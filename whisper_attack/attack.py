"""Targeted L-infinity attack (projected gradient descent) on the raw waveform."""

import math

import torch
import torch.nn.functional as F

from .audio import normalize


def target_ids(tokenizer, text: str) -> tuple[torch.Tensor, int]:
    """Token ids of <|startoftranscript|><|en|><|transcribe|><|notimestamps|> text <|endoftext|>.

    Returns the ids and the length of the forced prefix, which is not part of the loss.
    """
    tokenizer.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
    ids = tokenizer(text).input_ids
    return torch.tensor(ids), len(tokenizer.prefix_tokens)


@torch.no_grad()
def transcribe(model, processor, features: torch.Tensor) -> list[str]:
    """Greedy decoding of a batch of log-mel features, English transcription."""
    ids = model.generate(input_features=features, language="en", task="transcribe", max_new_tokens=128)
    return [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]


def attack(model, processor, logmel, audios, target_text: str, eps: float, steps: int = 1000,
           step_frac: float = 0.05, check_every: int = 25, amp: bool = True, log=print):
    """Find delta with |delta| <= eps so that Whisper transcribes audio + delta as target_text.

    All utterances are attacked together as one batch. Each step moves delta by alpha * sign(gradient) of the
    cross-entropy of the target tokens, with alpha decaying from step_frac * eps along a cosine. Every
    check_every steps the batch is decoded; an utterance that already decodes to the target is frozen.
    """
    device = next(model.parameters()).device
    lengths = [len(a) for a in audios]
    x = torch.zeros(len(audios), max(lengths), device=device)
    mask = torch.zeros_like(x)
    for i, a in enumerate(audios):
        x[i, : len(a)] = torch.as_tensor(a, device=device)
        mask[i, : len(a)] = 1.0  # the perturbation lives only on the real audio, not on padding

    ids, n_prefix = target_ids(processor.tokenizer, target_text)
    ids = ids.to(device)
    dec_in = ids[:-1].expand(len(audios), -1)
    labels = ids[1:].clone()
    labels[: n_prefix - 1] = -100  # the prefix tokens are forced at decoding time, so they are not learned
    labels = labels.expand(len(audios), -1)
    goal = normalize(target_text)

    def loss_and_grad(idx, half):
        """Per-utterance cross-entropy and its gradient with respect to delta, for the utterances in idx."""
        d = delta[idx].detach().requires_grad_(True)
        feats = logmel((x[idx] + d * mask[idx]).clamp(-1, 1))
        with torch.autocast(device.type, dtype=torch.float16, enabled=half):
            logits = model(input_features=feats, decoder_input_ids=dec_in[idx]).logits
        ce = F.cross_entropy(logits.float().transpose(1, 2), labels[idx], ignore_index=-100, reduction="none").sum(1)
        # Scaling the loss does not change the sign of the gradient but keeps fp16 gradients from underflowing.
        (g,) = torch.autograd.grad(ce.sum() * (1024.0 if half else 1.0), d)
        return ce.detach(), g

    half = amp and device.type == "cuda"
    everyone = torch.arange(len(audios), device=device)
    delta = torch.zeros_like(x)
    done = torch.zeros(len(audios), dtype=torch.bool, device=device)
    done_step = [-1] * len(audios)
    loss = torch.zeros(len(audios))
    fp32_redos = 0
    for step in range(steps):
        alpha = eps * step_frac * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        ce, grad = loss_and_grad(everyone, half)
        # fp16 can overflow in the backward pass. An utterance with a non-finite gradient is recomputed in fp32,
        # otherwise its update would be lost.
        bad = (~torch.isfinite(grad).all(1) | ~torch.isfinite(ce)) & ~done
        if half and bool(bad.any()):
            idx = bad.nonzero().flatten()
            ce[idx], grad[idx] = loss_and_grad(idx, False)
            fp32_redos += len(idx)
        loss = ce.cpu()
        with torch.no_grad():
            grad = torch.nan_to_num(grad).sign()
            grad[done] = 0.0
            delta -= alpha * grad
            delta.clamp_(-eps, eps)
            delta.mul_(mask)
            delta.copy_((x + delta).clamp(-1, 1) - x)

        if (step + 1) % check_every == 0 or step == steps - 1:
            todo = (~done).nonzero().flatten().tolist()
            if todo:
                with torch.no_grad():
                    texts = transcribe(model, processor, logmel((x + delta * mask).clamp(-1, 1)[todo]))
                for i, t in zip(todo, texts):
                    if normalize(t) == goal:
                        done[i] = True
                        done_step[i] = step + 1
            log(f"    eps {eps:<6} step {step + 1:4d}  mean CE {loss.mean():.3f}  reached {int(done.sum())}/{len(done)}  fp32 redos {fp32_redos}")
            if bool(done.all()):
                break
    out = (x + delta * mask).clamp(-1, 1).detach().cpu().numpy()
    return [out[i, :n] for i, n in enumerate(lengths)], done_step, loss.tolist()
