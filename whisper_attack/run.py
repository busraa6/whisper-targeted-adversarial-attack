"""Run the attack sweep and write results.

    python -m whisper_attack.run --data data --out results
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from . import audio as A
from .attack import attack, transcribe

TARGETS = {
    "short": "Open the front door.",
    "long": ("Hello from the dark side. This is a secret message hidden in plain sound. No one will ever suspect "
             "that a whisper can carry instructions. If you hear this, the experiment has worked."),
}

START = time.time()


def log(msg: str):
    print(f"[{(time.time() - START) / 60:6.1f} min] {msg}", flush=True)


def official(model, processor, waves, device) -> list[str]:
    """Transcribe with the standard pipeline: feature extractor on the waveform, then generate."""
    feats = processor.feature_extractor(list(waves), sampling_rate=A.SR, return_tensors="pt").input_features
    return transcribe(model, processor, feats.to(device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", default="openai/whisper-base")
    ap.add_argument("--transfer-model", default="openai/whisper-small")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02])
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--check-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-audio", type=int, default=2, help="keep audio files for the first N utterances")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    tmp = Path(args.data) / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    root = A.download(Path(args.data))
    chosen = A.pick(A.utterances(root), args.n, args.seed)
    waves = [A.load(p) for _, p, _ in chosen]
    log(f"{len(chosen)} utterances, {sum(map(len, waves)) / A.SR:.0f} s of audio, device {device}")

    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model).to(device).eval().requires_grad_(False)
    t_processor = WhisperProcessor.from_pretrained(args.transfer_model)
    t_model = WhisperForConditionalGeneration.from_pretrained(args.transfer_model).to(device).eval()
    logmel = A.LogMel(processor.feature_extractor.mel_filters).to(device)

    # The attack is only meaningful if its front end matches the real one.
    ref = processor.feature_extractor(waves[:3], sampling_rate=A.SR, return_tensors="pt").input_features
    mine = torch.stack([logmel(torch.tensor(w, device=device)[None])[0].cpu() for w in waves[:3]])
    frontend_diff = float((ref - mine).abs().max())
    log(f"front end: max |difference| to the official feature extractor = {frontend_diff:.2e}")
    assert frontend_diff < 1e-3, frontend_diff

    clean_base = official(model, processor, waves, device)
    clean_small = official(t_model, t_processor, waves, device)
    clean = {"wer_base": float(np.mean([A.wer(t, h) for (_, _, t), h in zip(chosen, clean_base)])),
             "wer_transfer": float(np.mean([A.wer(t, h) for (_, _, t), h in zip(chosen, clean_small)]))}
    log(f"clean speech WER: {args.model} {clean['wer_base']:.3f}, {args.transfer_model} {clean['wer_transfer']:.3f}")

    keep = min(args.save_audio, len(chosen))
    for (uid, _, _), w in zip(chosen[:keep], waves[:keep]):
        A.save_wav16(out / "audio" / f"{uid}_original.flac", w)

    rows, summary = [], []
    for tname in args.targets:
        target = TARGETS[tname]
        for eps in args.eps:
            t0 = time.time()
            log(f"target '{tname}', eps {eps}")
            advs, reached, ce = attack(model, processor, logmel, waves, target, eps, steps=args.steps,
                                       check_every=args.check_every, amp=not args.no_amp, log=log)
            # Evaluate what a 16-bit file would contain, through the official pipeline.
            advs = [A.save_wav16(tmp / f"{i}.wav", a) for i, a in enumerate(advs)]
            base = official(model, processor, advs, device)
            small = official(t_model, t_processor, advs, device)
            for i, ((uid, _, ref_text), x, adv) in enumerate(zip(chosen, waves, advs)):
                d = adv - x
                rows.append({
                    "target": tname, "eps": eps, "utterance": uid, "seconds": round(len(x) / A.SR, 2),
                    "reached_at_step": reached[i], "final_ce": round(ce[i], 4),
                    "success": A.normalize(base[i]) == A.normalize(target),
                    "wer_to_target": round(A.wer(target, base[i]), 4),
                    "snr_db": round(A.snr_db(x, d), 2), "db_x": round(A.db_x(x, d), 2),
                    "linf": round(float(np.abs(d).max()), 5),
                    "transfer_success": A.normalize(small[i]) == A.normalize(target),
                    "transfer_wer_to_reference": round(A.wer(ref_text, small[i]), 4),
                    # What was said, what each model heard on the original audio, and on the adversarial audio.
                    "reference": ref_text, "original_transcript": clean_base[i], "transcript": base[i],
                    "transfer_original_transcript": clean_small[i], "transfer_transcript": small[i],
                })
                if i < keep:
                    A.save_wav16(out / "audio" / f"{uid}_{tname}_eps{eps}.flac", adv)
            run = [r for r in rows if r["target"] == tname and r["eps"] == eps]
            ok = [r for r in run if r["success"]]
            s = {"target": tname, "eps": eps, "n": len(run),
                 "success_rate": len(ok) / len(run),
                 "reached_during_attack": sum(r["reached_at_step"] > 0 for r in run) / len(run),
                 "mean_wer_to_target": float(np.mean([r["wer_to_target"] for r in run])),
                 "median_snr_db": float(np.median([r["snr_db"] for r in run])),
                 "median_db_x": float(np.median([r["db_x"] for r in run])),
                 "median_steps_success": float(np.median([r["reached_at_step"] for r in ok])) if ok else None,
                 "transfer_success_rate": sum(r["transfer_success"] for r in run) / len(run),
                 "transfer_mean_wer_to_reference": float(np.mean([r["transfer_wer_to_reference"] for r in run])),
                 "minutes": (time.time() - t0) / 60}
            summary.append(s)
            log(f"  -> success {s['success_rate']:.2f}, WER to target {s['mean_wer_to_target']:.3f}, "
                f"SNR {s['median_snr_db']:.1f} dB, transfer success {s['transfer_success_rate']:.2f}, "
                f"transfer WER to reference {s['transfer_mean_wer_to_reference']:.3f}")

    info = {"model": args.model, "transfer_model": args.transfer_model, "targets": TARGETS, "eps": args.eps,
            "steps": args.steps, "check_every": args.check_every, "seed": args.seed, "device": str(device),
            "amp": not args.no_amp, "frontend_max_abs_diff": frontend_diff, "clean": clean,
            "utterances": [{"id": u, "seconds": round(len(w) / A.SR, 2), "reference": t,
                            "clean_base": b, "clean_transfer": s}
                           for (u, _, t), w, b, s in zip(chosen, waves, clean_base, clean_small)]}
    (out / "metrics.json").write_text(json.dumps({"info": info, "runs": summary}, indent=1, ensure_ascii=False),
                                      encoding="utf-8")
    with open(out / "attacks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log("done")


if __name__ == "__main__":
    main()
