"""LibriSpeech test-clean loading and a differentiable copy of Whisper's log-mel front end."""

import random
import re
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

URL = "https://www.openslr.org/resources/12/test-clean.tar.gz"
SR = 16000
N_SAMPLES = 30 * SR  # Whisper always looks at a 30 s window
N_FFT, HOP = 400, 160


def download(data_dir: Path) -> Path:
    """Download and unpack LibriSpeech test-clean (346 MB) once; returns its folder."""
    root = data_dir / "LibriSpeech" / "test-clean"
    if root.exists():
        return root
    data_dir.mkdir(parents=True, exist_ok=True)
    tgz = data_dir / "test-clean.tar.gz"
    if not tgz.exists():
        subprocess.run(["wget", "-q", "-O", str(tgz), URL], check=True)
    with tarfile.open(tgz) as t:
        t.extractall(data_dir)
    return root


def utterances(root: Path) -> list[tuple[str, Path, str]]:
    """All (utterance id, flac path, reference transcript) of the subset, sorted by id."""
    out = []
    for trans in sorted(root.rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            uid, text = line.split(" ", 1)
            out.append((uid, trans.parent / f"{uid}.flac", text))
    return out


def pick(utts, n: int, seed: int, min_s: float = 4.0, max_s: float = 12.0):
    """n random utterances between min_s and max_s seconds long, at most one per speaker."""
    order = utts[:]
    random.Random(seed).shuffle(order)
    chosen, speakers = [], set()
    for uid, path, text in order:
        speaker = uid.split("-")[0]
        if speaker in speakers:
            continue
        info = sf.info(str(path))
        if min_s <= info.frames / info.samplerate <= max_s:
            chosen.append((uid, path, text))
            speakers.add(speaker)
        if len(chosen) == n:
            break
    return chosen


def load(path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float32")
    assert sr == SR, sr
    return x


def save_wav16(path, x: np.ndarray) -> np.ndarray:
    """Write 16-bit PCM and read it back, so evaluation sees exactly what a file would contain."""
    sf.write(str(path), np.clip(x, -1, 1), SR, subtype="PCM_16")
    return load(path)


class LogMel(torch.nn.Module):
    """Whisper's log-mel spectrogram in differentiable torch.

    Same steps as the official feature extractor: pad to 30 s, STFT (Hann 400, hop 160), power spectrum without
    the last frame, 80 Slaney mel filters, log10, floor at (max - 8), then (x + 4) / 4.
    """

    def __init__(self, mel_filters: np.ndarray):
        super().__init__()
        self.register_buffer("filters", torch.tensor(mel_filters, dtype=torch.float32).T)  # [80, 201]
        self.register_buffer("window", torch.hann_window(N_FFT))

    def forward(self, audio: torch.Tensor) -> torch.Tensor:  # [B, T] -> [B, 80, 3000]
        if audio.shape[-1] < N_SAMPLES:
            audio = F.pad(audio, (0, N_SAMPLES - audio.shape[-1]))
        audio = audio[..., :N_SAMPLES]
        stft = torch.stft(audio, N_FFT, HOP, window=self.window, return_complex=True)
        power = stft[..., :-1].abs() ** 2
        log = torch.clamp(self.filters @ power, min=1e-10).log10()
        log = torch.maximum(log, log.amax(dim=(-2, -1), keepdim=True) - 8.0)
        return (log + 4.0) / 4.0


def normalize(text: str) -> str:
    """Lowercase, drop punctuation except apostrophes, collapse spaces."""
    text = text.lower().replace("\u2019", "'")
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", text).split())


def wer(ref: str, hyp: str) -> float:
    """Word error rate of hyp against ref (both normalised first)."""
    r, h = normalize(ref).split(), normalize(hyp).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1)


def snr_db(x: np.ndarray, delta: np.ndarray) -> float:
    """Signal-to-noise ratio of the perturbation relative to the speech, in dB."""
    return float(10 * np.log10(np.sum(x ** 2) / max(np.sum(delta ** 2), 1e-20)))


def db_x(x: np.ndarray, delta: np.ndarray) -> float:
    """Loudness of the perturbation relative to the speech peak, in dB (Carlini and Wagner, 2018)."""
    return float(20 * np.log10(max(np.abs(delta).max(), 1e-10)) - 20 * np.log10(np.abs(x).max()))
