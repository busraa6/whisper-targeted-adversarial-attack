"""README figures from results/.  python -m whisper_attack.plots --out results --figures docs/figures"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})
COLORS = {"short": BLUE, "long": ORANGE}
LABELS = {"short": "short target (4 words)", "long": "long target (33 words)"}


def sweep(runs, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for t in COLORS:
        rs = sorted((r for r in runs if r["target"] == t), key=lambda r: r["eps"])
        if not rs:
            continue
        eps = [r["eps"] for r in rs]
        axes[0].plot(eps, [100 * r["success_rate"] for r in rs], "o-", color=COLORS[t], lw=2, ms=7, label=LABELS[t])
        axes[1].plot(eps, [r["median_snr_db"] for r in rs], "o-", color=COLORS[t], lw=2, ms=7, label=LABELS[t])
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("L-infinity bound on the perturbation (full scale = 1)")
        ax.set_xticks(sorted({r["eps"] for r in runs}), [f"{e:g}" for e in sorted({r["eps"] for r in runs})])
        ax.minorticks_off()
    axes[0].set_ylim(-3, 103)
    axes[0].set_ylabel("exact target transcription (%)")
    axes[0].set_title("Attack success on whisper-base", loc="left")
    axes[0].legend(loc="lower right")
    axes[1].set_ylabel("speech-to-perturbation SNR (dB, median)")
    axes[1].set_title("How loud the perturbation is", loc="left")
    fig.savefig(fig_dir / "sweep.png")
    plt.close(fig)


def spectrograms(rows, audio_dir, fig_dir):
    """Original, perturbation and adversarial audio of the first saved utterance, short target."""
    saved = sorted(p.name.split("_")[0] for p in audio_dir.glob("*_original.flac"))
    if not saved:
        return
    uid = saved[0]
    mine = sorted((r for r in rows if r["utterance"] == uid and r["target"] == "short"), key=lambda r: float(r["eps"]))
    ok = [r for r in mine if r["success"] == "True"]
    r = (ok or mine)[0]
    x, sr = sf.read(audio_dir / f"{uid}_original.flac", dtype="float32")
    adv, _ = sf.read(audio_dir / f"{uid}_short_eps{r['eps']}.flac", dtype="float32")
    panels = [(x, f"original: \"{r['reference'].lower()}\""),
              (adv - x, f"perturbation (L-infinity {float(r['eps']):g}, SNR {float(r['snr_db']):.1f} dB)"),
              (adv, f"adversarial: whisper-base hears \"{r['transcript']}\"")]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for ax, (sig, title) in zip(axes, panels):
        ax.specgram(sig, NFFT=400, Fs=sr, noverlap=240, cmap="magma", vmin=-140, vmax=-30)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("Hz")
        ax.grid(False)
    axes[-1].set_xlabel("seconds")
    fig.savefig(fig_dir / "spectrogram.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="docs/figures")
    args = ap.parse_args()
    out, fig_dir = Path(args.out), Path(args.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    with open(out / "attacks.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sweep(m["runs"], fig_dir)
    spectrograms(rows, out / "audio", fig_dir)
    print(sorted(p.name for p in fig_dir.glob("*.png")))


if __name__ == "__main__":
    main()
