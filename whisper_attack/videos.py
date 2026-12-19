"""Short listening videos for the README: original clip, then the attacked versions, with what Whisper hears.

    python -m whisper_attack.videos --out results --videos docs/videos

GitHub plays video in a README but not audio, so every sample is a video of its spectrogram with the sound.
The audio track is AAC for listening only; the exact adversarial files are the FLAC files in results/audio/.
"""

import argparse
import csv
import subprocess
import tempfile
import textwrap
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

INK, INK2, ACCENT = "#191919", "#666666", "#c0392b"
GAP = 0.8  # seconds of silence between the parts


def frame(path, sig, sr, part, n_parts, title, said, heard, attacked):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.04, 0.93, f"part {part} of {n_parts}", color=INK2, fontsize=14)
    fig.text(0.04, 0.86, title, color=ACCENT if attacked else INK, fontsize=24, weight="bold")
    fig.text(0.04, 0.79, "said:  " + "\n           ".join(textwrap.wrap(said, 95)), color=INK2, fontsize=13,
             va="top")
    fig.text(0.04, 0.68, "whisper-base hears:", color=INK, fontsize=14, weight="bold", va="top")
    fig.text(0.04, 0.635, "\n".join(textwrap.wrap(f"\"{heard}\"", 80)), color=ACCENT if attacked else INK,
             fontsize=17, va="top")
    ax = fig.add_axes([0.06, 0.08, 0.9, 0.36])
    ax.specgram(sig, NFFT=400, Fs=sr, noverlap=240, cmap="magma", vmin=-140, vmax=-30)
    ax.set_ylabel("Hz", color=INK2)
    ax.set_xlabel("seconds", color=INK2)
    ax.tick_params(colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def video(rows, audio_dir, uid, out_path):
    """Original, then the short and the long target at the smallest bound where each succeeded."""
    x, sr = sf.read(audio_dir / f"{uid}_original.flac", dtype="float32")
    mine = [r for r in rows if r["utterance"] == uid]
    said = mine[0]["reference"].capitalize()
    parts = [(x, "Original recording", mine[0]["original_transcript"], False)]
    for target in ("short", "long"):
        ok = sorted((r for r in mine if r["target"] == target and r["success"] == "True"),
                    key=lambda r: float(r["eps"]))
        if ok:
            r = ok[0]
            adv, _ = sf.read(audio_dir / f"{uid}_{target}_eps{r['eps']}.flac", dtype="float32")
            title = f"Attacked: L-infinity bound {float(r['eps']):g}, SNR {float(r['snr_db']):.0f} dB"
            parts.append((adv, title, r["transcript"], True))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        lines, audio = [], []
        for k, (sig, title, heard, attacked) in enumerate(parts, 1):
            frame(tmp / f"{k}.png", sig, sr, k, len(parts), title, said, heard, attacked)
            seg = np.concatenate([sig, np.zeros(int(GAP * sr), dtype=np.float32)])
            audio.append(seg)
            lines += [f"file '{k}.png'", f"duration {len(seg) / sr:.3f}"]
        lines.append(f"file '{len(parts)}.png'")  # the concat demuxer needs the last image twice
        (tmp / "list.txt").write_text("\n".join(lines) + "\n")
        sf.write(tmp / "audio.wav", np.concatenate(audio), sr, subtype="PCM_16")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                        "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-i", str(tmp / "audio.wav"),
                        "-vf", "fps=10,format=yuv420p", "-c:v", "libx264", "-c:a", "aac", "-b:a", "160k",
                        "-ar", "44100", "-shortest", "-movflags", "+faststart", str(out_path)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--videos", default="docs/videos")
    args = ap.parse_args()
    out, vid_dir = Path(args.out), Path(args.videos)
    vid_dir.mkdir(parents=True, exist_ok=True)
    with open(out / "attacks.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for p in sorted((out / "audio").glob("*_original.flac")):
        uid = p.name.split("_")[0]
        video(rows, out / "audio", uid, vid_dir / f"{uid}.mp4")
        print(vid_dir / f"{uid}.mp4")


if __name__ == "__main__":
    main()
