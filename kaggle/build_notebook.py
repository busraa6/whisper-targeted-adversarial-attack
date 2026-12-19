"""Build the self-contained Kaggle notebook from the whisper_attack package.

    python kaggle/build_notebook.py            # full run (GPU)
    python kaggle/build_notebook.py --smoke    # 2 utterances, few steps, for a quick CPU check

Kaggle settings: GPU T4, internet on (the notebook downloads LibriSpeech and the Whisper models).
Output: whisper_attack_results.zip.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = "/kaggle/working"
MODULES = ["__init__.py", "audio.py", "attack.py", "run.py"]
SMOKE = "--smoke" in sys.argv
ARGS = "--n 2 --eps 0.01 --steps 4 --check-every 2 --transfer-model openai/whisper-tiny --no-amp" if SMOKE else ""


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


cells = [md("""
# Targeted adversarial attack on Whisper

Optimises a small, bounded perturbation of LibriSpeech utterances so that whisper-base transcribes a chosen
target sentence, for four L-infinity bounds and two targets, and tests transfer to whisper-small.
Settings: **GPU T4**, **Internet on**. Output: `whisper_attack_results.zip`.
"""), code(f"!pip install -q soundfile\n!mkdir -p {WORK}/whisper_attack && (nvidia-smi --query-gpu=name --format=csv,noheader || true)")]
cells += [code(f"%%writefile {WORK}/whisper_attack/{m}\n" + (ROOT / "whisper_attack" / m).read_text(encoding="utf-8"))
          for m in MODULES]
cells += [
    code(f"""
import subprocess
p = subprocess.run("cd {WORK} && python -m whisper_attack.run --data {WORK}/data --out {WORK}/results {ARGS} "
                   "2>&1 | grep -v -E 'attention mask|attention_mask|forced_decoder_ids|past_key_values|warnings.warn|max_new_tokens|generation_config|clean_up_tokenization|Loading weights|HF_TOKEN' "
                   "| tee {WORK}/run_log.txt", shell=True)
"""),
    code(f"""
import json, shutil
m = json.load(open("{WORK}/results/metrics.json"))
shutil.copy("{WORK}/run_log.txt", "{WORK}/results/run_log.txt")
shutil.make_archive("{WORK}/whisper_attack_results", "zip", "{WORK}/results")
for d in ("data", "whisper_attack", "results"):
    shutil.rmtree(f"{WORK}/{{d}}", ignore_errors=True)
print([(r["target"], r["eps"], r["success_rate"]) for r in m["runs"]])
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell{i}"
name = "whisper_attack_smoke.ipynb" if SMOKE else "whisper_attack_kaggle.ipynb"
(ROOT / "kaggle" / name).write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote kaggle/{name}")
