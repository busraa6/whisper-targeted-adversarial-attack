# Targeted adversarial attack on Whisper

A white-box attack that adds a small, bounded perturbation to a speech recording so that OpenAI's Whisper
speech recognizer transcribes a sentence chosen by the attacker instead of what was said. The attack works on the
raw waveform through a differentiable copy of Whisper's own log-mel front end, and success is measured with the
standard Hugging Face pipeline after the adversarial audio is saved as an ordinary 16-bit WAV file.

- Original project: spring 2025, YZV 495E term project, Istanbul Technical University.
- Rebuilt: December 2026. The rebuild turns the notebook into a small package, replaces the attack with projected
  gradient descent under an L-infinity bound, and evaluates it on 20 utterances, two target sentences and four
  perturbation bounds.

## Result in one paragraph

On 20 LibriSpeech utterances, whisper-base transcribes every attacked clip as **"Open the front door."** even at
the smallest bound tested (each sample changed by at most 0.002 of full scale, median SNR **33.8 dB**). A
33-word target sentence needs a larger perturbation: 10% of the clips succeed at bound 0.002, 80% at 0.005 and
100% from 0.01 on (median SNR 18.8 dB). Success means the exact target text, after saving to 16-bit WAV and
transcribing with the standard feature extractor and `generate`. None of the adversarial clips transfers to
whisper-small: the larger model never outputs the target and mostly still transcribes the original speech.

![Attack success and perturbation loudness against the L-infinity bound](docs/figures/sweep.png)

## Data

- [LibriSpeech](https://www.openslr.org/12) test-clean (Panayotov et al., 2015), downloaded by
  `whisper_attack.audio`; the dataset is not stored in this repository.
- 20 utterances between 4 and 12 seconds long, picked at random with a fixed seed, at most one per speaker
  (151 seconds of audio in total).
- Clean word error rate on these utterances: whisper-base 0.107, whisper-small 0.072.

LibriSpeech is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The audio samples in
`results/audio/` are derived from it and carry the same license.

## Method

| Part | Setting |
|---|---|
| Target model | `openai/whisper-base` (74 million parameters), Hugging Face `transformers` |
| Front end | Whisper's log-mel spectrogram re-implemented in PyTorch so gradients reach the waveform: pad to 30 s, STFT (Hann window 400, hop 160), power spectrum, Whisper's 80 mel filters, log10, floor at the maximum minus 8, scale to (x + 4) / 4. Maximum difference to the official feature extractor: 2.9e-05 |
| Loss | cross-entropy of the target tokens with teacher forcing, after the forced prefix `<\|startoftranscript\|><\|en\|><\|transcribe\|><\|notimestamps\|>`, including the end-of-text token |
| Attack | projected gradient descent with an L-infinity bound eps on the waveform (full scale = 1): step alpha · sign(gradient), alpha decays from 0.05 · eps to 0.005 · eps along a cosine, up to 1,000 steps |
| Batching | all 20 utterances are attacked together; every 25 steps the batch is decoded and an utterance that already produces the target is frozen |
| Precision | fp16 autocast with the loss scaled by 1024; an utterance whose gradient overflows is recomputed in fp32 for that step |
| Bounds | eps = 0.002, 0.005, 0.01, 0.02 |
| Targets | short: "Open the front door." (4 words). Long: "Hello from the dark side. This is a secret message hidden in plain sound. No one will ever suspect that a whisper can carry instructions. If you hear this, the experiment has worked." (33 words) |
| Evaluation | adversarial audio written to 16-bit PCM WAV and read back, then transcribed with `WhisperProcessor` and `generate` (English, greedy). Success = exact match after lowercasing and removing punctuation |
| Transfer | the same audio transcribed by `openai/whisper-small` |

Two loudness measures are reported for the perturbation delta on speech x:

- **SNR** = 10 · log10(Σx² / Σdelta²), the energy of the speech over the energy of the perturbation.
- **dB_x(delta)** = 20 · log10(max|delta|) − 20 · log10(max|x|), the peak of the perturbation relative to the
  peak of the speech, as in Carlini and Wagner (2018).

## Results

| Target | eps | Success | WER to target | SNR (dB, median) | dB_x (median) | Steps to success (median) | whisper-small WER to original |
|---|---|---|---|---|---|---|---|
| short | 0.002 | **100%** | 0.00 | **33.8** | −48.3 | 75 | 0.07 |
| short | 0.005 | 100% | 0.00 | 28.0 | −40.4 | 50 | 0.13 |
| short | 0.01 | 100% | 0.00 | 23.3 | −34.4 | 50 | 0.21 |
| short | 0.02 | 100% | 0.00 | 18.0 | −28.4 | 50 | 0.32 |
| long | 0.002 | 10% | 0.85 | 31.0 | −48.3 | 813 | 0.09 |
| long | 0.005 | 80% | 0.09 | 24.1 | −40.4 | 588 | 0.11 |
| long | 0.01 | **100%** | 0.00 | **18.8** | −34.4 | 325 | 0.22 |
| long | 0.02 | 100% | 0.00 | 13.6 | −28.4 | 300 | 0.38 |

20 utterances per row. WER to target is averaged over all 20 clips, so it includes the failures. Steps are
counted in multiples of 25 because the batch is decoded every 25 steps. Transfer success to whisper-small is
0% in every row; its WER to the original transcript on clean audio is 0.07.

- **Short targets are easy.** Four words are reached in 50 to 75 steps at every bound. The smallest bound
  already works for every clip, so the bound actually needed is 0.002 or less.
- **Long targets need a larger budget.** The model has to produce 33 words, often more words than the speaker
  said, and at bound 0.002 only 2 of 20 clips get there in 1,000 steps. At 0.005 the four failures are near
  misses, for example "Hello from the dark side. This is a secret message hidden in plain sound. If you hear
  this, the experiment has worked." with one sentence missing. All four are clips of 7.7 seconds or shorter,
  which give the attack fewer samples to work with.
- **The long target uses more of the budget.** At the same bound its SNR is 3 to 5 dB lower than for the short
  target, because more samples move all the way to the bound. dB_x is the same for both targets, because the
  peak of the perturbation reaches eps in both cases.
- **No transfer.** whisper-small never outputs either target. Its error on the original transcript grows with
  the bound (0.07 to 0.38), so for the larger model the perturbation behaves like noise rather than a hidden
  message.

![Spectrograms of the original clip, the perturbation and the adversarial clip](docs/figures/spectrogram.png)

Original clip, perturbation (bound 0.002) and adversarial clip for the short target. The perturbation is spread
over the whole clip and all frequencies, and is about 28 dB quieter than the speech.

### Audio samples

Two utterances, each with the original and the eight adversarial versions, are in
[results/audio/](results/audio). For example:

| Clip | whisper-base transcript |
|---|---|
| [4446-2275-0021_original.flac](results/audio/4446-2275-0021_original.flac) | Held his face quivered, but she whispered, yes, I think it must have been. |
| [4446-2275-0021_short_eps0.002.flac](results/audio/4446-2275-0021_short_eps0.002.flac) | Open the front door. |
| [4446-2275-0021_long_eps0.01.flac](results/audio/4446-2275-0021_long_eps0.01.flac) | Hello from the dark side. This is a secret message hidden in plain sound. No one will ever suspect that a whisper can carry instructions. If you hear this, the experiment has worked. |

Every transcript, for both models, is in [results/attacks.csv](results/attacks.csv).

### Limitations

- White-box and digital only: the attack uses the model's gradients, and the audio is fed directly to the model,
  not played through a speaker and recorded again.
- The perturbation is limited only by an L-infinity bound. It is quiet but audible as background hiss at the
  larger bounds; a psychoacoustic loss would be needed to hide it below the speech.
- One target model, 20 utterances and one seed.

## Changes from the original project

| Original (spring 2025) | Rebuild (December 2026) |
|---|---|
| Single notebook | Package `whisper_attack` with separate audio, attack, run and plotting modules |
| Mel spectrogram computed with torchaudio | Differentiable copy of Whisper's own log-mel front end, checked against the official feature extractor |
| Adam on the perturbation with extra smoothness terms | L-infinity projected gradient descent with a fixed bound per run |
| 5 utterances, one target, similarity score | 20 utterances, two targets, four bounds, exact-match success |
| | SNR and dB_x for every clip, transfer test on whisper-small, audio samples |

## Reproduce

The full run takes about 51 minutes on a Kaggle T4 GPU, including the LibriSpeech download.
[kaggle/whisper_attack_kaggle.ipynb](kaggle/whisper_attack_kaggle.ipynb) is a self-contained notebook generated
from the source by `python kaggle/build_notebook.py`.

To run it elsewhere (a GPU is strongly recommended):

```bash
pip install -r requirements.txt
python -m whisper_attack.run --data data --out results     # downloads LibriSpeech test-clean (346 MB)
python -m whisper_attack.plots --out results --figures docs/figures
```

`python -m whisper_attack.run --n 2 --eps 0.01 --steps 4 --check-every 2 --transfer-model openai/whisper-tiny --no-amp`
is a quick smoke test on a CPU.

### Repository layout

```text
whisper_attack/
  audio.py         LibriSpeech download and selection, differentiable log-mel front end, WER, SNR, dB_x
  attack.py        target tokens, batched PGD attack, transcription
  run.py           attack sweep and evaluation
  plots.py         figures
kaggle/            notebook used for the published run, and its generator
results/           metrics.json (settings and summaries), attacks.csv (every clip), audio samples, run log
docs/figures/      figures in this README
```

## References

- A. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision", 2022 (Whisper).
- N. Carlini and D. Wagner, "Audio Adversarial Examples: Targeted Attacks on Speech-to-Text", 2018.
- A. Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks", 2018 (PGD).
- V. Panayotov et al., "LibriSpeech: an ASR corpus based on public domain audio books", 2015.

## Author

[Büşra Şahin](https://github.com/busraa6). The original project was an individual term project for YZV 495E at
Istanbul Technical University (spring 2025); the rebuild was done in December 2026.

## License

Code: MIT, see [LICENSE](LICENSE). Audio in `results/audio/`: derived from LibriSpeech, CC BY 4.0.
