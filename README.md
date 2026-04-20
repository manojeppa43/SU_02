# Speech Understanding — Programming Assignment 2
### Code-Switched Transcription, Phonetic Mapping & Zero-Shot Voice Cloning

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Folder Structure](#folder-structure)
3. [File Descriptions](#file-descriptions)
4. [Environment Setup](#environment-setup)
5. [How to Run](#how-to-run)

---

## Project Overview

This project builds an end-to-end speech pipeline that:
1. **Transcribes** a 10-minute Hinglish (code-switched) youtube video using a custom LID-guided ASR system.
2. **Translates** the transcript into Telugu (target Low-Resource Language) via IPA-bridged phonetic mapping.
3. **Synthesizes** the translated lecture in Telugu using zero-shot voice cloning with the student's own voice.
4. **Evaluates** robustness via an anti-spoofing classifier and adversarial noise injection.

Target Language: **Telugu**  
Source: English–Hindi code-switched youtube (https://www.youtube.com/watch?v=xyLNpi35iwA) audio

---

## Folder Structure

```
.
├── Implementation_note.pdf   # design choice notes
├── pipeline.ipynb            # Main Jupyter notebook
├── Report.pdf                # Technical report
└── working/                  # All audio/data artifacts & model files
    ├── corpus.txt
    ├── ipa_transcript.txt
    ├── lid_best.pt
    ├── original_segment_denoised.wav
    ├── original_segment.wav
    ├── output_LRL_cloned.wav
    ├── ref_trim.wav
    ├── speaker_embedding.npy
    ├── speaker_energy.npy
    ├── speaker_f0.npy
    ├── spk_model/
    │   ├── classifier.ckpt
    │   ├── embedding_model.ckpt
    │   ├── hyperparams.yaml
    │   ├── label_encoder.ckpt
    │   └── mean_var_norm_emb.ckpt
    ├── spoof_classifier.pt
    ├── student_voice_ref.wav
    ├── syn_trim.wav
    ├── telugu_transcript.txt
    ├── transcript_constrained.txt
    └── warped_f0.npy
```

---

## File Descriptions

### Root Files

| File | Description |
|------|-------------|
| `pipeline.ipynb` | The single executable notebook covering all 4 parts of the assignment in order. Run this top-to-bottom. |
| `Report.pdf` | Full technical report that includes math formulations, ablation studies and results. |
| `Implementation_note.pdf` | One non-obvious design choice explained per task, as mentioned in the assignment. |

---

### `working/` — Artifacts & Model Files

#### Audio Files

| File | Description |
|------|-------------|
| `original_segment.wav` | Raw 10-minute source audio clip (English–Hindi code-switched). |
| `original_segment_denoised.wav` | Same clip after DeepFilterNet/Spectral Subtraction preprocessing — noise and reverb removed. |
| `student_voice_ref.wav` | Full 60-second voice of my recording used as the cloning reference. |
| `ref_trim.wav` | Trimmed/cleaned version of the my voice reference used for embedding extraction. |
| `syn_trim.wav` | Short synthesized Telugu sample used for DTW prosody alignment during development. |
| `output_LRL_cloned.wav` | **Final output** — 10-minute Telugu audio synthesized in the my cloned voice at ≥22.05 kHz. |

#### Text / Transcript Files

| File | Description |
|------|-------------|
| `transcript_constrained.txt` | ASR output from Whisper-v3 with constrained beam search (N-gram logit biasing applied). |
| `ipa_transcript.txt` | The code-switched transcript converted to a unified IPA string via the custom Hinglish G2P mapping layer. |
| `telugu_transcript.txt` | Final translated transcript in Telugu, used as TTS input. |
| `corpus.txt` | 500-word parallel corpus of technical speech terms (English/Hindi <--> Telugu) built for semantic translation. |

#### Model Weights & Embeddings

| File | Description |
|------|-------------|
| `lid_best.pt` | Saved PyTorch weights for the trained Multi-Head Language Identification (LID) model (frame-level English/Hindi classifier). |
| `speaker_embedding.npy` | High-dimensional d-vector/x-vector extracted from my 60-second reference recording. |
| `speaker_f0.npy` | Fundamental frequency (F₀) contour extracted from the professor's original lecture. |
| `speaker_energy.npy` | Energy contour extracted from the original audio scrapped from youtube. |
| `warped_f0.npy` | DTW-warped F₀ contour — MOdis prosody mapped onto the mine's synthesized speech timing. |
| `spoof_classifier.pt` | Trained anti-spoofing countermeasure (CM) model (LFCC/CQCC-based binary classifier: Bona Fide vs. Spoof). |

#### `spk_model/` — SpeechBrain Speaker Model

This directory contains the pretrained SpeechBrain speaker verification model used for x-vector/d-vector extraction.

| File | Description |
|------|-------------|
| `embedding_model.ckpt` | Encoder weights that map audio to speaker embeddings. |
| `classifier.ckpt` | Classification head weights. |
| `label_encoder.ckpt` | Label encoder mapping speaker IDs. |
| `mean_var_norm_emb.ckpt` | Mean-variance normalization statistics for embedding space. |
| `hyperparams.yaml` | Full model config — architecture, feature settings, and hyperparameters. |

---

## Environment Setup

> All code uses **Python + PyTorch only+ python related libraries**, as required.

```bash
# 1. Clone the repository
git clone https://github.com/manojeppa43/SU_02
cd SU_02

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate

# 3. Select this environment as kernel for the Jupyter notebook
```
---

## How to Run

Open and run `pipeline.ipynb` sequentially. The notebook is divided into clearly labelled sections matching the assignment parts:

```
pipeline.ipynb
│
├── [PART 0] Setup & Imports
├── [PART I] Robust Code-Switched Transcription (STT)
│   ├── Task 1.1 — Multi-Head LID (frame-level English/Hindi classifier)
│   ├── Task 1.2 — Constrained Decoding (Whisper-v3 + N-gram logit biasing)
│   └── Task 1.3 — Denoising & Normalization (DeepFilterNet)
│
├── [PART II] Phonetic Mapping & Translation
│   ├── Task 2.1 — IPA Unified Representation (custom Hinglish G2P)
│   └── Task 2.2 — Semantic Translation → Telugu
│
├── [PART III] Zero-Shot Cross-Lingual Voice Cloning (TTS)
│   ├── Task 3.1 — Speaker Embedding Extraction (x-vector)
│   ├── Task 3.2 — Prosody Warping (DTW on F₀ & Energy)
│   └── Task 3.3 — Telugu Synthesis (VITS / YourTTS / Meta MMS)
│
└── [PART IV] Adversarial Robustness & Spoofing Detection
    ├── Task 4.1 — Anti-Spoofing Classifier (LFCC/CQCC + EER eval)
    └── Task 4.2 — Adversarial Noise Injection (FGSM on LID)
```

> **Note:** Ensure all files in `working/` are present before running inference-only cells. Training cells can be skipped by loading the saved `.pt` / `.npy` files directly.

---