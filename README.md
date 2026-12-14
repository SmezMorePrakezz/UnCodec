# UnCodec

**UnCodec** is an AI audio restoration tool that reconstructs lossy compressed and low-bitdepth audio—covering **YouTube Opus (`251`)**, **YouTube AAC (`140`)**, **CBR MP3 (`64k–192k`)**, **AAC-LC (`32k–192k`)**, **OGG Vorbis (`32k–320k`)**, and **PlayStation CD-XA (`4-bit ADPCM`)**—back into **48 kHz, 24-bit stereo WAV**.

> **Origin & Versatility:** UnCodec was originally designed specifically to restore **YouTube 128 kbps Opus (`251`)**. Because its **Mid/Side + Left/Right** architecture directly mirrors how perceptual codecs allocate and quantize stereo information—and works as a 2D complex denoiser + bandwidth extender—it proved effective across other **Joint-Stereo codecs** (AAC, MP3, Vorbis) as well as **non-joint-stereo ADPCM** (PlayStation CD-XA). You are encouraged to experiment with preparing datasets and training on additional codecs or genres!

Instead of relying on simple EQ boosts or exciter filters, UnCodec operates in the **2D complex time-frequency domain** using sub-harmonic conditioning and tonal/stochastic separation to rebuild missing high frequencies, remove quantization noise, and restore stereo imaging and transient sharpness.

---

## Pre-Trained Checkpoints (`models/`)

All pre-trained checkpoints are hosted on Hugging Face ([Smez/UnCodec](https://huggingface.co/Smez/UnCodec/tree/main)) and were trained for 100 epochs on **500+ true-lossless contemporary music tracks**.

| Checkpoint | Target Codec | Download | Local Path | Windows Launcher |
| :--- | :--- | :--- | :--- | :--- |
| `ytopus251-e100.pt` | YouTube Opus (`251`, 128 kbps VBR) | [Download](https://huggingface.co/Smez/UnCodec/resolve/main/models/ytopus251-e100.pt) | `models/ytopus251-e100.pt` | `3.1_restore-opus.bat` |
| `ytaac140-e100.pt` | YouTube AAC (`140`, ~112–160k LC) | [Download](https://huggingface.co/Smez/UnCodec/resolve/main/models/ytaac140-e100.pt) | `models/ytaac140-e100.pt` | `3.2_restore-aac.bat` |
| `mp3-e100.pt` | CBR MP3 (`64k–192k`, Joint & L/R Stereo) | [Download](https://huggingface.co/Smez/UnCodec/resolve/main/models/mp3-e100.pt) | `models/mp3-e100.pt` | `3.3_restore-mp3.bat` |
| `aaclc-e100.pt` | AAC-LC (`32k–192k`, varied encoder flags) | [Download](https://huggingface.co/Smez/UnCodec/resolve/main/models/aaclc-e100.pt) | `models/aaclc-e100.pt` | `3.4_restore-aaclc.bat` |
| `vorbis-e100.pt` | OGG Vorbis (`32k–320k`, VBR & Managed) | [Download](https://huggingface.co/Smez/UnCodec/resolve/main/models/vorbis-e100.pt) | `models/vorbis-e100.pt` | `3.5_restore-vorbis.bat` |
| `psx_xa-e100.pt` | PlayStation CD-XA (`37.8k / 18.9k`, 4-bit ADPCM) | [Download](https://huggingface.co/Smez/UnCodec/resolve/main/models/psx_xa-e100.pt) | `models/psx_xa-e100.pt` | `3.6_restore-psx_xa.bat` |

### How to Install the Checkpoints

**Option 1: Manual Download**
1. Create a `models` folder inside your `UnCodec` root directory (if it doesn't exist).
2. Download the `.pt` files you need from the table above and place them inside `UnCodec/models/`:
   ```text
   UnCodec/
   └── models/
       ├── ytopus251-e100.pt
       ├── ytaac140-e100.pt
       ├── mp3-e100.pt
       ├── aaclc-e100.pt
       ├── vorbis-e100.pt
       └── psx_xa-e100.pt
   ```

**Option 2: Command Line (`curl`)**

*Windows (Command Prompt):*
```bat
if not exist models mkdir models
curl -L -o models\ytopus251-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/ytopus251-e100.pt
curl -L -o models\ytaac140-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/ytaac140-e100.pt
curl -L -o models\mp3-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/mp3-e100.pt
curl -L -o models\aaclc-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/aaclc-e100.pt
curl -L -o models\vorbis-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/vorbis-e100.pt
curl -L -o models\psx_xa-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/psx_xa-e100.pt
```

*Linux / macOS:*
```bash
mkdir -p models
curl -L -o models/ytopus251-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/ytopus251-e100.pt
curl -L -o models/ytaac140-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/ytaac140-e100.pt
curl -L -o models/mp3-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/mp3-e100.pt
curl -L -o models/aaclc-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/aaclc-e100.pt
curl -L -o models/vorbis-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/vorbis-e100.pt
curl -L -o models/psx_xa-e100.pt https://huggingface.co/Smez/UnCodec/resolve/main/models/psx_xa-e100.pt
```

> **Want to specialize on a different genre?** These checkpoints are tuned for modern pop, electronic, rock, and vocal-heavy mixes. You can fine-tune them or train from scratch on **classical music, EDM, acoustic/jazz, retro game soundtracks, or speech**.

---

## Key Features

- **6 Built-In Codec Pipelines:**
  - **YouTube Opus (`yt_opus251`)**: 128 kbps VBR Opus (`48 kHz`)
  - **YouTube AAC (`yt_aac140`)**: `112k–160k` AAC-LC (`44.1 kHz`, `14–17 kHz` varied cutoff)
  - **All-Rounder MP3 (`mp3`)**: CBR `64k–192k` (`libmp3lame`, Joint Stereo & L/R Stereo, weighted `q` `0–9`)
  - **All-Rounder AAC-LC (`aac_lc`)**: `32k–192k` (`44.1 / 48 kHz`, randomized M/S, Intensity Stereo, PNS, TNS, coder)
  - **All-Rounder OGG Vorbis (`vorbis`)**: `32k–320k` VBR (`q -1` to `9`) & Managed Bitrate with randomized impulse block bias
  - **PlayStation CD-XA (`psx_xa`)**: 4-bit ADPCM at `37,800 Hz` / `18,900 Hz` (uses `psxavenc.exe` when present, or FFmpeg `adpcm_ms` / `adpcm_ima_wav` fallback)
- **True-Lossless Dataset Guard & Bandwidth Stretch:** Automatically detects transcoded ("fake lossless") sources (`< 18 kHz`) and skips them, while varispeed-stretching rolled-off CDs (e.g., `20 kHz`) to full `48 kHz` (`24 kHz` Nyquist) before codec degradation.
- **High-Precision SoX Resampling & Exact Sample Alignment:** Uses `libsoxr` (`precision=28`, `cutoff=0.96`, `cheby=1`) and zero-phase `400 Hz – 12 kHz` bandpass FFT cross-correlation with post-alignment verification (`verify_lag == 0`) so degraded and lossless pairs align to the exact sample.
- **Click-Free Batched Inference:** Restores arbitrarily long audio files (including direct `.xa`/`.str` rips) using 50%-overlapping Hann-windowed chunks with FP16 GPU acceleration.
- **Windows Batch Launchers:** Includes ready-to-use `.bat` scripts with drag-and-drop support.

---

## How It Works

### 1. Mid/Side + 2D Complex Representation (`model.py`)
Lossy codecs allocate bits asymmetrically between the **Mid** (`M = (L + R) / 2`) and **Side** (`S = (L - R) / 2`) channels—preserving Mid relatively well while heavily quantizing or discarding high-frequency Side details.
- UnCodec converts stereo audio to **Mid/Side**, computes a `2048`-pt STFT (`hop = 512`), and applies `0.3` power-law complex compression (`|X|^0.3`) so quiet high-frequency harmonics remain clearly visible alongside loud bass.
- **Sub-Harmonic Folding:** Lower-frequency Mid (`f/2` to `f/8`) and Side (`f/2` to `f/4`) magnitudes are linearly sampled and stacked alongside `[M_re, M_im, S_re, S_im]` and a normalized frequency coordinate channel (`14` channels total). This lets 2D convolutions directly inspect intact lower harmonic combs when reconstructing wiped-out high-frequency bands.

### 2. 2D Complex Residual U-Net + Axial Attention (`model.py`)
- **Encoder–Decoder:** A 4-level 2D Residual U-Net (~5.31M parameters) with GroupNorm, SiLU, Squeeze-and-Excitation channel attention, and bilinear upsampling.
- **Axial Time-Frequency Attention:** The bottleneck applies Frequency-axis self-attention followed by Time-axis self-attention so high-frequency bands can globally reference lower fundamentals and temporal context.
- **Dual Tonal + Pan-Correlated Stochastic Noise Head:**
  - **Tonal Branch:** Predicts coherent, temporally steady complex residuals for synths, vocals, and acoustic overtones (and subtracts ADPCM quantization hiss on `psx_xa`).
  - **Stochastic Noise Branch:** Predicts a **Tonality Gate**, noise amplitude, and **Mid-Side Noise Correlation** (`rho` in `[-1, 1]`) to inject STFT-consistent unit noise (`z_S = rho * z_M + sqrt(1 - rho^2) * z_perp`). This restores crisp cymbals, breath, and air without leaking phantom noise into the opposite channel on hard-panned sounds.

### 3. Dual-Domain Losses & Spectrogram GAN (`losses.py` / `discriminator.py`)
- **Joint Mid/Side & Left/Right Supervision:** Losses are computed simultaneously in both **M/S** and **L/R** to prevent stereo phase cancellation and boundary seams:
  - Compressed Complex STFT L1
  - Multi-Resolution STFT (`512`–`8192` FFT) + 2D Spectral Gradients (`Δf`, `Δt`)
  - Target-Tonality-Weighted Instantaneous Frequency Coherence Loss (enforces sinusoidal phase on tones without penalizing valid noise)
  - Band Spectral Flatness Loss (distinguishes peaky harmonic bands from flat broadband noise)
- **Multi-Resolution Spectrogram GAN (`--use-gan`):** After warmup epochs, two 4-scale 2D discriminators (one on M/S, one on L/R) sharpen high-frequency micro-texture using Hinge + Feature Matching loss.

---

## Examples & Spectrogram Comparison

All examples below are generated from the same reference track (`example/`) using the 100-epoch checkpoints. Click any **WAV** link to download and A/B listen locally.

### Reference (48 kHz Lossless)

| Stage | Left / Right (`L/R`) | Mid / Side (`M/S`) | Audio |
| :--- | :---: | :---: | :---: |
| **Lossless Reference** | ![Reference LR](example/example_1_ref_48k_spec_LR.jpg) | ![Reference MS](example/example_1_ref_48k_spec_MS.jpg) | [Download WAV](example/example_1_ref_48k.wav) |

---

### YouTube Opus (`251` — 128 kbps VBR)

| Stage | Left / Right (`L/R`) | Mid / Side (`M/S`) | Audio |
| :--- | :---: | :---: | :---: |
| **Degraded (`yt_opus251`)** | ![Opus 251 Degraded LR](example/example_2_yt_opus251_48k_spec_LR.jpg) | ![Opus 251 Degraded MS](example/example_2_yt_opus251_48k_spec_MS.jpg) | [Download WAV](example/example_2_yt_opus251_48k.wav) |
| **Restored (`ytopus251-e100.pt`)** | ![Opus 251 Restored LR](example/ep100_example_2_yt_opus251_48k_restored_spec_LR.jpg) | ![Opus 251 Restored MS](example/ep100_example_2_yt_opus251_48k_restored_spec_MS.jpg) | [Download WAV](example/ep100_example_2_yt_opus251_48k_restored.wav) |

---

### YouTube AAC (`140` — 128 kbps LC)

| Stage | Left / Right (`L/R`) | Mid / Side (`M/S`) | Audio |
| :--- | :---: | :---: | :---: |
| **Degraded (`yt_aac140`)** | ![AAC 140 Degraded LR](example/example_2_yt_aac140_48k_spec_LR.jpg) | ![AAC 140 Degraded MS](example/example_2_yt_aac140_48k_spec_MS.jpg) | [Download WAV](example/example_2_yt_aac140_48k.wav) |
| **Restored (`ytaac140-e100.pt`)** | ![AAC 140 Restored LR](example/ep100_example_2_yt_aac140_48k_restored_spec_LR.jpg) | ![AAC 140 Restored MS](example/ep100_example_2_yt_aac140_48k_restored_spec_MS.jpg) | [Download WAV](example/ep100_example_2_yt_aac140_48k_restored.wav) |

---

### MP3 (`64 kbps` CBR, Joint Stereo, `q=0`)

| Stage | Left / Right (`L/R`) | Mid / Side (`M/S`) | Audio |
| :--- | :---: | :---: | :---: |
| **Degraded (`mp3 64k`)** | ![MP3 64k Degraded LR](example/example_2_mp3_64k_js_q0_48k_spec_LR.jpg) | ![MP3 64k Degraded MS](example/example_2_mp3_64k_js_q0_48k_spec_MS.jpg) | [Download WAV](example/example_2_mp3_64k_js_q0_48k.wav) |
| **Restored (`mp3-e100.pt`)** | ![MP3 64k Restored LR](example/ep100_example_2_mp3_64k_js_q0_48k_restored_spec_LR.jpg) | ![MP3 64k Restored MS](example/ep100_example_2_mp3_64k_js_q0_48k_restored_spec_MS.jpg) | [Download WAV](example/ep100_example_2_mp3_64k_js_q0_48k_restored.wav) |

---

### AAC-LC (`64 kbps`)

| Stage | Left / Right (`L/R`) | Mid / Side (`M/S`) | Audio |
| :--- | :---: | :---: | :---: |
| **Degraded (`aac_lc 64k`)** | ![AAC-LC 64k Degraded LR](example/example_2_aac_lc_64k_48k_spec_LR.jpg) | ![AAC-LC 64k Degraded MS](example/example_2_aac_lc_64k_48k_spec_MS.jpg) | [Download WAV](example/example_2_aac_lc_64k_48k.wav) |
| **Restored (`aaclc-e100.pt`)** | ![AAC-LC 64k Restored LR](example/ep100_example_2_aac_lc_64k_48k_restored_spec_LR.jpg) | ![AAC-LC 64k Restored MS](example/ep100_example_2_aac_lc_64k_48k_restored_spec_MS.jpg) | [Download WAV](example/ep100_example_2_aac_lc_64k_48k_restored.wav) |

---

### OGG Vorbis (`128 kbps`)

| Stage | Left / Right (`L/R`) | Mid / Side (`M/S`) | Audio |
| :--- | :---: | :---: | :---: |
| **Degraded (`vorbis 128k`)** | ![Vorbis 128k Degraded LR](example/example_2_vorbis_128k_48k_spec_LR.jpg) | ![Vorbis 128k Degraded MS](example/example_2_vorbis_128k_48k_spec_MS.jpg) | [Download WAV](example/example_2_vorbis_128k_48k.wav) |
| **Restored (`vorbis-e100.pt`)** | ![Vorbis 128k Restored LR](example/ep100_example_2_vorbis_128k_48k_restored_spec_LR.jpg) | ![Vorbis 128k Restored MS](example/ep100_example_2_vorbis_128k_48k_restored_spec_MS.jpg) | [Download WAV](example/ep100_example_2_vorbis_128k_48k_restored.wav) |

---

### PlayStation CD-XA (`37,800 Hz`, 4-bit ADPCM)

| Stage | Left / Right (`L/R`) | Mid / Side (`M/S`) | Audio |
| :--- | :---: | :---: | :---: |
| **Degraded (`psx_xa 37800`)** | ![PSX CD-XA Degraded LR](example/example_2_psx_xa_37800_48k_spec_LR.jpg) | ![PSX CD-XA Degraded MS](example/example_2_psx_xa_37800_48k_spec_MS.jpg) | [Download WAV](example/example_2_psx_xa_37800_48k.wav) |
| **Restored (`psx_xa-e100.pt`)** | ![PSX CD-XA Restored LR](example/ep100_example_2_psx_xa_37800_48k_restored_spec_LR.jpg) | ![PSX CD-XA Restored MS](example/ep100_example_2_psx_xa_37800_48k_restored_spec_MS.jpg) | [Download WAV](example/ep100_example_2_psx_xa_37800_48k_restored.wav) |

---

## Repository Structure

```text
UnCodec/
├── models/                     # Pre-trained checkpoints (downloaded from Hugging Face)
├── example/                    # Reference, degraded, and restored WAVs + spectrogram comparisons
├── 1_prepare_dataset.bat       # Build sample-aligned multi-codec training pairs
├── 2_train.bat                 # Train / auto-resume model training
├── 3.0_restore-train.bat       # Restore using checkpoints/best.pt, latest.pt, or custom .pt path
├── 3.1_restore-opus.bat        # Restore using models/ytopus251-e100.pt
├── 3.2_restore-aac.bat         # Restore using models/ytaac140-e100.pt
├── 3.3_restore-mp3.bat         # Restore using models/mp3-e100.pt
├── 3.4_restore-aaclc.bat       # Restore using models/aaclc-e100.pt
├── 3.5_restore-vorbis.bat      # Restore using models/vorbis-e100.pt
├── 3.6_restore-psx_xa.bat      # Restore using models/psx_xa-e100.pt
├── 4_make_test_audio.bat       # Create sample-aligned 48 kHz reference & degraded test WAVs
├── audio_utils.py              # Mid/Side transforms, FFmpeg/psxavenc wrappers, cutoff stretch, sample aligner
├── config.py                   # Audio, STFT, model, and training hyperparameters
├── dataset.py                  # PyTorch Dataset with shared-memory RAM caching
├── discriminator.py            # Multi-Resolution 2D Spectrogram Discriminator
├── losses.py                   # Dual-domain M/S + L/R tonal-aware restoration losses
├── model.py                    # MSComplexResUNet2D architecture
├── prepare_dataset.py          # Parallel dataset preparation & alignment verification
├── restore.py                  # Batched overlap-add inference script
├── train.py                    # AMP training loop with auto-resume & validation exports
├── example.wav                 # Sample lossless audio file
└── psxavenc.exe                # (Optional) Place here for bit-accurate PS1 CD-XA dataset prep
```

---

## Installation

### Prerequisites
1. **Python 3.10+** (64-bit)
2. **FFmpeg** installed and added to your system `PATH` (with `libopus`, `libmp3lame`, `libvorbis`, and `libsoxr` support):
   - **Windows:** `winget install Gyan.FFmpeg` (or download from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) and add `bin\` to `PATH`)
   - **Linux (Ubuntu/Debian):** `sudo apt update && sudo apt install ffmpeg`
   - **macOS:** `brew install ffmpeg`
3. *(Optional, for PS1 CD-XA dataset preparation)* Place **`psxavenc.exe`** (or `psxavenc` on Linux/macOS) in the `UnCodec` root directory if you want bit-accurate `.xa` encoding. If omitted, `prepare_dataset.py` falls back to FFmpeg `adpcm_ms` / `adpcm_ima_wav`.

Verify FFmpeg works:
```bash
ffmpeg -version
```

---

### Step 1: Create the Virtual Environment (`venv`)
The Windows `.bat` launchers expect a `venv` folder in the **root directory** of the repository.

**Windows (Command Prompt / PowerShell):**
```bat
git clone https://github.com/SmezMorePrakezz/UnCodec.git
cd UnCodec
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
```

**Linux / macOS:**
```bash
git clone https://github.com/SmezMorePrakezz/UnCodec.git
cd UnCodec
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

---

### Step 2: Install PyTorch (Choose GPU or CPU)

#### Option A: GPU Users (NVIDIA CUDA — Recommended)
Install PyTorch with CUDA support (check [pytorch.org](https://pytorch.org/get-started/locally/) if you need a specific CUDA version for your driver):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```
Verify GPU detection:
```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

#### Option B: CPU-Only Users
If you do not have an NVIDIA GPU (inference works on CPU, though slower; training is strongly recommended on GPU):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

### Step 3: Install Remaining Dependencies
With `venv` still activated:
```bash
pip install numpy scipy soundfile tqdm
```

---

## Usage

### Restoring Audio (Windows `.bat` Workflow)
Download the checkpoints into `models/`, then double-click the launcher matching your source format and drag-and-drop your audio file:
- **`3.1_restore-opus.bat`** — YouTube Opus (`251` / `.webm` / `.opus`)
- **`3.2_restore-aac.bat`** — YouTube AAC (`140` / `.m4a` / `.aac`)
- **`3.3_restore-mp3.bat`** — MP3 files (`.mp3`)
- **`3.4_restore-aaclc.bat`** — General AAC-LC (`.m4a` / `.aac` / `.mp4`)
- **`3.5_restore-vorbis.bat`** — OGG Vorbis (`.ogg`)
- **`3.6_restore-psx_xa.bat`** — PlayStation CD-XA (`.xa` / `.str` / decoded `.wav`)
- **`3.0_restore-train.bat`** — Lets you pick `checkpoints\best.pt`, `latest.pt`, or any custom `.pt` file

Output files are saved as **48 kHz 24-bit WAV** prefixed with the checkpoint epoch (e.g., `ep100_song_restored.wav`).

### Restoring Audio (CLI / Linux / macOS)
```bash
python restore.py --input path/to/audio.m4a --output restored.wav --checkpoint models/ytaac140-e100.pt
```
Optional flags: `--batch-size 8` (faster on 12GB+ GPUs), `--chunk-sec 4.0`, `--cpu` (force CPU).

### Creating Test Pairs (`4_make_test_audio.bat`)
Double-click **`4_make_test_audio.bat`** and drop in any lossless track (such as `example.wav`) to generate a sample-aligned `48 kHz` reference WAV and degraded WAV (`yt_opus251`, `yt_aac140`, `mp3`, `aac_lc`, `vorbis`, or `psx_xa`) for side-by-side A/B testing.

---

## Training Your Own Model

1. **Prepare Dataset (`1_prepare_dataset.bat` or CLI):**
   Put clean, **true-lossless** `.wav` / `.flac` files in a folder (avoid MP3-to-FLAC transcodes):
   ```bash
   python prepare_dataset.py --source ./raw_lossless --out ./dataset_codecs --codecs yt_aac140 yt_opus251 mp3
   ```
   Supported `--codecs` presets: `yt_aac140`, `yt_opus251`, `mp3`, `aac_lc`, `vorbis`, `psx_xa`.
   *(Tip: If training on `psx_xa`, train in its own fresh checkpoint folder using `--fresh` rather than resuming from an MP3/AAC/Opus checkpoint.)*

2. **Train (`2_train.bat` or CLI):**
   ```bash
   python train.py --dataset ./dataset_codecs --checkpoints ./checkpoints --epochs 100 --batch-size 4 --workers 4 --use-gan --gan-start-epoch 15
   ```
   - **VRAM Guide:** Use `--batch-size 2` for **8 GB VRAM** GPUs (e.g., RTX 3050), `--batch-size 4` for **12 GB VRAM**, and `--batch-size 8` for **24 GB+ VRAM**.
   - **RAM Caching:** Add `--cache-ram-gb 8.0` (up to ~50% of free system RAM) to cache audio in shared memory and keep the GPU saturated.
   - **Auto-Resume:** Training automatically resumes from `checkpoints/latest.pt` (or `best.pt`) if you run the same command again. Pass `--fresh` to start over from Epoch 1.
   - **Validation Exports:** Audio snippets (`epXXX_opus.wav`, `epXXX_restored.wav`, `epXXX_target.wav`) are saved to `checkpoints/val_samples/` every 5 epochs.

---

### Preparing a Custom Dataset Manually (Other Codecs)

If you want to experiment with codecs not built into `1_prepare_dataset.bat` (e.g., HE-AAC, QAAC, aoTuV Vorbis, ATRAC, WMA, etc.), you can generate the WAV pairs using any external encoder/script as long as your dataset follows this structure:

```text
my_custom_dataset/
├── train/
│   ├── target/
│   │   ├── 00001_trackA.wav
│   │   └── 00002_trackB.wav
│   └── degraded/
│       ├── 00001_trackA__heaac64.wav    # Double underscore '__' links to 00001_trackA.wav
│       ├── 00001_trackA__atrac3.wav     # Multiple degraded codecs can share 1 target file
│       └── 00002_trackB.wav             # 1-to-1 matching without '__' also works
└── val/                                 # Keep ~10% of tracks here for validation
    ├── target/
    │   └── 00003_valTrack.wav
    └── degraded/
        └── 00003_valTrack__heaac64.wav
```

**Important Rules for Custom Datasets:**
1. **Format:** Every WAV in both `target/` and `degraded/` must be **48,000 Hz, 2-channel Stereo** (24-bit PCM or 32-bit float recommended).
2. **Filename Matching:** Either use the exact same filename in `degraded/` and `target/`, or use `<target_stem>__<codec_tag>.wav` (everything before the double underscore `__` must match the target filename).
3. **Zero Sample Offset & Matching Length:** External encoders often add priming/padding samples at the start or end. Every `degraded` WAV **must be sample-aligned and trimmed/padded to the exact same sample count** as its `target` WAV—otherwise the model will learn to shift audio or smear transients.
   *(Tip: You can reuse `sample_align_pair()` from `audio_utils.py` in your own script to align pairs automatically.)*
4. **Verify Your Custom Dataset:** Before training, run the built-in alignment checker to confirm every pair has `lag = 0` and matching sample length:
   ```bash
   python prepare_dataset.py --out ./my_custom_dataset --verify-only
   ```
