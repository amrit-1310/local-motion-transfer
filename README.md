# Local Motion Transfer (Wan 2.2 & Pose)

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Windows / CUDA](https://img.shields.io/badge/Platform-Windows%20%7C%20NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![GitHub stars](https://img.shields.io/github/stars/amrit-1310/local-motion-transfer?style=social)

An **auto-tuned, offline-ready local AI video motion transfer & image-to-video (I2V) pipeline** built for consumer Windows/NVIDIA GPUs (including **8 GB VRAM + 16 GB RAM** systems).

It profiles your hardware before starting, selects safe resolution/memory settings automatically, splits 2×3 character reference sheets, monitors GPU temperature via `nvidia-smi`, and outputs 25 fps `libx264` MP4 videos.

---

## Key Features

- **Two Generation Modes:**
  - **`wan22` (Wan 2.2 I2V A14B):** Uses Q4 GGUF HighNoise + LowNoise transformers with LightX2V 4-step LoRAs (`Wan-AI/Wan2.2-I2V-A14B-Diffusers`). Generates part-by-part segments and stitches them to match your driving video's full duration.
  - **`pose` (Skeleton-Driven Motion Transfer):** AnimateDiff + ControlNet OpenPose + IP-Adapter (Realistic Vision V5.1) with overlapping chunk blending.
- **Auto System Capability Check:** Inspects GPU VRAM, system RAM, Windows pagefile/commit limit, and free disk space at startup, automatically selecting a safe profile.
- **Smart Reference Handling (`ref/`):** Detects 2×3 character reference sheets automatically, crops the Front, Side, and Face panels, and skips the Back view to prevent facial ghosting. Also supports individual images (`front.jpg`, `side.jpg`, etc.).
- **Any-Filename Video Input (`input/`):** Picks up any `.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, or `.m4v` file in `input/`, resamples to target FPS (default `25.0`), and encodes high-quality `libx264` (`-crf 16`, `yuv420p`) MP4 outputs.
- **Offline-First Model Management (`models/`):** Reuses local weights in `models/wan22/` and `models/pose/` offline when present; automatically downloads missing weights from Hugging Face otherwise.
- **GPU Thermal Guard:** Polls `nvidia-smi` between chunks/segments and pauses to cool down whenever GPU temperature reaches `--max_temp` (default `82°C`).
- **Safe Stop (`Ctrl + Esc`):** Built-in Windows hotkey listener that stops cleanly after the current denoising step and frees GPU memory.

---

## Auto-Tuned Hardware Profiles

| Profile | `pose` Short Side | `pose` Chunk / Overlap | `pose` Steps | `wan22` Short Side |
| :--- | :---: | :---: | :---: | :---: |
| `HIGH_VRAM_12GB+` | `512` | `16` / `4` | `15` | `512` |
| `MID_8GB_VRAM` | `448` | `12` / `3` | `12` | `384` |
| `LOW_VRAM_<8GB` | `384` | `8` / `2` | `10` | `320` |
| `CPU_FALLBACK` | `320` | `8` / `2` | `8` | `256` |

---

## Folder Structure

```text
├── motion_transfer.py   # Main CLI pipeline
├── requirements.txt     # Python dependencies
├── input/               # Driving video (any filename)
├── ref/                 # 2x3 character sheet or reference images
├── models/              # Local cache for pose/ and wan22/ weights (gitignored)
└── output/              # Final MP4s (wan22_result.mp4, pose_result.mp4) & _parts/
```

---

## Setup

1. Install **Python 3.12** with CUDA-enabled **PyTorch**.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. **Important for 8 GB VRAM + 16 GB RAM (Windows) running `wan22`:**
   - Ensure at least **20–25 GB free disk space** on your system drive.
   - Set Windows Virtual Memory (Pagefile) to a custom size:
     - **Initial size:** `16384 MB`
     - **Maximum size:** `32768 MB`
     - Path: `Win + R` → `sysdm.cpl` → **Advanced** → **Performance Settings** → **Advanced** → **Virtual memory**, then restart Windows.

---

## Quick Start

### Step 1: Prepare Your Reference Image(s)

Drop either individual reference images (`front.jpg`, `side.jpg`, etc.) **or** a 2×3 character reference sheet into `ref/`.

To generate a 2×3 sheet with an AI image editor:

> Create a 2×3 (6-panel) photorealistic character reference sheet of the exact person in the uploaded image, preserving their face, skin tone, hair, and body proportions. Clean white studio background, soft even lighting, thin white grid dividers:
>
> Top row (full-body, relaxed standing pose, matching casual studio outfit — plain fitted t-shirt and joggers):
> 1. Front view
> 2. Side profile view
> 3. Back view
>
> Bottom row (close-up head-and-shoulders portraits, looking at camera):
> 4. Neutral expression
> 5. Warm natural smile
> 6. Subtle neutral-closed expression

Save the generated image into `ref/`.

### Step 2: Run Motion Transfer

Place your driving video in `input/` and run:

```bash
# Wan 2.2 mode (full video generated in segments and stitched automatically)
python motion_transfer.py --mode wan22

# Pose mode (skeleton-driven AnimateDiff + OpenPose + IP-Adapter)
python motion_transfer.py --mode pose
```

Quick short test runs:

```bash
python motion_transfer.py --mode wan22 --max_frames 49
python motion_transfer.py --mode pose --max_frames 50
```

Press **`Ctrl + Esc`** at any time on Windows to stop cleanly after the current step and release VRAM.

---

## CLI Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mode` | `pose` | Generation pipeline: `pose` or `wan22` |
| `--video` | First file in `input/` | Path to driving video |
| `--refs` | Files in `ref/` | One or more reference image paths |
| `--ref_layout` | `auto` | Force `auto`, `grid_2x3`, or `single` reference handling |
| `--fps` | `25.0` | Output frame rate |
| `--short_side` | Auto (by VRAM) | Override resolution short side (e.g., `320`, `384`, `448`, `512`, `720`) |
| `--steps` | Auto (by VRAM) | Override denoising steps for `pose` mode |
| `--cfg` | `6.5` | Guidance scale |
| `--ip_scale` | `0.65` | IP-Adapter influence scale (`pose` mode) |
| `--control_scale` | `1.0` | OpenPose ControlNet conditioning scale (`pose` mode) |
| `--max_frames` | Full video length | Limit total output frames |
| `--segment_sec` | `5.0` | Target segment length in seconds (`wan22` mode) |
| `--hand_face` | `false` | Enable hand and face OpenPose keypoints in `pose` mode (slower) |
| `--seed` | `42` | Random seed |
| `--max_temp` | `82` | Pause generation when GPU temperature hits this °C |
| `--cool_temp` | `72` | Resume generation after cooling down to this °C |
| `--cooldown` | `10` | Seconds to wait between checks during cooldown |
| `--prompt` | Built-in photorealistic prompt | Custom positive prompt |
| `--negative_prompt` | Built-in artifact filter | Custom negative prompt |

---

## Benchmarks

Benchmarks vary by GPU, resolution, frame count, and system RAM/pagefile speed. Tested results from the community are welcome — open an issue or PR with your GPU, VRAM/RAM, mode, resolution, frame count, render time, and peak temperature to be added here.

---

## Contributing & Feedback

Issues, pull requests, and benchmark reports from different GPUs (8 GB / 12 GB / 16 GB / 24 GB) are welcome!
If this project saved you from an OOM crash or helped your local video workflow, consider leaving a ⭐ on GitHub.

## License

This project is licensed under the [MIT License](LICENSE).

> **Note:** Downloaded third-party model weights (Wan 2.2, LightX2V LoRAs, IP-Adapter, OpenPose annotators, and base checkpoints) are governed by their respective upstream licenses on Hugging Face.
