cd "C:/AI/Video maker" && cat << 'EOF' > README.md
# Local Motion Transfer (Pose & Wan 2.2 I2V)

An auto-tuned, local-first Python pipeline for full-body motion transfer and long-form Image-to-Video (I2V) generation on consumer GPUs (optimized for 8 GB+ VRAM).

Supports two distinct video generation engines:
1. **Pose Transfer (`--mode pose`)**: Extracts OpenPose skeletons from a driving video and renders smooth, identity-consistent video using **Realistic Vision V5.1**, **AnimateDiff**, **ControlNet OpenPose**, and **IP-Adapter** with overlapping chunk blending.
2. **Wan 2.2 I2V (`--mode wan22`)**: Generates full-length videos from a character reference image using quantized **Wan 2.2 A14B GGUF (`Q4_K_S`)** models accelerated with **LightX2V 4-step LoRAs** and block-level CPU offloading—automatically splitting long videos into VRAM-safe parts and stitching them seamlessly.

---

## Key Features

- **Automatic Hardware Profiling**: Inspects GPU VRAM, system RAM, Windows pagefile commit limit, and free disk space at startup to choose a safe hardware tier (`HIGH_VRAM_12GB+`, `MID_8GB_VRAM`, `LOW_VRAM_<8GB`, or `CPU_FALLBACK`) and auto-configure resolution, frame counts, chunk sizes, and memory slicing.
- **Part-by-Part Generation & Auto-Stitching (`wan22`)**: Avoids CUDA Out-of-Memory (OOM) errors on 8 GB GPUs by generating videos in 49-frame parts (`output/_parts/part_01.mp4`, `part_02.mp4`, etc.), chaining the final frame of each part into the next, and encoding the complete stitched video (`output/wan22_result.mp4`).
- **Overlapping Chunk Blending (`pose`)**: Processes long driving videos in 12-frame chunks with a 3-frame overlap and linear alpha blending to eliminate hard cuts between segments.
- **Smart 2x3 Character Reference Sheet Splitting**: Automatically detects 2x3 character reference sheets via grid-divider analysis and extracts the **Front**, **Side**, and **Face** panels while skipping the **Back** view to prevent facial ghosting.
- **GPU Thermal Guard**: Queries `nvidia-smi` between chunks and parts; automatically pauses generation if GPU temperature hits `--max_temp` and resumes once it cools to `--cool_temp`.
- **Clean Interrupt (`Ctrl + Esc`)**: Background hotkey listener on Windows lets you stop generation cleanly after the current diffusion step without corrupting files.

---

## Hardware Auto-Tuning Profiles

When `--short_side`, `--steps`, or `--max_frames` are omitted, the script selects parameters automatically based on detected hardware:

| Profile | Trigger Condition | Pose `short_side` | Pose `chunk` / `overlap` | Pose `steps` | Wan 2.2 `short_side` | Wan 2.2 `part_frames` | Attention Slicing |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HIGH_VRAM_12GB+`** | VRAM >= 11.5 GB & RAM >= 28 GB | `512` | `16` / `4` | `15` | `512` | `65` | Off (`None`) |
| **`MID_8GB_VRAM`** | VRAM >= 7.5 GB (e.g., RTX 5060 8 GB) | `448` | `12` / `3` | `12` | `384` | `49` | `max` |
| **`LOW_VRAM_<8GB`** | VRAM < 7.5 GB | `384` | `8` / `2` | `10` | `320` | `33` | `max` |
| **`CPU_FALLBACK`** | No CUDA GPU detected | `320` | `8` / `2` | `8` | `256` | `17` | `max` |

---

## Directory Structure

```text
local-motion-transfer/
├── motion_transfer.py     # Main auto-tuned pipeline script
├── requirements.txt       # Python package dependencies
├── .gitignore             # Excludes models/, input/, ref/, output/, and large weights
├── README.md              # Project documentation
├── input/                 # Place driving videos (.mp4, .mov, .avi, .mkv, .webm, .m4v) here
├── ref/                   # Place reference images (.jpg, .png, .webp) or 2x3 character sheets here
├── models/                # Auto-downloaded Hugging Face models (git-ignored)
│   ├── pose/              # Realistic Vision V5.1, AnimateDiff, ControlNet OpenPose, IP-Adapter
│   └── wan22/             # Wan 2.2 Diffusers base, Q4_K_S GGUF weights, LightX2V 4-step LoRAs
└── output/                # Final rendered videos (pose_result.mp4 / wan22_result.mp4)
    └── _parts/            # Individual stitched segments & frame cache for wan22 mode
