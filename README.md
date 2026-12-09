Local Motion Transfer (Wan 2.2 & Pose)
An auto-tuned, offline-ready local video generation and motion transfer pipeline for Windows/NVIDIA GPUs. It checks your system hardware before starting, automatically adjusts resolution and memory settings, splits 2x3 character reference sheets, monitors GPU temperature, and saves 25 fps MP4 outputs.

Key Features
Two Generation Modes:

wan22: Wan 2.2 I2V A14B (Q4 GGUF HighNoise + LowNoise + LightX2V 4-step LoRA) with part-by-part generation and automatic stitching to match your input video's full duration.

pose: AnimateDiff + ControlNet OpenPose + IP-Adapter (Realistic Vision V5.1) for skeleton-driven motion transfer.

Auto System Capability Check: Inspects GPU VRAM, System RAM, Windows pagefile/commit limit, and free disk space at startup, automatically selecting HIGH_VRAM_12GB+, MID_8GB_VRAM, LOW_VRAM_<8GB, or CPU_FALLBACK.

Smart Reference Handling (ref/): Automatically detects 2x3 character reference sheets, crops Front, Side, and Face panels, and skips the Back view to prevent facial ghosting. Also supports individual images (front.jpg, side.jpg, etc.).

Any-Filename Video Input (input/): Automatically picks up any .mp4, .mov, .avi, .mkv, .webm, or .m4v file in input/, resamples to 25 fps, and encodes high-quality libx264 (-crf 16) MP4s.

Offline-First Model Management (models/): Uses local models in models/wan22/ and models/pose/ offline if already downloaded; automatically downloads missing weights from Hugging Face if absent.

GPU Thermal Guard: Polls nvidia-smi between chunks/parts and pauses to cool down if GPU temperature reaches --max_temp (default 82°C).

Safe Stop (Ctrl + Esc): Built-in Windows hotkey listener that stops cleanly after the current denoising step and frees GPU memory.

Folder Structure
motion_transfer.py — Main script

input/ — Place your driving video here (any filename)

ref/ — Place your 2x3 character sheet or reference images here

models/ — Auto-created local cache for pose/ and wan22/ weights (excluded from Git)

output/ — Final outputs (wan22_result.mp4, pose_result.mp4) and output/_parts/ for stitched segments

Setup
Install Python 3.12 with CUDA-enabled PyTorch.

Install dependencies:
pip install -r requirements.txt

Important for 8 GB VRAM + 16 GB RAM (Windows) running wan22:

Ensure at least 20-25 GB free disk space on your system drive.

Set Windows Virtual Memory (Pagefile) to Custom Size: Initial 16384 MB, Maximum 32768 MB (Win + R -> sysdm.cpl -> Advanced -> Performance Settings -> Advanced -> Virtual memory), then restart Windows.

Step 1: Create Your 2x3 Character Reference Sheet
Upload a clear photo of your person to an AI image generator/editor (such as Gemini / Nano Banana).

Use this prompt to generate a 6-panel reference sheet:

Create a 2x3 (6-panel) photorealistic character reference sheet of the exact person in the uploaded image, preserving their face, skin tone, hair, and body proportions. Clean white studio background, soft even lighting, thin white grid dividers:

Top row (full-body, barefoot, relaxed standing pose, matching fitted dark green satin camisole and biker shorts):

Front view

Side profile view

Back view

Bottom row (close-up head-and-shoulders portraits, looking at camera):
4. Neutral expression
5. Warm natural smile
6. Subtle pout expression

Save the generated image into ref/.

Step 2: Run Motion Transfer
Place your video in input/ and your reference sheet in ref/, then run:

Wan 2.2 mode (full video generated in parts and stitched automatically):
python motion_transfer.py --mode wan22

Pose mode (skeleton-driven AnimateDiff + OpenPose):
python motion_transfer.py --mode pose

Quick short test:
python motion_transfer.py --mode wan22 --max_frames 49
python motion_transfer.py --mode pose --max_frames 50

Useful CLI Flags
--mode wan22 or pose — Select generation pipeline (default: pose)

--video <path> — Specific input video path (defaults to first video in input/)

--refs <paths...> — Specific reference image(s) (defaults to ref/)

--ref_layout auto|grid_2x3|single — Force 2x3 sheet splitting or single image mode

--fps 25.0 — Output frame rate (default: 25.0)

--short_side <int> — Override auto-tuned resolution short side (e.g. 384, 448, 512, 720)

--max_frames <int> — Limit total output frames (defaults to full input video length)

--steps <int> — Override denoising steps for pose mode

--hand_face — Enable hand/face OpenPose keypoints in pose mode (slower)

--max_temp 82 --cool_temp 72 --cooldown 10 — GPU thermal guard thresholds

--prompt "..." / --negative_prompt "..." — Custom text prompts

Troubleshooting
OSError 1455 (Paging file too small) or silent exit -1073741819 (0xC0000005): Free space on C:\, increase the Windows paging file to 16-32 GB, reboot, and close heavy background apps before running wan22.

CUDA Out of Memory: Lower --short_side 320 or --max_frames 33.

Choreography transfer note: wan22 mode uses Wan2.2-I2V-A14B (animates the reference image in parts). For exact driving-video dance/body transfer at Wan 2.2 quality, use Wan2.2-Animate-14B GGUF in ComfyUI.
