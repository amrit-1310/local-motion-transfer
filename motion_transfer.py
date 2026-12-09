import os
import sys
import gc
import time
import glob
import shutil
import ctypes
import threading
import argparse
import traceback
import subprocess
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import cv2
import imageio
from huggingface_hub import snapshot_download, hf_hub_download

# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
INPUT_DIR = os.path.join(BASE_DIR, "input")
REF_DIR = os.path.join(BASE_DIR, "ref")
FALLBACK_REF_DIR = os.path.join(BASE_DIR, "refs")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

POSE_MODELS_DIR = os.path.join(MODELS_DIR, "pose")
WAN_MODELS_DIR = os.path.join(MODELS_DIR, "wan22")

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# ---------------- CTRL + ESC STOP HANDLER ----------------
STOP_EVENT = threading.Event()


class UserStoppedError(Exception):
    pass


def start_ctrl_esc_listener():
    if os.name != "nt":
        return

    def _watch():
        user32 = ctypes.windll.user32
        vk_ctrl = 0x11
        vk_esc = 0x1B
        while not STOP_EVENT.is_set():
            ctrl_down = (user32.GetAsyncKeyState(vk_ctrl) & 0x8000) != 0
            esc_down = (user32.GetAsyncKeyState(vk_esc) & 0x8000) != 0
            if ctrl_down and esc_down:
                STOP_EVENT.set()
                print("\n[STOP] Ctrl+Esc detected. Stopping cleanly after current step...")
                break
            time.sleep(0.1)

    t = threading.Thread(target=_watch, daemon=True)
    t.start()


def check_stop():
    if STOP_EVENT.is_set():
        raise UserStoppedError("Stopped by user (Ctrl+Esc).")


def step_stop_callback(pipe, step_index, timestep, callback_kwargs):
    check_stop()
    return callback_kwargs


# ---------------- SYSTEM CAPABILITY CHECK ----------------
def gpu_temp():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def get_memory_info_gb():
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        gb = 1024 ** 3
        return {
            "total_ram": stat.ullTotalPhys / gb,
            "avail_ram": stat.ullAvailPhys / gb,
            "total_commit": stat.ullTotalPageFile / gb,
            "avail_commit": stat.ullAvailPageFile / gb,
        }
    return {"total_ram": 16.0, "avail_ram": 8.0, "total_commit": 32.0, "avail_commit": 16.0}


def detect_system_capabilities(mode):
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram_gb = props.total_memory / (1024 ** 3)
    else:
        gpu_name = "CPU (No CUDA)"
        vram_gb = 0.0

    mem = get_memory_info_gb()
    disk_free_gb = shutil.disk_usage(BASE_DIR).free / (1024 ** 3)
    temp = gpu_temp()
    t_str = f"{temp}°C" if temp is not None else "?°C"

    if not has_cuda:
        profile = {
            "name": "CPU_FALLBACK",
            "pose_short_side": 320,
            "pose_chunk": 8,
            "pose_overlap": 2,
            "pose_steps": 8,
            "attention_slicing": "max",
            "wan_short_side": 256,
            "wan_part_frames": 17,
            "wan_block_group": 1,
        }
    elif vram_gb >= 11.5 and mem["total_ram"] >= 28.0:
        profile = {
            "name": "HIGH_VRAM_12GB+",
            "pose_short_side": 512,
            "pose_chunk": 16,
            "pose_overlap": 4,
            "pose_steps": 15,
            "attention_slicing": None,
            "wan_short_side": 512,
            "wan_part_frames": 65,
            "wan_block_group": 2,
        }
    elif vram_gb >= 7.5:
        profile = {
            "name": "MID_8GB_VRAM",
            "pose_short_side": 448,
            "pose_chunk": 12,
            "pose_overlap": 3,
            "pose_steps": 12,
            "attention_slicing": "max",
            "wan_short_side": 384,
            "wan_part_frames": 49,
            "wan_block_group": 1,
        }
    else:
        profile = {
            "name": "LOW_VRAM_<8GB",
            "pose_short_side": 384,
            "pose_chunk": 8,
            "pose_overlap": 2,
            "pose_steps": 10,
            "attention_slicing": "max",
            "wan_short_side": 320,
            "wan_part_frames": 33,
            "wan_block_group": 1,
        }

    print("=== System Capability Check ===")
    print(f"  GPU        : {gpu_name} ({vram_gb:.2f} GB VRAM) | Temp: {t_str}")
    print(f"  System RAM : {mem['total_ram']:.1f} GB total ({mem['avail_ram']:.1f} GB free)")
    print(f"  Pagefile   : {mem['total_commit']:.1f} GB commit limit ({mem['avail_commit']:.1f} GB free)")
    print(f"  Disk Free  : {disk_free_gb:.1f} GB")
    print(f"  Profile    : {profile['name']} | Mode: {mode.upper()}")
    print("===============================")

    if disk_free_gb < 1.5:
        raise RuntimeError(
            f"Only {disk_free_gb:.2f} GB free disk space on '{BASE_DIR}'. Free at least 2 GB before running."
        )

    if mode == "wan22" and mem["avail_commit"] < 18.0:
        print(
            f"[WARN] Available Windows commit/pagefile memory is {mem['avail_commit']:.1f} GB (< 18 GB). "
            "Close heavy apps if Wan2.2 exits unexpectedly."
        )

    return profile


def thermal_guard(max_temp=82, cool_temp=72, cooldown=10):
    check_stop()
    t = gpu_temp()
    if t is not None and t >= max_temp:
        print(f"\n[THERMAL] GPU at {t}°C (>= {max_temp}°C). Cooling down...")
        while True:
            check_stop()
            time.sleep(cooldown)
            t = gpu_temp()
            if t is None or t <= cool_temp:
                print(f"[THERMAL] GPU cooled to {t}°C. Resuming.")
                break
            print(f"[THERMAL] GPU still {t}°C, waiting {cooldown}s...")
    elif cooldown > 0:
        time.sleep(min(cooldown, 2))


# ---------------- INPUT & REF DISCOVERY ----------------
def find_input_video(video_arg=None):
    os.makedirs(INPUT_DIR, exist_ok=True)
    if video_arg:
        if os.path.isfile(video_arg):
            return video_arg
        candidate = os.path.join(INPUT_DIR, video_arg)
        if os.path.isfile(candidate):
            return candidate
        raise FileNotFoundError(f"Input video not found: {video_arg}")

    files = sorted(
        f for f in glob.glob(os.path.join(INPUT_DIR, "*"))
        if os.path.splitext(f)[1].lower() in VIDEO_EXTS
    )
    if not files:
        raise FileNotFoundError(
            f"No video found in '{INPUT_DIR}'. Place your input video (.mp4/.mov) inside '{INPUT_DIR}'."
        )
    return files[0]


def get_video_target_frames(video_path, target_fps=25.0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    duration = max(1.0, src_count / src_fps)
    return max(1, int(round(duration * target_fps))), duration


def is_2x3_character_sheet(img: Image.Image) -> bool:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    if h < 200 or w < 200:
        return False

    row_means = arr.mean(axis=(1, 2))
    row_stds = arr.std(axis=(1, 2))
    h_mid = any(
        row_means[y] > 235.0 and row_stds[y] < 20.0
        for y in range(int(h * 0.45), int(h * 0.55))
    )

    col_means = arr.mean(axis=(0, 2))
    col_stds = arr.std(axis=(0, 2))
    v_1 = any(
        col_means[x] > 235.0 and col_stds[x] < 20.0
        for x in range(int(w * 0.28), int(w * 0.38))
    )
    v_2 = any(
        col_means[x] > 235.0 and col_stds[x] < 20.0
        for x in range(int(w * 0.62), int(w * 0.72))
    )
    return h_mid and (v_1 or v_2)


def split_2x3_sheet(img: Image.Image, trim_pct=0.025):
    w, h = img.size
    col_w = w / 3.0
    row_h = h / 2.0

    def crop_cell(r, c):
        x0 = int(c * col_w + col_w * trim_pct)
        y0 = int(r * row_h + row_h * trim_pct)
        x1 = int((c + 1) * col_w - col_w * trim_pct)
        y1 = int((r + 1) * row_h - row_h * trim_pct)
        return img.crop((x0, y0, x1, y1))

    front_body = crop_cell(0, 0)
    side_body = crop_cell(0, 1)
    face_1 = crop_cell(1, 0)
    return front_body, [front_body, face_1, side_body]


def load_reference_images(refs_arg=None, layout="auto"):
    os.makedirs(REF_DIR, exist_ok=True)
    ref_files = []

    if refs_arg:
        for p in refs_arg:
            if os.path.isfile(p):
                ref_files.append(p)
            elif os.path.isfile(os.path.join(REF_DIR, p)):
                ref_files.append(os.path.join(REF_DIR, p))
            else:
                raise FileNotFoundError(f"Reference image not found: {p}")
    else:
        search_dir = REF_DIR
        ref_files = sorted(
            f for f in glob.glob(os.path.join(REF_DIR, "*"))
            if os.path.splitext(f)[1].lower() in IMAGE_EXTS
        )
        if not ref_files and os.path.isdir(FALLBACK_REF_DIR):
            ref_files = sorted(
                f for f in glob.glob(os.path.join(FALLBACK_REF_DIR, "*"))
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS
            )
            if ref_files:
                search_dir = FALLBACK_REF_DIR
        if not ref_files:
            raise FileNotFoundError(
                f"No reference images found in '{REF_DIR}'. Place your character sheet or reference images inside '{REF_DIR}'."
            )
        print(f"Using reference folder: {search_dir}")

    processed_refs = []
    primary_front = None

    for path in ref_files:
        name = os.path.basename(path).lower()
        img = Image.open(path).convert("RGB")

        use_grid = (layout == "grid_2x3") or (layout == "auto" and is_2x3_character_sheet(img))
        if use_grid:
            print(f"  [REF] Detected 2x3 character sheet: {os.path.basename(path)} -> extracting Front, Side & Face panels (skipping Back)")
            front_panel, panels = split_2x3_sheet(img)
            if primary_front is None:
                primary_front = front_panel
            processed_refs.extend(panels)
        else:
            if "back" in name:
                print(f"  [REF] Skipping '{os.path.basename(path)}' for IP-Adapter to prevent facial ghosting.")
                continue
            print(f"  [REF] Loaded single reference: {os.path.basename(path)}")
            if primary_front is None or "front" in name:
                primary_front = img
            processed_refs.append(img)

    if not processed_refs:
        img = Image.open(ref_files[0]).convert("RGB")
        processed_refs = [img]
        primary_front = img

    return primary_front, processed_refs


# ---------------- MODEL CHECK / DOWNLOAD ----------------
def find_local_file(root_dir, patterns):
    for pat in patterns:
        matches = sorted(glob.glob(os.path.join(root_dir, "**", pat), recursive=True))
        if matches:
            return matches[0]
    return None


def ensure_pose_models():
    os.makedirs(POSE_MODELS_DIR, exist_ok=True)
    repos = {
        "ControlNet": ("lllyasviel/ControlNet", None),
        "Realistic_Vision_V5.1_noVAE": ("SG161222/Realistic_Vision_V5.1_noVAE", None),
        "animatediff-motion-adapter-v1-5-2": ("guoyww/animatediff-motion-adapter-v1-5-2", None),
        "control_v11p_sd15_openpose": ("lllyasviel/control_v11p_sd15_openpose", None),
        "IP-Adapter": ("h94/IP-Adapter", ["models/*sd15*", "models/image_encoder/*"]),
    }
    paths = {}
    for folder, (repo_id, patterns) in repos.items():
        check_stop()
        local_path = os.path.join(POSE_MODELS_DIR, folder)
        if os.path.isdir(local_path) and os.listdir(local_path):
            print(f"  [OK] Found {folder}")
        else:
            print(f"  [DL] Downloading {repo_id} -> {local_path}")
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_path,
                allow_patterns=patterns,
                resume_download=True,
            )
        paths[folder] = local_path

    ckpt_dir = os.path.join(paths["ControlNet"], "annotator", "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    for fname in ("body_pose_model.pth", "hand_pose_model.pth", "facenet.pth"):
        check_stop()
        fpath = os.path.join(ckpt_dir, fname)
        if os.path.isfile(fpath):
            print(f"  [OK] Found {fname}")
        else:
            print(f"  [DL] Downloading {fname} -> {ckpt_dir}")
            hf_hub_download(
                repo_id="lllyasviel/Annotators",
                filename=fname,
                local_dir=ckpt_dir,
            )
    paths["annotator_ckpts"] = ckpt_dir
    return paths


def ensure_wan22_models():
    os.makedirs(WAN_MODELS_DIR, exist_ok=True)
    diffusers_dir = os.path.join(WAN_MODELS_DIR, "Wan2.2-I2V-A14B-Diffusers")
    if os.path.isdir(diffusers_dir) and os.listdir(diffusers_dir):
        print("  [OK] Found Wan2.2-I2V-A14B-Diffusers")
    else:
        print("  [DL] Downloading Wan2.2-I2V-A14B-Diffusers...")
        snapshot_download(
            repo_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            local_dir=diffusers_dir,
            ignore_patterns=["transformer/*", "transformer_2/*"],
            resume_download=True,
        )

    files = {
        "high_gguf": (
            ["*HighNoise*.gguf"],
            "QuantStack/Wan2.2-I2V-A14B-GGUF",
            "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_S.gguf",
        ),
        "low_gguf": (
            ["*LowNoise*.gguf"],
            "QuantStack/Wan2.2-I2V-A14B-GGUF",
            "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_S.gguf",
        ),
        "high_lora": (
            ["*high_noise*.safetensors"],
            "lightx2v/Wan2.2-Lightning",
            "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors",
        ),
        "low_lora": (
            ["*low_noise*.safetensors"],
            "lightx2v/Wan2.2-Lightning",
            "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors",
        ),
    }

    paths = {"diffusers": diffusers_dir}
    for key, (patterns, repo_id, filename) in files.items():
        check_stop()
        found = find_local_file(WAN_MODELS_DIR, patterns)
        if found:
            print(f"  [OK] Found {os.path.basename(found)}")
            paths[key] = found
        else:
            print(f"  [DL] Downloading {filename}...")
            downloaded = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=WAN_MODELS_DIR)
            paths[key] = downloaded
    return paths


# ---------------- VIDEO & POSE HELPERS ----------------
def read_video_frames(video_path, target_fps=25.0, max_frames=0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    raw_frames = []
    while True:
        check_stop()
        ret, frame = cap.read()
        if not ret:
            break
        raw_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    if not raw_frames:
        raise RuntimeError(f"Video has 0 frames: {video_path}")

    duration = len(raw_frames) / src_fps
    out_count = max(1, int(round(duration * target_fps)))
    indices = np.linspace(0, len(raw_frames) - 1, out_count).astype(int)
    frames = [Image.fromarray(raw_frames[i]) for i in indices]

    if max_frames > 0:
        frames = frames[:max_frames]

    return frames, src_fps, (src_w, src_h)


def compute_target_size(src_w, src_h, short_side):
    if src_w <= src_h:
        w = (short_side // 8) * 8
        h = int(round((src_h / src_w) * w / 8) * 8)
    else:
        h = (short_side // 8) * 8
        w = int(round((src_w / src_h) * h / 8) * 8)
    return w, h


def encode_frames_to_mp4(frame_paths, out_path, fps=25.0):
    print(f"Encoding {len(frame_paths)} frames @ {fps:.2f} fps -> {out_path}")
    writer = imageio.get_writer(
        out_path,
        fps=fps,
        codec="libx264",
        quality=None,
        ffmpeg_params=["-crf", "16", "-pix_fmt", "yuv420p"],
    )
    try:
        for p in tqdm(frame_paths, desc="Encoding MP4"):
            check_stop()
            img = imageio.v2.imread(p)
            writer.append_data(img)
    finally:
        writer.close()


# ---------------- POSE MODE (AnimateDiff + OpenPose + IP-Adapter) ----------------
def run_pose(args, profile, primary_front, refs, video_path, out_path):
    from controlnet_aux import OpenposeDetector
    from diffusers import (
        AnimateDiffControlNetPipeline,
        ControlNetModel,
        DPMSolverMultistepScheduler,
        MotionAdapter,
    )

    short_side = args.short_side or profile["pose_short_side"]
    steps = args.steps or profile["pose_steps"]
    chunk_size = profile["pose_chunk"]
    overlap = profile["pose_overlap"]
    max_frames = args.max_frames if (args.max_frames is not None and args.max_frames > 0) else 0

    print(f"Auto-tuned POSE params: short_side={short_side}, steps={steps}, chunk={chunk_size}, overlap={overlap}")
    paths = ensure_pose_models()

    frames, src_fps, (src_w, src_h) = read_video_frames(
        video_path, target_fps=args.fps, max_frames=max_frames
    )
    target_w, target_h = compute_target_size(src_w, src_h, short_side)
    print(f"Resampled {src_fps:.2f} fps -> {args.fps:.2f} fps | {len(frames)} frames | {target_w}x{target_h}")

    print("Extracting OpenPose skeletons...")
    openpose = OpenposeDetector.from_pretrained(paths["annotator_ckpts"], local_files_only=True)
    pose_frames = []
    for f in tqdm(frames, desc="Extracting poses"):
        check_stop()
        p_img = openpose(
            f.resize((target_w, target_h), Image.LANCZOS),
            hand_and_face=args.hand_face,
            detect_resolution=min(target_w, 512),
            image_resolution=target_w,
        ).resize((target_w, target_h), Image.LANCZOS)
        pose_frames.append(p_img)

    del openpose
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    check_stop()
    print("Loading AnimateDiff, ControlNet, and IP-Adapter...")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    motion_adapter = MotionAdapter.from_pretrained(
        paths["animatediff-motion-adapter-v1-5-2"],
        torch_dtype=dtype,
        local_files_only=True,
    )
    controlnet = ControlNetModel.from_pretrained(
        paths["control_v11p_sd15_openpose"],
        torch_dtype=dtype,
        local_files_only=True,
    )
    pipe = AnimateDiffControlNetPipeline.from_pretrained(
        paths["Realistic_Vision_V5.1_noVAE"],
        motion_adapter=motion_adapter,
        controlnet=controlnet,
        torch_dtype=dtype,
        local_files_only=True,
    )

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        beta_schedule="linear",
        use_karras_sigmas=True,
        algorithm_type="dpmsolver++",
    )

    ip_models_dir = os.path.join(paths["IP-Adapter"], "models")
    weight_name = "ip-adapter-plus-face_sd15.bin"
    if not os.path.isfile(os.path.join(ip_models_dir, weight_name)):
        weight_name = "ip-adapter_sd15.bin"

    pipe.load_ip_adapter(
        paths["IP-Adapter"],
        subfolder="models",
        weight_name=weight_name,
        local_files_only=True,
    )
    pipe.set_ip_adapter_scale(args.ip_scale)

    if profile["attention_slicing"]:
        pipe.enable_attention_slicing(profile["attention_slicing"])
    if torch.cuda.is_available():
        pipe.enable_model_cpu_offload()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    ip_input = refs[0] if len(refs) == 1 else [refs]

    tmp_dir = os.path.join(OUTPUT_DIR, "_tmp_frames")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    step = max(1, chunk_size - overlap)
    total_frames = len(pose_frames)
    seg_frames = max(chunk_size, int(round(args.segment_sec * args.fps)))

    saved_paths = [None] * total_frames
    generator = torch.Generator(device="cpu").manual_seed(args.seed)

    num_segments = (total_frames + seg_frames - 1) // seg_frames
    idx = 0
    seg_idx = 0

    try:
        while idx < total_frames:
            check_stop()
            current_seg = (idx // seg_frames) + 1
            if current_seg != seg_idx:
                seg_idx = current_seg
                t_str = f"{gpu_temp()}°C" if gpu_temp() is not None else "?°C"
                print(f"\n--- Segment {seg_idx}/{num_segments} | GPU: {t_str} ---")

            end = min(idx + chunk_size, total_frames)
            start = max(0, end - chunk_size)
            cond_slice = pose_frames[start:end]

            print(f"  Chunk {start + 1}..{end}/{total_frames}")
            thermal_guard(args.max_temp, args.cool_temp, args.cooldown)

            res = pipe(
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                num_frames=len(cond_slice),
                conditioning_frames=cond_slice,
                ip_adapter_image=ip_input,
                width=target_w,
                height=target_h,
                num_inference_steps=steps,
                guidance_scale=args.cfg,
                controlnet_conditioning_scale=args.control_scale,
                generator=generator,
                callback_on_step_end=step_stop_callback,
            )
            out_imgs = res.frames[0]

            for offset, pil_img in enumerate(out_imgs):
                frame_idx = start + offset
                frame_file = os.path.join(tmp_dir, f"frame_{frame_idx:05d}.png")
                if saved_paths[frame_idx] is not None and os.path.isfile(frame_file):
                    prev_arr = np.asarray(Image.open(frame_file).convert("RGB"), dtype=np.float32)
                    curr_arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
                    alpha = (offset + 1) / float(overlap + 1)
                    blended = np.clip((1.0 - alpha) * prev_arr + alpha * curr_arr, 0, 255).astype(np.uint8)
                    Image.fromarray(blended).save(frame_file)
                else:
                    pil_img.save(frame_file)
                    saved_paths[frame_idx] = frame_file

            if end >= total_frames:
                break
            idx += step
    finally:
        del pipe, motion_adapter, controlnet
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    valid_paths = [p for p in saved_paths if p is not None]
    encode_frames_to_mp4(valid_paths, out_path, fps=args.fps)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[DONE] Saved Pose output: {out_path}")


# ---------------- WAN 2.2 I2V MODE (PART-BY-PART + STITCH) ----------------
def run_wan22(args, profile, primary_front, refs, video_path, out_path):
    from diffusers import WanImageToVideoPipeline, WanTransformer3DModel, GGUFQuantizationConfig
    from transformers import UMT5EncoderModel, AutoTokenizer
    from safetensors.torch import load_file as load_safetensors

    short_side = args.short_side or profile["wan_short_side"]
    part_frames = profile["wan_part_frames"]
    block_group = profile["wan_block_group"]

    total_target_frames, duration_s = get_video_target_frames(video_path, target_fps=args.fps)
    if args.max_frames is not None and args.max_frames > 0:
        total_target_frames = args.max_frames

    # Part 1 gives part_frames; each next part drops frame 0 (overlap) -> part_frames - 1 new frames
    step_frames = max(1, part_frames - 1)
    if total_target_frames <= part_frames:
        num_parts = 1
    else:
        num_parts = 1 + ((total_target_frames - part_frames + step_frames - 1) // step_frames)

    print(
        f"Auto-tuned WAN2.2 params: short_side={short_side}, target={total_target_frames} frames "
        f"({total_target_frames / args.fps:.2f}s), part_size={part_frames}, parts={num_parts}"
    )
    paths = ensure_wan22_models()

    check_stop()
    print("Encoding prompt with UMT5...")
    tokenizer = AutoTokenizer.from_pretrained(paths["diffusers"], subfolder="tokenizer", local_files_only=True)
    text_encoder = UMT5EncoderModel.from_pretrained(
        paths["diffusers"], subfolder="text_encoder", torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe_enc = WanImageToVideoPipeline.from_pretrained(
        paths["diffusers"],
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=None,
        transformer_2=None,
        vae=None,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    prompt_embeds, negative_prompt_embeds = pipe_enc.encode_prompt(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        do_classifier_free_guidance=False,
    )
    del pipe_enc, text_encoder, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    check_stop()
    print("Loading Wan2.2 Q4 GGUF transformers...")
    q_cfg = GGUFQuantizationConfig(compute_dtype=torch.bfloat16)
    t_high = WanTransformer3DModel.from_single_file(
        paths["high_gguf"],
        quantization_config=q_cfg,
        config=os.path.join(paths["diffusers"], "transformer"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    t_low = WanTransformer3DModel.from_single_file(
        paths["low_gguf"],
        quantization_config=q_cfg,
        config=os.path.join(paths["diffusers"], "transformer_2"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )

    pipe = WanImageToVideoPipeline.from_pretrained(
        paths["diffusers"],
        transformer=t_high,
        transformer_2=t_low,
        text_encoder=None,
        tokenizer=None,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )

    print("Loading LightX2V 4-step LoRAs...")
    sd_high = load_safetensors(paths["high_lora"], device="cpu")
    pipe.load_lora_weights(sd_high, adapter_name="light_high")
    del sd_high
    gc.collect()

    sd_low = load_safetensors(paths["low_lora"], device="cpu")
    pipe.load_lora_weights(sd_low, adapter_name="light_low", load_into_transformer_2=True)
    del sd_low
    gc.collect()

    pipe.set_adapters(["light_high", "light_low"], adapter_weights=[1.0, 1.0])

    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()

    pipe.enable_group_offload(
        onload_device=torch.device("cuda"),
        offload_device=torch.device("cpu"),
        offload_type="block_level",
        num_blocks_per_group=block_group,
    )

    w, h = compute_target_size(primary_front.width, primary_front.height, short_side)
    w = (w // 16) * 16
    h = (h // 16) * 16

    parts_dir = os.path.join(OUTPUT_DIR, "_parts")
    frames_dir = os.path.join(parts_dir, "frames")
    shutil.rmtree(parts_dir, ignore_errors=True)
    os.makedirs(frames_dir, exist_ok=True)

    curr_img = primary_front.resize((w, h), Image.LANCZOS)
    all_frame_paths = []
    global_frame_idx = 0

    try:
        for p_idx in range(1, num_parts + 1):
            check_stop()
            remaining = total_target_frames - len(all_frame_paths)
            if remaining <= 0:
                break

            # Wan2.2 works best with 4k+1 frames (e.g. 49, 33, 17); generate part_frames then trim
            gen_frames = part_frames
            t_str = f"{gpu_temp()}°C" if gpu_temp() is not None else "?°C"
            print(f"\n--- Part {p_idx}/{num_parts} ({gen_frames} frames @ {w}x{h}) | GPU: {t_str} ---")
            thermal_guard(args.max_temp, args.cool_temp, args.cooldown)

            result = pipe(
                image=curr_img,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                height=h,
                width=w,
                num_frames=gen_frames,
                num_inference_steps=4,
                guidance_scale=1.0,
                output_type="pt",
                callback_on_step_end=step_stop_callback,
            ).frames[0]

            part_paths = []
            start_i = 0 if p_idx == 1 else 1  # drop duplicate transition frame
            for i in range(start_i, result.shape[0]):
                if len(all_frame_paths) >= total_target_frames:
                    break
                t = result[i].permute(1, 2, 0) if result[i].shape[0] in (1, 3, 4) else result[i]
                arr = (t.clamp(0, 1).float().cpu().numpy() * 255).astype(np.uint8)
                pil_frame = Image.fromarray(arr)
                frame_file = os.path.join(frames_dir, f"frame_{global_frame_idx:05d}.png")
                pil_frame.save(frame_file)
                all_frame_paths.append(frame_file)
                part_paths.append(frame_file)
                global_frame_idx += 1

            # Save individual part MP4 in output/_parts/
            part_mp4 = os.path.join(parts_dir, f"part_{p_idx:02d}.mp4")
            encode_frames_to_mp4(part_paths, part_mp4, fps=args.fps)

            # Use the last frame as the starting image for the next part
            curr_img = Image.open(all_frame_paths[-1]).convert("RGB")
            del result
            gc.collect()
            torch.cuda.empty_cache()

    finally:
        del pipe, t_high, t_low
        gc.collect()
        torch.cuda.empty_cache()

    if all_frame_paths:
        print(f"\nStitching {len(all_frame_paths)} frames from {num_parts} part(s)...")
        encode_frames_to_mp4(all_frame_paths, out_path, fps=args.fps)
        print(f"[DONE] Saved full stitched Wan2.2 video: {out_path}")
        print(f"[INFO] Individual parts kept in: {parts_dir}")


# ---------------- MAIN ----------------
def main():
    start_ctrl_esc_listener()

    parser = argparse.ArgumentParser(description="Auto-Tuned Local Motion Transfer (Pose & Wan2.2)")
    parser.add_argument("--mode", choices=["pose", "wan22"], default="pose")
    parser.add_argument("--video", default=None, help="Path to driving video (defaults to first video in input/)")
    parser.add_argument("--refs", nargs="+", default=None, help="Reference image(s) (defaults to ref/ folder)")
    parser.add_argument("--ref_layout", choices=["auto", "grid_2x3", "single"], default="auto")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--short_side", type=int, default=None, help="Auto-selected from GPU VRAM if omitted")
    parser.add_argument("--steps", type=int, default=None, help="Auto-selected from GPU VRAM if omitted")
    parser.add_argument("--cfg", type=float, default=6.5)
    parser.add_argument("--ip_scale", type=float, default=0.65)
    parser.add_argument("--control_scale", type=float, default=1.0)
    parser.add_argument("--max_frames", type=int, default=None, help="Override total output frames (defaults to full input video)")
    parser.add_argument("--segment_sec", type=float, default=5.0)
    parser.add_argument("--hand_face", action="store_true", help="Enable hand/face OpenPose keypoints (slower)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_temp", type=int, default=82)
    parser.add_argument("--cool_temp", type=int, default=72)
    parser.add_argument("--cooldown", type=int, default=10)
    parser.add_argument(
        "--prompt",
        default="photorealistic, high quality, natural lighting, sharp focus, consistent face and outfit, smooth natural motion",
    )
    parser.add_argument(
        "--negative_prompt",
        default="blurry, ghosting, double face, deformed limbs, extra arms, lowres, watermark, text, collage, grid, split screen",
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output folder: {OUTPUT_DIR} (Press Ctrl+Esc anytime to stop)")

    try:
        profile = detect_system_capabilities(args.mode)
        video_path = find_input_video(args.video)
        print(f"Input video: {video_path}")
        primary_front, refs = load_reference_images(args.refs, layout=args.ref_layout)

        out_name = f"{args.mode}_result.mp4"
        out_path = os.path.join(OUTPUT_DIR, out_name)

        if args.mode == "wan22":
            run_wan22(args, profile, primary_front, refs, video_path, out_path)
        else:
            run_pose(args, profile, primary_front, refs, video_path, out_path)

    except (UserStoppedError, KeyboardInterrupt):
        print("\n[EXIT] Stopped cleanly.")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sys.exit(0)
    except torch.cuda.OutOfMemoryError:
        print("\n[ERROR] CUDA Out of Memory! Try lowering --short_side 320.")
        traceback.print_exc()
        sys.exit(1)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()