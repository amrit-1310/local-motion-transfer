# Local Motion Transfer (Pose & Wan 2.2)

Auto-tuned local AI video motion transfer & Image-to-Video pipeline (Wan 2.2 GGUF + LightX2V & AnimateDiff + OpenPose + IP-Adapter) with hardware capability profiling, chunked segment stitching, 2x3 character sheet splitting, and GPU thermal protection.

## Setup

    pip install -r requirements.txt

## Usage

1. Place your driving video in `input/`
2. Place your reference image or 2x3 character sheet in `ref/`
3. Run:

    python motion_transfer.py --mode wan22
    python motion_transfer.py --mode pose
