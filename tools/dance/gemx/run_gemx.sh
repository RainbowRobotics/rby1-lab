#!/usr/bin/env bash
# Video -> GEM-X body motion: static camera, contact/IK postprocess. Writes OUTPUT_DIR/motion.pt and infer.log,
# with --render also render/overlay.mp4 and render/world.mp4 (CPU renderer, about as long as the inference again).
#
#   tools/dance/gemx/run_gemx.sh VIDEO OUTPUT_DIR [--start SECONDS] [--duration SECONDS] [--render]
#
# One dancer, full body in view, a camera that does not move. At most 60 s per run (GEM-X): --duration is needed
# on a longer video. About 7 s per second of video on an RTX 5090, 5 to 7 GB of GPU memory.
# Then: export_keypoints.py --input OUTPUT_DIR/motion.pt --output keypoints/<clip>.npz
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
usage() {
    echo "usage: $0 VIDEO OUTPUT_DIR [--start SECONDS] [--duration SECONDS] [--render]" >&2
    exit 2
}

[[ $# -ge 2 ]] || usage
VIDEO="$(realpath -- "$1")"
OUTPUT="$(realpath -m -- "$2")"
shift 2
INTERVAL=()
RENDER=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --start | --duration)
            [[ $# -ge 2 ]] || usage
            INTERVAL+=("$1" "$2")
            shift 2
            ;;
        --render)
            RENDER=(--render-dir "$OUTPUT/render" --render-views overlay world --render-backend software)
            shift
            ;;
        *) usage ;;
    esac
done
[[ -f "$VIDEO" ]] || { echo "error: no such video: $VIDEO" >&2; exit 1; }
[[ -x "$ROOT/.venv/bin/gem-infer" ]] || { echo "error: GEM-X is not installed: run $ROOT/setup_gemx.sh" >&2; exit 1; }

export PATH="$ROOT/bin:$ROOT/.venv/bin:$PATH"                 # bin/ffmpeg and the environment's entry points
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0                     # GEM-X INSTALL.md: keeps its IEEE matmul scopes effective
export WARP_CACHE_PATH="$ROOT/.warp_cache"                    # kernel caches stay here, not in ~/.cache
export PYTORCH_KERNEL_CACHE_PATH="$ROOT/.torch_kernel_cache"
SOMA_ASSETS="$ROOT/GEM-X/assets/soma"

mkdir -p "$OUTPUT"
cd "$ROOT/GEM-X"   # the config's weight paths are relative to it
SECONDS=0
gem-infer motion-video --task body \
    --input "$VIDEO" \
    --config weights/body_video_native77.yaml \
    "${INTERVAL[@]}" \
    --camera-mode static \
    --device cuda \
    --postprocess --soma-assets "$SOMA_ASSETS" \
    --output "$OUTPUT/motion.pt" \
    "${RENDER[@]}" \
    2>&1 | tee "$OUTPUT/infer.log"
echo "wall_seconds=$SECONDS" | tee -a "$OUTPUT/infer.log"
echo "wrote $OUTPUT/motion.pt"
