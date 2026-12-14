#!/usr/bin/env bash
# Install NVIDIA GEM-X (video -> body motion) next to this script: source at a pinned commit, a Python 3.11
# environment of its own, the checkpoints and the SOMA-X body assets. About 18 GB; nothing outside this folder
# changes except uv's download cache. Safe to run again: finished steps are skipped.
#
#   tools/dance/gemx/setup_gemx.sh [--dry-run]
#
# Needs: git, curl, uv (https://docs.astral.sh/uv/), an NVIDIA GPU with a CUDA 12.8 capable driver, and network
# access to github.com, download.pytorch.org, pypi.org, huggingface.co and download.openmmlab.com.
# Licences (README.md): GEM-X code and SOMA-X assets Apache-2.0, GEM-X weights NVIDIA Open Model License.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEMX_REPOSITORY=https://github.com/NVlabs/GEM-X
GEMX_COMMIT=4aef1452e5df171deff4f293c08e643eb450981e   # 2026-11-02: the revision the keypoints here were made with
PYTHON_VERSION=3.11
TORCH_VERSION=2.10.0
TORCH_INDEX=https://download.pytorch.org/whl/cu128     # CUDA 12.8 build: supports RTX 50 (sm_120)
GEMX_WEIGHTS_URL=https://huggingface.co/nvidia/GEM-X/resolve/main
SOMA_ASSETS_URL=https://huggingface.co/nvidia/SOMA-X/resolve/v0.3.3
DETECTOR_URL=https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip
GEMX_WEIGHTS=(body_s240000.ckpt body_config.json motion_native77_e774_s292175.ckpt motion_stats_raw.npz
              motion_native77.yaml body_video_native77.yaml vitpose.pth)
SOMA_ASSETS=(SOMA_neutral.npz SOMA_template_rig.usda SOMA_procedural_transforms.json correctives_model.pt)

DRY_RUN=0
case "${1:-}" in
    "") ;;
    --dry-run) DRY_RUN=1 ;;
    *) echo "usage: $0 [--dry-run]" >&2; exit 2 ;;
esac

UV="$(command -v uv || true)"
[[ -n "$UV" ]] || UV="$HOME/.local/bin/uv"
if [[ ! -x "$UV" ]]; then
    echo "error: uv not found (install: https://docs.astral.sh/uv/getting-started/installation/)" >&2
    exit 1
fi

run() {
    echo "+ $*"
    [[ "$DRY_RUN" == 1 ]] || "$@"
}

# download URL to FILE unless FILE is there; an interrupted download resumes from its .part
fetch() {
    local url="$1" file="$2"
    if [[ -s "$file" ]]; then
        echo "  have $(basename "$file")"
        return
    fi
    run curl --fail --location --continue-at - --output "$file.part" "$url"
    run mv "$file.part" "$file"
}

cd "$ROOT"

echo "[1/5] GEM-X source at ${GEMX_COMMIT:0:8}"
if [[ "$(git -C GEM-X rev-parse HEAD 2>/dev/null || true)" == "$GEMX_COMMIT" ]]; then
    echo "  have GEM-X"
else
    run mkdir -p GEM-X
    run git -C GEM-X init --quiet
    run git -C GEM-X fetch --quiet --depth 1 "$GEMX_REPOSITORY" "$GEMX_COMMIT"
    run git -C GEM-X checkout --quiet FETCH_HEAD
fi

echo "[2/5] Python $PYTHON_VERSION environment with torch $TORCH_VERSION (CUDA 12.8)"
[[ -x .venv/bin/python ]] || run "$UV" venv .venv --python "$PYTHON_VERSION"
# the CUDA build of torch goes in before GEM-X, as its INSTALL.md asks
run "$UV" pip install --python .venv/bin/python --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION" torchvision
run "$UV" pip install --python .venv/bin/python -e './GEM-X[video,render]' huggingface_hub imageio-ffmpeg

echo "[3/5] ffmpeg from the imageio-ffmpeg wheel (bin/ffmpeg; no system package needed)"
run mkdir -p bin
if [[ "$DRY_RUN" == 1 ]]; then
    echo "+ ln -sfn <imageio_ffmpeg binary> bin/ffmpeg"
else
    ln -sfn "$(.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" bin/ffmpeg
fi

echo "[4/5] GEM-X checkpoints (6.6 GB) and the person detector (0.4 GB, from a 0.35 GB archive)"
run mkdir -p GEM-X/weights weights
for name in "${GEMX_WEIGHTS[@]}"; do
    fetch "$GEMX_WEIGHTS_URL/$name" "GEM-X/weights/$name"
done
if [[ -s GEM-X/weights/yolox_humanart.onnx ]]; then
    echo "  have yolox_humanart.onnx"
else
    fetch "$DETECTOR_URL" weights/yolox_humanart.zip
    # the archive holds the model as .../end2end.onnx; only that member is read, to a path given here
    if [[ "$DRY_RUN" == 1 ]]; then
        echo "+ extract end2end.onnx from weights/yolox_humanart.zip to GEM-X/weights/yolox_humanart.onnx"
    else
        .venv/bin/python -I - weights/yolox_humanart.zip GEM-X/weights/yolox_humanart.onnx <<'PY'
import shutil
import sys
import zipfile

archive, target = sys.argv[1:3]
with zipfile.ZipFile(archive) as bundle:
    members = [name for name in bundle.namelist() if name.endswith("/end2end.onnx") or name == "end2end.onnx"]
    if len(members) != 1:
        raise SystemExit(f"expected one end2end.onnx in {archive}, found {members}")
    with bundle.open(members[0]) as source, open(target + ".part", "wb") as out:
        shutil.copyfileobj(source, out)
shutil.move(target + ".part", target)
PY
    fi
fi

echo "[5/5] SOMA-X v0.3.3 body assets (0.1 GB)"
run mkdir -p GEM-X/assets/soma
for name in "${SOMA_ASSETS[@]}"; do
    fetch "$SOMA_ASSETS_URL/$name" "GEM-X/assets/soma/$name"
done

if [[ "$DRY_RUN" == 1 ]]; then
    echo "dry run: nothing was installed"
else
    .venv/bin/python -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())'
    echo "done. Next: $ROOT/run_gemx.sh VIDEO OUTPUT_DIR"
fi
