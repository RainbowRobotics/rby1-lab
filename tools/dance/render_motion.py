# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render a dance motion file to a video with MuJoCo (kinematic playback, no physics).

Uses the rby1-sdk MuJoCo model of Model M (meshes included): the one of the hardware version the motion was made for
(its metadata ``robot_model``; v1.2 for a motion that names none) unless ``--model`` gives a file. The models are not
in the rby1-sdk wheel: they are read from an rby1-sdk checkout (https://github.com/RainbowRobotics/rby1-sdk), the one
``RBY1_SDK_DIR`` names. Needs an OpenGL context: ``MUJOCO_GL=egl`` works without a display. ``imageio`` writes the
mp4 with an ffmpeg binary on the path (or ``IMAGEIO_FFMPEG_EXE``).

.. code-block:: bash

    RBY1_SDK_DIR=<rby1-sdk checkout> MUJOCO_GL=egl uv run --extra isaacsim python tools/dance/render_motion.py \
        src/rby1_lab/assets/data/motions/<name>.npz out.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

SDK_DIR_VARIABLE = "RBY1_SDK_DIR"
"""Environment variable that names the rby1-sdk checkout whose MuJoCo models are used."""

MODEL_DIR_IN_SDK = Path("models/rby1m/mujoco")
"""Folder of the Model M MuJoCo models in an rby1-sdk checkout."""

DEFAULT_MODEL = Path.home() / "rb5090/rby1-dev-sdk/rby1-sdk" / MODEL_DIR_IN_SDK / "model_v1.2.xml"
"""Model M v1.2's model where :data:`SDK_DIR_VARIABLE` is not set: the checkout of the PC this tool was written on,
kept so that its commands go on working."""

MODEL_FILES = {"m_v1.2": "model_v1.2.xml", "m_v1.3": "model_v1.3.xml"}
"""Model key of a motion (``rby1_lab.assets.rby1_models``) -> rby1-sdk MuJoCo model in :func:`model_dir`."""


def model_dir() -> Path:
    """Folder the rby1-sdk MuJoCo models are read from: that of the checkout :data:`SDK_DIR_VARIABLE` names, else that
    of :data:`DEFAULT_MODEL`."""
    sdk_dir = os.environ.get(SDK_DIR_VARIABLE)
    return Path(sdk_dir).expanduser() / MODEL_DIR_IN_SDK if sdk_dir else DEFAULT_MODEL.parent


def model_of_motion(metadata: dict) -> Path:
    """The MuJoCo model of the hardware version a motion was made for (:data:`MODEL_FILES`, in :func:`model_dir`).

    A motion that names no model is Model M v1.2's; a v1.3 motion on the v1.2 model would show a wrist the robot does
    not have.

    Raises:
        ValueError: The motion names a model without a MuJoCo file here.
    """
    record = metadata.get("robot_model")
    key = record.get("key") if isinstance(record, dict) else "m_v1.2"
    if key not in MODEL_FILES:
        raise ValueError(f"No MuJoCo model for the motion's robot model {key!r}; give one with --model.")
    return model_dir() / MODEL_FILES[key]


def draw_label(frame: np.ndarray, text: str) -> np.ndarray:
    """Draw a caption bar with ``text`` at the top of an RGB frame (any installed CJK font, else PIL's default)."""
    import glob

    from PIL import Image, ImageDraw, ImageFont

    fonts = glob.glob("/usr/share/fonts/**/*CJK*", recursive=True)
    font = ImageFont.truetype(fonts[0], 26) if fonts else ImageFont.load_default()
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 44), fill=(20, 28, 36))
    draw.text((16, 7), text, font=font, fill=(240, 240, 240))
    return np.asarray(image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("motion", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="MuJoCo model file (default: the model of the motion's hardware version in the rby1-sdk checkout that"
        f" {SDK_DIR_VARIABLE} names).",
    )
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--size", type=int, nargs=2, default=(960, 720))
    parser.add_argument("--label", default=None, help="Text drawn at the top of every frame.")
    parser.add_argument(
        "--azimuth", type=float, default=180.0, help="Camera azimuth [deg]; 180 looks at the robot's front."
    )
    parser.add_argument("--distance", type=float, default=4.0, help="Camera distance [m].")
    parser.add_argument("--lookat-height", type=float, default=0.9, help="Height the camera looks at [m].")
    args = parser.parse_args()

    with np.load(args.motion, allow_pickle=False) as motion:
        fps = float(motion["fps"])
        names = [str(n) for n in motion["dof_names"]]
        positions = motion["dof_positions"].astype(np.float64)
        metadata = json.loads(str(motion["metadata"])) if "metadata" in motion.files else {}
    model_file = args.model if args.model is not None else model_of_motion(metadata)
    # MuJoCo's own message names the path only; the reader needs to know where the models come from
    if not model_file.is_file():
        sys.exit(
            f"error: no MuJoCo model at {model_file}. Set {SDK_DIR_VARIABLE} to an rby1-sdk checkout"
            f" (https://github.com/RainbowRobotics/rby1-sdk, models in {MODEL_DIR_IN_SDK}) or give the file with"
            " --model."
        )
    model = mujoco.MjModel.from_xml_path(str(model_file))
    model.vis.global_.offwidth, model.vis.global_.offheight = args.size
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=args.size[1], width=args.size[0])
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = args.distance, -15.0, args.azimuth
    free = model.joint("world_j").qposadr[0]
    joints = {n: model.joint(n).qposadr[0] for n in names if not n.startswith("base_")}
    base = [names.index(n) for n in ("base_x", "base_y", "base_yaw")]
    frames = np.arange(0.0, (len(positions) - 1) / fps, 1.0 / args.fps)
    with imageio.get_writer(args.output, fps=args.fps, codec="libx264", quality=7) as writer:
        for t in frames:
            k = min(int(round(t * fps)), len(positions) - 1)
            x, y, yaw = positions[k, base]
            data.qpos[free : free + 3] = (x, y, 0.0)
            data.qpos[free + 3 : free + 7] = Rotation.from_euler("z", yaw).as_quat(scalar_first=True)
            for name, address in joints.items():
                data.qpos[address] = positions[k, names.index(name)]
            mujoco.mj_forward(model, data)
            camera.lookat[:] = (x, y, args.lookat_height)
            renderer.update_scene(data, camera)
            frame = renderer.render()
            if args.label:
                frame = draw_label(frame, args.label)
            writer.append_data(frame)
    print(f"wrote {args.output} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
