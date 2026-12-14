# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render a dance motion file to a video with MuJoCo (kinematic playback, no physics).

Uses the rby1-sdk MuJoCo model of Model M (meshes included). Needs an OpenGL context: ``MUJOCO_GL=egl``
works without a display. ``imageio`` writes the mp4 with an ffmpeg binary on the path (or ``IMAGEIO_FFMPEG_EXE``).

.. code-block:: bash

    MUJOCO_GL=egl uv run --extra isaacsim python tools/dance/render_motion.py \
        src/rby1_lab/assets/data/motions/<name>.npz out.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_MODEL = Path.home() / "rb5090/rby1-dev-sdk/rby1-sdk/models/rby1m/mujoco/model_v1.2.xml"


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
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--size", type=int, nargs=2, default=(960, 720))
    parser.add_argument("--label", default=None, help="Text drawn at the top of every frame.")
    parser.add_argument(
        "--azimuth", type=float, default=180.0, help="Camera azimuth [deg]; 180 looks at the robot's front."
    )
    parser.add_argument("--distance", type=float, default=4.0, help="Camera distance [m].")
    parser.add_argument("--lookat-height", type=float, default=0.9, help="Height the camera looks at [m].")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.model))
    model.vis.global_.offwidth, model.vis.global_.offheight = args.size
    data = mujoco.MjData(model)
    with np.load(args.motion, allow_pickle=False) as motion:
        fps = float(motion["fps"])
        names = [str(n) for n in motion["dof_names"]]
        positions = motion["dof_positions"].astype(np.float64)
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
