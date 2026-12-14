#!/usr/bin/env python
# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Turn a GEM-X body-motion result (.pt) into the neutral keypoint file the RB-Y1 retargeting reads.

Runs SOMA-X forward kinematics (the GEM adapter, as GEM's renderer does) on the world-frame parameters
and writes the 77 public joint positions per frame, converted from GEM's gravity-view frame (Y up) to a
Z-up frame (x' = x, y' = -z, z' = y), and the world rotation of each joint's frame in the same Z-up frame. The
retargeting takes the hand's bend from the forearm joint's frame: unlike the plane of shoulder, elbow and
wrist, it is defined while the arm is straight. Only commercially licensed parts are used: GEM-X code/weights
and SOMA-X assets; no SMPL model is involved.

.. code-block:: bash

    cd tools/dance/gemx   # after setup_gemx.sh and run_gemx.sh
    WARP_CACHE_PATH=.warp_cache .venv/bin/python export_keypoints.py --input outputs/<clip>/motion.pt \
        --output keypoints/<clip>.npz --song-time 31.2 [--end-time 12.1]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--soma-assets", default=str(ROOT / "GEM-X/assets/soma"))
    ap.add_argument("--song-time", type=float, default=None, help="Song time at the first frame [s], if known.")
    ap.add_argument("--end-time", type=float, default=None, help="Keep the frames up to this time [s].")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from gem.common.soma import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
    from gem.motion.frontend.joint_sets import SOMA77_JOINT_NAMES

    result = torch.load(args.input, map_location="cpu", weights_only=False)
    params = {k: v.to(args.device) for k, v in result["pred_soma_params_global"].items()}
    body = SomaFixedGs1BodyAdapter(
        SomaRuntimeConfig(
            data_root=args.soma_assets,
            device=args.device,
            lod="xlo",
            mode="warp",
            apply_correctives=False,
            enable_procedural_transforms=True,
            procedural_reference="runtime",
        )
    )
    with torch.inference_mode():
        output = body(**params, pose2rot=True, return_joints_only=True)
    joints = output["joints"][0].cpu().numpy().astype(np.float64)
    # gravity view (Y up) -> Z up, right-handed
    to_z_up = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    positions = joints @ to_z_up.T
    # the joints' frames; the runtime returns one transform more than the public joints, ahead of them
    transforms = output["transforms"][0].cpu().numpy().astype(np.float64)
    first = transforms.shape[1] - joints.shape[1]
    if not np.allclose(transforms[:, first:, :3, 3], joints, atol=1e-5):
        raise SystemExit("the SOMA runtime's transforms do not line up with its public joints")
    rotations = to_z_up @ transforms[:, first:, :3, :3]
    times = result["frame_times"][0].numpy().astype(np.float64)
    times = times - times[0]
    keep = slice(None) if args.end_time is None else times <= args.end_time + 1e-9
    metadata = {
        "source": str(Path(args.input).resolve()),
        "estimator": "NVIDIA GEM-X (SOMA-X 77 joints)",
        "release": str(result.get("release", "")),
        "fps": float(result["sampling_fps"]),
        "frame_convention": "Z up, x' = x_gem, y' = -z_gem, z' = y_gem [m]",
        "song_time_at_first_frame": args.song_time,
        "static_contact_order": ["left_ankle", "left_foot", "right_ankle", "right_foot", "left_wrist", "right_wrist"],
        "rotations": "world rotation of each joint's frame, same Z-up frame as the positions",
    }
    if args.end_time is not None:
        metadata["trimmed"] = {"end_s": args.end_time, "frames": int(np.count_nonzero(keep))}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        fps=np.float64(result["sampling_fps"]),
        times=times[keep],
        joint_names=np.array(SOMA77_JOINT_NAMES),
        positions=positions[keep].astype(np.float32),
        rotations=rotations[keep].astype(np.float32),
        static_contact_logits=result["static_conf_logits"][0].numpy().astype(np.float32)[keep],
        metadata=json.dumps(metadata),
    )
    print(f"wrote {out}: {positions[keep].shape[0]} frames at {metadata['fps']} fps")


if __name__ == "__main__":
    main()
