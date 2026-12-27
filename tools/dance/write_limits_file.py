# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write the per-joint torque and current limits that ``deploy/tools/analyze_dance_run.py --limits-from`` reads.

The run analysis runs on the robot PC with NumPy only, without the drive data (``rby1_lab.assets.rby1_drive_data``) and
the URDF reader of the motion checks (:mod:`motion_io`). This file carries their numbers there, so nobody types them.
A JSON object of tables joint name -> limit for the 22 joints of a dance (:data:`motion_io.JOINT_NAMES`):

* ``gear_peak_torque``: the gear's momentary peak rating, the URDF effort [N*m] (:func:`motion_io.effort_limits`);
* ``gear_repeated_torque``: the gear's repeated peak rating [N*m] (``REPEATED_PEAK_TORQUE``);
* ``drive_peak_torque``: the joint torque the drive delivers at its current limit [N*m] (``DRIVE_PEAK_TORQUE``);
* ``current_limit``: the drive's firmware current limit [A] (``CURRENT_LIMIT_A``);

and ``source``, where they come from (the URDF and the drive data module, each with its sha256) and the robot model,
which the analysis holds against the record's. The figures are Model M v1.2's unless ``--urdf`` names the copy of
another registered hardware version (``rby1_lab.assets.rby1_models``), whose drive tables are then used and whose
version is written as ``source.robot_model_version``.

A hardware version with a gear whose repeated rating is not known (the wrist of Model M v1.3) gets no file: the
analysis needs a rating for every joint.

Exit status: 0 with the file written; 2 when the URDF cannot be read, is not valid XML or lacks a joint's effort, a
rating of its hardware version is not known, or the file cannot be written.

.. code-block:: bash

    .venv/bin/python tools/dance/write_limits_file.py rby1_m_limits.json
    # copied to the robot PC next to the runtime's tools/:
    python3 tools/analyze_dance_run.py runs/<run> --limits-from rby1_m_limits.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from xml.etree import ElementTree

_TOOLS_DIR = str(Path(__file__).resolve().parent)
# motion_io is a sibling module, not a package; no second entry when the caller has the directory on its path already
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from motion_io import (  # noqa: E402
    DEFAULT_URDF,
    JOINT_NAMES,
    PROJECT_ROOT,
    effort_limits,
    rby1_drive_data,
    rby1_models,
)

DRIVE_TABLES = {
    "gear_repeated_torque": "repeated_peak_torque",
    "drive_peak_torque": "drive_peak_torque",
    "current_limit": "current_limit_a",
}
"""The tables of the file that come from the drive data -> their table in ``rby1_models.DriveTables``, keyed there by
actuator group."""

UNITS = {"gear_peak_torque": "N*m", "gear_repeated_torque": "N*m", "drive_peak_torque": "N*m", "current_limit": "A"}


def limits_file(urdf: Path = DEFAULT_URDF) -> dict:
    """The content of the file (see the module docstring), tables in the order of ``analyze_dance_run.LIMIT_TABLES``.

    Raises:
        OSError: The URDF cannot be read.
        ValueError: The URDF is not valid XML or gives no effort for a dance joint, or a rating of its hardware
            version is not known.
    """
    urdf = Path(urdf).resolve()
    try:
        efforts = effort_limits(urdf)
    except ElementTree.ParseError as error:
        # a SyntaxError subclass: as a ValueError it gets main's exit status 2 instead of a traceback
        raise ValueError(f"The URDF '{urdf}' is not valid XML: {error}") from None
    lacking = [name for name in JOINT_NAMES if name not in efforts]
    if lacking:
        raise ValueError(f"The URDF '{urdf}' gives no effort for {lacking}.")
    model = rby1_models.model_for_urdf(urdf)
    groups = {name: rby1_drive_data.drive_group(name) for name in JOINT_NAMES}
    tables = {"gear_peak_torque": {name: efforts[name] for name in JOINT_NAMES}}
    tables |= {
        key: {name: getattr(model.drive, table)[groups[name]] for name in JOINT_NAMES}
        for key, table in DRIVE_TABLES.items()
    }
    unknown = sorted(
        {f"{key} of {name}" for key, table in tables.items() for name, limit in table.items() if limit is None}
    )
    if unknown:
        raise ValueError(
            f"Model {model.name} {model.version} has no known {', '.join(unknown)}: the run analysis needs a limit for"
            " every joint, so no file is written."
        )
    # a URDF inside the project is named relative to it: the absolute path is the writing machine's
    shown = urdf.relative_to(PROJECT_ROOT).as_posix() if urdf.is_relative_to(PROJECT_ROOT) else str(urdf)
    return {
        **tables,
        "source": {
            "robot_model": model.name,
            "robot_model_version": model.version,
            "drive_data": rby1_drive_data.__name__,
            # a copy on a robot PC outlives the tables it was written from
            "drive_data_sha256": hashlib.sha256(Path(rby1_drive_data.__file__).read_bytes()).hexdigest(),
            "urdf": shown,
            "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
            "units": UNITS,
            "written_by": "tools/dance/write_limits_file.py",
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="JSON file to write, e.g. rby1_m_limits.json.")
    parser.add_argument(
        "--urdf",
        type=Path,
        default=DEFAULT_URDF,
        help="URDF copy of the hardware version the limits are of (default: Model M v1.2).",
    )
    args = parser.parse_args(argv)
    try:
        content = limits_file(args.urdf)
        args.output.write_text(json.dumps(content, indent=1, allow_nan=False) + "\n")
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"wrote {args.output}: limits of {len(JOINT_NAMES)} joints from {content['source']['urdf']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
