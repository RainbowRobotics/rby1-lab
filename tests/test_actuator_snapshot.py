# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Every actuator field of the exported RB-Y1 robot configurations against a recorded snapshot.

The simulated actuators decide what the trained policies learned, so a refactoring of where their values come
from must leave them float-identical, and a deliberate change must touch only what it names. The snapshot
``data/actuator_snapshot.json`` holds the values; :data:`EXPECTED_CHANGES` lists each intended difference from
it, and any other difference fails :func:`test_actuators_match_the_snapshot`.

Run the file without arguments to print the differences (exit status 1 if there are any). Rebaseline only on
purpose, and empty :data:`EXPECTED_CHANGES` in the same change:

.. code-block:: bash

    .venv/bin/python tests/test_actuator_snapshot.py --write
"""

import argparse
import copy
import dataclasses
import inspect
import json
import typing
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

from isaaclab.actuators import ActuatorBaseCfg
from isaaclab.assets.articulation import ArticulationCfg

import rby1_lab.assets.robots as robots

SNAPSHOT_FILE = Path(__file__).resolve().parent / "data" / "actuator_snapshot.json"

ACTUATOR_FUNCTION_CALLS: dict[str, Callable[[], dict[str, ActuatorBaseCfg] | ActuatorBaseCfg]] = {
    "rby1_impedance_arm_actuators('right')": lambda: robots.rby1_impedance_arm_actuators("right"),
    "rby1_impedance_arm_actuators('left')": lambda: robots.rby1_impedance_arm_actuators("left"),
    "rby1_core_impedance_arm_actuators('right')": lambda: robots.rby1_core_impedance_arm_actuators("right"),
    "rby1_core_impedance_arm_actuators('left')": lambda: robots.rby1_core_impedance_arm_actuators("left"),
}
"""Exported actuator factories, called with their default arguments for both arms (tasks add their own overrides)."""

SINGLE_ACTUATOR_GROUP = "actuator"
"""Group name under which an exported stand-alone actuator config is recorded."""

EXPECTED_CHANGES: dict[str, dict[str, dict[str, object]]] = {
    # S9 (user decision 2026-12-01): the dance takes the drive data of arm_6, in the units of the corrected core
    # torque constant, and of the head; Reach, Gear and the other configurations keep their values
    "RBY1_M_PLANAR_DANCE_CFG": {
        "arm_wrist_roll": {
            "armature": 0.150,
            "friction": 1.99,
            "dynamic_friction": 1.99,
            "viscous_friction": 1.55,
            "stiffness": 6866.3,
            "damping": 7.52,
            "joint_effort_limit": 33.1,
        },
        "head": {"joint_effort_limit": 38.5},
    },
}
"""Intended differences from the snapshot: source -> actuator group -> field -> new value.

A step that changes a simulated actuator on purpose lists every changed field here, in the types the
configurations use (they are recorded the way the snapshot records them), for example
``{"RBY1_M_PLANAR_DANCE_CFG": {"arm_wrist_roll": {"armature": 0.150}}}``. A listed value replaces the field
whole, so a per-joint dict lists every joint. A group that the snapshot lacks is added with the listed fields,
which must then be all of them.
"""


def _json_value(value: object) -> object:
    """``value`` in the types JSON round-trips exactly, so the comparison with the file is exact."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, type):
        # Isaac Lab stores class_type as "module:Class" text; a class object is recorded the same way
        return f"{value.__module__}:{value.__qualname__}"
    raise TypeError(f"Cannot record actuator field value {value!r} of type {type(value).__name__}.")


def actuator_fields(cfg: ActuatorBaseCfg) -> dict[str, object]:
    """Every dataclass field of an actuator config, after the name of its config class."""
    fields: dict[str, object] = {"cfg_class": type(cfg).__name__}
    for field in dataclasses.fields(cfg):
        fields[field.name] = _json_value(getattr(cfg, field.name))
    return fields


def _is_actuator_table(value: object) -> bool:
    return (
        isinstance(value, Mapping) and bool(value) and all(isinstance(cfg, ActuatorBaseCfg) for cfg in value.values())
    )


def _actuator_groups(value: object) -> dict[str, ActuatorBaseCfg] | None:
    """The actuator groups ``value`` carries, or None if it carries none."""
    if isinstance(value, ArticulationCfg):
        return dict(value.actuators)
    if isinstance(value, ActuatorBaseCfg):
        return {SINGLE_ACTUATOR_GROUP: value}
    if _is_actuator_table(value):
        return dict(value)
    return None


def _builds_actuators(function: Callable) -> bool:
    """Whether an exported function is an actuator factory, by its name or by its annotated return type."""
    if function.__name__.endswith("_actuators"):
        return True
    returned = typing.get_type_hints(function).get("return")
    if typing.get_origin(returned) in (dict, Mapping):
        returned = typing.get_args(returned)[-1]
    return inspect.isclass(returned) and issubclass(returned, ActuatorBaseCfg)


def exported_sources() -> dict[str, dict[str, ActuatorBaseCfg]]:
    """Actuator groups of everything ``rby1_lab.assets.robots`` exports that carries actuators, by exported name."""
    sources: dict[str, dict[str, ActuatorBaseCfg]] = {}
    for name, value in vars(robots).items():
        if (groups := _actuator_groups(value)) is not None:
            sources[name] = groups
    for name, call in ACTUATOR_FUNCTION_CALLS.items():
        if (groups := _actuator_groups(call())) is None:
            raise TypeError(f"{name} returned no actuator configuration.")
        sources[name] = groups
    return sources


def current_actuators() -> dict[str, dict[str, dict[str, object]]]:
    """The snapshot's content as the configurations build it now."""
    return {
        source: {group: actuator_fields(cfg) for group, cfg in groups.items()}
        for source, groups in exported_sources().items()
    }


def load_snapshot() -> dict[str, dict[str, dict[str, object]]]:
    return json.loads(SNAPSHOT_FILE.read_text())["sources"]


def expected_actuators() -> dict[str, dict[str, dict[str, object]]]:
    """The snapshot with :data:`EXPECTED_CHANGES` applied."""
    expected = copy.deepcopy(load_snapshot())
    for source, groups in EXPECTED_CHANGES.items():
        for group, fields in groups.items():
            recorded = {field: _json_value(value) for field, value in fields.items()}
            expected.setdefault(source, {}).setdefault(group, {}).update(recorded)
    return expected


def differences(expected: object, actual: object, path: str = "") -> list[str]:
    """One line per field that differs, named ``source.group.field[.joint]``."""
    if not (isinstance(expected, dict) and isinstance(actual, dict)):
        return [] if expected == actual else [f"{path}: expected {expected!r}, built {actual!r}"]
    lines: list[str] = []
    for key in [*expected, *(key for key in actual if key not in expected)]:
        where = f"{path}.{key}" if path else key
        if key not in actual:
            lines.append(f"{where}: expected, no longer built")
        elif key not in expected:
            lines.append(f"{where}: built, not in the snapshot or EXPECTED_CHANGES")
        else:
            lines += differences(expected[key], actual[key], where)
    return lines


@pytest.mark.unit
def test_every_exported_actuator_source_is_recorded():
    """A newly exported configuration or factory must be added to the snapshot before it can drift unnoticed."""
    exported_factories = {
        name for name, value in vars(robots).items() if inspect.isfunction(value) and _builds_actuators(value)
    }
    assert exported_factories == {name.split("(")[0] for name in ACTUATOR_FUNCTION_CALLS}
    assert sorted(exported_sources()) == sorted(expected_actuators())


@pytest.mark.unit
def test_actuators_match_the_snapshot():
    """Every actuator field equals the snapshot except the differences listed in EXPECTED_CHANGES."""
    lines = differences(expected_actuators(), current_actuators())
    assert not lines, "Actuator fields differ from tests/data/actuator_snapshot.json:\n" + "\n".join(lines)


@pytest.mark.unit
def test_expected_changes_are_changes():
    """An EXPECTED_CHANGES entry that the snapshot already holds is stale (the snapshot was rebaselined)."""
    snapshot = load_snapshot()
    stale = [
        f"{source}.{group}.{field}"
        for source, groups in EXPECTED_CHANGES.items()
        for group, fields in groups.items()
        for field, value in fields.items()
        if snapshot.get(source, {}).get(group, {}).get(field, object()) == _json_value(value)
    ]
    assert not stale, f"Already in the snapshot, remove from EXPECTED_CHANGES: {stale}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="Rewrite the snapshot from the current configurations.")
    args = parser.parse_args()
    if not args.write:
        lines = differences(expected_actuators(), current_actuators())
        print("\n".join(lines) if lines else "Actuators match the snapshot (with EXPECTED_CHANGES applied).")
        return 1 if lines else 0
    document = {
        "description": (
            "Every actuator field of the exported RB-Y1 robot configurations. Checked by"
            " tests/test_actuator_snapshot.py; intended differences go to its EXPECTED_CHANGES."
        ),
        "regenerate": ".venv/bin/python tests/test_actuator_snapshot.py --write",
        "sources": current_actuators(),
    }
    SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_FILE.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {SNAPSHOT_FILE}")
    if EXPECTED_CHANGES:
        # The rewritten snapshot already holds them, so test_expected_changes_are_changes fails until it is emptied
        print("EXPECTED_CHANGES is not empty: the rebaselined snapshot already holds them, so empty it.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
