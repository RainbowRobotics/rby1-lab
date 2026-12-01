# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Conversion of an rsl_rl actor into the files the deployment runtime loads (NumPy weights and ONNX), and the checks
an export must pass before it writes a bundle (:func:`require_parity`, :func:`require_runtime_rates`)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

ONNX_OPSET = 13
ONNX_IR_VERSION = 8

ACTION_TOLERANCE = 1e-4
"""Largest difference [action units] of an exported backend's actions to rsl_rl's over the trace."""

OBSERVATION_TOLERANCE = 1e-3
"""Largest difference of the runtime's observations to the simulation's over the trace."""

RUNTIME_DECISION_PERIOD = 0.1
"""Decision period [s] the dance runtime is validated at: its ``lead_time`` and ``max_state_age`` default to it
(``deploy/rby1_reach_runtime/dance_session.py``)."""

_PERIOD_TOLERANCE = 1e-6


def max_abs_error(predicted: np.ndarray, expected: np.ndarray) -> float:
    """Largest absolute difference of two arrays of the same shape, NaN if any element is NaN or both are empty.

    One NumPy reduction over every row: Python's ``max`` over per-row errors drops a NaN that is not in the first row
    (``max(0.1, nan)`` is 0.1), which let a broken row pass a ``>`` gate.

    Raises:
        ValueError: The shapes differ: broadcasting (N, 1, A) against (N, A) would compare every row with every other.
    """
    predicted, expected = np.asarray(predicted, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if predicted.shape != expected.shape:
        raise ValueError(f"Cannot compare arrays of shapes {predicted.shape} and {expected.shape}.")
    difference = np.abs(predicted - expected)
    # an empty comparison proves nothing; NaN fails the gate like a NaN row does
    return float(np.max(difference)) if difference.size else float("nan")


def require_parity(
    parity: Mapping[str, float],
    action_tolerance: float = ACTION_TOLERANCE,
    observation_tolerance: float = OBSERVATION_TOLERANCE,
) -> None:
    """Raise unless every backend's action error and the observation error are within their tolerances.

    Args:
        parity: ``<backend>_action_max_error`` for each exported backend and ``observation_max_error``; other keys
            are not checked.
        action_tolerance: Tolerance of the action errors.
        observation_tolerance: Tolerance of the observation error.

    Raises:
        RuntimeError: An error is above its tolerance or NaN (``not error <= tolerance``), or a key is missing.
    """
    tolerances = {key: action_tolerance for key in parity if key.endswith("_action_max_error")}
    if not tolerances or "observation_max_error" not in parity:
        raise RuntimeError(f"Parity check needs backend action errors and observation_max_error, got {sorted(parity)}.")
    tolerances["observation_max_error"] = observation_tolerance
    failed = [
        f"{key} {parity[key]} (tolerance {tolerance:g})"
        for key, tolerance in tolerances.items()
        if not parity[key] <= tolerance
    ]
    if failed:
        raise RuntimeError(f"Parity check failed: {'; '.join(failed)}.")


def require_runtime_rates(step_dt: float, joint_stream_rate: float, base_stream_rate: float) -> None:
    """Raise unless the task decides and streams the way the dance runtime does.

    Args:
        step_dt: The task's decision period [s].
        joint_stream_rate: Rate the joint action term streams targets at [Hz].
        base_stream_rate: Rate the base action term streams commands at [Hz].

    Raises:
        RuntimeError: The decision period is not :data:`RUNTIME_DECISION_PERIOD` (either way), or the two stream rates
            differ: the runtime streams joints and base at one rate (``control.rate``).
    """
    if not abs(step_dt - RUNTIME_DECISION_PERIOD) <= _PERIOD_TOLERANCE:
        raise RuntimeError(
            f"The dance runtime is validated at {1.0 / RUNTIME_DECISION_PERIOD:g} Hz decisions (lead_time and"
            f" max_state_age default to {RUNTIME_DECISION_PERIOD:g} s); the task decides every {step_dt:g} s."
        )
    if not abs(joint_stream_rate - base_stream_rate) <= _PERIOD_TOLERANCE * max(abs(joint_stream_rate), 1.0):
        raise RuntimeError(
            f"The dance runtime streams joints and base at one rate (control.rate); the task streams joints at"
            f" {joint_stream_rate:g} Hz and the base at {base_stream_rate:g} Hz."
        )


def fold_normalization(
    state_dict: dict[str, torch.Tensor], eps: float, action_dim: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return float32 layer weights and biases of the deterministic policy.

    rsl_rl normalizes with ``(x - mean) / (std + eps)`` before the first linear layer, which is the
    same as scaling that layer's columns and shifting its bias, so the normalization is folded in.
    A policy with state-dependent noise outputs the action mean followed by the noise scale; only
    the rows of the mean are kept.
    """
    layer_ids = sorted(int(key.split(".")[1]) for key in state_dict if key.startswith("mlp.") and "weight" in key)
    weights = [state_dict[f"mlp.{i}.weight"].double().cpu().numpy() for i in layer_ids]
    biases = [state_dict[f"mlp.{i}.bias"].double().cpu().numpy() for i in layer_ids]
    if "obs_normalizer._mean" in state_dict:
        mean = state_dict["obs_normalizer._mean"].double().cpu().numpy().reshape(-1)
        scale = 1.0 / (state_dict["obs_normalizer._std"].double().cpu().numpy().reshape(-1) + eps)
        biases[0] = biases[0] - weights[0] @ (mean * scale)
        weights[0] = weights[0] * scale
    if weights[-1].shape[0] == 2 * action_dim:
        weights[-1], biases[-1] = weights[-1][:action_dim], biases[-1][:action_dim]
    if weights[-1].shape[0] != action_dim:
        raise RuntimeError(f"The policy network has {weights[-1].shape[0]} outputs for {action_dim} actions.")
    return [w.astype(np.float32) for w in weights], [b.astype(np.float32) for b in biases]


def write_onnx(path: Path, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
    """Write the network as an ONNX graph of Gemm and Elu nodes with a fixed batch of one."""
    nodes, initializers = [], []
    tensor = "observation"
    for i, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
        initializers += [numpy_helper.from_array(weight, f"weight_{i}"), numpy_helper.from_array(bias, f"bias_{i}")]
        is_last = i == len(weights) - 1
        linear = "action" if is_last else f"linear_{i}"
        nodes.append(helper.make_node("Gemm", [tensor, f"weight_{i}", f"bias_{i}"], [linear], transB=1))
        tensor = linear
        if not is_last:
            nodes.append(helper.make_node("Elu", [linear], [f"elu_{i}"], alpha=1.0))
            tensor = f"elu_{i}"
    graph = helper.make_graph(
        nodes,
        "reach_policy",
        [helper.make_tensor_value_info("observation", TensorProto.FLOAT, [1, weights[0].shape[1]])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, weights[-1].shape[0]])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET)], producer_name="rby1_lab")
    model.ir_version = ONNX_IR_VERSION
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
