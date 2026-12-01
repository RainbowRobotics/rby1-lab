# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Conversion of an rsl_rl actor into the files the deployment runtime loads (NumPy weights and ONNX)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

ONNX_OPSET = 13
ONNX_IR_VERSION = 8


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
