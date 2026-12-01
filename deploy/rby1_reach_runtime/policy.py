# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Inference backends for the exported policy.

The policy is a small multilayer perceptron. At this size the inference time is set by call
overhead rather than arithmetic, so the default backend is plain NumPy on one thread. ONNX Runtime
is available as an alternative; ``tools/benchmark_policy.py`` measures both on the target machine.

Both backends map one float32 observation vector to one float32 action vector and reuse their
buffers: the returned array is overwritten by the next call.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BACKENDS = ("numpy", "onnxruntime")
"""Names of the available inference backends."""


class NumpyPolicy:
    """Multilayer perceptron with ELU activations evaluated with NumPy.

    The weight file holds ``weight_<i>`` of shape (out, in) and ``bias_<i>`` of shape (out,) for
    each layer ``i``. The observation normalization is already folded into the first layer.
    """

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as data:
            activation = str(data["activation"])
            if activation != "elu":
                raise ValueError(f"Unsupported activation '{activation}'. Only 'elu' is implemented.")
            num_layers = sum(name.startswith("weight_") for name in data.files)
            self._weights = [np.ascontiguousarray(data[f"weight_{i}"], dtype=np.float32) for i in range(num_layers)]
            self._biases = [np.ascontiguousarray(data[f"bias_{i}"], dtype=np.float32) for i in range(num_layers)]
        for i in range(1, num_layers):
            if self._weights[i].shape[1] != self._weights[i - 1].shape[0]:
                raise ValueError(f"Layer {i} does not match the output size of layer {i - 1}.")
        self._outputs = [np.zeros(weight.shape[0], dtype=np.float32) for weight in self._weights]
        self._scratch = [np.zeros(weight.shape[0], dtype=np.float32) for weight in self._weights[:-1]]

    @property
    def observation_dim(self) -> int:
        """Size of the observation vector."""
        return self._weights[0].shape[1]

    @property
    def action_dim(self) -> int:
        """Size of the action vector."""
        return self._weights[-1].shape[0]

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        """Return the action for an observation of shape (observation_dim,)."""
        x = observation
        last = len(self._weights) - 1
        for i, (weight, bias, out) in enumerate(zip(self._weights, self._biases, self._outputs, strict=True)):
            np.dot(weight, x, out=out)
            out += bias
            if i < last:
                # elu(x) = max(x, 0) + expm1(min(x, 0))
                scratch = self._scratch[i]
                np.minimum(out, 0.0, out=scratch)
                np.expm1(scratch, out=scratch)
                np.maximum(out, 0.0, out=out)
                out += scratch
            x = out
        return x


class OnnxPolicy:
    """The same network evaluated by ONNX Runtime on one CPU thread."""

    def __init__(self, path: str | Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        model_input = self._session.get_inputs()[0]
        model_output = self._session.get_outputs()[0]
        self._input_name = model_input.name
        self._output_names = [model_output.name]
        self._observation_dim = int(model_input.shape[1])
        self._action_dim = int(model_output.shape[1])
        self._input = np.zeros((1, self._observation_dim), dtype=np.float32)

    @property
    def observation_dim(self) -> int:
        """Size of the observation vector."""
        return self._observation_dim

    @property
    def action_dim(self) -> int:
        """Size of the action vector."""
        return self._action_dim

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        """Return the action for an observation of shape (observation_dim,)."""
        self._input[0] = observation
        return self._session.run(self._output_names, {self._input_name: self._input})[0][0]


def load_policy(bundle_dir: str | Path, backend: str = "numpy", files: dict[str, str] | None = None):
    """Load the policy of a bundle with the requested backend.

    Args:
        bundle_dir: Directory of the policy bundle.
        backend: One of :data:`BACKENDS`.
        files: File name per backend. Defaults to ``policy.npz`` and ``policy.onnx``.
    """
    files = {"numpy": "policy.npz", "onnxruntime": "policy.onnx", **(files or {})}
    if backend == "numpy":
        return NumpyPolicy(Path(bundle_dir) / files["numpy"])
    if backend == "onnxruntime":
        return OnnxPolicy(Path(bundle_dir) / files["onnxruntime"])
    raise ValueError(f"Unknown policy backend '{backend}'. Available: {BACKENDS}.")
