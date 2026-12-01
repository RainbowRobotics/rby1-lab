# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The checks a policy export must pass before it writes a bundle, and the ONNX file it writes."""

import itertools

import numpy as np
import pytest

from rby1_lab.policy_export import (
    ACTION_TOLERANCE,
    OBSERVATION_TOLERANCE,
    max_abs_error,
    require_parity,
    require_runtime_rates,
    write_onnx,
)

V15_PARITY = {
    "numpy_action_max_error": 2.98e-7,
    "onnxruntime_action_max_error": 3.76e-7,
    "observation_max_error": 1.91e-6,
}
"""The parity of the deployed bundle ``dance_upload_63-77_crisp_v15``."""


@pytest.mark.unit
def test_parity_gate_passes_small_errors():
    require_parity(V15_PARITY)
    require_parity(V15_PARITY | {"target_interpolation": "smooth"})


@pytest.mark.unit
def test_parity_gate_rejects_an_onnx_error():
    with pytest.raises(RuntimeError, match="onnxruntime_action_max_error 0.01") as error:
        require_parity(V15_PARITY | {"onnxruntime_action_max_error": 1e-2})
    assert "numpy" not in str(error.value)


@pytest.mark.unit
def test_parity_gate_rejects_an_observation_error_at_its_own_tolerance():
    require_parity(V15_PARITY | {"observation_max_error": OBSERVATION_TOLERANCE})
    with pytest.raises(RuntimeError, match="observation_max_error"):
        require_parity(V15_PARITY | {"observation_max_error": 2.0 * OBSERVATION_TOLERANCE})
    with pytest.raises(RuntimeError, match="numpy_action_max_error"):
        require_parity(V15_PARITY | {"numpy_action_max_error": 2.0 * ACTION_TOLERANCE})


@pytest.mark.unit
def test_nan_in_a_later_row_reaches_the_gate():
    predicted = np.array([[0.1], [np.nan], [0.2]])
    # the reduction before took Python's max over rows, which drops a NaN that is not first
    assert max(float(np.abs(row).max()) for row in predicted) == 0.2
    error = max_abs_error(predicted, np.zeros_like(predicted))
    assert np.isnan(error)
    with pytest.raises(RuntimeError, match="nan"):
        require_parity(V15_PARITY | {"numpy_action_max_error": error})


@pytest.mark.unit
def test_a_missing_or_empty_comparison_fails():
    assert np.isnan(max_abs_error(np.zeros((0, 25)), np.zeros((0, 25))))
    # a backend that returned (1, A) rows would otherwise be compared with every row of the trace
    with pytest.raises(ValueError, match="shapes"):
        max_abs_error(np.zeros((3, 1, 25)), np.zeros((3, 25)))
    with pytest.raises(RuntimeError, match="observation_max_error"):
        require_parity({"numpy_action_max_error": 0.0})
    with pytest.raises(RuntimeError, match="backend action errors"):
        require_parity({"observation_max_error": 0.0})


@pytest.mark.unit
def test_onnx_file_reproduces_the_network(tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(3)
    sizes = (110, 64, 32, 25)
    weights = [rng.normal(0.0, 0.3, (n_out, n_in)).astype(np.float32) for n_in, n_out in itertools.pairwise(sizes)]
    biases = [rng.normal(0.0, 0.1, n_out).astype(np.float32) for n_out in sizes[1:]]
    write_onnx(tmp_path / "policy.onnx", weights, biases)
    session = onnxruntime.InferenceSession(str(tmp_path / "policy.onnx"), providers=["CPUExecutionProvider"])
    for observation in rng.normal(0.0, 1.0, (5, 1, sizes[0])).astype(np.float32):
        layer = observation.astype(np.float64)
        for i, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
            layer = layer @ weight.T + bias
            if i < len(weights) - 1:
                layer = np.where(layer > 0.0, layer, np.expm1(layer))
        (action,) = session.run(None, {"observation": observation})
        np.testing.assert_allclose(action, layer, atol=1e-5)


@pytest.mark.unit
def test_runtime_rates_are_checked_on_both_sides():
    require_runtime_rates(0.1, 100.0, 100.0)
    require_runtime_rates(25 * 0.004, 100.0, 100.0)
    for step_dt in (0.05, 0.2, float("nan")):
        with pytest.raises(RuntimeError, match="lead_time and max_state_age"):
            require_runtime_rates(step_dt, 100.0, 100.0)
    with pytest.raises(RuntimeError, match="joints at 100 Hz and the base at 50 Hz"):
        require_runtime_rates(0.1, 100.0, 50.0)
