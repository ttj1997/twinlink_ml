"""Windowing: channels that are known in the history only (``history_input_names``)."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from twinlink_ml.data.splits import RunSplit, SplitName
from twinlink_ml.data.windows import (
    HISTORY_ONLY_SUFFIX,
    TrajectoryWindowDataset,
    WindowConfig,
)
from twinlink_ml.simulation.base import Trajectory

OUTPUTS = ("y", "m1", "m2")
HISTORY, HORIZON, STEPS = 6, 5, 40


def trajectory(seed: int = 0, runs: int = 4) -> Trajectory:
    rng = np.random.default_rng(seed)
    outputs = rng.normal(size=(runs, STEPS, 3)).cumsum(axis=1)
    return Trajectory(
        run_id=tuple(f"r{i}" for i in range(runs)),
        time_s=np.arange(STEPS, dtype=np.float64),
        actions=rng.normal(size=(runs, STEPS, 2)),
        disturbances=rng.normal(size=(runs, STEPS, 1)),
        states=np.zeros((runs, STEPS, 0)),
        outputs=outputs,
        measurements=outputs + 0.01 * rng.normal(size=outputs.shape),
        metadata={
            "output_names": OUTPUTS,
            "action_names": ("u1", "u2"),
            "disturbance_names": ("z",),
        },
    )


SPLIT = RunSplit(train=("r0", "r1"), val=(), test=("r2", "r3"), splitter_digest="test")


def config(**changes: Any) -> WindowConfig:
    return WindowConfig(
        history_length=HISTORY, horizon=HORIZON, target_names=("y",), stride=1, **changes
    )


def sets(data: Trajectory, window: WindowConfig, scalers=None):
    train = TrajectoryWindowDataset.from_trajectory(
        data, SPLIT, SplitName.TRAIN, window, scalers=scalers
    )
    test = TrajectoryWindowDataset.from_trajectory(
        data, SPLIT, SplitName.TEST, window, scalers=train.scalers
    )
    return train, test


def test_the_channels_are_in_the_history_and_zero_in_the_future() -> None:
    data = trajectory()
    train, test = sets(data, config(history_input_names=("m1", "y")))
    assert train.exogenous_names == ("u1", "u2", "z", "m1" + HISTORY_ONLY_SUFFIX, "y@history")
    assert train.autoregressive_index == (5,)
    batch = test.full_batch()
    assert batch.history_inputs.shape[-1] == 6 and batch.future_exogenous.shape[-1] == 5
    assert np.all(batch.future_exogenous[..., 3:] == 0.0)
    assert np.all(np.abs(batch.future_exogenous[..., :3]).sum(axis=(0, 1)) > 0.0)
    # history: the standardised measurement of the channel, run r2, first window
    scaler = train.input_scaler
    expected = (data.measurements[2, :HISTORY, 1] - scaler.mean[3]) / scaler.scale[3]
    assert np.array_equal(batch.history_inputs[0, :, 3], expected)
    # a target as history input: the same values as its autoregressive channel
    assert np.array_equal(batch.history_inputs[..., 4], batch.history_inputs[..., 5])


def test_the_other_channels_are_bit_identical_to_the_data_set_without_the_switch() -> None:
    data = trajectory()
    plain_train, plain_test = sets(data, config())
    train, test = sets(data, config(history_input_names=("m1", "m2")))
    assert plain_train.exogenous_names == ("u1", "u2", "z")
    for with_switch, without in ((train, plain_train), (test, plain_test)):
        a, b = with_switch.full_batch(), without.full_batch()
        assert np.array_equal(a.history_inputs[..., :3], b.history_inputs[..., :3])
        assert np.array_equal(a.history_inputs[..., -1], b.history_inputs[..., -1])
        assert np.array_equal(a.future_exogenous[..., :3], b.future_exogenous)
        assert np.array_equal(a.future_targets, b.future_targets)
        assert np.array_equal(a.future_targets_truth, b.future_targets_truth)
    # the default is the empty switch
    assert config() == config(history_input_names=())


def test_leak_what_is_measured_after_the_origin_does_not_reach_a_window() -> None:
    data = trajectory()
    window = config(history_input_names=("m1", "m2", "y"))
    train, test = sets(data, window)
    start = 9  # the history of this window covers the steps 9 to 14, its future 15 to 19
    changed = data.measurements.copy()
    changed[:, start + HISTORY :, :] += 100.0
    later = dataclasses.replace(data, measurements=changed)
    _, test_later = sets(later, window, scalers=train.scalers)
    index = [start, test.n_windows // 2 + start]  # the window of both test runs
    before, after = test.batch(index), test_later.batch(index)
    assert np.array_equal(before.window_start, [start, start])
    assert np.array_equal(before.history_inputs, after.history_inputs)
    assert np.array_equal(before.future_exogenous, after.future_exogenous)
    # the labels are the future of the target and do change: the change reached the trajectory
    assert not np.array_equal(before.future_targets, after.future_targets)
    # a window that starts one step later has the changed step in its history
    one_later = [start + 1]
    assert not np.array_equal(
        test.batch(one_later).history_inputs, test_later.batch(one_later).history_inputs
    )

    # control: the switch for inputs known over the horizon does pass the future on
    known = config(measured_input_names=("m1", "m2"))
    train_known, test_known = sets(data, known)
    _, test_known_later = sets(later, known, scalers=train_known.scalers)
    assert not np.array_equal(
        test_known.batch(index).future_exogenous, test_known_later.batch(index).future_exogenous
    )


def test_what_the_switch_refuses() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        config(history_input_names=("m1", "m1"))
    with pytest.raises(ValueError, match="share channels"):
        config(history_input_names=("m1",), measured_input_names=("m1",))
    with pytest.raises(ValueError, match="unobserved targets"):
        config(history_input_names=("y",), observed_target_names=())
    with pytest.raises(ValueError, match="unknown history inputs"):
        sets(trajectory(), config(history_input_names=("nope",)))
