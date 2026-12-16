"""Transfer study: loss on sparse targets and fine-tuning of the composite of Befund 94."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

pytest.importorskip("torch")

from test_dyssol_transfer_data import cell
from twinlink_ml.data.splits import SplitName
from twinlink_ml.data.windows import TrajectoryWindowDataset
from twinlink_ml.dyssol_dynamic.transfer_data import HISTORY_INPUTS, size_loss_steps
from twinlink_ml.dyssol_dynamic.transfer_models import (
    SparseLossModel,
    TransferComposite,
)
from twinlink_ml.models.composite import CompositeSequenceModel
from twinlink_ml.models.torch_sequence import TorchSequenceConfig
from twinlink_ml.models.transfer import FreezeSpec

CONFIG = TorchSequenceConfig(
    core="gru", hidden_size=8, max_epochs=3, patience=0, batch_size=64, device="cpu"
)


def inline_sets(data):
    split = data.split(data.roles["s_training"], data.roles["s_validation"])
    window = data.inline_spec.window
    train = TrajectoryWindowDataset.from_trajectory(data.inline, split, SplitName.TRAIN, window)
    test = TrajectoryWindowDataset.from_trajectory(
        data.inline, split, SplitName.TEST, window, scalers=train.scalers
    )
    return train, test


def size_sets(data, train_runs):
    split = data.split(train_runs)
    window = data.size_spec.window
    train = TrajectoryWindowDataset.from_trajectory(data.sizes, split, SplitName.TRAIN, window)
    test = TrajectoryWindowDataset.from_trajectory(
        data.sizes, split, SplitName.TEST, window, scalers=train.scalers
    )
    return train, test


def test_without_loss_steps_the_composite_is_that_of_befund_94_bit_for_bit() -> None:
    train, test = inline_sets(cell())
    reference = CompositeSequenceModel(CONFIG)
    reference.fit(train, seed=7)
    model = TransferComposite(CONFIG)
    model.fit(train, seed=7)
    batch = test.batch(range(64))
    assert np.array_equal(model.predict(batch), reference.predict(batch))
    assert model.loss_steps is None and model.describe()["loss_steps"] is None


def test_the_weights_count_only_the_steps_that_carry_a_sample() -> None:
    model = SparseLossModel(CONFIG, loss_steps=size_loss_steps(3600.0))
    weights = model._horizon_weights(288, "cpu").numpy()
    assert np.flatnonzero(weights).tolist() == [143, 287]
    assert weights.mean() == pytest.approx(1.0) and weights[143] == pytest.approx(144.0)
    plain = SparseLossModel(CONFIG)._horizon_weights(288, "cpu").numpy()
    assert np.array_equal(plain, np.ones(288, dtype=np.float32))
    with pytest.raises(ValueError, match="beyond the horizon"):
        SparseLossModel(CONFIG, loss_steps=(300,))._horizon_weights(288, "cpu")
    with pytest.raises(ValueError, match="counted from 1"):
        SparseLossModel(CONFIG, loss_steps=(0, 36))


def test_the_loss_ignores_what_lies_between_the_samples() -> None:
    """Two data sets that differ only between the samples train the same networks."""
    data = cell(3600.0)
    train, test = size_sets(data, data.roles["s_training"])
    steps = size_loss_steps(3600.0)

    class Scrambled:
        """The training set with the targets between the loss steps replaced by noise."""

        def __init__(self, base) -> None:
            self._base = base

        def __getattr__(self, name: str) -> object:
            return getattr(self._base, name)

        def iter_batches(self, batch_size, *, rng=None):
            keep = np.zeros(288, dtype=bool)
            keep[np.asarray(steps) - 1] = True
            for batch in self._base.iter_batches(batch_size, rng=rng):
                batch.future_targets[:, ~keep, :] = 1.0e3
                yield batch

    model = TransferComposite(CONFIG, loss_steps=steps)
    model.fit(train, seed=3)
    batch = test.full_batch()
    first = model.predict(batch)
    assert first.shape == (batch.n_windows, 288, 3)

    scrambled = SparseLossModel(CONFIG, loss_steps=steps)
    plain = SparseLossModel(CONFIG, loss_steps=steps)
    from twinlink_ml.models.composite import _SingleTargetView

    view = _SingleTargetView(train, 1)
    plain.fit(view, seed=5)
    scrambled.fit(Scrambled(view), seed=5)
    sub = _SingleTargetView(test, 1).full_batch()
    assert np.array_equal(plain.predict(sub), scrambled.predict(sub))
    # without the switch the scrambled targets do change the network
    dense, dense_scrambled = SparseLossModel(CONFIG), SparseLossModel(CONFIG)
    dense.fit(view, seed=5)
    dense_scrambled.fit(Scrambled(view), seed=5)
    assert not np.array_equal(dense.predict(sub), dense_scrambled.predict(sub))


def test_fine_tuning_starts_from_the_pretraining_and_keeps_its_scalers() -> None:
    data = cell(1800.0)
    steps = size_loss_steps(1800.0)
    train, test = size_sets(data, data.roles["s_training"])
    pretrained = TransferComposite(CONFIG, loss_steps=steps)
    pretrained.fit(train, seed=3)
    batch = test.full_batch()
    before = pretrained.predict(batch)

    plant_split = data.split(data.plant_runs(2))
    window = data.size_spec.window
    plant = TrajectoryWindowDataset.from_trajectory(
        data.sizes, plant_split, SplitName.TRAIN, window, scalers=train.scalers
    )
    tuned = pretrained.copy()
    tuned.fine_tune(plant, seed=3, learning_rate=1e-3, max_epochs=2)
    after = tuned.predict(batch)
    assert not np.array_equal(after, before)
    # the pretraining is untouched, and a second copy tuned the same way gives the same
    assert np.array_equal(pretrained.predict(batch), before)
    again = pretrained.copy()
    again.fine_tune(plant, seed=3, learning_rate=1e-3, max_epochs=2)
    assert np.array_equal(again.predict(batch), after)
    # frozen core: only the head moves
    head_only = pretrained.copy()
    head_only.fine_tune(
        plant, seed=3, learning_rate=1e-3, max_epochs=1, freeze=FreezeSpec(core=True)
    )
    state_before = pretrained.state_dict()["bed_d50_m"]
    state_after = head_only.state_dict()["bed_d50_m"]
    moved = {k for k in state_before if not np.array_equal(state_before[k], state_after[k])}
    assert moved and all(name.startswith("head.") for name in moved)
    # a data set standardised with the plant's own statistics is refused
    own = TrajectoryWindowDataset.from_trajectory(data.sizes, plant_split, SplitName.TRAIN, window)
    with pytest.raises(ValueError, match="scaler"):
        pretrained.copy().fine_tune(own, seed=3, learning_rate=1e-3, max_epochs=1)
    with pytest.raises(RuntimeError, match="fit"):
        TransferComposite(CONFIG).fine_tune(plant, seed=3, learning_rate=1e-3, max_epochs=1)


def test_a_saved_composite_predicts_the_same_and_keeps_its_scalers(tmp_path) -> None:
    data = cell(3600.0)
    steps = size_loss_steps(3600.0)
    train, test = size_sets(data, data.roles["s_training"])
    model = TransferComposite(CONFIG, loss_steps=steps)
    with pytest.raises(RuntimeError, match="fit"):
        model.save(tmp_path / "empty.pt")
    model.fit(train, seed=3)
    model.save(tmp_path / "sizes_gru.pt")
    loaded = TransferComposite.load(tmp_path / "sizes_gru.pt")
    batch = test.full_batch()
    assert np.array_equal(loaded.predict(batch), model.predict(batch))
    assert loaded.loss_steps == steps and loaded.config == CONFIG
    plant = TrajectoryWindowDataset.from_trajectory(
        data.sizes,
        data.split(data.plant_runs(1)),
        SplitName.TRAIN,
        data.size_spec.window,
        scalers=train.scalers,
    )
    first, second = model.copy(), loaded.copy()
    first.fine_tune(plant, seed=3, learning_rate=1e-3, max_epochs=1)
    second.fine_tune(plant, seed=3, learning_rate=1e-3, max_epochs=1)
    assert np.array_equal(first.predict(batch), second.predict(batch))


# --------------------------------------------------- measured signals in the history only


@pytest.mark.parametrize("task", ["sizes", "inline"])
def test_leak_a_network_does_not_see_what_is_measured_after_the_origin(task: str) -> None:
    """Mandatory test (a) of the decision of 2026-12-03.

    The future of the measured channels is changed; the prediction stays bit-identical.
    """
    data = cell(3600.0)
    trajectory, window = (
        (data.sizes, data.size_window) if task == "sizes" else (data.inline, data.inline_window)
    )
    assert window.history_input_names == HISTORY_INPUTS
    steps = size_loss_steps(3600.0) if task == "sizes" else None
    split = data.split(data.roles["s_training"])

    def sets(source, config, scalers=None):
        train = TrajectoryWindowDataset.from_trajectory(
            source, split, SplitName.TRAIN, config, scalers=scalers
        )
        test = TrajectoryWindowDataset.from_trajectory(
            source, split, SplitName.TEST, config, scalers=train.scalers
        )
        return train, test

    train, test = sets(trajectory, window)
    model = TransferComposite(CONFIG, steps)
    model.fit(train, seed=3)
    per_run = test.n_windows // len(data.roles["test"])
    index = [2, per_run + 2, 2 * per_run + 2]
    start = int(test.batch(index).window_start[0])
    origin = start + window.history_length - 1

    # every measured channel after the origin is changed (the labels of the task among them)
    changed = trajectory.measurements.copy()
    changed[:, origin + 1 :, :] *= 1.5
    later = dataclasses.replace(trajectory, measurements=changed)
    _, test_later = sets(later, window, train.scalers)
    before, after = test.batch(index), test_later.batch(index)
    assert not np.array_equal(before.future_targets, after.future_targets)
    assert np.array_equal(model.predict(before), model.predict(after))

    # control: a change of the other measured signals before the origin reaches the prediction
    changed = trajectory.measurements.copy()
    changed[:, origin - 4 : origin + 1, 3:] *= 1.5
    _, test_earlier = sets(
        dataclasses.replace(trajectory, measurements=changed), window, train.scalers
    )
    assert not np.array_equal(model.predict(before), model.predict(test_earlier.batch(index)))

    # control: as inputs known over the horizon the same signals do carry their future
    others = tuple(name for name in HISTORY_INPUTS if name not in window.target_names)
    known = dataclasses.replace(window, history_input_names=(), measured_input_names=others)
    train_known, test_known = sets(trajectory, known)
    leaky = TransferComposite(CONFIG, steps)
    leaky.fit(train_known, seed=3)
    _, test_known_later = sets(later, known, train_known.scalers)
    assert not np.array_equal(
        leaky.predict(test_known.batch(index)), leaky.predict(test_known_later.batch(index))
    )


def test_the_networks_of_a_task_have_the_measured_channels_as_inputs() -> None:
    data = cell(1800.0)
    split = data.split(data.plant_runs(2))
    train = TrajectoryWindowDataset.from_trajectory(
        data.sizes, split, SplitName.TRAIN, data.size_window
    )
    model = TransferComposite(CONFIG, size_loss_steps(1800.0))
    model.fit(train, seed=5)
    plain = TrajectoryWindowDataset.from_trajectory(
        data.sizes, split, SplitName.TRAIN, data.size_spec.window
    )
    reference = TransferComposite(CONFIG, size_loss_steps(1800.0))
    reference.fit(plain, seed=5)
    # three inputs, the age, six measured channels against three inputs and the age
    assert len(train.exogenous_names) == 10 and len(plain.exogenous_names) == 4
    assert model.n_parameters > reference.n_parameters
