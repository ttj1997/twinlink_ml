"""Transfer study: arms A to D of one cell on synthetic runs (tiny networks, a few epochs)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from test_dyssol_transfer_data import cell
from twinlink_ml.dyssol_dynamic.transfer_arms import (
    INLINE,
    SIZES,
    TrainingSettings,
    TuningSettings,
    arx2_sizes,
    arx_inline,
    arx_sizes,
    evaluate_cell,
    inline_errors,
    perturbed,
    pretrain,
    size_errors,
    yardsticks,
)
from twinlink_ml.dyssol_dynamic.transfer_data import size_loss_steps
from twinlink_ml.dyssol_dynamic.transfer_plant import (
    INLINE_TARGETS,
    SIZE_TARGETS,
    inline_origins,
)

SETTINGS = TrainingSettings(max_epochs=2, patience=1, device="cpu")
TUNING = TuningSettings(epochs_c=1, epochs_d=1, learning_rate_d=1e-3)


def test_size_errors_of_the_truth_and_of_the_sample_held() -> None:
    data = cell(1800.0)
    runs = data.roles["test"]
    steps = np.asarray(size_loss_steps(1800.0)) - 1
    truth, held = [], []
    for run_id in runs:
        samples = data.runs[run_id].samples(1800.0, 0.02)
        anchors = samples.anchors()
        for anchor in anchors:
            window_truth = np.full((288, 3), np.nan)
            window_truth[steps] = samples.true[anchor + 1 : anchor + 5]
            truth.append(window_truth)
            held.append(np.broadcast_to(samples.sampled[anchor], (288, 3)))
    exact = size_errors(data, np.stack(truth))
    assert set(exact) == set(SIZE_TARGETS)
    assert exact["bed_d50_m"]["2h_true"]["median"] == pytest.approx(0.0, abs=1e-15)
    assert exact["bed_d50_m"]["next_true"]["median"] == pytest.approx(0.0, abs=1e-15)
    assert exact["bed_d50_m"]["2h_sampled"]["median"] > 1e-6
    persistence = size_errors(data, np.stack(held))
    sticks = yardsticks(data)
    assert persistence["bed_d50_m"]["2h_true"]["runs"] == pytest.approx(
        sticks["bed_d50_m"]["persistence"]
    )
    assert len(persistence["bed_d90_m"]["2h_true"]["runs"]) == len(runs)
    with pytest.raises(ValueError, match="do not match the anchors"):
        size_errors(data, np.stack(truth)[:-1])


def test_inline_errors_of_the_measured_value_held_are_the_persistence_of_the_yardsticks() -> None:
    data = cell()
    origins = inline_origins(1153)
    held = []
    for run_id in data.roles["test"]:
        view = data.runs[run_id].view
        measured = np.column_stack([view.inline[name].measured for name in INLINE_TARGETS])
        held.append(np.repeat(measured[origins][:, None, :], 36, axis=1))
    errors = inline_errors(data, np.concatenate(held))
    sticks = yardsticks(data)
    for name in INLINE_TARGETS:
        assert errors[name]["true"]["runs"] == pytest.approx(sticks[name]["persistence"])
    # against the sensor the held value of a noisy channel has another error than against the truth
    temperature = errors["exhaust_temperature_kelvin"]
    assert temperature["measured"]["median"] != pytest.approx(temperature["true"]["median"])


def test_the_arx_of_the_sizes_beats_the_sample_held_on_a_growing_bed() -> None:
    data = cell(900.0, 0.01)
    result = arx_sizes(data, 2)
    sticks = yardsticks(data)
    d50 = result["bed_d50_m"]
    assert d50["2h_true"]["median"] < 0.5 * float(np.median(sticks["bed_d50_m"]["persistence"]))
    # the ARX predicts the value 2 h ahead only
    assert d50["next_true"]["median"] is None and d50["next_true"]["runs"][0] is None
    assert len(result["coefficients"]["slope"]) == 3
    inline = arx_inline(data, 1)
    assert set(inline) == set(INLINE_TARGETS)
    assert all(np.isfinite(inline[name]["true"]["median"]) for name in INLINE_TARGETS)


def test_arm_a2_is_the_arx_of_the_sizes_with_the_measured_signals() -> None:
    data = cell(900.0, 0.01)
    result = arx2_sizes(data, 2)
    sticks = yardsticks(data)
    d50 = result["bed_d50_m"]
    assert d50["2h_true"]["median"] < 0.5 * float(np.median(sticks["bed_d50_m"]["persistence"]))
    assert d50["next_true"]["median"] is None
    assert result["coefficients"]["regressors"] == [
        "planned_spray_mass_kg",
        *(f"mean_{name}" for name in INLINE_TARGETS),
    ]
    assert np.shape(result["coefficients"]["standardised"]) == (4, 3)
    assert result["anchors"] == 2 * 24 and result["determined"] and result["rank"] <= 5
    # one run at 60 min: 6 anchors for 5 coefficients
    sparse = arx2_sizes(cell(3600.0, 0.01), 1)
    assert sparse["anchors"] == 6 and np.isfinite(sparse["bed_d50_m"]["2h_true"]["median"])


def test_the_perturbation_is_tiny_and_the_same_for_a_simulation_run_in_every_cell() -> None:
    data = cell(900.0, 0.02)
    noisy = perturbed(data)
    ratio = noisy.sizes.outputs / data.sizes.outputs
    assert np.abs(ratio - 1.0).max() <= 1.001e-12 and not np.array_equal(ratio, np.ones_like(ratio))
    measured = noisy.sizes.measurements / data.sizes.measurements
    assert np.allclose(measured, ratio, rtol=0.0, atol=1e-15)
    # the targets of a task alone: the measured signals that are inputs stay as they are
    assert np.array_equal(noisy.sizes.measurements[..., 3:], data.sizes.measurements[..., 3:])
    assert np.array_equal(noisy.inline.measurements[..., 3:], data.inline.measurements[..., 3:])
    assert not np.array_equal(noisy.inline.measurements[..., :3], data.inline.measurements[..., :3])
    assert np.array_equal(noisy.inline_arx.outputs, data.inline_arx.outputs)
    assert np.array_equal(noisy.sizes.actions, data.sizes.actions)
    other = perturbed(cell(900.0, 0.01))
    s_runs = [data.sizes.run_id.index(r) for r in data.roles["s_training"]]
    assert np.array_equal(noisy.sizes.outputs[s_runs], other.sizes.outputs[s_runs])
    assert np.array_equal(noisy.inline.outputs[s_runs], other.inline.outputs[s_runs])


def test_every_arm_of_a_cell_is_scored_on_the_test_pool() -> None:
    data = cell(3600.0)
    pretrained = {(task, "gru"): pretrain(data, "gru", task, SETTINGS) for task in (SIZES, INLINE)}
    pretrained_r = {
        (task, "gru"): pretrain(perturbed(data), "gru", task, SETTINGS) for task in (SIZES, INLINE)
    }
    assert pretrained[(SIZES, "gru")].loss_steps == (144, 288)
    assert pretrained[(INLINE, "gru")].loss_steps is None
    tuning = dict.fromkeys(pretrained, TUNING)
    record = evaluate_cell(
        data,
        pretrained,
        tuning,
        SETTINGS,
        sizes=(1, 2),
        networks=("gru",),
        pretrained_r=pretrained_r,
    )
    expected = {
        f"{task}/{label}/n{n}"
        for task in (SIZES, INLINE)
        for label, sizes in (
            ("arx", (1, 2)),
            ("B_gru", (0,)),
            ("C_gru", (1, 2)),
            ("D_gru", (1, 2)),
            ("R_gru", (1, 2)),
        )
        for n in sizes
    } | {"sizes/arx2/n1", "sizes/arx2/n2"}
    assert set(record["results"]) == expected
    assert record["history_input_names"] == [*INLINE_TARGETS, *SIZE_TARGETS]
    for key, entry in record["results"].items():
        targets = SIZE_TARGETS if key.startswith(SIZES) else INLINE_TARGETS
        metric = "2h_true" if key.startswith(SIZES) else "true"
        for name in targets:
            assert np.isfinite(entry[name][metric]["median"]) and entry[name][metric]["median"] > 0
            assert len(entry[name][metric]["runs"]) == 3
    tuned = record["results"]["sizes/D_gru/n2"]
    assert tuned["training"]["epochs"] == dict.fromkeys(SIZE_TARGETS, 1)
    assert tuned["training"]["windows"] == 2 * 6
    # the repetition differs from arm D by the reproduction noise only
    repeated = record["results"]["sizes/R_gru/n2"]
    assert repeated["bed_d50_m"]["2h_true"]["median"] == pytest.approx(
        tuned["bed_d50_m"]["2h_true"]["median"], rel=1e-3
    )
    assert record["plant_runs"] == list(data.roles["calibration"]) and record["seed"] == 1
    assert record["tuning"]["sizes/gru"]["epochs_d"] == 1
    assert set(record["yardsticks"]) == {*SIZE_TARGETS, *INLINE_TARGETS}
    # a subset of the arms (the tuning stage) and the guard of arm R
    only_c = evaluate_cell(
        data,
        pretrained,
        tuning,
        SETTINGS,
        sizes=(2,),
        networks=("gru",),
        arms=("C",),
        tasks=(SIZES,),
    )
    assert set(only_c["results"]) == {"sizes/C_gru/n2"}
    with pytest.raises(ValueError, match="arm R needs"):
        evaluate_cell(data, pretrained, tuning, SETTINGS, networks=("gru",))
    with pytest.raises(ValueError, match="adapt_d"):
        TuningSettings(epochs_c=1, epochs_d=1, learning_rate_d=1e-3, adapt_d="core")
