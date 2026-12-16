"""Transfer study: the response surface of arm E, its calibration and its predictions."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from numpy.typing import ArrayLike

from test_dyssol_transfer_data import EIGHT_HOURS, grid_1s
from twinlink_ml.dyssol_dynamic.spray_transfer import PLANTS, star_points, transfer_plan
from twinlink_ml.dyssol_dynamic.transfer_data import RunData, run_data
from twinlink_ml.dyssol_dynamic.transfer_plant import (
    EXHAUST_SENSORS,
    INLINE_TARGETS,
    SIZE_TARGETS,
    exact_view,
    inline_origins,
)
from twinlink_ml.dyssol_dynamic.transfer_surface import (
    OBSERVED,
    PARAMETERS,
    REPLACEMENT_STEP,
    STARTS,
    PlanSurface,
    Surface,
    calibrate,
    from_unit,
    inline_predictions,
    moved_candidates,
    observations,
    plan_surface,
    replacement_candidates,
    size_predictions,
    star_plan_runs,
    to_unit,
)

TRUE = (0.4, -0.3, 0.6)
"""Constants of the synthetic plant in the coordinates of the box."""
PRODUCT_SCALE = 2.5e-6


def star_grid(seed: int, form: str, unit: ArrayLike) -> dict:
    """A synthetic run at a point of the box: quadratic in each constant, no interaction."""
    u = np.asarray(unit, dtype=float)
    grid = grid_1s(seed, form)
    growth = grid["bed_d50_m"] - 400e-6
    factor = -0.3 * u[0] - 0.1 * u[0] ** 2 + 0.2 * u[1] + 0.05 * u[1] ** 2
    for name in SIZE_TARGETS:
        grid[name] = grid[name] + factor * growth
    grid["exhaust_temperature_kelvin"] = (
        grid["exhaust_temperature_kelvin"] - 3.0 * u[2] - 1.0 * u[2] ** 2
    )
    grid["exhaust_humidity_kg_per_kg"] = grid["exhaust_humidity_kg_per_kg"] * (1.0 - 0.1 * u[0])
    grid["product_solids_kg_per_s"] = grid["product_solids_kg_per_s"] * (
        1.0 - 0.2 * u[1] - 0.1 * u[1] ** 2
    )
    return grid


def star_surface(seed: int, form: str) -> PlanSurface:
    return plan_surface(
        {
            name: exact_view(star_grid(seed, form, to_unit(point)))
            for name, point in star_points().items()
        }
    )


def plant_run(
    run_id: str, run_seed: int, form: str, unit: ArrayLike, seed: int | None = 1
) -> RunData:
    plan = transfer_plan(form, run_seed, float(EIGHT_HOURS))
    return run_data(run_id, star_grid(run_seed, form, unit), plan, seed=seed, run_seed=run_seed)


def test_the_coordinates_of_the_box() -> None:
    assert PARAMETERS == ("overspray", "elutriation_share_per_s", "heat_loss_gas_w_per_m2_k")
    points = star_points()
    assert to_unit(points["centre"]) == pytest.approx([0.0, 0.0, 0.0], abs=1e-15)
    assert to_unit(points["overspray_low"]) == pytest.approx([-1.0, 0.0, 0.0], abs=1e-15)
    assert to_unit(points["heat_loss_gas_w_per_m2_k_high"]) == pytest.approx([0.0, 0.0, 1.0])
    assert from_unit([0.0, 0.0, 0.0]) == points["centre"]
    assert to_unit(from_unit([0.2, -0.4, 0.6])) == pytest.approx([0.2, -0.4, 0.6], abs=1e-12)
    # the simulation lies on the edge of the box, the plants inside
    assert to_unit(PLANTS["S"])[[0, 2]] == pytest.approx([-1.0, -1.0])
    assert all(np.all(np.abs(to_unit(PLANTS[p])) < 1.0) for p in ("P-small", "PP", "P-large"))
    assert len(STARTS) == 9 and STARTS[0] == (0.0, 0.0, 0.0)


def test_the_star_design_gives_a_quadratic_without_interaction_exactly() -> None:
    rng = np.random.default_rng(0)
    c, b, q = rng.normal(size=(4, 2)), rng.normal(size=(3, 4, 2)), rng.normal(size=(3, 4, 2))

    def truth(u: ArrayLike) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        return c + np.tensordot(u, b, axes=1) + np.tensordot(u**2, q, axes=1)

    values = {name: truth(to_unit(point)) for name, point in star_points().items()}
    surface = Surface.from_star(values)
    assert surface.centre == pytest.approx(c) and surface.linear == pytest.approx(b)
    assert surface.quadratic == pytest.approx(q)
    assert surface.at([0.3, -0.7, 0.9]) == pytest.approx(truth([0.3, -0.7, 0.9]), abs=1e-12)
    with pytest.raises(ValueError, match="exactly the 7 points"):
        Surface.from_star({k: v for k, v in values.items() if k != "centre"})
    with pytest.raises(ValueError, match="differ in shape"):
        Surface.from_star({**values, "overspray_low": np.zeros((3, 2))})
    with pytest.raises(ValueError, match="not finite"):
        Surface.from_star({**values, "overspray_low": np.full((4, 2), np.nan)})
    with pytest.raises(ValueError, match="three coordinates"):
        surface.at([0.0, 0.0])


def test_the_surfaces_of_a_plan_reproduce_a_run_inside_the_box() -> None:
    surface = star_surface(5000, "training")
    direct = exact_view(star_grid(5000, "training", TRUE))
    assert surface.time_s.size == 1153
    assert surface.sizes.at(TRUE) == pytest.approx(direct.sizes, rel=1e-12)
    inline = np.column_stack([direct.inline[name].true for name in INLINE_TARGETS])
    assert surface.inline.at(TRUE) == pytest.approx(inline, rel=1e-12)
    # the start bed is the same at every point of the box
    assert np.all(surface.sizes.linear[:, 0] == 0.0) and np.all(surface.sizes.quadratic[:, 0] == 0)
    views = {
        name: exact_view(star_grid(5000, "training", to_unit(point)))
        for name, point in star_points().items()
    }
    with pytest.raises(ValueError, match="model grid differs"):
        plan_surface({**views, "overspray_low": exact_view(grid_1s(5000), every=50)})


def test_the_observations_of_a_plant_run() -> None:
    run = plant_run("p", 5000, "training", TRUE)
    samples = run.samples(900.0, 0.02)
    observed = observations(run.view, samples, 0.02, PRODUCT_SCALE)
    assert observed.sample_steps.tolist() == list(range(36, 1153, 36))
    assert observed.sizes == pytest.approx(samples.sampled[1:])
    assert observed.size_scale == pytest.approx(0.02 * samples.sampled[1:])
    assert observed.inline_steps[[0, -1]].tolist() == [36, 1152]
    assert observed.inline.shape == (1153 - 36, 3)
    temperature = run.view.inline["exhaust_temperature_kelvin"].measured
    assert observed.inline[:, 0] == pytest.approx(temperature[36:])
    assert observed.inline_scale == pytest.approx(
        [
            EXHAUST_SENSORS["exhaust_temperature_kelvin"].noise_sd,
            EXHAUST_SENSORS["exhaust_humidity_kg_per_kg"].noise_sd,
            PRODUCT_SCALE,
        ]
    )
    hourly = observations(run.view, run.samples(3600.0, 0.02), 0.02, PRODUCT_SCALE)
    assert hourly.sample_steps.tolist() == list(range(144, 1153, 144))
    with pytest.raises(ValueError, match="must be positive"):
        observations(run.view, samples, 0.02, 0.0)


def test_the_calibration_recovers_the_constants_of_the_plant() -> None:
    seeds = (5000, 5001)
    surfaces = [star_surface(s, "training") for s in seeds]
    # without noise: exactly
    exact = [plant_run(f"p_{s}", s, "training", TRUE, seed=None) for s in seeds]
    observed = [observations(r.view, r.samples(1800.0, 0.02), 0.02, PRODUCT_SCALE) for r in exact]
    fit = calibrate(surfaces, observed)
    assert fit.unit == pytest.approx(TRUE, abs=1e-6) and fit.cost == pytest.approx(0.0, abs=1e-9)
    assert to_unit(fit.constants) == pytest.approx(fit.unit, abs=1e-12)
    assert fit.at_bound == (False, False, False) and len(fit.start_costs) == len(STARTS)
    assert fit.cost == min(fit.start_costs) == fit.start_costs[fit.best_start]
    assert fit.residuals == 2 * (16 * 3 + (1153 - 36) * 3)
    # with the noise of the plant path: closely
    noisy = [plant_run(f"p_{s}", s, "training", TRUE) for s in seeds]
    observed = [observations(r.view, r.samples(1800.0, 0.02), 0.02, PRODUCT_SCALE) for r in noisy]
    fit = calibrate(surfaces, observed)
    assert fit.unit == pytest.approx(TRUE, abs=0.02) and fit.cost > 1.0
    # a plant outside the box ends at its bound
    outside = [plant_run(f"p_{s}", s, "training", (1.4, -0.3, 0.6)) for s in seeds]
    observed = [observations(r.view, r.samples(1800.0, 0.02), 0.02, PRODUCT_SCALE) for r in outside]
    fit = calibrate(surfaces, observed)
    assert fit.unit[0] == pytest.approx(1.0, abs=1e-9) and fit.at_bound[0]
    assert fit.constants.overspray == pytest.approx(0.25)
    with pytest.raises(ValueError, match="one surface per observed run"):
        calibrate(surfaces[:1], observed)


def test_the_anchored_prediction_starts_from_the_sample_the_free_one_is_the_surface() -> None:
    surface = star_surface(6000, "slow")
    run = plant_run("p", 6000, "slow", TRUE)
    samples = run.samples(1800.0, 0.02)
    anchors = samples.anchors()
    free = size_predictions(surface, TRUE, samples, anchored=False)
    assert free.shape == (anchors.size, 4, 3)
    assert free[:, -1] == pytest.approx(samples.true[anchors + 4], rel=1e-12)
    assert free[:, 0] == pytest.approx(samples.true[anchors + 1], rel=1e-12)
    anchored = size_predictions(surface, TRUE, samples, anchored=True)
    # the error of the sample at the anchor is carried over the horizon
    shift = samples.sampled[anchors] - samples.true[anchors]
    assert anchored[:, -1] - free[:, -1] == pytest.approx(shift, abs=1e-15)
    assert np.abs(shift).max() > 1e-6
    # at other constants the anchored prediction is off by the change alone
    centre = size_predictions(surface, (0.0, 0.0, 0.0), samples, anchored=True)
    centre_free = size_predictions(surface, (0.0, 0.0, 0.0), samples, anchored=False)
    assert np.abs(centre - anchored).max() < np.abs(centre_free - free).max()


def test_the_inline_prediction_is_the_surface_over_the_rollout() -> None:
    surface = star_surface(6000, "slow")
    direct = exact_view(star_grid(6000, "slow", TRUE))
    predicted = inline_predictions(surface, TRUE)
    origins = inline_origins(1153)
    assert predicted.shape == (origins.size, 36, 3)
    for column, name in enumerate(INLINE_TARGETS):
        true = direct.inline[name].true
        assert predicted[:, 0, column] == pytest.approx(true[origins + 1], rel=1e-12)
        assert predicted[:, -1, column] == pytest.approx(true[origins + 36], rel=1e-12)


def test_the_candidates_of_a_replaced_run_and_the_runs_of_a_plan() -> None:
    assert REPLACEMENT_STEP == 0.02
    # the centre: one step along each constant, upwards first
    assert replacement_candidates("centre") == (
        (0.02, 0.0, 0.0),
        (-0.02, 0.0, 0.0),
        (0.0, 0.02, 0.0),
        (0.0, -0.02, 0.0),
        (0.0, 0.0, 0.02),
        (0.0, 0.0, -0.02),
    )
    # a bound: inwards along its constant
    low = replacement_candidates("overspray_low")
    assert [x[0] for x in low] == pytest.approx([-0.98, -0.96, -0.94]) and not np.any(
        np.asarray(low)[:, 1:]
    )
    high = replacement_candidates("heat_loss_gas_w_per_m2_k_high")
    assert [x[2] for x in high] == pytest.approx([0.98, 0.96, 0.94])
    for point in star_points():
        for x in replacement_candidates(point):
            assert np.all(np.abs(to_unit(from_unit(x))) <= 1.0)
    names, at = star_plan_runs("star_test_6002")
    assert names == {point: f"star_test_6002_{point}" for point in star_points()} and at == {}
    replaced = {
        "star_test_6002_centre": {"run": "star_test_6002_centre_r1", "unit": [0.02, 0.0, 0.0]},
        "star_test_6003_centre": {"run": "star_test_6003_centre_r2", "unit": [-0.02, 0.0, 0.0]},
    }
    names, at = star_plan_runs("star_test_6002", replaced)
    assert names["centre"] == "star_test_6002_centre_r1" and at == {"centre": (0.02, 0.0, 0.0)}
    assert names["overspray_low"] == "star_test_6002_overspray_low"


def test_the_surface_through_moved_points_is_that_of_the_star_design() -> None:
    nominal = star_surface(5000, "training")

    def views(moved: dict[str, tuple[float, float, float]]) -> dict:
        return {
            name: exact_view(
                star_grid(5000, "training", moved[name] if name in moved else to_unit(point))
            )
            for name, point in star_points().items()
        }

    # through the 7 points of the star design: the closed form up to rounding
    points = [
        (to_unit(point), nominal.sizes.at(to_unit(point))) for point in star_points().values()
    ]
    solved = Surface.from_points(points)
    for a, b in ((solved.centre, nominal.sizes.centre), (solved.linear, nominal.sizes.linear)):
        assert a == pytest.approx(b, rel=1e-12, abs=1e-18)
    assert solved.quadratic == pytest.approx(nominal.sizes.quadratic, rel=1e-9, abs=1e-18)
    # the runs of the synthetic unit are quadratic in each constant: moved points, same surface
    for moved in (
        {"centre": (0.02, 0.0, 0.0)},
        {"centre": (0.0, 0.0, -0.02)},
        {"overspray_low": (-0.94, 0.0, 0.0)},
        {"centre": (0.0, 0.02, 0.0), "heat_loss_gas_w_per_m2_k_high": (0.0, 0.0, 0.98)},
    ):
        surface = plan_surface(views(moved), moved)
        for part, reference in ((surface.sizes, nominal.sizes), (surface.inline, nominal.inline)):
            for x in ((0.0, 0.0, 0.0), TRUE, (-1.0, 1.0, 0.3)):
                assert part.at(x) == pytest.approx(reference.at(x), rel=1e-9)
    # a run at a moved point read as if it were at its nominal point is another surface
    wrong = plan_surface(views({"overspray_low": (-0.94, 0.0, 0.0)}))
    assert np.abs(wrong.sizes.at(TRUE) - nominal.sizes.at(TRUE)).max() > 1e-7
    with pytest.raises(ValueError, match="not a point of the star design"):
        plan_surface(views({}), {"corner": (1.0, 1.0, 1.0)})
    with pytest.raises(ValueError, match="do not determine"):
        Surface.from_points([((0.0, 0.0, 0.0), np.ones(3))] * 7)
    with pytest.raises(ValueError, match="7 points"):
        Surface.from_points(points[:6])


def test_the_points_one_step_beside_a_point_stay_in_the_box() -> None:
    assert moved_candidates((0.0, 0.0, 0.0)) == replacement_candidates("centre")
    inside = moved_candidates((0.4, -0.3, 0.6))
    assert len(inside) == 6
    assert inside[0] == pytest.approx((0.42, -0.3, 0.6)) and inside[1] == pytest.approx(
        (0.38, -0.3, 0.6)
    )
    assert inside[5] == pytest.approx((0.4, -0.3, 0.58))
    # at a bound only inwards
    edge = moved_candidates((1.0, 0.0, -0.99))
    assert [x for x in edge if x[0] != 1.0] == [pytest.approx((0.98, 0.0, -0.99))]
    assert len(edge) == 4 and all(abs(v) <= 1.0 for x in edge for v in x)
    with pytest.raises(ValueError, match="three coordinates"):
        moved_candidates((0.0, 0.0))


def test_a_calibration_on_the_sizes_alone_leaves_the_other_observations_out() -> None:
    """Arm E_g of the addendum Phase C: the sum of squares holds the size samples alone."""
    assert (*SIZE_TARGETS, *INLINE_TARGETS) == OBSERVED
    seeds = (5000, 5001)
    surfaces = [star_surface(s, "training") for s in seeds]
    runs = [plant_run(f"p_{s}", s, "training", TRUE) for s in seeds]
    observed = [observations(r.view, r.samples(1800.0, 0.02), 0.02, PRODUCT_SCALE) for r in runs]
    full = calibrate(surfaces, observed)
    # every quantity named, in any order: the calibration of arm E, bit for bit
    assert calibrate(surfaces, observed, OBSERVED) == full
    assert calibrate(surfaces, observed, tuple(reversed(OBSERVED))) == full
    assert set(full.cost_by_target) == set(OBSERVED)

    sizes = calibrate(surfaces, observed, SIZE_TARGETS)
    assert sizes.residuals == 2 * 16 * 3 and len(sizes.start_costs) == len(STARTS)
    assert tuple(sizes.cost_by_target) == SIZE_TARGETS
    assert sum(sizes.cost_by_target.values()) == pytest.approx(sizes.cost)
    assert sizes.cost == min(sizes.start_costs) and np.all(np.abs(sizes.unit) <= 1.0)
    # the measured signals and the product flow do not enter: change them, the same constants
    changed = [dataclasses.replace(o, inline=o.inline + 5.0) for o in observed]
    assert calibrate(surfaces, changed, SIZE_TARGETS) == sizes
    assert calibrate(surfaces, changed).unit != full.unit
    # ... and neither does their scale
    scaled = [dataclasses.replace(o, inline_scale=10.0 * o.inline_scale) for o in observed]
    assert calibrate(surfaces, scaled, SIZE_TARGETS) == sizes

    # without noise the surface at the calibrated constants gives the sizes of the plant; the
    # sizes of the synthetic unit do not depend on the third constant, which stays undetermined
    exact = [plant_run(f"p_{s}", s, "training", TRUE, seed=None) for s in seeds]
    observed = [observations(r.view, r.samples(1800.0, 0.02), 0.02, PRODUCT_SCALE) for r in exact]
    fit = calibrate(surfaces, observed, SIZE_TARGETS)
    assert fit.cost == pytest.approx(0.0, abs=1e-9)
    for surface in surfaces:
        assert surface.sizes.at(fit.unit) == pytest.approx(surface.sizes.at(TRUE), rel=1e-6)
    one = calibrate(surfaces, observed, ("bed_d50_m",))
    assert one.residuals == 2 * 16 and tuple(one.cost_by_target) == ("bed_d50_m",)

    for wrong in ((), ("bed_d50_m", "bed_d50_m"), ("bed_mass_kg",)):
        with pytest.raises(ValueError, match="observed quantities"):
            calibrate(surfaces, observed, wrong)
