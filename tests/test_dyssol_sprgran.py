"""Probe of the stock spray granulator of Dyssol: script, distributions, database supplement.

No test here needs the Dyssol installation; exports and databases are synthetic.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from twinlink_ml.dyssol_dynamic.export import parse_export, psd_quantiles, sauter_diameter
from twinlink_ml.dyssol_dynamic.flowsheets import GAS_FLOW, GAS_TEMPERATURE
from twinlink_ml.dyssol_dynamic.installation import replace_dependent_property, unit_inventory
from twinlink_ml.dyssol_dynamic.runner import TIMEOUT_RETURNCODE, run_script
from twinlink_ml.dyssol_dynamic.spray_granulator import (
    DISCHARGE_MODES,
    PLOT_CURVES,
    SPRAY_BOUNDS,
    SPRAY_COMPOUNDS,
    SPRAY_NOMINAL,
    SPRAY_RATE,
    SPRAY_TYPES,
    STREAMS,
    SprayGranulatorSetup,
    constant_plan,
    spray_granulator_script,
    spray_plan,
    state_variables,
)

KEYS = {name: f"KEY{i}" for i, name in enumerate(SPRAY_COMPOUNDS)}


def script_of(setup: SprayGranulatorSetup, plan) -> list[str]:
    text = spray_granulator_script(
        setup,
        plan,
        compound_keys=KEYS,
        materials_db=Path("db.dmdb"),
        models_dir=Path("units"),
        result=Path("result.dflw"),
        export=Path("export.txt"),
    )
    return text.splitlines()


def numbers(line: str, after: str) -> list[float]:
    return [float(v) for v in line.split(after, 1)[1].split()]


# ------------------------------------------------------------------------------------------ setup


def test_setup_keeps_the_solids_mass_between_initial_states() -> None:
    first = SprayGranulatorSetup()
    second = first.with_initial_state(333.15, 0.01, 4.5e-4)
    assert first.bed_mass_kg != second.bed_mass_kg
    for setup in (first, second):
        solid = 1.0 - setup.bed_liquid_fraction - setup.bed_gas_fraction
        assert setup.bed_mass_kg * solid == pytest.approx(2.0)
    assert second.bed_kelvin == 333.15 and second.bed_mean_diameter_m == 4.5e-4


def test_setup_distributions_sum_to_one_and_sit_where_they_should() -> None:
    setup = SprayGranulatorSetup()
    edges = np.array(setup.size_edges_m)
    assert edges.size == setup.classes + 1
    assert edges[0] == setup.size_min_m and edges[-1] == setup.size_max_m
    bed = np.array(setup.bed_size_fractions)
    assert bed.sum() == pytest.approx(1.0)
    assert psd_quantiles(edges, bed)[0, 1] == pytest.approx(setup.bed_mean_diameter_m, rel=1e-3)
    nuclei = np.array(setup.nuclei_size_fractions)
    assert nuclei.sum() == pytest.approx(1.0)
    # 150 um is a class edge of the default grid: the nuclei are split between its two classes
    assert np.nonzero(nuclei)[0].tolist() == [1, 2]
    inside = replace(setup, nuclei_diameter_m=1.6e-4)
    assert np.nonzero(inside.nuclei_size_fractions)[0].tolist() == [2]
    coarse = replace(setup, classes=10)
    assert np.nonzero(coarse.nuclei_size_fractions)[0].tolist() == [0]
    assert setup.suspension_size_fractions[0] == 1.0


def test_setup_rejects_unknown_options() -> None:
    with pytest.raises(ValueError, match="discharge"):
        SprayGranulatorSetup(discharge="weir")
    with pytest.raises(ValueError, match="spray_type"):
        SprayGranulatorSetup(spray_type="side")
    with pytest.raises(ValueError, match="solids and liquid"):
        SprayGranulatorSetup(suspension_solid_fraction=1.0)
    with pytest.raises(ValueError, match="nuclei must lie"):
        SprayGranulatorSetup(nuclei_diameter_m=2e-3)
    with pytest.raises(ValueError, match="size_min_m"):
        SprayGranulatorSetup(size_min_m=1e-3)


def test_nuclei_follow_the_suspension_unless_fixed() -> None:
    setup = SprayGranulatorSetup()
    spray = 1.5 / 3600.0
    share = setup.nuclei_flow(spray) / (
        setup.nuclei_flow(spray) + setup.suspension_solid_fraction * spray
    )
    assert share == pytest.approx(0.008)
    assert setup.nuclei_flow(2.0 * spray) == pytest.approx(2.0 * setup.nuclei_flow(spray))
    fixed = replace(setup, nuclei_fixed_kg_per_s=1e-6)
    assert fixed.nuclei_flow(spray) == fixed.nuclei_flow(2.0 * spray) == 1e-6


# ------------------------------------------------------------------------------------------ plans


def test_plans_excite_three_channels_within_their_bounds() -> None:
    plan = spray_plan(3, 7200.0)
    assert [c.name for c in plan.channels] == [GAS_TEMPERATURE, GAS_FLOW, SPRAY_RATE]
    assert plan.edge_s == 5.0
    for channel in plan.channels:
        low, high = SPRAY_BOUNDS[channel.name]
        _, levels = plan.schedule(channel.name)
        assert levels.size > 5 and low <= levels.min() and levels.max() <= high
        assert low < SPRAY_NOMINAL[channel.name] < high


def test_constant_plan_holds_one_level_per_channel() -> None:
    plan = constant_plan(3600.0, {SPRAY_RATE: 1.2 / 3600.0})
    for channel in plan.channels:
        starts, levels = plan.schedule(channel.name)
        assert starts.tolist() == [0.0]
        expected = 1.2 / 3600.0 if channel.name == SPRAY_RATE else SPRAY_NOMINAL[channel.name]
        assert levels.tolist() == [expected]
        assert (
            plan.applied(channel.name, np.array([0.0, 1800.0, 3600.0])).tolist() == [expected] * 3
        )
    assert plan.step_times().size == 0
    with pytest.raises(ValueError, match="levels"):
        constant_plan(3600.0, {"something": 1.0})


# ----------------------------------------------------------------------------------------- script


def test_script_connects_all_six_ports_and_sets_the_options_by_index() -> None:
    lines = script_of(SprayGranulatorSetup(discharge="zigzag"), constant_plan(600.0))
    streams = [line for line in lines if line.startswith("STREAM ")]
    assert len(streams) == len(STREAMS) == 6
    for port in ("Suspension", "External nuclei", "Fluidization gas", "Classification gas"):
        assert any(f'"Granulator" "{port}"' in line for line in streams)
    assert 'STREAM "Exhaust" "Granulator" "Dust" "OutExhaust" "In"' in streams
    assert (
        f'UNIT_PARAMETER "Granulator" "Granules output" {DISCHARGE_MODES.index("zigzag")}' in lines
    )
    assert SPRAY_TYPES == ("top", "bottom")
    assert 'UNIT_PARAMETER "Granulator" "Spray type" 1' in lines
    top = script_of(SprayGranulatorSetup(spray_type="top"), constant_plan(600.0))
    assert 'UNIT_PARAMETER "Granulator" "Spray type" 0' in top
    assert 'UNIT_PARAMETER "Granulator" "Relative tolerance" 1e-05' in lines
    assert 'UNIT_PARAMETER "Granulator" "Absolute tolerance" 1e-08' in lines
    assert 'UNIT_PARAMETER "Granulator" "cmp_liq" "KEY2"' in lines
    assert 'UNIT_PARAMETER "Granulator" "cmp_vap" "KEY3"' in lines
    # the unit's own name of the cut size ends with a blank
    assert 'UNIT_PARAMETER "Granulator" "d_cut " 0.00075' in lines
    assert lines.index("KEEP_EXISTING_HOLDUPS_VALUES NO") > max(
        i for i, line in enumerate(lines) if line.startswith("UNIT_PARAMETER")
    )


def test_script_writes_the_plan_as_feeds_and_the_nuclei_with_the_suspension() -> None:
    setup = SprayGranulatorSetup()
    plan = spray_plan(1, 1800.0)
    lines = script_of(setup, plan)
    spray = next(
        line for line in lines if line.startswith('HOLDUP_OVERALL "FeedSpray" "InputMaterial" MASS')
    )
    nuclei = next(
        line
        for line in lines
        if line.startswith('HOLDUP_OVERALL "FeedNuclei" "InputMaterial" MASS')
    )
    spray_values = numbers(spray, "MASS_FLOW")
    nuclei_values = numbers(nuclei, "MASS_FLOW")
    points = plan.points(SPRAY_RATE)
    assert spray_values[0::2] == pytest.approx([t for t, _ in points])
    assert spray_values[1::2] == pytest.approx([v for _, v in points])
    assert nuclei_values[0::2] == spray_values[0::2]
    ratio = np.array(nuclei_values[1::2]) / np.array(spray_values[1::2])
    assert ratio == pytest.approx(
        setup.nuclei_per_spray_solids * setup.suspension_solid_fraction, rel=1e-9
    )
    # every property of a feed on all time points of that feed (Befund 135)
    phases = next(line for line in lines if line.startswith('HOLDUP_PHASES "FeedSpray"'))
    assert numbers(phases, '"InputMaterial"')[0::4] == spray_values[0::2]
    gas_flow = next(
        line for line in lines if line.startswith('HOLDUP_OVERALL "FeedGas" "InputMaterial" MASS')
    )
    gas_temperature = next(
        line for line in lines if line.startswith('HOLDUP_OVERALL "FeedGas" "InputMaterial" TEMP')
    )
    assert numbers(gas_flow, "MASS_FLOW")[0::2] == numbers(gas_temperature, "TEMPERATURE")[0::2]
    fixed = script_of(replace(setup, nuclei_fixed_kg_per_s=2e-6), plan)
    fixed_line = next(
        line
        for line in fixed
        if line.startswith('HOLDUP_OVERALL "FeedNuclei" "InputMaterial" MASS')
    )
    assert set(numbers(fixed_line, "MASS_FLOW")[1::2]) == {2e-6}


def test_script_gives_the_bed_its_mass_and_distribution_and_exports_distributions() -> None:
    setup = SprayGranulatorSetup()
    lines = script_of(setup, constant_plan(600.0))
    assert f'HOLDUP_OVERALL "Granulator" "Holdup" MASS {setup.bed_mass_kg:.12g}' in lines
    grid = next(line for line in lines if line.startswith("DISTRIBUTION_GRID"))
    assert f"DIAMETER {setup.classes} 0.0001 0.000125 " in grid
    bed = next(line for line in lines if line.startswith('HOLDUP_DISTRIBUTION "Granulator"'))
    values = numbers(bed, "MANUAL")
    assert values[0] == 0.0 and sum(values[1:]) == pytest.approx(1.0)
    assert len(values) == 1 + setup.classes
    for stream in ("Nuclei", "Product", "Exhaust"):
        assert f'EXPORT_STREAM_PSD "{stream}"' in lines
    for stream in STREAMS:
        assert f'EXPORT_STREAM_OVERALLS "{stream}"' in lines
    exported = [line for line in lines if line.startswith("EXPORT_UNIT_STATE_VARIABLE")]
    assert len(exported) == len(state_variables(setup.classes))
    assert 'EXPORT_UNIT_STATE_VARIABLE "Granulator" "m_liq_drz29"' in exported
    assert 'EXPORT_UNIT_STATE_VARIABLE "Granulator" "i_q3_spz_i0"' in exported
    assert 'UNIT_PARAMETER "Granulator" "Min liquid mass" 0.0001' in lines
    plots = [line for line in lines if line.startswith("EXPORT_UNIT_PLOT")]
    assert len(plots) == len(PLOT_CURVES)
    assert 'EXPORT_UNIT_PLOT "Granulator" "Bed height" "bed"' in plots


# ---------------------------------------------------------------------------------- distributions


def test_plot_curves_and_distributions_are_parsed() -> None:
    export = "\n".join(
        [
            'STREAM_PSD "Product" 0 0 0.5 0.5 0 10 0 0.25 0.5 0.25',
            'UNIT_PLOT "Bed height" "bed" 0 0.2 10 0.25',
            'UNIT_PLOT "Mass flows gas" "flu -> spz" 0 0.001 10 0.002',
        ]
    )
    data = parse_export(export, phases=3, compounds=4, classes=4)
    assert data["UNIT_PLOT:Bed height/bed"].values[:, 0].tolist() == [0.2, 0.25]
    assert data["UNIT_PLOT:Mass flows gas/flu -> spz"].time.tolist() == [0.0, 10.0]
    assert data["STREAM_PSD:Product"].values.shape == (2, 4)


def test_quantiles_of_a_distribution_interpolate_within_the_classes() -> None:
    edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    one_class = psd_quantiles(edges, np.array([0.0, 1.0, 0.0, 0.0]))
    assert one_class[0].tolist() == pytest.approx([1.1, 1.5, 1.9])
    two = psd_quantiles(edges, np.array([[0.0, 0.5, 0.5, 0.0], [0.0, 0.0, 0.2, 0.8]]))
    assert two[0].tolist() == pytest.approx([1.2, 2.0, 2.8])
    assert two[1].tolist() == pytest.approx([2.5, 3.375, 3.875])
    # a gap between two occupied classes holds no mass: no quantile falls into it
    gap = psd_quantiles(edges, np.array([0.5, 0.0, 0.5, 0.0]), (0.25, 0.75))
    assert gap[0].tolist() == pytest.approx([0.5, 2.5])
    # fractions that do not sum to one are normalised, a row without mass has no quantile
    scaled = psd_quantiles(edges, np.array([[0.0, 2.0, 2.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))
    assert scaled[0].tolist() == pytest.approx([1.2, 2.0, 2.8])
    assert np.isnan(scaled[1]).all()
    with pytest.raises(ValueError, match="edges"):
        psd_quantiles(edges, np.array([1.0, 0.0]))


def test_sauter_diameter_is_the_harmonic_mean_of_the_class_means() -> None:
    edges = np.array([0.0, 2.0, 4.0])
    assert sauter_diameter(edges, np.array([0.0, 1.0]))[0] == pytest.approx(3.0)
    assert sauter_diameter(edges, np.array([0.5, 0.5]))[0] == pytest.approx(1.5)
    assert np.isnan(sauter_diameter(edges, np.array([0.0, 0.0]))[0])


# --------------------------------------------------------------------------------------- database

DATABASE = "\n".join(
    [
        "DyssolMaterialsDatabase 3",
        "",
        "21 KEYA \t$ Compound's unique key",
        "22 Air \t$ Compound's name",
        "27 226 0 253 373 1000 1e+09 253 1.6e-05 373 2.2e-05 \t$ Dynamic Viscosity",
        "",
        "21 KEYB \t$ Compound's unique key",
        "22 H2O_gas \t$ Compound's name",
        "27 207 2 10 10000 1000 1e+09 1906 \t$ Heat capacity",
        "27 226 2 10 10000 1000 1e+09 9.6e-08 \t$ Dynamic Viscosity; Constant",
        "27 234 0 273 1973 1000 1e+09 273 0.8 373 0.59 \t$ Density",
        "",
        "21 KEYC \t$ Compound's unique key",
        "22 Sand \t$ Compound's name",
        "27 207 2 10 10000 1000 1e+09 830 \t$ Heat capacity",
        "",
    ]
)
NEW_LINE = "27 226 0 273.15 473.15 1000 1e+09 273.15 9.2e-06 473.15 1.6e-05 \t$ supplemented"


def test_a_dependent_property_is_replaced_in_its_compound_only() -> None:
    text, removed = replace_dependent_property(DATABASE, "H2O_gas", 226, NEW_LINE)
    assert removed == ["27 226 2 10 10000 1000 1e+09 9.6e-08 $ Dynamic Viscosity; Constant"]
    old, new = DATABASE.split("\n"), text.split("\n")
    assert len(old) == len(new)
    changed = [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]
    assert changed == [
        old.index("27 226 2 10 10000 1000 1e+09 9.6e-08 \t$ Dynamic Viscosity; Constant")
    ]
    assert new[changed[0]] == NEW_LINE


def test_a_missing_dependent_property_is_appended_to_the_compound() -> None:
    line = "27 226 2 10 10000 1000 1e+09 1 \t$ supplemented"
    text, removed = replace_dependent_property(DATABASE, "Sand", 226, line)
    assert removed == []
    rows = text.split("\n")
    assert rows[rows.index("22 Sand \t$ Compound's name") + 2] == line
    middle = "27 208 3 200 2773 1000 1e+09 1005 0 0 \t$ supplemented"
    text, removed = replace_dependent_property(DATABASE, "Air", 208, middle)
    rows = text.split("\n")
    assert removed == []
    assert rows[rows.index("22 Air \t$ Compound's name") + 2] == middle
    assert rows[rows.index(middle) + 1] == "" and rows[rows.index(middle) + 2].startswith("21 KEYB")


def test_database_replacement_rejects_wrong_requests() -> None:
    with pytest.raises(ValueError, match="not in the database"):
        replace_dependent_property(DATABASE, "Urea", 226, NEW_LINE)
    with pytest.raises(ValueError, match="must start"):
        replace_dependent_property(DATABASE, "H2O_gas", 234, NEW_LINE)


def test_unit_inventory_is_read_from_a_result_file(tmp_path) -> None:
    import h5py

    result = tmp_path / "result.dflw"
    with h5py.File(result, "w") as file:
        unit = file.create_group("Flowsheet/Models/Model0/Unit")
        unit.create_dataset("UnitParameters/ParamsNames", data=[b"cmp_liq", b"X_eq"])
        for i, name in enumerate([b"Holdup", b"holdup solph spz"]):
            unit.create_dataset(f"InternalMaterials/HoldupsWork/Holdup{i}/StreamName", data=[name])
        unit.create_dataset("InternalMaterials/HoldupsWork/Names", data=[b"x"])
        unit.create_dataset(
            "InternalMaterials/StreamsWork/Stream0/StreamName", data=[b"stream solph spz -> grn"]
        )
        for i, name in enumerate([b"i_m_sol_spz", b"m_gas_spz", b"H_solph_spz"]):
            unit.create_dataset(f"StateVariables/StateVariable{i}/Name", data=[name])
        unit.create_dataset("Plots/Plot0/PlotName", data=[b"Temperatures"])
        for i in range(4):
            unit.create_dataset(f"Plots/Plot0/Curves/Curve{i}/CurveName", data=[b"c"])
        other = file.create_group("Flowsheet/Models/Model1/Unit")
        other.create_dataset("UnitParameters/ParamsNames", data=[b"something"])
    inventory = unit_inventory(result, "X_eq")
    assert inventory == {
        "holdups": ["Holdup", "holdup solph spz"],
        "internal_streams": ["stream solph spz -> grn"],
        "state_variables": ["i_m_sol_spz", "m_gas_spz", "H_solph_spz"],
        "plots": {"Temperatures": 4},
    }
    with pytest.raises(ValueError, match="no unit"):
        unit_inventory(result, "missing")


# ----------------------------------------------------------------------------------------- driver

ROOT = Path(__file__).resolve().parents[1]


def driver():
    import importlib.util
    import sys

    name = "_under_test_run_dyssol_sprgran_probe"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "run_dyssol_sprgran_probe.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


THERMAL = {
    "cp_Air": 1000.0,
    "cp_Sand": 800.0,
    "cp_H2O": 4000.0,
    "cp_H2O_gas": 2000.0,
    "heat_of_vaporization_j_per_kg": 2.0e6,
}
T0 = 298.15


def synthetic_export(setup: SprayGranulatorSetup, end: float, leak: float = 0.0) -> str:
    """Export of a run in which nothing changes and every balance closes (``leak`` = 0).

    All streams at the reference temperature except the gas (T0 + 60 K) and the exhaust, whose
    temperature carries the heat that is left after the evaporation. ``leak`` [kg/s] of solids
    is taken out of the product without a trace.
    """
    spray, nuclei, gas, class_gas = 1.0e-3, 1.0e-5, 0.03, 0.003
    solids, water = 0.3 * spray + nuclei, 0.7 * spray
    product_liquid = 1.0e-5
    evaporated = water - product_liquid
    air, vapour_in = 0.99 * (gas + class_gas), 0.01 * (gas + class_gas)
    exhaust = air + vapour_in + evaporated
    heat_in = gas * 60.0 * (0.99 * 1000.0 + 0.01 * 2000.0) + vapour_in * 2.0e6
    capacity = air * 1000.0 + (vapour_in + evaporated) * 2000.0
    exhaust_kelvin = T0 + (heat_in - (vapour_in + evaporated) * 2.0e6) / capacity
    product = solids - leak + product_liquid
    streams = {
        "Spray": (spray, T0, [0.3, 0.7, 0.0], [0.0, 0.3, 0.7, 0.0]),
        "Nuclei": (nuclei, T0, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
        "Gas": (gas, T0 + 60.0, [0.0, 0.0, 1.0], [0.99, 0.0, 0.0, 0.01]),
        "ClassGas": (class_gas, T0, [0.0, 0.0, 1.0], [0.99, 0.0, 0.0, 0.01]),
        "Product": (
            product,
            T0,
            [(solids - leak) / product, product_liquid / product, 0.0],
            [0.0, (solids - leak) / product, product_liquid / product, 0.0],
        ),
        "Exhaust": (
            exhaust,
            exhaust_kelvin,
            [0.0, 0.0, 1.0],
            [air / exhaust, 0.0, 0.0, (vapour_in + evaporated) / exhaust],
        ),
    }
    times = (0.0, 0.5 * end, end)

    def line(key: str, names: tuple[str, ...], values: list[float]) -> str:
        body = " ".join(f"{t:.12g} " + " ".join(f"{v:.12g}" for v in values) for t in times)
        return f"{key} " + " ".join(f'"{n}"' for n in names) + " " + body

    rows = []
    for stream, (flow, kelvin, phases, compounds) in streams.items():
        rows.append(line("STREAM_OVERALLS", (stream,), [flow, kelvin, 101325.0]))
        rows.append(line("STREAM_PHASES", (stream,), phases))
        rows.append(line("STREAM_COMPOUNDS", (stream,), compounds))
    fractions = [0.0] * setup.classes
    fractions[3], fractions[4] = 0.25, 0.75
    for stream in ("Nuclei", "Product", "Exhaust"):
        rows.append(line("STREAM_PSD", (stream,), fractions))
    width = (setup.size_max_m - setup.size_min_m) / setup.classes
    values = {
        "i_m_sol_spz": 0.1,
        "i_m_sol_drz": 1.9,
        "m_gas_spz": 0.001,
        "m_gas_drz": 0.009,
        "m_vap_spz": 1e-5,
        "m_vap_drz": 9e-5,
        "mdot_sol_sep": solids,
        "H_solph_spz": 10.0,
        "H_solph_drz": 190.0,
        "H_gasph_spz": 1.0,
        "H_gasph_drz": 9.0,
    }
    for zone in ("spz", "drz"):
        for i in range(setup.classes):
            values[f"m_liq_{zone}{i}"] = 0.001 * fractions[i]
            # the spraying zone holds the coarser material: all of it in class 4
            share = fractions[i] if zone == "drz" else float(i == 4)
            values[f"i_q3_{zone}_i{i}"] = share / width
    rows += [line("UNIT_STATE_VAR", (name,), [value]) for name, value in values.items()]
    plots = {
        ("Temperatures", "T_solph_spz"): T0,
        ("Temperatures", "T_solph_drz"): T0,
        ("Bed height", "bed"): 0.25,
        ("Cut size in zig-zag", "d_cut_zz"): 7.5e-4,
    }
    rows += [line("UNIT_PLOT", names, [value]) for names, value in plots.items()]
    return "\n".join(rows)


def synthetic_signals(module, t, leak: float = 0.0):
    setup = SprayGranulatorSetup()
    text = synthetic_export(setup, float(t[-1]), leak)
    data = parse_export(text, phases=3, compounds=4, classes=setup.classes)
    return data, module.granulator_signals(data, t, setup)


def test_signals_of_a_synthetic_export_give_moisture_humidity_and_the_bed_distribution() -> None:
    module = driver()
    setup = SprayGranulatorSetup()
    t = np.array([0.0, 25.0, 100.0])
    data, signals = synthetic_signals(module, t)
    assert signals[SPRAY_RATE].tolist() == [1.0e-3] * 3
    assert signals[GAS_TEMPERATURE].tolist() == pytest.approx([T0 + 60.0] * 3)
    assert signals["product_moisture_kg_per_kg"] == pytest.approx(1.0e-5 / 3.1e-4)
    assert signals["exhaust_humidity_kg_per_kg"] == pytest.approx((3.3e-4 + 6.9e-4) / 0.03267)
    assert signals["bed_solids_kg"] == pytest.approx(2.0)
    assert signals["bed_moisture_kg_per_kg"] == pytest.approx(0.002 / 2.0)
    assert signals["bed_height_m"].tolist() == [0.25] * 3
    # product: a quarter of the mass in class 3, the rest in class 4
    edges = np.array(setup.size_edges_m)
    width = edges[1] - edges[0]
    assert signals["product_d10_m"] == pytest.approx(edges[3] + 0.4 * width)
    assert signals["product_d50_m"] == pytest.approx(edges[4] + (0.25 / 0.75) * width)
    # bed: the drying zone (1.9 kg) has the product's distribution, the spraying zone (0.1 kg)
    # sits in class 4 alone
    bed = module.bed_distribution(data, t, setup)
    assert bed[0, 3] == pytest.approx(1.9 * 0.25 / 2.0)
    assert bed[0, 4] == pytest.approx((1.9 * 0.75 + 0.1) / 2.0)
    assert bed.sum(axis=1) == pytest.approx(1.0)
    assert np.all(signals["bed_d50_m"] > signals["product_d50_m"])


def test_balances_close_on_a_synthetic_export_and_see_a_leak() -> None:
    module = driver()
    t = np.linspace(0.0, 100.0, 5)
    closed = module.balances(synthetic_signals(module, t)[1], t, THERMAL)
    assert closed["solids"]["in_kg"] == pytest.approx(3.1e-4 * 100.0)
    assert closed["water"]["in_kg"] == pytest.approx((7.0e-4 + 3.3e-4) * 100.0)
    assert closed["dry_gas"]["in_kg"] == pytest.approx(0.99 * 0.033 * 100.0)
    for part in ("solids", "water", "dry_gas"):
        assert abs(closed[part]["residual_relative_to_in"]) < 1e-9
    assert closed["heat"]["in_j"] == pytest.approx(
        100.0 * (0.03 * 60.0 * (0.99 * 1000.0 + 0.01 * 2000.0) + 3.3e-4 * 2.0e6)
    )
    assert closed["heat"]["stored_change_j"] == 0.0
    assert abs(closed["heat"]["residual_relative_to_in"]) < 1e-9
    leaking = module.balances(synthetic_signals(module, t, 1e-5)[1], t, THERMAL)
    assert leaking["solids"]["residual_kg"] == pytest.approx(1e-5 * 100.0)
    assert leaking["solids"]["residual_relative_to_in"] == pytest.approx(1e-5 / 3.1e-4)
    assert abs(leaking["water"]["residual_relative_to_in"]) < 1e-9


def test_run_specs_build_their_setup_and_plan() -> None:
    module = driver()
    constant = module.RunSpec(
        "x", "throughput", "bed_height", None, 600.0, levels=((SPRAY_RATE, 5e-4),)
    )
    assert constant.setup().discharge == "bed_height"
    assert constant.plan().schedule(SPRAY_RATE)[1].tolist() == [5e-4]
    excited = module.RunSpec(
        "y", "excited", "const_holdup", 2, 7200.0, initial="B", overrides=(("classes", 30),)
    )
    setup = excited.setup()
    assert (setup.classes, setup.bed_kelvin, setup.bed_liquid_fraction) == (30, 333.15, 0.01)
    assert excited.plan() == spray_plan(2, 7200.0)
    states = {
        state: module.RunSpec("z", "g", "zigzag", None, 60.0, initial=state).setup()
        for state in "ABC"
    }
    solids = [
        s.bed_mass_kg * (1.0 - s.bed_liquid_fraction - s.bed_gas_fraction) for s in states.values()
    ]
    assert solids == pytest.approx([2.0, 2.0, 2.0])
    assert states["C"].bed_mean_diameter_m != states["A"].bed_mean_diameter_m
    names = [spec.name for spec in module.PROGRAMME]
    assert len(names) == len(set(names))
    assert all(spec.discharge in DISCHARGE_MODES for spec in module.PROGRAMME)


def test_messages_of_dyssol_are_counted_by_kind() -> None:
    module = driver()
    warning = "Warning! eta_sep_elu_spz is out of range [0...1]. Current value is 1.000000. Time "
    summary = module.message_summary(
        (
            warning + "0.0017",
            warning + "0.0019",
            "Error during initialization: Port 'Dust' in unit 'G' is unconnected.",
        )
    )
    assert summary["lines"] == 3 and summary["errors"] == 1
    assert max(summary["kinds"].values()) == 2 and len(summary["kinds"]) == 2


def test_ramps_are_left_out_and_settling_is_the_last_time_outside_the_band() -> None:
    module = driver()
    plan = spray_plan(1, 1800.0)
    step = float(plan.step_times()[0])
    t = np.array([step - 3.0, step + 1.0])
    assert module.away_from_ramps(t, plan, 0.0).tolist() == [False, False]
    assert not module.away_from_ramps(np.array([1.0, 50.0]), plan, 1e9).any()
    assert module.away_from_ramps(np.array([1.0]), constant_plan(600.0), 0.0).tolist() == [True]
    assert module.settled_after(np.arange(5.0), np.array([0.0, 5.0, 9.0, 9.95, 10.0])) == 3.0
    assert module.settled_after(np.arange(3.0), np.array([1.0, 1.0, 1.0])) is None


# ----------------------------------------------------------------------------------------- runner


@pytest.mark.skipif(sys.platform != "win32", reason="a .cmd file stands in for DyssolC")
def test_a_start_that_does_not_begin_its_job_is_stopped(tmp_path) -> None:
    waiting = tmp_path / "bin" / "wait.cmd"
    waiting.parent.mkdir()
    waiting.write_text("@echo off\r\nping -n 4 127.0.0.1 > nul\r\n", encoding="ascii")

    def script(name: str, begun: bool) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        if begun:  # Dyssol creates this folder when it begins its job
            (folder / "cache").mkdir()
        (folder / "script.txt").write_text("JOB\n", encoding="utf-8")
        return folder / "script.txt"

    hung = run_script(waiting, script("hung", False), 60.0, start_timeout_s=0.5, poll_s=0.1)
    assert hung.returncode == TIMEOUT_RETURNCODE
    assert hung.messages == ("Error: no start of the job within 0.5 s, stopped",)
    assert not hung.ok
    begun = run_script(waiting, script("begun", True), 60.0, start_timeout_s=0.5, poll_s=0.1)
    assert begun.returncode == 0 and begun.messages == ()
    slow = run_script(waiting, script("slow", True), 0.5, start_timeout_s=0.2, poll_s=0.1)
    assert slow.returncode == TIMEOUT_RETURNCODE
    assert slow.messages == ("Error: stopped at the wall-time limit of 0.5 s",)
    plain = run_script(waiting, script("plain", False))
    assert plain.returncode == 0 and (tmp_path / "plain" / "dyssol.log").exists()


# --------------------------------------------------------------------------------------- artifact

RUNS = ROOT / "artifacts" / "runs"


def test_artifact_holds_the_numbers_of_the_document_and_of_the_lab_book_entry() -> None:
    art = json.loads((RUNS / "dyssol_sprgran_probe_v1.json").read_text(encoding="utf-8"))
    runs = art["runs"]
    records = [art, art["inventory"], art["database"], *runs.values()]
    assert all(r["provenance"]["git/dirty"] is False for r in records)
    assert all(r["provenance"]["code/root_checked"] is True for r in records)
    assert len(art["programme"]) == 51 and len(runs) == 29 and len(art["not_run"]) == 22
    assert {n.split("_")[0] for n in art["not_run"]} == {"std", "var"}
    done = {n: r for n, r in runs.items() if "native_grid" in r}
    assert len(done) == 20
    assert all(r["run"]["returncode"] == 0 and r["messages"]["lines"] == 0 for r in done.values())

    unit = art["inventory"]["unit"]
    assert unit["ports"] == [
        "Suspension",
        "External nuclei",
        "Fluidization gas",
        "Classification gas",
        "Dust",
        "Product",
    ]
    counts = [len(unit[k]) for k in ("parameters", "holdups", "state_variables", "plots")]
    assert counts == [37, 5, 193, 52]
    parameters = unit["parameters"]
    assert (parameters["Spray type"], parameters["Granules output"]) == (1, 1)
    assert (parameters["Relative tolerance"], parameters["Absolute tolerance"]) == (1e-5, 1e-8)
    assert "d_cut " in parameters and parameters["X_eq"] == 0.01 and parameters["a_elu"] == 1e-5
    supplements = art["database"]["supplements"]
    assert [(s["compound"], s["property"]) for s in supplements] == [("H2O_gas", 226)]
    assert " 9.6e-08 " in supplements[0]["removed"][0]

    projection = art["projection"]
    alone = projection["alone"]
    assert (round(alone["wall_s"], 1), round(alone["simulation_s"], 1)) == (76.5, 47.3)
    assert round(projection["four_at_once_batch_wall_s"], 1) == 122.8
    assert projection["identical_exports_among_the_five"]
    assert {
        n: (round(p["one_after_another_s"]), round(p["four_at_once_s"]))
        for n, p in projection["runs"].items()
    } == {"32": (2448, 983), "64": (4896, 1966)}
    excited = {n: r for n, r in done.items() if r["spec"]["group"] == "excited"}
    assert len(excited) == 9
    simulation = [r["run"]["simulation_s"] for r in excited.values()]
    assert (round(min(simulation), 1), round(max(simulation), 1)) == (68.9, 144.2)
    constant = [r for r in done.values() if r["spec"]["group"] == "constant"]
    assert sorted(round(r["run"]["simulation_s"], 1) for r in constant) == [
        288.9,
        554.5,
        572.4,
        826.7,
    ]

    stopped = art["stopped_runs"]
    assert len(stopped) == 9
    stuck = {n for n, s in stopped.items() if s["times_the_last_one_was_logged"] > 20}
    assert stuck == {"con_ch_C", "con_bh_C", "con_zz_C", "thr_zz_12"}
    assert [n for n, s in stopped.items() if s["never_started"]] == ["thr_zz_18"]
    assert round(stopped["con_ch_C"]["last_logged_process_s"], 1) == 277.5

    def worst(which: str, part: str) -> float:
        return max(abs(r[which][part]["residual_relative_to_in"]) for r in excited.values())

    native = [worst("balances_native", p) for p in ("solids", "water", "dry_gas", "heat")]
    assert all(
        value < limit for value, limit in zip(native, (1.9e-6, 5e-6, 2.2e-8, 2.7e-5), strict=False)
    )
    grid = [worst("balances_25s_grid", p) for p in ("solids", "water", "dry_gas", "heat")]
    assert 0.0027 < max(grid) < 0.0029

    driest = min(r["stability"]["bed_moisture_min_max"][0] for r in excited.values())
    assert round(driest, 4) == 0.0102
    median = sorted(round(1e6 * r["first_last"]["bed_d50_m"][1], 1) for r in excited.values())
    assert (median[0], median[-1]) == (452.4, 463.4)
    assert all(r["first_last"]["bed_d50_m"][0] == pytest.approx(4.0e-4) for r in excited.values())
    holdup = [r["first_last"]["bed_solids_kg"][1] for n, r in excited.items() if "_ch_" in n]
    assert holdup == pytest.approx([2.0, 2.0, 2.0], abs=1e-6)
    filled = [r["first_last"]["bed_solids_kg"][1] for n, r in excited.items() if "_ch_" not in n]
    assert min(filled) > 2.62 and max(filled) < 2.66
    dust = [r["first_last"]["dust_solids_kg_per_s"][0] for r in done.values()]
    assert dust == pytest.approx([2.0e-5] * 20, rel=1e-3)

    response = art["size_response"]
    spray_only = [response[n]["bed_d50_m"]["spray_rate_only"]["r2"] for n in excited]
    assert min(spray_only) > 0.90 and max(spray_only) < 0.98
    gain = [
        response[n]["bed_d50_m"]["all_inputs"]["r2"]
        - response[n]["bed_d50_m"]["spray_rate_only"]["r2"]
        for n in excited
    ]
    assert max(gain) < 0.021

    throughput = art["throughput"]
    assert set(throughput) == {"const_holdup", "bed_height"}
    assert round(throughput["const_holdup"]["solids_fed_kg"], 4) == 0.7258
    spread = throughput["const_holdup"]["spread_between_rows"]
    assert spread["bed_d50_m"] < 1e-7 and spread["bed_d10_m"] < 2e-7 and spread["bed_d90_m"] < 7e-7
    assert throughput["bed_height"]["spread_between_rows"]["bed_d10_m"] < 5e-7
    grown = throughput["const_holdup"]["change_from_start_first_row"]
    assert 4.1e-5 < grown["bed_d10_m"] < grown["bed_d90_m"] < 7.7e-5

    start = {
        mode: art["start_up"][mode]["pairs"]["A_vs_B"] for mode in ("const_holdup", "bed_height")
    }
    thermal = (
        "product_temperature_kelvin",
        "exhaust_temperature_kelvin",
        "exhaust_humidity_kg_per_kg",
    )
    assert [start["const_holdup"][t]["start_up_s"] for t in thermal] == [424.0, 424.0, 323.0]
    assert [start["bed_height"][t]["start_up_s"] for t in thermal] == [431.0, 431.0, 325.0]
    assert start["const_holdup"]["bed_d50_m"]["start_up_s"] == 0.0

    assert art["steady"] == {} and art["variants"] == {}
    dry = art["dry_run"]
    assert len(dry["runs"]) == 51
    assert set(dry["stopped_runs"]) == {"var_top_spray", "var_default_tolerance"}
    assert dry["stopped_runs"]["var_default_tolerance"]["times_the_last_one_was_logged"] == 60
    assert dry["variants"]["var_stock_db"]["difference"]["bed_d50_m"] == pytest.approx(
        0.0, abs=1e-9
    )
    assert set(art["kept_files"]["exc_ch_s1"]) == {
        "script.txt",
        "dyssol.log",
        "export.txt.gz",
        "grid_1s.npz",
        "grid_25s.npz",
    }
