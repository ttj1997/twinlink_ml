"""What the Dyssol installation holds, read from its files: database entries, unit parameters.

Both readers exist to put into the record what a run used: the lines of the compounds in the
materials database, and the parameters of a unit as Dyssol saved them in a result file (the help
of the stock dryer names neither its parameters nor its ports).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_KEY, _NAME = "21", "22"


def database_entries(text: str, names: Sequence[str]) -> dict[str, list[str]]:
    """Lines of the named compounds in the text of a Dyssol materials database.

    A compound begins with its key line (``21``) followed by its name line (``22``); the lines up
    to the next key line are its entries (``26``: constants, ``27``: temperature- or
    pressure-dependent properties). Every line is returned with single spaces and with the
    comment Dyssol writes after ``$`` (it names the property).
    """
    entries: dict[str, list[str]] = {}
    current: list[str] | None = None
    for raw in text.splitlines():
        tokens = raw.split()
        if not tokens:
            continue
        if tokens[0] == _KEY:
            current = None
        elif tokens[0] == _NAME:
            name = " ".join(raw.split("$", 1)[0].split()[1:])
            current = entries.setdefault(name, []) if name in names else None
        elif current is not None:
            current.append(" ".join(tokens))
    return entries


def _text(value: Any) -> Any:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value


def _plain(raw: Any) -> Any:
    flat = [_text(v) for v in np.asarray(raw).ravel().tolist()]
    return flat[0] if len(flat) == 1 else flat


def unit_parameters(result: Path, marker: str) -> dict[str, Any]:
    """Parameters and ports of the unit that has the parameter ``marker``, from a result file.

    ``result`` is a ``.dflw`` file (HDF5) saved by Dyssol; the values are the ones of that run,
    i.e. the unit's defaults where the script set nothing.
    """
    import h5py

    with h5py.File(result, "r") as file:
        for model in file["Flowsheet/Models"].values():
            if not isinstance(model, h5py.Group) or "Unit/UnitParameters/ParamsNames" not in model:
                continue
            group = model["Unit/UnitParameters"]
            names = [str(_text(n)) for n in np.asarray(group["ParamsNames"][()]).ravel().tolist()]
            if marker not in names:
                continue
            parameters = {
                name: _plain(group[f"UnitParameter{i}/Values"][()]) for i, name in enumerate(names)
            }
            ports = model["Unit/Ports"]
            count = sum(1 for key in ports if key.startswith("Port"))
            return {
                "parameters": parameters,
                "ports": [str(_plain(ports[f"Port{i}/Name"][()])) for i in range(count)],
            }
    raise ValueError(f"{result}: no unit with a parameter {marker!r}")


def unit_inventory(result: Path, marker: str) -> dict[str, Any]:
    """Holdups, internal streams, state variables and plots of the unit with parameter ``marker``.

    Read from a result file like :func:`unit_parameters`; ``plots`` maps a plot name to the number
    of its curves (a distributed plot has one curve per saved time point).
    """
    import h5py

    def names(group: Any, prefix: str, field: str) -> list[str]:
        count = sum(1 for key in group if key.startswith(prefix) and key[len(prefix) :].isdigit())
        return [str(_plain(group[f"{prefix}{i}/{field}"][()])) for i in range(count)]

    with h5py.File(result, "r") as file:
        for model in file["Flowsheet/Models"].values():
            if not isinstance(model, h5py.Group) or "Unit/UnitParameters/ParamsNames" not in model:
                continue
            unit = model["Unit"]
            listed = np.asarray(unit["UnitParameters/ParamsNames"][()]).ravel().tolist()
            if marker not in [str(_text(n)) for n in listed]:
                continue
            materials = unit["InternalMaterials"]
            plots = unit["Plots"]
            return {
                "holdups": names(materials["HoldupsWork"], "Holdup", "StreamName"),
                "internal_streams": names(materials["StreamsWork"], "Stream", "StreamName"),
                "state_variables": names(unit["StateVariables"], "StateVariable", "Name"),
                "plots": {
                    name: sum(1 for key in plots[f"Plot{i}/Curves"] if key.startswith("Curve"))
                    for i, name in enumerate(names(plots, "Plot", "PlotName"))
                },
            }
    raise ValueError(f"{result}: no unit with a parameter {marker!r}")


def replace_dependent_property(
    text: str, compound: str, prop: int, line: str
) -> tuple[str, list[str]]:
    """Text of a materials database with one temperature-dependent property of a compound replaced.

    All lines ``27 <prop> ...`` of the compound (its correlations of that property) are removed and
    ``line`` is put in their place (appended to the compound if it had none). Returns the new
    text and the removed lines, for the record of the deviation from the shipped database. Line
    ends and all other bytes are kept; decode and encode the file as ``latin-1`` around this call.
    """
    tokens = line.split("$", 1)[0].split()
    if tokens[:2] != ["27", str(prop)]:
        raise ValueError(f"the new line must start with '27 {prop}'")
    out: list[str] = []
    removed: list[str] = []
    inside = found = placed = False

    def append_to_compound() -> None:
        """Put the line at the end of the compound's lines, before the empty lines after it."""
        tail = len(out)
        while tail > 0 and not out[tail - 1].strip():
            tail -= 1
        out.insert(tail, line)

    for raw in text.split("\n"):
        head = raw.split("$", 1)[0].split()
        if head[:1] == [_KEY]:
            if inside and not placed:
                append_to_compound()
                placed = True
            inside = False
        elif head[:1] == [_NAME]:
            inside = " ".join(head[1:]) == compound
            found = found or inside
        elif inside and head[:2] == ["27", str(prop)]:
            removed.append(" ".join(raw.split()))
            if not placed:
                out.append(line)
                placed = True
            continue
        out.append(raw)
    if inside and not placed:
        append_to_compound()
    if not found:
        raise ValueError(f"compound {compound!r} is not in the database")
    return "\n".join(out), removed
