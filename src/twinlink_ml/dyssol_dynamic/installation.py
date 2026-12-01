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
