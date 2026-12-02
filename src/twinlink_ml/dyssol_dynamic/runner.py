"""One ``DyssolC`` process per script: wall time, Dyssol's own times, peak memory, messages."""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from twinlink_ml.dyssol_steady.flowsheet import peak_working_set

_SIMULATION = re.compile(r"Simulation finished in ([0-9.eE+-]+) \[s\]")
_JOB = re.compile(r"Script job finished in ([0-9.eE+-]+) \[s\]")


@dataclass(frozen=True)
class DyssolRun:
    """Outcome of one ``DyssolC`` process."""

    returncode: int
    wall_s: float
    simulation_s: float | None
    job_s: float | None
    peak_bytes: int | None
    messages: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.messages


def parse_log(log: str) -> tuple[float | None, float | None, tuple[str, ...]]:
    """Simulation time, job time and the lines that name an error or a warning."""
    simulation = _SIMULATION.search(log)
    job = _JOB.search(log)
    messages = tuple(
        line.strip()
        for line in log.splitlines()
        if "error" in line.lower() or "warning" in line.lower()
    )
    return (
        float(simulation.group(1)) if simulation else None,
        float(job.group(1)) if job else None,
        messages,
    )


TIMEOUT_RETURNCODE = -9
"""Return code of a run that was stopped at its wall-time limit."""


def run_script(executable: Path, script: Path, timeout_s: float | None = None) -> DyssolRun:
    """Run ``DyssolC --script=<script>`` in the script's folder; the log is written next to it.

    With ``timeout_s`` the process is stopped after that wall time; the outcome then has the
    return code :data:`TIMEOUT_RETURNCODE` and a message that says so.
    """
    t0 = time.perf_counter()
    process = subprocess.Popen(
        [str(executable), f"--script={script}"],
        cwd=script.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stopped = False
    try:
        log, _ = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        stopped = True
        process.kill()
        log, _ = process.communicate()
    wall = time.perf_counter() - t0
    peak = peak_working_set(int(getattr(process, "_handle", 0)))
    (script.parent / "dyssol.log").write_text(log, encoding="utf-8")
    simulation, job, messages = parse_log(log)
    if stopped:
        limit = f"Error: stopped at the wall-time limit of {timeout_s:g} s"
        return DyssolRun(TIMEOUT_RETURNCODE, wall, simulation, job, peak, (*messages, limit))
    return DyssolRun(process.returncode, wall, simulation, job, peak, messages)
