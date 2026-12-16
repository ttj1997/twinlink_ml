"""One ``DyssolC`` process per script: wall time, Dyssol's own times, peak memory, messages."""

from __future__ import annotations

import re
import subprocess
import threading
import time
from collections.abc import Callable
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


STOPPED_BY_RULE = "Error: stopped by the rule of the caller on the output"
_READER_JOIN_S = 30.0


def _run_watched(
    executable: Path,
    script: Path,
    timeout_s: float | None,
    start_timeout_s: float | None,
    poll_s: float,
    stop_when: Callable[[str], bool],
) -> DyssolRun:
    """:func:`run_script` with the output read by a thread while the process runs."""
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
    lines: list[str] = []

    def read() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    stopped: str | None = None
    begun = start_timeout_s is None
    while True:
        waits = [poll_s]
        if timeout_s is not None:
            waits.append(max(timeout_s - (time.perf_counter() - t0), 0.0))
        try:
            process.wait(timeout=min(waits))
            break
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - t0
            begun = begun or (script.parent / "cache").exists()
            if timeout_s is not None and elapsed >= timeout_s:
                stopped = f"Error: stopped at the wall-time limit of {timeout_s:g} s"
            elif not begun and start_timeout_s is not None and elapsed >= start_timeout_s:
                stopped = f"Error: no start of the job within {start_timeout_s:g} s, stopped"
            elif stop_when("".join(lines)):
                stopped = STOPPED_BY_RULE
            if stopped is not None:
                process.kill()
                process.wait()
                break
    wall = time.perf_counter() - t0
    # the pipe closes with the process; a child that outlives it is not waited for
    reader.join(timeout=_READER_JOIN_S)
    if process.stdout is not None and not reader.is_alive():
        process.stdout.close()
    peak = peak_working_set(int(getattr(process, "_handle", 0)))
    log = "".join(lines)
    (script.parent / "dyssol.log").write_text(log, encoding="utf-8")
    simulation, job, messages = parse_log(log)
    if stopped is not None:
        return DyssolRun(TIMEOUT_RETURNCODE, wall, simulation, job, peak, (*messages, stopped))
    return DyssolRun(process.returncode, wall, simulation, job, peak, messages)


def run_script(
    executable: Path,
    script: Path,
    timeout_s: float | None = None,
    start_timeout_s: float | None = None,
    poll_s: float = 5.0,
    stop_when: Callable[[str], bool] | None = None,
) -> DyssolRun:
    """Run ``DyssolC --script=<script>`` in the script's folder; the log is written next to it.

    With ``timeout_s`` the process is stopped after that wall time. With ``start_timeout_s`` it
    is stopped if Dyssol has not begun its job by then: Dyssol creates the folder ``cache`` next
    to the script when it does, and a start that waits (e.g. for the licence check of a protected
    unit) never gets there. In both cases the outcome has the return code
    :data:`TIMEOUT_RETURNCODE` and a message that says which limit it was.

    With ``stop_when`` the output is read while the process runs, and the process is stopped
    as soon as ``stop_when(output so far)`` holds (checked every ``poll_s``); the outcome
    then has the same return code and the message :data:`STOPPED_BY_RULE`. Without it
    nothing changes.
    """
    if stop_when is not None:
        return _run_watched(executable, script, timeout_s, start_timeout_s, poll_s, stop_when)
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
    stopped: str | None = None
    begun = start_timeout_s is None
    while True:
        waits = [poll_s] if not begun else []
        if timeout_s is not None:
            waits.append(max(timeout_s - (time.perf_counter() - t0), 0.0))
        try:
            log, _ = process.communicate(timeout=min(waits) if waits else None)
            break
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - t0
            begun = begun or (script.parent / "cache").exists()
            if timeout_s is not None and elapsed >= timeout_s:
                stopped = f"Error: stopped at the wall-time limit of {timeout_s:g} s"
            elif not begun and start_timeout_s is not None and elapsed >= start_timeout_s:
                stopped = f"Error: no start of the job within {start_timeout_s:g} s, stopped"
            if stopped is not None:
                process.kill()
                log, _ = process.communicate()
                break
    wall = time.perf_counter() - t0
    peak = peak_working_set(int(getattr(process, "_handle", 0)))
    (script.parent / "dyssol.log").write_text(log, encoding="utf-8")
    simulation, job, messages = parse_log(log)
    if stopped is not None:
        return DyssolRun(TIMEOUT_RETURNCODE, wall, simulation, job, peak, (*messages, stopped))
    return DyssolRun(process.returncode, wall, simulation, job, peak, messages)
