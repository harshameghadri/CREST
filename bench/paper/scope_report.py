"""Run a command inside the memory scope of a benchmark run and record the scope's memory counters when it ends.

    python scope_report.py --report FILE -- COMMAND [ARG ...]

``run_all.py`` starts every run as ``systemd-run --user --scope -p MemoryMax=... -- python scope_report.py ...``. A
transient scope and its cgroup are removed as soon as the last process in it has exited, so the counters that tell
why a process died (``memory.events``, ``memory.peak``) can only be read while a process of the scope is still alive.
This wrapper is that process: it starts the command, waits for it, reads the counters of its own cgroup and writes them
as JSON to FILE before it exits with the command's status (128 + n after a signal n).

The JSON has the keys

* ``returncode``: the command's return code, negative after a signal, and ``signal``: that signal's number or null;
* ``events``: ``memory.events`` as a dict. ``oom_kill`` counts the processes the kernel's out-of-memory killer ended in
  this cgroup *for any reason*, including a machine-wide kill; ``oom`` counts the times the cgroup's own limit
  triggered the killer;
* ``peak_bytes``, ``max_bytes`` (null when the scope has no limit) and ``current_bytes``: ``memory.peak``,
  ``memory.max`` and ``memory.current`` (null when the file is missing, e.g. before Linux 5.19 for ``memory.peak``);
* ``cgroup``: the directory the counters were read from (null when the cgroup is not readable).

Only the standard library is used, so that the wrapper itself stays small (the kernel's out-of-memory killer then picks
the command, not the wrapper).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

CGROUP_ROOT = Path("/sys/fs/cgroup")


def own_cgroup(proc_cgroup: str = "/proc/self/cgroup", root: Path = CGROUP_ROOT) -> Path | None:
    """The cgroup v2 directory of this process, or None (cgroup v1, no /proc, a path that does not exist)."""
    try:
        for line in Path(proc_cgroup).read_text().splitlines():
            hierarchy, _, rest = line.partition(":")
            if hierarchy == "0":
                path = root / rest.partition(":")[2].lstrip("/")
                return path if path.is_dir() else None
    except OSError:
        pass
    return None


def _int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def read_counters(cgroup: Path | None) -> dict:
    """The memory counters of a cgroup directory (see the module docstring); missing files give None / {}."""
    out = {"cgroup": str(cgroup) if cgroup else None, "events": {}, "peak_bytes": None, "max_bytes": None,
           "current_bytes": None}
    if cgroup is None:
        return out
    try:
        for line in (cgroup / "memory.events").read_text().splitlines():
            key, _, val = line.partition(" ")
            if val.strip().isdigit():
                out["events"][key] = int(val)
    except OSError:
        pass
    out["peak_bytes"] = _int(cgroup / "memory.peak")
    out["max_bytes"] = _int(cgroup / "memory.max")        # "max" (no limit) is not a number: None
    out["current_bytes"] = _int(cgroup / "memory.current")
    return out


def run_and_report(cmd: list[str], report: Path, cgroup: Path | None = None) -> int:
    """Run ``cmd``, write the report, return the exit status to use."""
    try:
        child = subprocess.Popen(cmd)
    except OSError as exc:
        print(f"scope_report: cannot start {cmd[0]!r}: {exc}", file=sys.stderr)
        rc = 127
        data = {"returncode": rc, "signal": None, **read_counters(cgroup or own_cgroup())}
        _write(report, data)
        return rc
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):    # a stop of the scope reaches the command
        signal.signal(sig, lambda n, _f: child.send_signal(n))
    rc = child.wait()
    data = {"returncode": rc, "signal": -rc if rc < 0 else None, **read_counters(cgroup or own_cgroup())}
    _write(report, data)
    return 128 - rc if rc < 0 else rc


def _write(report: Path, data: dict) -> None:
    tmp = report.with_name(report.name + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, report)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--report", required=True, type=Path, help="file the counters are written to (JSON)")
    ap.add_argument("--cgroup", type=Path, default=None, help="read the counters from this directory instead of the "
                    "cgroup of this process (for tests)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- COMMAND [ARG ...]")
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command")
    return run_and_report(cmd, a.report, a.cgroup)


if __name__ == "__main__":
    sys.exit(main())
