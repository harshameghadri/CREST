"""Host pre-flight for a timed benchmark pass: is the machine quiet enough to be timed on?

    python bench/paper/preflight.py --memory-cap-gb 92             # the table; exit status 1 when a check fails
    python bench/paper/preflight.py --memory-cap-gb 92 --allow-dirty-host --json results/env/preflight.jsonl

A timed pass measures wall time and memory, and the machine decides both as much as the code: a memory-pressure killer
ended whole passes in the shake-down, swap made runs slow, and other users' jobs held tens of gigabytes. The checks, and
the commands that fix a failed one:

* ``systemd-oomd``: service and socket both inactive, or ``ManagedOOMMemoryPressure`` of the user's ``user@.service`` not
  ``kill`` (systemd-oomd acts on memory pressure of the whole user session and ends a run, or the whole pass, although the
  per-run cap was not reached);
* swap in use below 1 GB;
* ``MemAvailable`` at least the per-run memory cap plus 10 GB;
* the 1-minute load average below 1.0;
* no process other than this one and its parents holding more than 2 GB of resident memory. The five biggest consumers
  (name and RSS) are always listed, R sessions, gnome-shell and containers included.

``--allow-dirty-host`` lets the pass start anyway; the override is recorded (``dirty_host_allowed``) so that the report can
flag it. Only the standard library is used. Every source is a parameter, so the checks run against a stubbed ``/proc`` and
a stubbed ``systemctl`` (the environment variables ``CREST_PREFLIGHT_PROC`` and ``CREST_PREFLIGHT_SYSTEMCTL`` select them).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

GB = 1024 ** 3
THRESHOLDS = {"max_swap_gb": 1.0, "headroom_gb": 10.0, "max_load1": 1.0, "max_foreign_rss_gb": 2.0, "top_n": 5}
OOMD_UNITS = ("systemd-oomd.service", "systemd-oomd.socket")
ACTIVE_STATES = ("active", "activating", "reloading")


# --------------------------------------------------------------------------- reading the host
def make_systemctl(command: str = "systemctl"):
    """A function ``f(args) -> (returncode, stdout)`` that runs ``command`` (``(None, "")`` when it cannot be run)."""
    def run(args):
        try:
            r = subprocess.run([command, *args], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None, ""
        return r.returncode, r.stdout
    return run


def read_meminfo(proc: Path) -> dict:
    """``/proc/meminfo`` as {key: bytes}."""
    out = {}
    try:
        for line in (proc / "meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            fields = rest.split()
            if fields and fields[0].isdigit():
                out[key] = int(fields[0]) * (1024 if len(fields) > 1 and fields[1] == "kB" else 1)
    except OSError:
        pass
    return out


def read_loadavg(proc: Path) -> float | None:
    try:
        return float((proc / "loadavg").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _status(proc: Path, pid: int) -> dict:
    out = {}
    try:
        for line in (proc / str(pid) / "status").read_text().splitlines():
            key, _, rest = line.partition(":")
            out[key] = rest.strip()
    except OSError:
        pass
    return out


def _ppid(proc: Path, pid: int) -> int | None:
    try:
        stat = (proc / str(pid) / "stat").read_text()
        return int(stat[stat.rindex(")") + 1:].split()[1])      # the command name is in parentheses and may hold spaces
    except (OSError, ValueError, IndexError):
        return None


def own_pids(proc: Path, pid: int) -> set:
    """``pid`` and its ancestors: the process that asks and the shell and driver that started it."""
    seen, cur = set(), pid
    while cur and cur not in seen:
        seen.add(cur)
        cur = _ppid(proc, cur)
    return seen


def list_processes(proc: Path, skip: set = frozenset()) -> list:
    """Processes with resident memory: [{pid, name, cmd, rss_bytes, uid}] (kernel threads have no RSS and are left out)."""
    out = []
    try:
        entries = [p for p in proc.iterdir() if p.name.isdigit()]
    except OSError:
        return out
    for p in entries:
        pid = int(p.name)
        if pid in skip:
            continue
        st = _status(proc, pid)
        rss = st.get("VmRSS", "").split()
        if not rss or not rss[0].isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            cmd = ""
        uid = st.get("Uid", "").split()
        out.append({"pid": pid, "name": st.get("Name", "?"), "cmd": cmd[:100], "rss_bytes": int(rss[0]) * 1024,
                    "uid": int(uid[0]) if uid and uid[0].isdigit() else None})
    return out


def gather(proc="/proc", systemctl=None, uid: int | None = None, pid: int | None = None) -> dict:
    """The facts the checks need. ``proc`` is a /proc directory, ``systemctl`` a function ``f(args) -> (rc, stdout)``."""
    proc = Path(proc)
    systemctl = systemctl or make_systemctl()
    uid = os.getuid() if uid is None and hasattr(os, "getuid") else uid
    pid = os.getpid() if pid is None else pid
    mem = read_meminfo(proc)
    facts = {"has_proc": bool(mem), "uid": uid, "mem_total_bytes": mem.get("MemTotal"),
             "mem_available_bytes": mem.get("MemAvailable"),
             "swap_used_bytes": (mem["SwapTotal"] - mem["SwapFree"]) if "SwapTotal" in mem and "SwapFree" in mem else None,
             "load1": read_loadavg(proc)}
    oomd = {}
    for unit in OOMD_UNITS:
        rc, out = systemctl(["is-active", unit])
        oomd[unit.split(".")[-1]] = (out.strip().splitlines() or ["unknown"])[0] if rc is not None else "unknown"
    rc, out = systemctl(["show", f"user@{uid}.service", "-p", "ManagedOOMMemoryPressure"]) if uid is not None else (None, "")
    pressure = None
    for line in out.splitlines():
        if line.startswith("ManagedOOMMemoryPressure="):
            pressure = line.split("=", 1)[1].strip() or None
    facts["oomd"] = {**oomd, "user_slice_pressure": pressure}
    skip = own_pids(proc, pid)
    facts["own_pids"] = sorted(skip)
    facts["processes"] = sorted(list_processes(proc, skip), key=lambda r: -r["rss_bytes"])
    return facts


# --------------------------------------------------------------------------- the checks
HINTS = {"gnome-shell": "log out of the desktop session for the benchmark window (do not kill it from a terminal)",
         "rsession": "close the R session (or let its job finish)", "R": "close the R session (or let its job finish)"}
OOMD_FIX = ["sudo systemctl mask --runtime systemd-oomd.socket systemd-oomd.service",
            "sudo systemctl stop systemd-oomd.socket systemd-oomd.service",
            "# after the pass: sudo systemctl unmask --runtime systemd-oomd.socket systemd-oomd.service "
            "&& sudo systemctl start systemd-oomd.socket",
            "# or, permanently, for the user session: sudo systemctl edit user@" + "UID" + ".service   "
            "(add [Service] ManagedOOMMemoryPressure=auto)"]


def evaluate(facts: dict, memory_cap_gb: float, thresholds: dict | None = None) -> list:
    """The checks, as dicts ``{name, ok (True / False / None when it cannot be checked), value, need, fix}``."""
    t = {**THRESHOLDS, **(thresholds or {})}
    checks = []

    def add(name, ok, value, need, fix=()):
        checks.append({"name": name, "ok": ok, "value": value, "need": need, "fix": list(fix) if ok is False else []})

    o = facts.get("oomd") or {}
    svc, sock, pressure = o.get("service", "unknown"), o.get("socket", "unknown"), o.get("user_slice_pressure")
    need = "service and socket inactive, or ManagedOOMMemoryPressure of user@.service not 'kill'"
    value = f"service {svc}, socket {sock}, user@.service ManagedOOMMemoryPressure={pressure or 'unset'}"
    if svc == "unknown" and sock == "unknown":
        add("systemd-oomd", None, "systemd cannot be asked (not checked)", need)
    elif svc not in ACTIVE_STATES and sock not in ACTIVE_STATES:
        add("systemd-oomd", True, value, need)
    elif pressure is not None and pressure != "kill":
        add("systemd-oomd", True, value, need)
    else:
        add("systemd-oomd", False, value, need, [c.replace("UID", str(facts.get("uid", "UID"))) for c in OOMD_FIX])

    swap = facts.get("swap_used_bytes")
    need = f"< {t['max_swap_gb']:g} GB"
    if swap is None:
        add("swap in use", None, "unknown (not checked)", need)
    else:
        add("swap in use", swap < t["max_swap_gb"] * GB, f"{swap / GB:.1f} GB", need,
            ["sudo swapoff -a && sudo swapon -a     # moves the swapped pages back into RAM: needs that much free memory"])

    avail, want = facts.get("mem_available_bytes"), (float(memory_cap_gb) + t["headroom_gb"])
    need = f">= {want:g} GB (memory cap {float(memory_cap_gb):g} GB + {t['headroom_gb']:g} GB)"
    if avail is None:
        add("MemAvailable", None, "unknown (not checked)", need)
    else:
        add("MemAvailable", avail >= want * GB, f"{avail / GB:.1f} GB", need,
            ["stop or pause the programs listed under 'five biggest consumers' (they hold the memory)",
             "or start the pass with a lower --memory-cap-gb"])

    load, need = facts.get("load1"), f"< {t['max_load1']:g}"
    if load is None:
        add("load average (1 min)", None, "unknown (not checked)", need)
    else:
        add("load average (1 min)", load < t["max_load1"], f"{load:.2f}", need,
            ["wait until `uptime` shows a 1-minute load below 1, or find the busy processes: top -b -n1 -o %CPU | head -15"])

    procs = facts.get("processes") or []
    big = [r for r in procs if r["rss_bytes"] > t["max_foreign_rss_gb"] * GB]
    need = f"no process other than this one and its parents above {t['max_foreign_rss_gb']:g} GB resident"
    if not facts.get("has_proc"):
        add("big foreign processes", None, "unknown (not checked)", need)
    else:
        value = (", ".join(f"{r['name']} (pid {r['pid']}) {r['rss_bytes'] / GB:.1f} GB" for r in big[:t["top_n"]])
                 if big else f"largest {procs[0]['name']} {procs[0]['rss_bytes'] / GB:.1f} GB" if procs else "none")
        add("big foreign processes", not big, value, need,
            [f"stop {r['name']} (pid {r['pid']}, {r['rss_bytes'] / GB:.1f} GB): " + HINTS.get(r["name"], f"close it, or kill {r['pid']}   "
             "# a container: docker stop <name>") for r in big[:t["top_n"]]])
    return checks


def consumers(facts: dict, top_n: int | None = None) -> list:
    """The biggest processes other than this one and its parents: [{pid, name, rss_gb, user, cmd}]."""
    n = top_n or THRESHOLDS["top_n"]
    out = []
    for r in (facts.get("processes") or [])[:n]:
        try:
            import pwd
            user = pwd.getpwuid(r["uid"]).pw_name if r.get("uid") is not None else "?"
        except (ImportError, KeyError):
            user = str(r.get("uid"))
        out.append({"pid": r["pid"], "name": r["name"], "rss_gb": round(r["rss_bytes"] / GB, 2), "user": user, "cmd": r["cmd"]})
    return out


def render(checks: list, top: list, memory_cap_gb: float) -> str:
    """The table printed to the terminal and the log."""
    width = max(len(c["name"]) for c in checks)
    lines = [f"Host pre-flight for a timed pass (per-run memory cap {float(memory_cap_gb):g} GB)", ""]
    for c in checks:
        mark = {True: "ok", False: "FAIL", None: "n/a"}[c["ok"]]
        lines += [f"  [{mark:>4}] {c['name']:<{width}}  {c['value']}", f"         {'':<{width}}  needs: {c['need']}"]
    lines += ["", "Five biggest consumers (processes other than this one and its parents):",
              f"  {'pid':>8}  {'RSS GB':>7}  {'user':<10} name / command"]
    lines += [f"  {r['pid']:>8}  {r['rss_gb']:>7.2f}  {r['user']:<10} {r['name']}  {r['cmd'][:60]}" for r in top] or ["  (none)"]
    failed = [c for c in checks if c["ok"] is False]
    for c in failed:
        lines += ["", f"To fix '{c['name']}':"] + [f"  {cmd}" for cmd in c["fix"]]
    return "\n".join(lines)


def run(memory_cap_gb: float, allow_dirty_host: bool = False, proc="/proc", systemctl=None, json_path=None,
        out=None) -> int:
    """Run the checks, print the table, append a JSON record to ``json_path`` and return the exit status:
    0 when every check passed (or could not be made) or the failures are allowed, 1 otherwise."""
    out = out or sys.stdout
    facts = gather(proc, systemctl)
    checks = evaluate(facts, memory_cap_gb)
    top = consumers(facts)
    failed = [c for c in checks if c["ok"] is False]
    print(render(checks, top, memory_cap_gb), file=out)
    clean = not failed
    if failed and allow_dirty_host:
        print(f"\nDIRTY HOST ALLOWED (--allow-dirty-host): {len(failed)} check(s) failed: "
              f"{', '.join(c['name'] for c in failed)}. The override is recorded in the results and flagged in the report.",
              file=out)
    elif failed:
        print(f"\nNOT READY: {len(failed)} check(s) failed. Fix them with the commands above, or start with "
              "--allow-dirty-host (recorded, and flagged in the report).", file=out)
    else:
        n_na = sum(c["ok"] is None for c in checks)
        print("\nREADY: every check passed." if not n_na else
              f"\nREADY: no check failed ({n_na} could not be made on this host).", file=out)
    if json_path:
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(), "memory_cap_gb": float(memory_cap_gb),
               "clean": clean, "allow_dirty_host": bool(allow_dirty_host), "dirty_host_allowed": bool(failed and allow_dirty_host),
               "failed": [c["name"] for c in failed], "checks": checks, "consumers": top, "thresholds": THRESHOLDS}
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "a") as f:                      # one line per start of a pass: a continued pass adds its own
            f.write(json.dumps(rec) + "\n")
    return 0 if clean or allow_dirty_host else 1


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--memory-cap-gb", type=float, default=0.0, help="the per-run memory cap of the pass (0: none)")
    ap.add_argument("--allow-dirty-host", action="store_true", help="exit 0 although a check fails (recorded)")
    ap.add_argument("--json", metavar="FILE", default=None, help="append a JSON record of this check to FILE (JSON lines)")
    a = ap.parse_args(argv)
    sysctl = os.environ.get("CREST_PREFLIGHT_SYSTEMCTL")
    return run(a.memory_cap_gb, a.allow_dirty_host, os.environ.get("CREST_PREFLIGHT_PROC", "/proc"),
               make_systemctl(sysctl) if sysctl else None, a.json)


if __name__ == "__main__":
    sys.exit(main())
