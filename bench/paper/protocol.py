"""Benchmark protocol rules, as pure functions (no benchmark data, no tool imports).

Everything the pre-registration fixes that can be expressed as a rule lives here, so that the
run planner (``run_all.py``), the single-run script (``run_one.py``) and the report
(``summarize.py``) apply the same rule and the unit tests can pin it:

* the thread grid and the CPU pinning policy (physical cores first, every run pinned);
* the per-tool thread / threading-layer settings that the untuned and the tuned runs use, and
  the untimed tuning pilot's choice among them;
* the run tag and the list of result files each run must leave behind;
* the per-run timeout, scaled to the dataset and the thread count from measured times;
* the quiet-host rule (foreign load during a run) and what to do about a violation.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

# --------------------------------------------------------------------------- thread grid
THREAD_GRID = (1, 2, 4, 8, 16, 32, 64)
THREAD_VARS = ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

PIN_POLICY = ("every run is pinned (sched_setaffinity) to the first p logical CPUs in physical-core-first order: "
              "one thread context of every core before any second SMT sibling; with p equal to the number of "
              "logical CPUs the mask is all CPUs; --no-pin switches pinning off for every run alike; a separate "
              "unpinned control at selected thread counts measures the effect of pinning")


def clamp_grid(requested, ncpu: int) -> list[int]:
    """Sorted distinct thread counts, each clamped to the number of logical CPUs."""
    return sorted({max(1, min(int(p), ncpu)) for p in requested})


# --------------------------------------------------------------------------- pinning
def parse_cpu_list(text: str) -> list[int]:
    """Linux cpu list syntax: ``"0,32"``, ``"0-3"``, ``"0-1,8-9"``."""
    out: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-")
            out += range(int(lo), int(hi) + 1)
        else:
            out.append(int(part))
    return out


def read_smt_siblings(root: str = "/sys/devices/system/cpu") -> dict[int, tuple[int, ...]]:
    """{cpu: its SMT siblings (itself included)} from sysfs ``thread_siblings_list``; empty where unavailable."""
    out: dict[int, tuple[int, ...]] = {}
    for p in sorted(Path(root).glob("cpu[0-9]*"), key=lambda q: int(q.name[3:])):
        f = p / "topology" / "thread_siblings_list"
        try:
            out[int(p.name[3:])] = tuple(parse_cpu_list(f.read_text()))
        except (OSError, ValueError):
            continue
    return out


def pin_order(cpus, siblings: dict | None = None) -> list[int]:
    """The CPUs in the order in which a p-thread run takes them: the lowest-numbered thread context of
    every physical core first (cores in order of that CPU), then the second context of every core, and
    so on. Without topology information the CPUs are taken in numerical order."""
    cpus = sorted(cpus)
    if not siblings:
        return cpus
    have = set(cpus)

    def key(c):
        group = sorted(s for s in siblings.get(c, (c,)) if s in have) or [c]
        return group.index(c), group[0]

    return sorted(cpus, key=lambda c: (key(c), c))


def pin_cpus(p: int, affinity, siblings: dict | None = None) -> list[int]:
    """The CPUs a run with ``p`` threads is pinned to."""
    return pin_order(affinity, siblings)[: max(1, int(p))]


# --------------------------------------------------------------------------- thread settings
_BASE_TOOL = {"crest": "crest", "crest-ooc": "crest", "scanpy": "scanpy", "scanpy-lean": "scanpy"}


def base_tool(tool: str) -> str:
    return _BASE_TOOL[tool]


# A variant changes which thread settings a tool gets at p threads. "default" is what a user who only
# sets the thread count gets (every variable = p). The others separate the causes of a slow high-thread
# regime: BLAS / OpenMP oversubscription, too many numba or rayon workers, the numba threading layer.
# Both tools get the same number of variants, i.e. the same tuning budget.
VARIANTS = {
    "scanpy": {
        "default": {},
        "blas1": {"blas_threads": 1, "omp_threads": 1},
        "numba_cap8": {"numba_threads": 8},
        "workqueue": {"numba_layer": "workqueue"},
    },
    "crest": {
        "default": {},
        "blas1": {"blas_threads": 1, "omp_threads": 1},
        "rayon_cap8": {"rayon_threads": 8},
        "rayon_half": {"rayon_threads": "half"},
    },
}
DEFAULT_VARIANT = "default"
# The pilot keeps the default unless another variant is at least this much faster (a larger margin
# than the run-to-run noise of one pilot repeat).
TUNING_MARGIN = 0.05


def variant_settings(tool: str, variant: str, p: int) -> dict:
    """Resolved thread settings of ``tool`` at ``p`` threads under ``variant``.

    ``numba_pool`` is the size of numba's thread pool (``NUMBA_NUM_THREADS``, the most threads any code may request);
    ``numba_threads`` is what the run requests of it (``numba.set_num_threads``). A variant that caps numba lowers the
    request and ``n_jobs`` (scanpy's ``n_jobs``, which pynndescent passes on to ``numba.set_num_threads``), never the
    pool: a pool of 8 with a request of 16 is an error ("The number of threads must be between 1 and 8").
    """
    base = base_tool(tool)
    if variant not in VARIANTS[base]:
        raise KeyError(f"unknown variant {variant!r} for {tool}")
    over = VARIANTS[base][variant]
    rayon = over.get("rayon_threads", p)
    rayon = max(1, p // 2) if rayon == "half" else min(p, rayon)
    numba = min(p, over.get("numba_threads", p))
    s = {"threads": p, "rayon_threads": rayon, "omp_threads": over.get("omp_threads", p),
         "blas_threads": over.get("blas_threads", p), "numba_threads": numba, "numba_pool": p,
         "numba_layer": over.get("numba_layer"), "n_jobs": numba}
    return s


def settings_env(s: dict) -> dict[str, str]:
    """Environment variables for a resolved settings dict."""
    env = {"RAYON_NUM_THREADS": str(s["rayon_threads"]), "OMP_NUM_THREADS": str(s["omp_threads"]),
           "OPENBLAS_NUM_THREADS": str(s["blas_threads"]), "MKL_NUM_THREADS": str(s["blas_threads"]),
           "VECLIB_MAXIMUM_THREADS": str(s["blas_threads"]),
           "NUMBA_NUM_THREADS": str(s.get("numba_pool", s["numba_threads"]))}
    if s.get("numba_layer"):
        env["NUMBA_THREADING_LAYER"] = s["numba_layer"]
    return env


def tuned_variant(tuning: dict | None, tool: str, p: int) -> str:
    """The variant the tuning pilot chose for ``tool`` at ``p`` threads (default when there is none)."""
    if not tuning:
        return DEFAULT_VARIANT
    return (tuning.get("variant", {}).get(base_tool(tool), {}) or {}).get(str(p), DEFAULT_VARIANT)


def choose_tuning(records: list[dict], margin: float = TUNING_MARGIN) -> dict:
    """Pick, from untimed pilot runs, each tool's variant per thread count and best thread count per dataset.

    ``records``: dicts with tool, dataset, threads, variant, seconds (None = failed). A variant is eligible
    at (tool, p) only if it completed on every pilot dataset that has any completed run at that point. Its
    score is the mean over datasets of seconds / (fastest eligible variant's seconds on that dataset). The
    lowest score wins, but the default keeps the place unless the winner is faster by more than ``margin``
    (score ratio). ``best_threads[tool][dataset]`` is the thread count with the lowest time under the
    chosen variants.
    """
    by: dict = {}
    for r in records:
        if r.get("seconds") is None:
            continue
        by.setdefault((base_tool(r["tool"]), int(r["threads"])), {}).setdefault(r["variant"], {})[r["dataset"]] = float(r["seconds"])
    chosen: dict = {}
    scores: dict = {}
    for (tool, p), per_var in by.items():
        datasets = sorted({d for v in per_var.values() for d in v})
        eligible = {v: t for v, t in per_var.items() if all(d in t for d in datasets)}
        if not eligible:
            continue
        fastest = {d: min(t[d] for t in eligible.values()) for d in datasets}
        score = {v: sum(t[d] / fastest[d] for d in datasets) / len(datasets) for v, t in eligible.items()}
        best = min(score, key=lambda v: (score[v], v != DEFAULT_VARIANT))
        pick = DEFAULT_VARIANT if DEFAULT_VARIANT in score and score[DEFAULT_VARIANT] <= (1 + margin) * score[best] else best
        chosen.setdefault(tool, {})[str(p)] = pick
        scores[(tool, p)] = {v: round(s, 4) for v, s in sorted(score.items())}
    best_threads: dict = {}
    for tool, per_p in chosen.items():
        times: dict = {}
        for p_s, v in per_p.items():
            for d, t in by[(tool, int(p_s))][v].items():
                times.setdefault(d, {})[int(p_s)] = t
        for d, tp in times.items():
            best_threads.setdefault(tool, {})[d] = min(tp, key=lambda q: (tp[q], q))
    runs_per_tool: dict = {}
    for r in records:
        runs_per_tool[base_tool(r["tool"])] = runs_per_tool.get(base_tool(r["tool"]), 0) + 1
    return {"variant": chosen, "best_threads": best_threads, "scores": {f"{t}@{p}": s for (t, p), s in scores.items()},
            "pilot_runs_per_tool": runs_per_tool, "margin": margin}


def tuning_budget_is_equal() -> bool:
    """Both tools get the same number of variants (the same tuning budget)."""
    return len({len(v) for v in VARIANTS.values()}) == 1


# --------------------------------------------------------------------------- per-run timeout
# A run that exceeds its timeout is killed and recorded as failed (timeout). The limit scales with the run: at least
# TIMEOUT_FLOOR_S, and TIMEOUT_FACTOR times the time the run is expected to take. 2.5 is the factor that keeps a run that
# is 2.5 times slower than measured (a loaded host, a slow disk) from being cut off while a hung process is still ended in
# a bounded time; the floor spares the short runs from limits of seconds.
TIMEOUT_FLOOR_S = 7200
TIMEOUT_FACTOR = 2.5
FULL_OVER_CORE = 3.0    # expected time of a module (full-profile) run that was not measured: this many times the core run

# Expected end-to-end seconds, measured in the shake-down of the complete protocol (best-grid mode, one repeat, the 15
# datasets of the panel on the 64-thread Threadripper workstation): the largest end_to_end_seconds over the runs of the
# same (tool, dataset, profile, thread count), rounded up, controls left out. scanpy-lean is the scanpy line. Between two
# measured thread counts the expected time is interpolated on log-log axes; outside them the nearest measured one holds.
# Points the shake-down could not measure (the run was killed, or timed out) are EXTRAPOLATED, and listed below:
#   * crest, parse_pbmc (9,697,974 cells), 1 thread: the run hit the old 7,200 s limit. Its 64-thread time (1,395 s) times
#     the 1-thread / 64-thread ratio measured on parse_pbmc_1m (822 s / 73 s = 11.3) gives 15,709 s;
#   * scanpy, neurons_1m, 1 and 64 threads (core) and 64 threads (full): killed for memory in the shake-down. The times of
#     neurons_1m_sub500k (the same dataset, a nested subsample) times the cell ratio 1,292,537 / 494,803 = 2.61;
#   * crest-ooc, 1 thread: only 64 threads were run. The 64-thread time times the crest 1-thread / 64-thread ratio of the
#     same dataset (the out-of-core engine scales with threads like the in-memory one on the measured pairs).
# (tool, dataset) -> {profile: {threads: seconds}}
EXPECTED_SECONDS = {
    ("crest", "pbmc3k"): {"core": {1: 6, 64: 4}, "full": {64: 5}},
    ("crest", "pbmc10k"): {"core": {1: 15, 64: 6}, "full": {64: 8}},
    ("crest", "neurons_1m_sub25k"): {"core": {1: 28, 64: 9}, "full": {64: 13}},
    ("crest", "kang"): {"core": {1: 21, 64: 6}, "full": {64: 11}},
    ("crest", "neurons_1m_sub50k"): {"core": {1: 56, 64: 14}, "full": {64: 22}},
    ("crest", "pbmc68k"): {"core": {1: 53, 2: 30, 4: 19, 8: 15, 16: 13, 32: 13, 64: 11}, "full": {64: 183}},
    ("crest", "neurons_1m_sub100k"): {"core": {1: 122, 64: 24}, "full": {64: 438}},
    ("crest", "neurons_1m_sub200k"): {"core": {1: 289, 64: 46}, "full": {64: 55}},
    ("crest", "parse_pbmc_sub250k"): {"core": {1: 155, 64: 18}, "full": {64: 29}},
    ("crest", "neurons_1m_sub500k"): {"core": {1: 982, 64: 118}, "full": {64: 150}},
    ("crest", "parse_pbmc_sub500k"): {"core": {1: 349, 64: 35}, "full": {64: 56}},
    ("crest", "covid_stephenson"): {"core": {1: 961, 64: 117}},
    ("crest", "parse_pbmc_1m"): {"core": {1: 822, 64: 73}, "full": {64: 114}},
    ("crest", "neurons_1m"): {"core": {1: 4646, 64: 392}, "full": {64: 486}},
    ("crest", "parse_pbmc"): {"core": {1: 15709, 64: 1395}, "full": {64: 1959}},
    ("crest-ooc", "pbmc3k"): {"core": {1: 6, 64: 4}, "full": {64: 5}},
    ("crest-ooc", "pbmc10k"): {"core": {1: 20, 64: 8}, "full": {64: 11}},
    ("crest-ooc", "neurons_1m_sub25k"): {"core": {1: 41, 64: 13}, "full": {64: 19}},
    ("crest-ooc", "kang"): {"core": {1: 25, 64: 7}, "full": {64: 14}},
    ("crest-ooc", "neurons_1m_sub50k"): {"core": {1: 100, 64: 25}, "full": {64: 39}},
    ("crest-ooc", "pbmc68k"): {"core": {1: 68, 64: 14}, "full": {64: 196}},
    ("crest-ooc", "neurons_1m_sub100k"): {"core": {1: 270, 64: 53}, "full": {64: 475}},
    ("crest-ooc", "neurons_1m_sub200k"): {"core": {1: 817, 64: 130}, "full": {64: 143}},
    ("crest-ooc", "parse_pbmc_sub250k"): {"core": {1: 190, 64: 22}, "full": {64: 31}},
    ("crest-ooc", "neurons_1m_sub500k"): {"core": {1: 4544, 64: 546}, "full": {64: 584}},
    ("crest-ooc", "parse_pbmc_sub500k"): {"core": {1: 379, 64: 38}, "full": {64: 62}},
    ("crest-ooc", "covid_stephenson"): {"core": {1: 3491, 64: 425}},
    ("crest-ooc", "parse_pbmc_1m"): {"core": {1: 935, 64: 83}, "full": {64: 127}},
    ("crest-ooc", "neurons_1m"): {"core": {1: 36031, 64: 3040}, "full": {64: 3112}},
    ("crest-ooc", "parse_pbmc"): {"core": {1: 21149, 64: 1878}, "full": {64: 2439}},
    ("scanpy", "pbmc3k"): {"core": {1: 17, 64: 15}, "full": {64: 17}},
    ("scanpy", "pbmc10k"): {"core": {1: 45, 8: 27, 64: 44}, "full": {64: 56}},
    ("scanpy", "neurons_1m_sub25k"): {"core": {1: 82, 64: 103}, "full": {64: 122}},
    ("scanpy", "kang"): {"core": {1: 79, 64: 103}, "full": {64: 130}},
    ("scanpy", "neurons_1m_sub50k"): {"core": {1: 166, 64: 201}, "full": {64: 250}},
    ("scanpy", "pbmc68k"): {"core": {1: 206, 2: 129, 4: 112, 8: 101, 16: 106, 32: 132, 64: 247}, "full": {64: 318}},
    ("scanpy", "neurons_1m_sub100k"): {"core": {1: 375, 64: 408}, "full": {64: 521}},
    ("scanpy", "neurons_1m_sub200k"): {"core": {1: 903, 64: 761}, "full": {64: 800}},
    ("scanpy", "parse_pbmc_sub250k"): {"core": {1: 316, 64: 218}, "full": {64: 272}},
    ("scanpy", "neurons_1m_sub500k"): {"core": {1: 3211, 64: 1643}, "full": {64: 1779}},
    ("scanpy", "parse_pbmc_sub500k"): {"core": {1: 718, 64: 395}, "full": {64: 533}},
    ("scanpy", "covid_stephenson"): {"core": {1: 4033, 64: 2072}, "full": {64: 2392}},
    ("scanpy", "parse_pbmc_1m"): {"core": {1: 2064, 64: 1114}, "full": {64: 1377}},
    ("scanpy", "neurons_1m"): {"core": {1: 8388, 64: 4292}, "full": {64: 4648}},
}
EXTRAPOLATED = (("crest", "parse_pbmc", "core", 1), ("scanpy", "neurons_1m", "core", 1), ("scanpy", "neurons_1m", "core", 64),
                ("scanpy", "neurons_1m", "full", 64), *(("crest-ooc", ds, "core", 1) for (t, ds) in EXPECTED_SECONDS if t == "crest-ooc"))
_TIMEOUT_FAMILY = {"crest": "crest", "crest-ooc": "crest-ooc", "scanpy": "scanpy", "scanpy-lean": "scanpy"}


def _interpolate(points: dict, p: int) -> float:
    """Value at ``p`` threads from ``{threads: seconds}``: log-log interpolation between the neighbours, the nearest point outside."""
    ps = sorted(points)
    if p <= ps[0]:
        return float(points[ps[0]])
    if p >= ps[-1]:
        return float(points[ps[-1]])
    lo, hi = max(q for q in ps if q <= p), min(q for q in ps if q >= p)
    if lo == hi:
        return float(points[lo])
    w = (math.log(p) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return math.exp((1 - w) * math.log(points[lo]) + w * math.log(points[hi]))


def expected_seconds(tool: str, dataset: str, profile: str, threads: int) -> float | None:
    """Expected end-to-end seconds of a run from the shake-down measurements (see EXPECTED_SECONDS); None for a dataset
    that was not in the shake-down. A module (full) run that was not measured is FULL_OVER_CORE times the core run."""
    by_profile = EXPECTED_SECONDS.get((_TIMEOUT_FAMILY[tool], dataset))
    if not by_profile:
        return None
    if profile in by_profile:
        return _interpolate(by_profile[profile], int(threads))
    if profile == "full" and "core" in by_profile:
        return FULL_OVER_CORE * _interpolate(by_profile["core"], int(threads))
    return None


def run_timeout(tool: str, dataset: str, profile: str, threads: int, fallback_seconds: float | None = None,
                factor: float = TIMEOUT_FACTOR, floor: float = TIMEOUT_FLOOR_S) -> dict:
    """The timeout of one run: ``max(floor, factor x expected)`` seconds. ``expected`` comes from the shake-down measurements;
    for a dataset that is not in them, from ``fallback_seconds`` (the planner's cost model); with neither the floor holds.
    Returns ``{"seconds", "expected_seconds", "basis", "factor", "floor"}``."""
    expected, basis = expected_seconds(tool, dataset, profile, threads), "shake-down measurements"
    if expected is None and fallback_seconds is not None:
        expected, basis = float(fallback_seconds), "planner cost model"
    if expected is None:
        basis = "floor"
    seconds = max(float(floor), factor * expected) if expected is not None else float(floor)
    return {"seconds": int(math.ceil(seconds)), "expected_seconds": expected, "basis": basis, "factor": factor, "floor": floor}



# --------------------------------------------------------------------------- pseudobulk DE design
PB_MIN_RESIDUAL_DF = 2   # a stratum needs at least this many samples beyond the model's coefficients
PB_RULE = ("design '~ condition' when no donor contributes to both contrast levels; donor-blocked '~ donor + condition' when "
           "donors are paired; a stratum (cell type) is tested only with at least %d residual degrees of freedom, "
           "otherwise it is skipped and the reason recorded" % PB_MIN_RESIDUAL_DF)


def pseudobulk_plan(counts, donor_cols, cond: str, levels, min_cells: int = 10) -> dict:
    """Decide the pseudobulk DE design from the data, per dataset, and which strata can be tested under it.

    ``counts``: rows ``(stratum, donor, level, n_cells)`` (donor: one value, or a tuple for several donor columns); only the
    two contrast ``levels`` are used. A sample is a (donor, level) with at least ``min_cells`` cells in the stratum.

    * the dataset is *paired* when some donor has samples in both levels (in any stratum): the design is the donor-blocked
      ``~ <donors> + <cond>``; otherwise ``~ <cond>`` (one sample per donor in one group: a donor term would be collinear
      with the condition, and the model not full rank);
    * a stratum is tested only when both levels have a sample and the residual degrees of freedom (samples minus the
      design's coefficients) are at least ``PB_MIN_RESIDUAL_DF``; otherwise it is skipped with the reason. A stratum is
      never an error.

    Returns ``{"paired", "design", "n_donors", "n_donors_both", "n_strata", "n_tested", "n_skipped", "strata": {stratum:
    {"n_samples", "n_donors", "df", "tested", "reason"}}, "rule"}``; ``design`` is None when no stratum can be tested."""
    levels = tuple(str(x) for x in levels)
    by_stratum: dict = {}
    seen: dict = {}
    for stratum, donor, level, n in counts:
        level = str(level)
        if level not in levels or n < min_cells:
            continue
        by_stratum.setdefault(str(stratum), set()).add((donor, level))
        seen.setdefault(donor, set()).add(level)
    paired = any(len(v) > 1 for v in seen.values())
    donor_terms = " + ".join(donor_cols) if not isinstance(donor_cols, str) else donor_cols
    design = f"~ {donor_terms} + {cond}" if paired else f"~ {cond}"
    out = {}
    for stratum, samples in sorted(by_stratum.items()):
        donors = {d for d, _ in samples}
        present = {lv for _, lv in samples}
        n_coef = (len(donors) + 1) if paired else 2
        df = len(samples) - n_coef
        reason = None
        if present != set(levels):
            reason = f"no sample with at least {min_cells} cells in {sorted(set(levels) - present)[0]!r}"
        elif df < PB_MIN_RESIDUAL_DF:
            reason = (f"{len(samples)} samples for {n_coef} coefficients of '{design}': {df} residual degrees of freedom, "
                      f"at least {PB_MIN_RESIDUAL_DF} are needed")
        out[stratum] = {"n_samples": len(samples), "n_donors": len(donors), "df": df, "tested": reason is None, "reason": reason}
    n_tested = sum(1 for v in out.values() if v["tested"])
    return {"paired": paired, "design": design if n_tested else None, "n_donors": len(seen),
            "n_donors_both": sum(1 for v in seen.values() if len(v) > 1), "n_strata": len(out), "n_tested": n_tested,
            "n_skipped": len(out) - n_tested, "strata": out, "rule": PB_RULE}


# --------------------------------------------------------------------------- run tags and result files
CONTROLS = ("unpinned", "default-settings")


def run_tag(tool: str, dataset: str, profile: str, threads: int, repeat: int, control: str | None = None,
            pilot_variant: str | None = None) -> str:
    """File stem of a run's result files; control runs (never part of the headline) and tuning-pilot runs
    carry a suffix."""
    tag = f"{tool}__{dataset}__{profile}__t{threads}__r{repeat}"
    if control:
        tag += f"__ctl-{control}"
    if pilot_variant:
        tag += f"__pilot-{pilot_variant}"
    return tag


def job_tag(job: dict) -> str:
    return run_tag(job["tool"], job["dataset"], job["profile"], job["threads"], job["repeat"], job.get("control"),
                   job.get("pilot_variant"))


def required_files(job: dict, status: str | None = "ok") -> list[str]:
    """Result files (relative to ``raw/``) that must exist for a planned run: its JSON always (a failed
    run leaves one saying why); for a run that finished ok also its timeline, and for the run that saves
    outputs the per-cell outputs."""
    tag = job_tag(job)
    files = [f"{tag}.json"]
    if status == "ok":
        files.append(f"{tag}.timeline.csv")
        if job.get("save") and job["repeat"] == 0:
            files.append(f"{tag}.outputs.npz")
    return files


def missing_result_files(res: Path) -> list[str]:
    """Required result files of ``res/plan.json``'s runs that are not on disk. ``plan.json`` itself missing
    is reported as one entry (the expectation cannot be checked)."""
    plan = Path(res) / "plan.json"
    if not plan.exists():
        return ["plan.json"]
    raw = Path(res) / "raw"
    missing = []
    for job in json.loads(plan.read_text()).get("runs", []):
        jf = raw / f"{job_tag(job)}.json"
        status = None
        if jf.exists():
            try:
                status = json.loads(jf.read_text()).get("status")
            except ValueError:
                status = None
        for f in required_files(job, status):
            if not (raw / f).exists():
                missing.append(f)
    return missing


# --------------------------------------------------------------------------- quiet host
QUIET_MAX_FOREIGN_CORES = 1.0   # per-run median of foreign busy cores must stay below this
QUIET_MAX_RERUNS = 1            # a violating run is re-run once


def foreign_busy_cores(core_util_percent, proc_cores: float) -> float:
    """Busy cores not due to this process: the sum of every logical core's utilisation (percent / 100)
    minus the cores the process itself used in the same interval, floored at 0."""
    return max(0.0, float(sum(core_util_percent)) / 100.0 - float(proc_cores))


def quiet_decision(violated: bool, n_attempts: int, max_reruns: int = QUIET_MAX_RERUNS) -> str:
    """``accept`` a quiet run; ``rerun`` a violating one while re-runs are left; otherwise ``flag`` it.
    ``n_attempts`` counts the completed attempts of this cell including the one just judged."""
    if not violated:
        return "accept"
    return "rerun" if n_attempts <= max_reruns else "flag"


def end_to_end_seconds(startup_seconds: float | None, total_seconds: float | None) -> float | None:
    """Primary endpoint: process start to the last pipeline step (imports and the timed pipeline, GC and
    result extraction included; the in-process JIT warm-up and the untimed accuracy extras excluded)."""
    if startup_seconds is None or total_seconds is None:
        return None
    return float(startup_seconds) + float(total_seconds)


def parse_subset_name(name: str):
    """``("<parent>", n_cells)`` for a real-subsample dataset name ``<parent>_sub<N>`` (N: digits with an
    optional k / m suffix), else None."""
    m = re.fullmatch(r"(?P<parent>.+)_sub(?P<n>\d+)(?P<u>[km]?)", name)
    if not m:
        return None
    return m["parent"], int(m["n"]) * {"": 1, "k": 1000, "m": 1_000_000}[m["u"]]


def subset_name(parent: str, n: int) -> str:
    if n % 1_000_000 == 0:
        return f"{parent}_sub{n // 1_000_000}m"
    if n % 1000 == 0:
        return f"{parent}_sub{n // 1000}k"
    return f"{parent}_sub{n}"
