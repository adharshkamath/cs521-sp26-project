import ast
import contextlib
import csv
import glob
import io
import json
import os
import argparse
from math import floor

from config_sampler import ConfigSampler
from conflict_resolver import ConflictResolver
from dtree_learner import DTreeLearner
from dtree_tester import CONFIG_EPSILONS


DELTA = ConflictResolver.CONFLICT_BUCKET

_TOLERANCES = [
    ("DELTA", {v: DELTA[v] for v in DELTA}),
    # ("DELTA+EPSILON", {v: DELTA[v] + CONFIG_EPSILONS.get(v, 0) for v in DELTA}),
    # ("2xDELTA",       {v: 2 * DELTA[v]                      for v in DELTA}),
]

sampler = ConfigSampler()
learner = DTreeLearner(base_features=list(sampler.config_subspace.keys()))


def _get_path_bounds(path: tuple) -> dict:
    """Return {var: [lb, ub]} for a path, filling unconstrained vars with global bounds."""
    pbounds = {v: list(sampler.config_subspace[v]) for v in sampler.config_subspace}
    for var, op, cut in path:
        if op == "<=":
            pbounds[var][1] = min(pbounds[var][1], cut)
        else:
            pbounds[var][0] = max(pbounds[var][0], cut)
    return pbounds


def _in_path(path: tuple, config: dict) -> bool:
    return all(
        (config[var] <= cut if op == "<=" else config[var] > cut)
        for var, op, cut in path
    )


def _close_except(
    safe_cfg: dict, unsafe_cfg: dict, target_var: str, tolerance: dict
) -> bool:
    """True if for every var except target_var, safe and unsafe are within tolerance of each other."""
    return all(
        abs(safe_cfg[v] - unsafe_cfg[v]) <= tolerance[v]
        for v in safe_cfg
        if v != target_var and v in tolerance
    )


def _violates_only(
    path: tuple,
    pbounds: dict,
    config: dict,
    target_var: str,
    target_op: str,
    target_cut: float,
) -> float | None:
    """
    Return the violation amount if config violates exactly (target_var, target_op, target_cut)
    by at most DELTA, while satisfying all other path constraints. Otherwise None.
    """
    delta = DELTA.get(target_var)
    if delta is None:
        return None
    val = config[target_var]

    if target_op == "<=" and target_cut < val <= target_cut + delta:
        amount = val - target_cut
    elif target_op == ">" and target_cut - delta <= val <= target_cut:
        amount = target_cut - val
    else:
        return None

    path_vars = {var for var, _, _ in path}
    other_ok = all(
        pbounds[v][0] <= config[v] <= pbounds[v][1]
        for v in path_vars
        if v != target_var
    )
    return round(amount, 4) if other_ok else None


def _read_dataset_data(expt_dir: str, col_names: list[str]) -> tuple[list, dict]:
    """Read dataset.data; return (rows, label_lookup) where lookup maps value-tuple → label."""
    rows = []
    lookup = {}
    with open(os.path.join(expt_dir, "dataset.data")) as f:
        for row in csv.reader(f):
            label = row[-1].strip().lower() == "true"
            config = {v: float(val) for v, val in zip(col_names, row)}
            key = tuple(config[v] for v in col_names)
            rows.append((config, label))
            lookup[key] = label
    return rows, lookup


def _data_label(config: dict, col_names: list[str], lookup: dict) -> bool | None:
    return lookup.get(tuple(config[v] for v in col_names))


# Column order used when writing dataset.data (and thus in conflict-detection log lines).
_LOG_COL_NAMES = list(ConfigSampler.CONFIG_VARS.keys())


def _parse_conflict_flipped(log_path: str) -> dict[tuple, tuple | None]:
    """
    Parse 'Conflict detected for [...], caused by [...], flipping label to false' lines
    (and the older form without 'caused by').
    Returns {flipped_key: causer_key_or_None} for every conflict-flipped config.
    Keys are float-value tuples in _LOG_COL_NAMES order.
    """
    import re
    flipped = {}
    pattern = re.compile(
        r"Conflict detected for \[(.+?)\](?:, caused by \[(.+?)\])?, flipping"
    )
    with open(log_path) as f:
        for line in f:
            m = pattern.search(line)
            if not m:
                continue
            def _parse_vals(s):
                vals = [v.strip().strip("'") for v in s.split(",")]
                try:
                    return tuple(float(v) for v in vals[: len(_LOG_COL_NAMES)])
                except ValueError:
                    return None
            key = _parse_vals(m.group(1))
            causer = _parse_vals(m.group(2)) if m.group(2) else None
            if key is not None:
                flipped[key] = causer
    return flipped


def _conflict_flip_info(config: dict, flipped: dict) -> dict | None:
    """
    If this config was conflict-flipped, return {flipped: True, causer_key: ...}.
    causer_key is a float tuple (in _LOG_COL_NAMES order) or None for old-format logs.
    Returns None if the config was not flipped.
    """
    if not flipped:
        return None
    raw_key  = tuple(config[v] for v in _LOG_COL_NAMES if v in config)
    round_key = tuple(round(config[v], 6) for v in _LOG_COL_NAMES if v in config)
    for k in (raw_key, round_key):
        if k in flipped:
            return {"flipped": True, "causer_key": flipped[k]}
    return None


def _check_infractions(config_name: str, logs_dir: str) -> dict | None:
    """
    Return infraction summary for a named config, or None if no file found.
    Valid unsafe = has CollisionTest OR missing BrakingBeforeObstacle.
    """
    if config_name is None:
        return None
    path = os.path.join(logs_dir, f"simulation_{config_name}", "infractions.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        data = json.load(f)
    types = {i["infraction"] for i in data.get("infractions", [])}
    has_collision = "CollisionTest" in types
    has_braking = "BrakingBeforeObstacle" in types
    return {
        "has_collision": has_collision,
        "has_braking": has_braking,
        "is_valid_unsafe": has_collision or not has_braking,
    }


def _in_same_conflict_bucket(a: dict, b: dict) -> bool:
    """Two configs are conflict-resolution neighbors if they share the same bucket for every var in DELTA."""
    return all(floor(a[v] / DELTA[v]) == floor(b[v] / DELTA[v]) for v in DELTA if v in a and v in b)


def _find_truly_unsafe_neighbor(
    u_cfg: dict, all_configs: dict, logs_dir: str, src_dir: str, max_hops: int = 4
) -> dict | None:
    """
    BFS up to max_hops steps over the DELTA-neighborhood graph of False configs to find
    one with valid infractions (the true source of conflict-resolution label propagation).
    Returns {name, config, infraction_check, videos, hops} or None.
    """
    false_configs = [(n, c) for n, (c, l) in all_configs.items() if not l]

    frontier = [u_cfg]
    visited = {tuple(sorted(u_cfg.items()))}

    for hop in range(1, max_hops + 1):
        next_frontier = []
        for from_cfg in frontier:
            for name, cfg in false_configs:
                key = tuple(sorted(cfg.items()))
                if key in visited:
                    continue
                if not _in_same_conflict_bucket(cfg, from_cfg):
                    continue
                visited.add(key)
                infr = _check_infractions(name, logs_dir)
                if infr is not None and infr["is_valid_unsafe"]:
                    return {
                        "name":             name,
                        "config":           cfg,
                        "infraction_check": infr,
                        "videos":           _find_videos(name, logs_dir, src_dir),
                        "hops":             hop,
                    }
                next_frontier.append(cfg)
        frontier = next_frontier
        if not frontier:
            break

    return None


def _find_videos(config_name: str, logs_dir: str, src_dir: str) -> list[str]:
    sim_folder = os.path.join(logs_dir, f"simulation_{config_name}")
    if not os.path.isdir(sim_folder):
        return []
    videos = sorted(glob.glob(os.path.join(sim_folder, "*_debug.mp4")))
    if not videos:
        videos = sorted(glob.glob(os.path.join(sim_folder, "recording.mp4")))
    return [os.path.relpath(v, src_dir) for v in videos]


def get_config_pairs(expt_dir: str, log_path: str | None = None) -> list[dict]:
    """
    For each True-labeled path in the last iteration's dtree, return one
    (safe, unsafe) pair per constraint in the path. The safe config lies inside
    the path; the unsafe config violates only that constraint by at most DELTA.

    Returns a list of path groups, each with:
      - path_str
      - path
      - constraint_pairs: one entry per path constraint that has a matching pair
    """
    expt_dir = os.path.abspath(expt_dir)
    src_dir = os.path.dirname(os.path.abspath(__file__))
    logs_dir = os.path.join(expt_dir, "logs")

    flipped = _parse_conflict_flipped(log_path) if log_path else set()

    with open(os.path.join(expt_dir, "dataset_log.json")) as f:
        dataset_log = json.load(f)

    dataset_log.pop("args", None)

    last_iter = str(max(dataset_log.keys(), key=int))
    iter_data = dataset_log[last_iter]
    dtree = ast.literal_eval(iter_data["dtree"])

    with contextlib.redirect_stdout(io.StringIO()):
        bounds = learner.get_bounds(dtree)

    all_configs = {}
    for it in dataset_log.values():
        for key in ("safety_candidate_cex_configs", "maximality_candidate_cex_configs"):
            for name, (cfg, lbl) in it.get(key, {}).items():
                all_configs[name] = (cfg, bool(lbl))

    true_paths = [path for path, lbl in bounds.items() if lbl]
    safe_named = [
        (n, c)
        for n, (c, l) in all_configs.items()
        if l and any(_in_path(path, c) for path in true_paths)
    ]
    unsafe_named = [
        (n, c)
        for n, (c, l) in all_configs.items()
        if not l and not any(_in_path(path, c) for path in true_paths)
    ]

    col_names = list(next(iter(all_configs.values()))[0].keys())
    all_data_rows, label_lookup = _read_dataset_data(expt_dir, col_names)

    def dl(config):
        return _data_label(config, col_names, label_lookup)

    # sort so configs whose dataset label matches their role come first,
    # and for unsafe, prefer those with valid infractions (collision or no braking)
    safe_named.sort(key=lambda nc: dl(nc[1]) is not True)

    def _unsafe_sort_key(nc):
        infr = _check_infractions(nc[0], logs_dir)
        valid_infr = infr is not None and infr["is_valid_unsafe"]
        label_ok = dl(nc[1]) is not False
        return (not valid_infr, label_ok)

    unsafe_named.sort(key=_unsafe_sort_key)

    unsafe_from_data = [
        (None, c)
        for c, l in all_data_rows
        if not l and not any(_in_path(path, c) for path in true_paths)
    ]

    results = []

    for path, label in bounds.items():
        if not label:
            continue

        pbounds = _get_path_bounds(path)
        path_str = " AND ".join(f"{v} {op} {cut}" for v, op, cut in path)

        safe_in_path = sorted(
            [(n, c) for n, c in safe_named if _in_path(path, c)],
            key=lambda nc: dl(nc[1]) is not True,
        )
        if not safe_in_path:
            continue

        def _pick_safe(u_cfg, var):
            # try close in all other features first
            for tol_name, tol in _TOLERANCES:
                match = next(
                    (
                        (n, c)
                        for n, c in safe_in_path
                        if _close_except(c, u_cfg, var, tol)
                    ),
                    None,
                )
                if match:
                    return match, tol_name
            # fallback: safe config whose var value is closest to the cut
            best = min(safe_in_path, key=lambda nc: abs(nc[1][var] - cut))
            return best, "closest-to-boundary"

        constraint_pairs = []
        for var, op, cut in path:
            found = False
            for u_name, u_cfg in unsafe_named:
                amount = _violates_only(path, pbounds, u_cfg, var, op, cut)
                if amount is None:
                    continue
                (s_name, s_cfg), tol_name = _pick_safe(u_cfg, var)
                if tol_name not in ("DELTA",):
                    print(f"NOTE: {var} {op} {cut} — safe match via {tol_name}")
                infr_check = _check_infractions(u_name, logs_dir)
                truly_unsafe = (
                    None
                    if (infr_check is not None and infr_check["is_valid_unsafe"])
                    else _find_truly_unsafe_neighbor(
                        u_cfg, all_configs, logs_dir, src_dir
                    )
                )
                constraint_pairs.append(
                    {
                        "constraint": f"{var} {op} {cut}",
                        "tolerance_used": tol_name,
                        "violated_var": var,
                        "violated_op": op,
                        "violated_cut": cut,
                        "violation_amount": amount,
                        "safe_name": s_name,
                        "safe_config": s_cfg,
                        "safe_data_label": dl(s_cfg),
                        "safe_videos": _find_videos(s_name, logs_dir, src_dir),
                        "unsafe_name": u_name,
                        "unsafe_config": u_cfg,
                        "unsafe_data_label": dl(u_cfg),
                        "unsafe_infraction_check": infr_check,
                        "unsafe_conflict_flipped": _conflict_flip_info(u_cfg, flipped),
                        "unsafe_videos": _find_videos(u_name, logs_dir, src_dir),
                        "truly_unsafe_neighbor": truly_unsafe,
                    }
                )
                found = True
                break

            if not found:
                # fallback: search dataset.data rows (no name, no videos)
                for u_name, u_cfg in unsafe_from_data:
                    amount = _violates_only(path, pbounds, u_cfg, var, op, cut)
                    if amount is None:
                        continue
                    (s_name, s_cfg), tol_name = _pick_safe(u_cfg, var)
                    constraint_pairs.append(
                        {
                            "constraint": f"{var} {op} {cut}",
                            "tolerance_used": f"{tol_name} (dataset.data fallback)",
                            "violated_var": var,
                            "violated_op": op,
                            "violated_cut": cut,
                            "violation_amount": amount,
                            "safe_name": s_name,
                            "safe_config": s_cfg,
                            "safe_data_label": dl(s_cfg),
                            "safe_videos": _find_videos(s_name, logs_dir, src_dir),
                            "unsafe_name": None,
                            "unsafe_config": u_cfg,
                            "unsafe_data_label": False,
                            "unsafe_infraction_check": None,
                            "unsafe_conflict_flipped": _conflict_flip_info(u_cfg, flipped),
                            "unsafe_videos": [],
                            "truly_unsafe_neighbor": _find_truly_unsafe_neighbor(
                                u_cfg, all_configs, logs_dir, src_dir
                            ),
                        }
                    )
                    found = True
                    break

        if constraint_pairs:
            results.append(
                {
                    "path_str": path_str,
                    "path": list(path),
                    "constraint_pairs": constraint_pairs,
                }
            )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Find (safe, unsafe) config pairs near each True path boundary."
    )
    parser.add_argument(
        "--expt_dir",
        help="Path to the experiment directory",
        default="expts/expt_20260424_092024",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output JSON file (default: <expt_dir>/config_pairs.json)",
    )
    parser.add_argument(
        "--log",
        help="Path to stdout log file (e.g. stdout_logs/27.txt) to detect conflict-flipped labels",
    )
    args = parser.parse_args()

    groups = get_config_pairs(args.expt_dir, log_path=args.log)

    out_path = args.output or os.path.join(
        os.path.abspath(args.expt_dir), "config_pairs.json"
    )
    with open(out_path, "w") as f:
        json.dump(groups, f, indent=2)
    total_pairs = sum(len(g["constraint_pairs"]) for g in groups)
    print(
        f"Wrote {len(groups)} path group(s), {total_pairs} constraint pair(s) to {out_path}"
    )
