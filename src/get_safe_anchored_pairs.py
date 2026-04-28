"""
Like get_config_pairs.py but anchored on safe configs:
for each safe config in a True path, for each constraint in that path,
find an unsafe config that violates only that constraint (within DELTA, with fallback).
"""
import ast
import contextlib
import glob
import io
import json
import os
import argparse

from config_sampler import ConfigSampler
from conflict_resolver import ConflictResolver
from dtree_learner import DTreeLearner
from dtree_tester import CONFIG_EPSILONS


DELTA = ConflictResolver.CONFLICT_BUCKET

_TOLERANCES = [
    ("DELTA",         {v: DELTA[v]                             for v in DELTA}),
    # ("DELTA+EPSILON", {v: DELTA[v] + CONFIG_EPSILONS.get(v, 0) for v in DELTA}),
    # ("2xDELTA",       {v: 2 * DELTA[v]                         for v in DELTA}),
]

sampler = ConfigSampler()
learner = DTreeLearner(base_features=list(sampler.config_subspace.keys()))


def _get_path_bounds(path):
    pbounds = {v: list(sampler.config_subspace[v]) for v in sampler.config_subspace}
    for var, op, cut in path:
        if op == "<=":
            pbounds[var][1] = min(pbounds[var][1], cut)
        else:
            pbounds[var][0] = max(pbounds[var][0], cut)
    return pbounds


def _in_path(path, config):
    return all(
        (config[var] <= cut if op == "<=" else config[var] > cut)
        for var, op, cut in path
    )


def _violates_only(path, pbounds, config, target_var, target_op, target_cut):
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
        for v in path_vars if v != target_var
    )
    return round(amount, 4) if other_ok else None


def _close_except(safe_cfg, unsafe_cfg, target_var, tolerance):
    return all(
        abs(safe_cfg[v] - unsafe_cfg[v]) <= tolerance[v]
        for v in safe_cfg
        if v != target_var and v in tolerance
    )


def _find_videos(config_name, logs_dir, src_dir):
    sim_folder = os.path.join(logs_dir, f"simulation_{config_name}")
    if not os.path.isdir(sim_folder):
        return []
    videos = sorted(glob.glob(os.path.join(sim_folder, "*_debug.mp4")))
    if not videos:
        videos = sorted(glob.glob(os.path.join(sim_folder, "recording.mp4")))
    return [os.path.relpath(v, src_dir) for v in videos]


def get_safe_anchored_pairs(expt_dir):
    """
    For each safe config in each True path, for each path constraint,
    find the closest unsafe config that violates only that constraint.

    Returns a list of path groups, each with:
      - path_str, path
      - safe_anchored: one entry per safe config, each with constraint_pairs
    """
    expt_dir = os.path.abspath(expt_dir)
    src_dir = os.path.dirname(os.path.abspath(__file__))
    logs_dir = os.path.join(expt_dir, "logs")

    with open(os.path.join(expt_dir, "dataset_log.json")) as f:
        dataset_log = json.load(f)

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
        (n, c) for n, (c, l) in all_configs.items()
        if l and any(_in_path(path, c) for path in true_paths)
    ]
    unsafe_named = [
        (n, c) for n, (c, l) in all_configs.items()
        if not l and not any(_in_path(path, c) for path in true_paths)
    ]

    results = []

    for path, label in bounds.items():
        if not label:
            continue

        pbounds = _get_path_bounds(path)
        path_str = " AND ".join(f"{v} {op} {cut}" for v, op, cut in path)
        safe_in_path = [(n, c) for n, c in safe_named if _in_path(path, c)]
        if not safe_in_path:
            continue

        safe_anchored = []
        for s_name, s_cfg in safe_in_path:
            constraint_pairs = []
            for var, op, cut in path:
                found = False
                for tol_name, tol in _TOLERANCES:
                    if found:
                        break
                    for u_name, u_cfg in unsafe_named:
                        amount = _violates_only(path, pbounds, u_cfg, var, op, cut)
                        if amount is None:
                            continue
                        if not _close_except(s_cfg, u_cfg, var, tol):
                            continue
                        constraint_pairs.append({
                            "constraint":       f"{var} {op} {cut}",
                            "tolerance_used":   tol_name,
                            "violated_var":     var,
                            "violated_op":      op,
                            "violated_cut":     cut,
                            "violation_amount": amount,
                            "unsafe_name":      u_name,
                            "unsafe_config":    u_cfg,
                            "unsafe_videos":    _find_videos(u_name, logs_dir, src_dir),
                        })
                        found = True
                        break

            if constraint_pairs:
                safe_anchored.append({
                    "safe_name":        s_name,
                    "safe_config":      s_cfg,
                    "safe_videos":      _find_videos(s_name, logs_dir, src_dir),
                    "constraint_pairs": constraint_pairs,
                })

        if safe_anchored:
            results.append({
                "path_str":      path_str,
                "path":          list(path),
                "safe_anchored": safe_anchored,
            })
        else:
            print(f"WARNING: no unsafe pairs found for any safe config in path [{path_str}]")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="For each safe config in each True path, find unsafe configs near each boundary."
    )
    parser.add_argument("expt_dir", help="Path to the experiment directory")
    parser.add_argument("-o", "--output", help="Output JSON file (default: <expt_dir>/safe_anchored_pairs.json)")
    args = parser.parse_args()

    groups = get_safe_anchored_pairs(args.expt_dir)

    out_path = args.output or os.path.join(os.path.abspath(args.expt_dir), "safe_anchored_pairs.json")
    with open(out_path, "w") as f:
        json.dump(groups, f, indent=2)
    total = sum(len(sa["constraint_pairs"]) for g in groups for sa in g["safe_anchored"])
    print(f"Wrote {len(groups)} path group(s), {total} constraint pair(s) to {out_path}")
