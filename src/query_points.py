import glob
import json
import os
import re
import argparse


def _collect_all_configs(dataset_log: dict) -> dict:
    """Return {config_name: (config, label)} from all iterations and both cex types."""
    configs = {}
    for iter_data in dataset_log.values():
        for key in ("safety_candidate_cex_configs", "maximality_candidate_cex_configs"):
            for config_name, (config, label) in iter_data.get(key, {}).items():
                configs[config_name] = (config, label)
    return configs


def _parse_constraints(constraint_strs: list[str]) -> list[tuple]:
    """Parse ['npc_speed>2.0', 'fog_density<=50'] into [(var, op, val), ...]."""
    result = []
    for s in constraint_strs:
        m = re.fullmatch(r"(\w+)\s*(<=|>=|<|>|==)\s*(-?[\d.]+)", s.strip())
        if not m:
            raise ValueError(
                f"Cannot parse constraint: {s!r}  (expected e.g. 'npc_speed>2.0')"
            )
        var, op, val = m.group(1), m.group(2), float(m.group(3))
        result.append((var, op, val))
    return result


def _satisfies(config: dict, constraints: list[tuple]) -> bool:
    ops = {
        "<=": float.__le__,
        ">=": float.__ge__,
        "<": float.__lt__,
        ">": float.__gt__,
        "==": float.__eq__,
    }
    return all(ops[op](float(config[var]), float(val)) for var, op, val in constraints)


def _find_videos(sim_folder: str, src_dir: str) -> list[str]:
    videos = sorted(glob.glob(os.path.join(sim_folder, "*_debug.mp4")))
    if not videos:
        videos = sorted(glob.glob(os.path.join(sim_folder, "recording.mp4")))
    return [os.path.relpath(v, src_dir) for v in videos]


def query_configs(expt_dir: str, constraint_strs: list[str]) -> list[dict]:
    """
    Return all configs from the experiment that satisfy the given constraints.
    Each result has: config_name, config, label, videos.
    """
    expt_dir = os.path.abspath(expt_dir)
    src_dir = os.path.dirname(os.path.abspath(__file__))

    with open(os.path.join(expt_dir, "dataset_log.json")) as f:
        dataset_log = json.load(f)

    all_configs = _collect_all_configs(dataset_log)
    constraints = _parse_constraints(constraint_strs)

    logs_dir = os.path.join(expt_dir, "logs")
    results = []

    for config_name, (config, label) in all_configs.items():
        if not _satisfies(config, constraints):
            continue

        sim_folder = os.path.join(logs_dir, f"simulation_{config_name}")
        videos = _find_videos(sim_folder, src_dir) if os.path.isdir(sim_folder) else []

        results.append(
            {
                "config_name": config_name,
                "config": config,
                "label": label,
                "videos": videos,
            }
        )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Query experiment configs by constraints and show labels and debug videos."
    )
    parser.add_argument("expt_dir", help="Path to the experiment directory")
    parser.add_argument(
        "constraints",
        nargs="+",
        metavar="CONSTRAINT",
        help="Constraints over config vars, e.g. 'npc_speed>2.0' 'fog_density<=50'",
    )
    args = parser.parse_args()

    results = query_configs(args.expt_dir, args.constraints)
    print(f"{len(results)} config(s) matched.\n")
    for entry in results:
        print(f"{entry['config_name']}")
        print(f"  label:  {entry['label']}")
        print(f"  config: {entry['config']}")
        for v in entry["videos"]:
            print(f"  video:  {v}")
        print()
