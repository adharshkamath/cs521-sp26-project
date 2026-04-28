import ast
import glob
import json
import os
import argparse


def _trace_path(node, config) -> list[str]:
    """Traverse the dict-based dtree following config values; return the list of branch conditions taken."""
    if node["children"] is None:
        label = "T" if node["classification"] else "F"
        return [f"-> {label}"]
    var, cut = node["attribute"], node["cut"]
    if config[var] <= cut:
        step = f"{var} <= {cut}"
        return [step] + _trace_path(node["children"][0], config)
    else:
        step = f"{var} > {cut}"
        return [step] + _trace_path(node["children"][1], config)


def dtree_path_str(dtree, config) -> str:
    return " | ".join(_trace_path(dtree, config))


def get_maximality_info(expt_dir: str) -> list[dict]:
    """
    For each maximality cex in the last iteration, return:
      - config_name
      - config values
      - dtree path string
      - debug video paths
    """
    dataset_log_path = os.path.join(expt_dir, "dataset_log.json")
    with open(dataset_log_path) as f:
        dataset_log = json.load(f)

    last_iter = str(max(dataset_log.keys(), key=int))
    iter_data = dataset_log[last_iter]
    dtree = ast.literal_eval(iter_data["dtree"])
    maximality_configs = iter_data.get("maximality_candidate_cex_configs", {})

    logs_dir = os.path.join(expt_dir, "logs")
    print(f"Looking for debug videos in {logs_dir} for maximality configs...")
    results = []

    for config_name, (config, label) in maximality_configs.items():
        path_str = dtree_path_str(dtree, config)

        sim_folder = os.path.join(logs_dir, f"simulation_{config_name}")
        debug_videos = []
        if os.path.isdir(sim_folder):
            debug_videos = sorted(glob.glob(os.path.join(sim_folder, "*_debug.mp4")))
            debug_videos = [os.path.relpath(v, os.getcwd()) for v in debug_videos]
            if not debug_videos:
                debug_videos = sorted(
                    glob.glob(os.path.join(sim_folder, "recording.mp4"))
                )

        results.append(
            {
                "config_name": config_name,
                "config": config,
                "label": label,
                "dtree_path": path_str,
                "videos": debug_videos,
            }
        )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Print dtree paths and debug video paths for maximality configs from the last iteration."
    )
    parser.add_argument(
        "expt_dir", help="Path to the experiment directory containing dataset_log.json"
    )
    args = parser.parse_args()

    for entry in get_maximality_info(args.expt_dir):
        print(f"\n{entry['config_name']}")
        print(f"  config:     {entry['config']}")
        print(f"  dtree path: {entry['dtree_path']}")
        print(f"  label:      {entry['label']}")
        for v in entry["videos"]:
            print(f"  video:      {v}")
