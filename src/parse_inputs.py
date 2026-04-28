import os
import json
import time
import tempfile


def read_seeds(config_vars, path):
    seed_files = []
    for file in os.listdir(path):
        if file.endswith(".data"):
            file_path = os.path.join(path, file)
            seed_files.append(file_path)
    seeds = []
    for path in seed_files:
        with open(path, "r") as f:
            for line in f:
                values = line.strip().split(",")
                if len(values) != len(config_vars):
                    raise ValueError(
                        f"Expected {len(config_vars)} values in seed file, got {len(values)} in line: {line.strip()}"
                    )
                config = {}
                for i, key in enumerate(config_vars):
                    config[key] = float(values[i])
                seeds.append(config)
    return seeds


def read_dataset(config_vars, path):
    if not path.endswith(".data"):
        raise ValueError(f"Expected dataset path to have extension '.data'")
    dataset = []
    with open(path, "r") as f:
        for line in f:
            values = line.strip().split(",")
            config = {}
            for i, key in enumerate(config_vars):
                config[key] = float(values[i])
            label = values[-1] == "true"
            dataset.append((config, label))
    return dataset


def read_inputs(config_vars, num_seeds, dataset_path=None, seeds_path=None):
    seeds = []
    dataset = []
    # read as many dataset points as possible
    if dataset_path:
        dataset = read_dataset(config_vars, dataset_path)
    if len(dataset) >= num_seeds:
        return seeds, dataset
    # read seed configs to fill up remaining slots
    if seeds_path:
        seeds = read_seeds(config_vars, seeds_path)
    return seeds, dataset
