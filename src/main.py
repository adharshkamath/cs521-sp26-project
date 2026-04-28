import os
import json
from config_sampler import ConfigSampler
from config_tester import ConfigTester, test_configs_parallel
from dtree_learner import DTreeLearner
from dtree_tester import DTreeTester
from conflict_resolver import ConflictResolver
from parse_inputs import read_inputs
import numpy as np
import pandas as pd
import sys
import csv
from copy import deepcopy as copy
import datetime
import argparse

# set random seed for reproducibility
np.random.seed(42)
expt_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

SCENARIO_NUM_FILE_NAME_MAP = {"1": "24333", "2": "24333_left"}


class SafeScenarioParamRegion:
    def __init__(
        self,
        fixed_config: dict,
        config_space: dict,
        work_dir="dataset",
        num_seeds=1,
        seeds_path=None,
        dataset_path=None,
        num_maximality_cexs=5,
        num_safety_cexs=5,
        seed=42,
        scenario_type="Scenario4",
        model="latentTF",
        gen_and_test_seeds=False,
        max_workers=5,
        test_parameters=None,
        args=None,
    ):
        self.config_space = config_space
        self.fixed_config = fixed_config
        self.max_workers = max_workers
        self.config_sampler = ConfigSampler(
            config_space=ConfigSampler.CONFIG_VAR_BOUNDS,
            fixed_config=self.fixed_config,
            testing_scenario_params=test_parameters,
            seed=seed,
        )  # config_subspace becomes the default fog_density and npc_speed space if not specified
        # self.config_tester = ConfigTester()
        self.config_tester = test_configs_parallel
        self.num_seeds = num_seeds
        self.seeds_path = seeds_path
        self.dataset_path = dataset_path
        self.learner = DTreeLearner(
            base_features=list(self.config_sampler.config_subspace.keys())
        )
        self.tester = DTreeTester(config_sampler=self.config_sampler)
        self.model = model
        self.work_dir = work_dir
        self.search_log = {
            "args": vars(args),
        }
        self.search_log["args"]["config_subspace"] = self.config_sampler.config_subspace
        self.search_log["args"]["fixed_config"] = self.fixed_config

        self.num_maximality_cexs = num_maximality_cexs
        self.num_safety_cexs = num_safety_cexs
        if not os.path.exists(self.work_dir):
            os.makedirs(self.work_dir)
            os.makedirs(os.path.join(self.work_dir, "logs"))
        if not gen_and_test_seeds:
            untested_seeds, tested_seeds = read_inputs(
                self.config_space.keys(),
                self.num_seeds,
                dataset_path=self.dataset_path,
                seeds_path=self.seeds_path,
            )
            # if there is a dataset, those seeds have already been tested
            self.tested_seeds = tested_seeds
            self.untested_seeds = untested_seeds
            self.scenario_type = scenario_type
            if len(self.tested_seeds) > 0:
                print(f"Read {len(self.tested_seeds)} tested seeds from dataset.")
                with open(os.path.join(self.work_dir, "dataset.data"), "w") as f:
                    for config, label in self.tested_seeds:
                        line = ",".join(
                            [
                                str(config[var])
                                for var in self.config_sampler.config_subspace
                            ]
                            + ["true" if label else "false"]
                        )
                        f.write(line + "\n")

    def cleanup_carla_processes(self):
        """
        Kills all CARLA processes. Useful for cleaning up after tests.
        """
        if sys.platform == "win32":
            os.system("taskkill /im CarlaUE4.exe")
            os.system("taskkill /im CarlaUE4Editor.exe")
        else:
            os.system("pkill CarlaUE4")

    def label_seed_configs(self):
        seeds_to_run = self.untested_seeds or None

        if seeds_to_run is not None:
            # add waypoints and other fixed config to each seed
            input_seeds_ = []
            for config in seeds_to_run:
                suffixed_config = self.config_sampler.add_defaults_to_config(config)
                input_seeds_.append(suffixed_config)
            seeds_to_run = input_seeds_
        else:
            print(
                "No seed configurations provided. Please provide seed configurations through a dataset file or seed config files."
            )
            return 0

        configs = [
            (expt_timestamp + f"_{i}", seed) for i, seed in enumerate(seeds_to_run)
        ]
        self.search_log["seeds_run"] = configs

        positive_configs = []
        negative_configs = []

        results = self.config_tester(
            configs,
            expt_id=self.work_dir,
            max_workers=min(len(configs), self.max_workers),
            lb_version=2,
            model=self.model,
        )
        for result in results:
            config = self.config_sampler.format_from_dict(result[1])
            print(f"Result for config {config}: {'SUCCESS' if result[2] else 'FAIL'}")
            if result[2] == True:
                print(f"Configuration is safe: {result[0]}")
                positive_configs.append((result[1], True))
                self.search_log["seeds_run"][result[0]]["label"] = True
            elif result[2] == False:
                print(f"Configuration is unsafe: {result[0]}")
                negative_configs.append((result[1], False))
                self.search_log["seeds_run"][result[0]]["label"] = False
            else:
                print(f"Configuration did not yield an answer: {result[0]}")
                self.search_log["seeds_run"][result[0]]["label"] = None

        if len(positive_configs) == 0 and len(negative_configs) == 0:
            print("No seeds were successfully tested, exiting.")
            return -1

        # Save the dataset to file
        path = os.path.join(self.work_dir, "dataset.data")
        dataset = self.tested_seeds + positive_configs + negative_configs
        with open(path, "w") as f:
            for config in dataset:
                line = ",".join(
                    [str(config[0][key]) for key in ConfigSampler.CONFIG_VARS.keys()]
                    + ["true" if config[1] else "false"]
                )
                f.write(line + "\n")
        print(f"Dataset saved to {path}")
        dataset_path = os.path.join(self.work_dir, "dataset_log.json")
        with open(dataset_path, "w") as f:
            json.dump(self.search_log, f, indent=4)

    def learner_tester_loop(self, num_iterations=100):
        iters = 0
        stopping_criteria_met = False
        dataset_path = os.path.join(self.work_dir, "dataset")
        ignored_mcex_candidates = []
        ignored_max_cexs = []
        while iters < num_iterations and not stopping_criteria_met:
            self.search_log[iters] = {}
            print(f"Starting iteration {iters+1}/{num_iterations}")
            # Learn decision tree
            dtree = self.learner.learn_dtree_scikit(dataset_path)

            self.search_log[iters]["dtree"] = str(dtree)
            bounds = self.learner.get_bounds(dtree)

            list_copy = copy(ignored_mcex_candidates)
            for mcex_candidate in list_copy:
                # The configs in ignored_mcex_candidates were found to be outside
                # the dtree in the previous iteration
                if not self.learner.is_safe(bounds, mcex_candidate):
                    print(
                        f"Point {mcex_candidate} was outside the tree, and is now ignored. Avoiding adding it as a counterexample."
                    )
                    ignored_max_cexs.append(mcex_candidate)
                    ignored_mcex_candidates.remove(mcex_candidate)

            _safety_cexs = self.tester.get_safety_cex_simpl(
                bounds, num=self.num_safety_cexs, random=True
            )
            safety_cexs = [
                (cex, self.learner.in_dtree(dtree, cex)) for cex in _safety_cexs
            ]
            for cex, label in safety_cexs:
                if label == False:
                    print(
                        f"Safety counterexample candidate {cex} is outside the decision tree bounds: {bounds}"
                    )
                    raise ValueError

            _maximality_cexs = self.tester.get_m_cex(
                bounds,
                num=self.num_maximality_cexs,
                random=True,
                previous_m_cexs=ignored_max_cexs,
            )
            print(f"Bounds from decision tree: {bounds}")
            for cex in _maximality_cexs:
                print(f"Maximality cex from bounds: {cex}")
                in_bounds = self.learner.is_safe(bounds, cex)
                if in_bounds:
                    print(f"Counterexample {cex} is in bounds: {bounds}")
                else:
                    print(f"Counterexample {cex} is NOT in bounds: {bounds}")
            maximality_cexs = [
                (cex, self.learner.in_dtree(dtree, cex)) for cex in _maximality_cexs
            ]
            for cex, label in maximality_cexs:
                if label == False:
                    print(f"Adding {cex} as a potentially ignored mcex")
                    ignored_mcex_candidates.append(cex)

            print(f"Maximality counterexamples from bounds: {maximality_cexs}")
            # exit(0)
            self.search_log[iters]["dtree"] = str(dtree)
            cexs = []
            benign_cexs = []
            candidate_cexs = {
                "safety": safety_cexs,
                "maximality": maximality_cexs,
            }
            self.search_log[iters]["candidate_cexs"] = candidate_cexs
            print(
                f"Found {len(candidate_cexs['safety'])} safety and {len(candidate_cexs['maximality'])} maximality candidate counterexamples."
            )
            safety_config_ids = {
                expt_timestamp + f"_safety_{i}_iter_{iters}": cex
                for i, cex in enumerate(candidate_cexs["safety"])
            }
            maximality_config_ids = {
                expt_timestamp + f"_maximality_{i}_iter_{iters}": cex
                for i, cex in enumerate(candidate_cexs["maximality"])
            }
            self.search_log[iters]["safety_candidate_cex_configs"] = safety_config_ids
            self.search_log[iters][
                "maximality_candidate_cex_configs"
            ] = maximality_config_ids

            safety_cexs = [
                (id, self.config_sampler.add_defaults_to_config(cex[0]))
                for id, cex in safety_config_ids.items()
            ]
            maximality_cexs = [
                (id, self.config_sampler.add_defaults_to_config(cex[0]))
                for id, cex in maximality_config_ids.items()
            ]

            if len(maximality_cexs) > 0:
                maximality_results = self.config_tester(
                    maximality_cexs,
                    expt_id=self.work_dir,
                    max_workers=min(len(maximality_cexs), self.max_workers),
                    model=self.model,
                    lb_version=2,
                )
            else:
                maximality_results = []
            safety_results = self.config_tester(
                safety_cexs,
                expt_id=self.work_dir,
                max_workers=min(len(safety_cexs), self.max_workers),
                model=self.model,
                lb_version=2,
            )
            for idx, result in enumerate(safety_results):
                config = self.config_sampler.format_from_dict(result[1])
                print(
                    f"Result for safety candidate config {config}: {'SUCCESS' if result[2] else 'FAIL'}"
                )
                if result[2] == True:
                    print(f"Configuration is safe: {config}")
                    benign_cexs.append((config, True))
                elif result[2] == False:
                    print(f"Configuration is unsafe: {config}")
                    cexs.append((config, False))
                else:
                    print(f"Configuration did not yield an answer: {config}")

            for result in maximality_results:
                config = self.config_sampler.format_from_dict(result[1])
                print(
                    f"Result for maximality candidate config {config}: {'SUCCESS' if result[2] else 'FAIL'}"
                )
                if result[2] == True and maximality_config_ids[result[0]][1] == False:
                    print(f"Found safe config outside of decision tree: {config}")
                    cexs.append((config, True))
                elif result[2] == True and maximality_config_ids[result[0]][1] == True:
                    print(f"Config {config} is safe and in DT: {config}")
                    benign_cexs.append((config, True))
                elif result[2] == False and maximality_config_ids[result[0]][1] == True:
                    print(f"Config {result[0]} is unsafe but in DT: {config}")
                    print(f"Adding counterexample: {(config, False)}")
                    cexs.append((config, False))
                elif (
                    result[2] == False and maximality_config_ids[result[0]][1] == False
                ):
                    print(f"Config {result[0]} is unsafe and not in DT: {config}")
                    print(f"Adding benign counterexample: {(config, False)}")
                    benign_cexs.append((config, False))
                else:
                    print(
                        f"Unexpected case in maximality candidate testing for config {config}: {result}"
                    )

            if len(cexs) == 0:
                print("No counterexamples found, stopping.")
                stopping_criteria_met = True
            else:
                existing_configs = []
                new_configs = []
                print(
                    f"Adding {len(cexs) + len(benign_cexs)} counterexamples to dataset."
                )
                for cex in cexs + benign_cexs:
                    print(f"Counterexample to add: {cex}")
                    config = cex[0]
                    label = cex[1]
                    config_list = [
                        config[key] for key in self.config_sampler.config_subspace
                    ] + ["true" if label else "false"]
                    if config_list not in existing_configs:
                        new_configs.append(config_list)
                dataset_file = os.path.join(self.work_dir, "dataset.data")
                existing_configs = []
                with open(dataset_file, "r") as f:
                    for line in f:
                        values = line.strip().split(",")
                        config = []
                        for i, key in enumerate(self.config_sampler.config_subspace):
                            config.append(float(values[i]))
                        label = values[-1] == "true"
                        config.append("true" if label else "false")
                        existing_configs.append(config)
                print(
                    f"Dataset size before adding counterexamples: {len(existing_configs)}"
                )
                # convert dataframe to list of lists without key names
                dataset = existing_configs + new_configs
                conflict_resolver = ConflictResolver()
                resolved_dataset = conflict_resolver.resolve_conflicts(dataset)
                self.search_log[iters]["num_cexs_added"] = len(new_configs)

                with open(dataset_file, "w") as f:
                    for data_point in resolved_dataset:
                        line = (
                            ",".join(map(str, data_point[:-1])) + f",{data_point[-1]}\n"
                        )
                        f.write(line)
                print(f"Dataset updated with counterexamples at {dataset_path}.")
            # num iterations of teach-learn loop
            iters += 1
            with open(dataset_path + "_log.json", "w") as f:
                json.dump(self.search_log, f, indent=4)
        print("Learner-tester loop finished.")
        print(f"Final DTree saved to {dataset_path}.json")

    def generate_and_test_seeds(self):
        seeds = self.config_sampler.get_seeds(self.num_seeds)
        seeds = [
            {var: seed[i] for i, var in enumerate(self.config_sampler.config_subspace)}
            for seed in seeds
        ]
        seed_folder = os.path.join(self.work_dir, "seeds")
        if not os.path.exists(seed_folder):
            os.makedirs(seed_folder)
        with open(os.path.join(seed_folder, "seeds.data"), "w") as f:
            for seed in seeds:
                line = ",".join(
                    str(seed[var]) for var in self.config_sampler.config_subspace
                )
                f.write(line + "\n")
        print(f"Seed configurations saved to {os.path.join(seed_folder, 'seeds.data')}")
        # add waypoints and other fixed config to each seed
        input_seeds = []
        for config in seeds:
            suffixed_config = self.config_sampler.add_defaults_to_config(config)
            input_seeds.append(suffixed_config)

        seed_results = {}
        # iterate over 5 at a time and test in parallel
        for i in range(0, len(input_seeds), 10):
            batch_seeds = input_seeds[i : i + 10]
            results = self.config_tester(
                [(str(i + j), seed) for j, seed in enumerate(batch_seeds)],
                expt_id=self.work_dir,
                max_workers=min(len(batch_seeds), self.max_workers),
                lb_version=2,
                model=self.model,
            )
            for result in results:
                config = self.config_sampler.format_from_dict(result[1])
                print(
                    f"Result for config {config}: {'SUCCESS' if result[2] else 'FAIL'}"
                )
                seed_results[result[0]] = (config, result[2])

        with open(os.path.join(seed_folder, "seeds_results.data"), "w") as f:
            for idx, (config, result) in seed_results.items():
                line = ",".join(
                    [str(config[var]) for var in self.config_sampler.config_subspace]
                    + ["true" if result else "false"]
                )
                f.write(line + "\n")
        print(
            f"Seed configuration results saved to {os.path.join(seed_folder, 'seeds_results.data')}"
        )


def parse_args(args):
    parser = argparse.ArgumentParser(
        description="Run SOCFinder with specified parameters."
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Number of iterations for the learner-tester loop.",
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=42,
        help="Random seed for sampling configurations.",
    )
    parser.add_argument(
        "--num-seed-configs",
        type=int,
        default=10,
        help="Number of seed configurations to start with.",
    )
    parser.add_argument(
        "--num-maximality-cexs",
        type=int,
        default=5,
        help="Number of samples to draw each time.",
    )
    parser.add_argument(
        "--num-safety-cexs",
        type=int,
        default=5,
        help="Number of samples to draw each time.",
    )
    parser.add_argument(
        "--seeds-path",
        type=str,
        default="new_seeds",
        help="Path to input seed files.",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to input dataset file.",
    )
    parser.add_argument(
        "--expt-dir",
        type=str,
        default=None,
        help="Directory to store experiment data.",
    )
    parser.add_argument(
        "--scenario-number",
        type=str,
        default="1",
        help="Scenario number 3, 4, 37, 51",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="latentTF",
        help="Model to use for driving (e.g., latentTF, transfuser, etc.).",
    )
    parser.add_argument(
        "--gen-seeds-and-test",
        action="store_true",
        help="Whether to only generate seed configurations, test them, and exit.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=5,
        help="Maximum number of parallel workers to use for testing configurations.",
    )
    parser.add_argument(
        "--reset-carla",
        action="store_true",
        help="Whether to kill all CARLA processes before starting.",
    )
    parser.add_argument(
        "--test-parameters",
        nargs="+",
        help="List of config parameters to vary in testing (the rest will be fixed to safe values).",
    )

    return parser.parse_args(args[1:])


if __name__ == "__main__":
    args = parse_args(sys.argv)

    default_data_dir = "expts/expt_" + expt_timestamp
    args.expt_dir = args.expt_dir or default_data_dir
    scenario_type = SCENARIO_NUM_FILE_NAME_MAP.get(args.scenario_number, "default")
    fixed_config_path = "fixed_configs/fixed_config_" + scenario_type + ".json"
    fixed_config = None
    with open(fixed_config_path, "r") as f:
        fixed_config = json.load(f)
    runner = SafeScenarioParamRegion(
        config_space=ConfigSampler.CONFIG_VARS,
        work_dir=args.expt_dir,
        dataset_path=args.dataset_path,
        seeds_path=args.seeds_path,
        num_maximality_cexs=args.num_maximality_cexs,
        num_safety_cexs=args.num_safety_cexs,
        seed=args.sampling_seed,
        fixed_config=fixed_config,
        scenario_type=scenario_type,
        num_seeds=args.num_seed_configs,
        gen_and_test_seeds=args.gen_seeds_and_test,
        max_workers=args.max_workers,
        model=args.model,
        test_parameters=args.test_parameters,
        args=args,
    )
    if args.reset_carla:
        runner.cleanup_carla_processes()
    try:
        if args.gen_seeds_and_test:
            runner.generate_and_test_seeds()
            print("Finished generating and testing seed configurations, exiting.")
            sys.exit(0)
        val = runner.label_seed_configs()
        if val == -1:
            print("No valid seed configurations, exiting.")
            sys.exit(0)
        runner.learner_tester_loop(num_iterations=args.iterations)
    except KeyboardInterrupt:
        with open(os.path.join(args.dataset_path, "partial_search_log.json"), "w") as f:
            json.dump(runner.search_log, f, indent=4)
        print("Interrupted by user, exiting.")
