import numpy as np
from copy import deepcopy as copy
from scipy.stats.qmc import LatinHypercube, scale, discrepancy


class ConfigSampler:
    CONFIG_VARS = {
        "fog_density": (0.0, 100.0),
        "cloudiness": (0.0, 100.0),
        "sun_altitude_angle": (-90.0, 90.0),
        "sun_azimuth_angle": (0.0, 360.0),
        "precipitation": (0.0, 100.0),
        "npc_speed": (1.5, 10.0),
    }

    CONFIG_VAR_SAFE_REGIONS = {
        "fog_density": (0.0, 20.0),
        "cloudiness": (0.0, 20.0),
        "sun_altitude_angle": (30.0, 60.0),
        "sun_azimuth_angle": (0.0, 60.0),
        "precipitation": (0.0, 20.0),
        "npc_speed": (4.5, 10.0),
    }

    CONFIG_VAR_BOUNDS = {
        "cloudiness": (0.0, 100.0),
        "precipitation": (0.0, 100.0),
        "precipitation_deposits": (0.0, 100.0),
        "wind_intensity": (0.0, 100.0),
        "sun_azimuth_angle": (0.0, 360.0),
        "sun_altitude_angle": (-90.0, 90.0),
        "fog_density": (0.0, 100.0),
        "wetness": (0.0, 100.0),
        "dust_storm": (0.0, 100.0),
        "npc_speed": (0.0, 10.0),
        "npc_min_starting_distance": (12.0, 19.0),
    }

    def __init__(
        self,
        config_space: dict = None,
        config_subspace_vars: list = None,
        testing_scenario_params: list = None,
        fixed_config: dict = None,
        seed: int = 42,
    ):
        self.config_space = (
            config_space if config_space is not None else self.CONFIG_VAR_BOUNDS
        )
        self.config_subspace = (
            {k: config_space[k] for k in config_subspace_vars}
            if config_subspace_vars is not None
            else self.CONFIG_VARS
        )
        if testing_scenario_params is not None:
            safe_config_vars = set(self.config_subspace.keys()) - set(
                testing_scenario_params
            )
            for var in safe_config_vars:
                self.config_subspace[var] = self.CONFIG_VAR_SAFE_REGIONS[var]

        self.fixed_config = fixed_config if fixed_config is not None else {}

        self.rng = np.random.default_rng(seed=seed).uniform
        self.lhs_sampler = LatinHypercube(d=len(self.config_subspace), seed=seed)

    def format_to_dict(self, config_dict):
        formatted_config = {
            "scenarios": {"parameters": {"other_actor": {}}},
            "weather": {},
        }
        for var in self.config_subspace:
            if var == "npc_speed":
                formatted_config["scenarios"]["parameters"]["other_actor"]["speed"] = (
                    config_dict[var]
                )
            else:
                formatted_config["weather"][var] = config_dict[var]
        return formatted_config

    def format_from_dict(self, config_dict):
        formatted_config = {}
        for var in self.config_subspace:
            if var == "npc_speed":
                formatted_config[var] = config_dict["scenarios"]["parameters"][
                    "other_actor"
                ]["speed"]
            else:
                formatted_config[var] = config_dict["weather"][var]
        return formatted_config

    def get_seeds(self, n, prec: list = None):
        if prec is None:
            prec = [None] * len(self.config_subspace)
            speed_idx = list(self.config_subspace.keys()).index("npc_speed")
            prec[speed_idx] = (
                1  # npc_speed is the only one that needs to be rounded to 1 decimal place
            )
        sample = self.lhs_sampler.random(n=n)
        lower = [self.config_subspace[var][0] for var in self.config_subspace]
        upper = [self.config_subspace[var][1] for var in self.config_subspace]
        configs = scale(sample, lower, upper)
        rounded_configs = []
        for config in configs:
            print(f"Original config: {config}")
            rounded_config = [
                round(config[i], prec[i]) for i in range(len(config))
            ]  # round to 1 decimal place
            rounded_configs.append(rounded_config)
        return rounded_configs

    def get_lh_samples(self, bounds, n, prec: list = None):
        if prec is None:
            prec = [None] * len(bounds)
            if "npc_speed" in bounds:
                idx = list(bounds.keys()).index("npc_speed")
                prec[idx] = 1
        sample = 1 - self.lhs_sampler.random(n=n)
        lower = [bounds[var][0] for var in bounds]
        upper = [bounds[var][1] for var in bounds]
        configs = scale(sample, lower, upper)
        rounded_configs = []
        for config in configs:
            rounded_config = [
                float(round(config[i], prec[i])) for i in range(len(config))
            ]  # round to 1 decimal place
            # now ensure that the rounded config is within bounds (this is necessary because of rounding)
            for i, var in enumerate(bounds):
                if rounded_config[i] <= bounds[var][0]:
                    if bounds[var][0] == bounds[var][1]:
                        rounded_config[i] = bounds[var][0]
                    else:
                        rounded_config[i] = bounds[var][0] + (
                            1.0 if prec[i] is None else 10 ** (-prec[i])
                        )
                elif rounded_config[i] > bounds[var][1]:
                    rounded_config[i] = bounds[var][1]
            rounded_configs.append(rounded_config)
        return rounded_configs

    def get_random_samples(self, bounds, n, prec: list = None):
        if prec is None:
            prec = [None] * len(bounds)
            if "npc_speed" in bounds:
                idx = list(bounds.keys()).index("npc_speed")
                prec[idx] = 1
        configs = []
        for _ in range(n):
            config = []
            for i, var in enumerate(bounds):
                low, high = bounds[var]
                sample = self.uniform_sample(low, high, precision=prec[i])
                if sample <= low:
                    if low == high:
                        sample = low
                    else:
                        sample = low + (1.0 if prec[i] is None else 10 ** (-prec[i]))
                elif sample > high:
                    sample = high
                config.append(sample)
            configs.append(config)
        return configs

    def uniform_sample(self, low, high, precision=None):
        # rounded uniform
        assert (
            low <= high
        ), f"Lower bound {low} must be less than or equal to upper bound {high}"
        if low == high:
            return low
        scaled_sample = low + (high - low) * (1 - self.rng(0, 1))
        # print(f"Uniform sample before rounding: {scaled_sample} from bounds ({low}, {high})")
        return round(scaled_sample, precision)

    def add_defaults_to_config(self, config: dict, fixed_config: dict = None):
        """
        Adds default values to a configuration dictionary if certain keys are missing.

        Args:
            config (dict): Configuration dictionary.
        Returns:
            dict: Configuration dictionary with defaults added.
        """
        if fixed_config is None:
            # base case: use the fixed config from the instance
            config = self.format_to_dict(config)
            fixed_config = self.fixed_config

        new_config = copy(config)
        # do a recursive diff between the fixed config and the new config
        for key, value in fixed_config.items():
            if key not in new_config:
                new_config[key] = value
            elif isinstance(value, dict) and isinstance(new_config[key], dict):
                new_config[key] = self.add_defaults_to_config(
                    {**value, **new_config[key]}, fixed_config=value
                )
        return new_config


if __name__ == "__main__":
    # Example configuration
    sampler = ConfigSampler()
    seeds = sampler.get_seeds(100)
    with open("seeds.csv", "w") as f:
        f.write(",".join(sampler.config_subspace.keys()) + "\n")
        for seed in seeds:
            f.write(",".join(str(s) for s in seed) + "\n")

    # sampler = ConfigSampler(
    #     config_space={
    #         "cloudiness": (0, 100),
    #         "precipitation": (0, 100),
    #         "precipitation_deposits": (0, 100),
    #         "wind_intensity": (0, 100),
    #         "sun_azimuth_angle": (0, 360),
    #         "sun_altitude_angle": (0, 90),
    #         "fog_density": (0, 100),
    #         "wetness": (0, 100),
    #         "dust_storm": (0, 100),
    #         "npc_speed": (0.0, 5.0),
    #         "npc_min_starting_distance": (5.0, 10.0),
    #     },
    #     fixed_config={
    #         "waypoints": [
    #             {
    #                 "x": 154.060257,
    #                 "y": 16.197557,
    #                 "z": 0.0,
    #                 "pitch": 0.0,
    #                 "roll": 0.0,
    #                 "yaw": 90.069595,
    #             },
    #             {
    #                 "x": 114.989754,
    #                 "y": 55.497005,
    #                 "z": 0.0,
    #                 "pitch": 0.0,
    #                 "roll": 0.0,
    #                 "yaw": 179.993011,
    #             },
    #         ]
    #     },
    # )
    # config = sampler.sample_config_from_subspace()
    # print("Sampled configuration:")
    # print(config)
