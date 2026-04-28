import numpy as np
import json
from math import floor
from config_sampler import ConfigSampler


def scale(value, old_min, old_max, new_min=0.0, new_max=1.0):
    """
    Scale a value from an old range to a new range.
    """
    if old_max == old_min:
        return new_min  # Avoid division by zero; arbitrary choice since all values are the same
    return ((value - old_min) / (old_max - old_min)) * (new_max - new_min) + new_min


def mostly_similar(lst1, lst2, similar_fn, threshold=0.5):
    """
    Check if two lists are mostly similar (at least threshold% of elements are similar).
    """
    if len(lst1) != len(lst2):
        raise ValueError("Lists must be of the same length")
    similar_count = sum(similar_fn(a, b) for a, b in zip(lst1, lst2))
    return (similar_count / len(lst1)) >= threshold


class ConflictResolver:

    CONFLICT_BUCKET = {
        "fog_density": 20.0,  # 5 bins
        "npc_speed": 1.0,  # 20 bins
        "cloudiness": 20.0,  # 5 bins
        "sun_altitude_angle": 20.0,  # 9 bins
        "precipitation": 20.0,  # 5 bins
        "sun_azimuth_angle": 30.0,  # 12 bins
        # "precipitation_deposits": 5.0,
        # "dust_storm": 5.0,
        # "wind_intensity": 2.0,
        # "wetness": 2.0,
    }

    def __init__(self, similar=None):
        self.similar = (
            similar
            if similar is not None
            else lambda x, y, bucket: floor(x / bucket) == floor(y / bucket)
        )

    def check_conflict(self, dp1, dp2):
        """
        Check if two data points are in conflict
        (i.e. they are very close to each other but have different labels).
        """
        similar = all(
            self.similar(a, b, self.CONFLICT_BUCKET[var])
            for a, b, var in zip(dp1[:-1], dp2[:-1], ConfigSampler.CONFIG_VARS)
        )
        return similar and (dp1[-1] != dp2[-1])

    def resolve_conflicts(self, dataset):
        """
        Resolve conflicts in the dataset.
        Flips the label of positive points
        that are "too close" to any negative point.
        """
        resolved_dataset = []
        for data_point in dataset:
            if data_point[-1] == "true":
                causer = next(
                    (other for other in dataset if self.check_conflict(data_point, other)),
                    None,
                )
                if causer is not None:
                    print(
                        f"Conflict detected for {data_point}, caused by {causer}, flipping label to false"
                    )
                    resolved_dataset.append([*data_point[:-1], "false"])
                else:
                    resolved_dataset.append(data_point)
            else:
                resolved_dataset.append(data_point)
        return resolved_dataset

    def get_similar_points(self, dataset):
        """
        Get pairs of points that are similar.
        """
        similar_pairs = []
        for i in range(len(dataset)):
            for j in range(i + 1, len(dataset)):
                if all(
                    self.similar(a, b, self.CONFLICT_BUCKET[var])
                    for a, b, var in zip(
                        dataset[i][:-1], dataset[j][:-1], ConfigSampler.CONFIG_VARS
                    )
                ):
                    similar_pairs.append((dataset[i], dataset[j]))
        return similar_pairs


if __name__ == "__main__":
    with open("expts/expt_20260322_025620/seeds/seeds_results.data", "r") as f:
        dataset = [line.strip().split(",") for line in f.readlines()]
        dataset = [
            [float(x) if i < len(line) - 1 else x for i, x in enumerate(line)]
            for line in dataset
        ]
    resolver = ConflictResolver()
    resolved_dataset = resolver.resolve_conflicts(dataset)
    with open("expts/expt_20260322_025620/seeds/resolved_seeds_results.data", "w") as f:
        for data_point in resolved_dataset:
            f.write(",".join(str(x) for x in data_point) + "\n")
