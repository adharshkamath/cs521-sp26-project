"""
Third-order AV safety monitor evaluation (Appendix A / Section 4 TODO).

Questions answered at each order (using tree_3 as the safety oracle):
  0-order: SafetyOracle(ground_truth) -> {safe, unsafe}
  1-order: Given sensor measurements, what is P(safe | measured)?
  2-order: For a given true ground truth, what is P(monitor falsely says safe)?
  3-order: Over a distribution of possible ground truths, what is
           E[P(monitor falsely says safe) | true ground truth is unsafe]?
           i.e. the false-safe rate integrated over the operational domain.

Program structure (Snippets 1-2 from the proposal, extended to 3rd order):

    outer = infer {
        true_gt ~ GroundTruthPrior()            # sample a scenario
        observe: SafetyOracle(true_gt) == False  # condition on unsafe (weight = 0 or -inf)

        middle = infer {
            measured ~ SensingModel(true_gt)     # sample a noisy observation

            inner = infer {
                gt ~ GroundTruthPrior()
                observe measured ~ SensingModel(gt)   # likelihood weight
                return SafetyOracle(gt)               # in {0, 1}
            }
            return E[inner] > threshold              # monitor's decision
        }
        return E[middle]                             # P(monitor says safe | true_gt)
    }
    false_safe_rate = E[outer]

Heatmap: sweep sigma_precipitation x sigma_npc_speed — the two features that
tree_3 uses — for two different sensor noise base configurations.
"""

import json
import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np

from src.config_sampler import ConfigSampler
from src.ppl import language
from src.ppl.summary_statistics import Expectation

# ---------------------------------------------------------------------------
# Feature space from ConfigSampler
# ---------------------------------------------------------------------------

FEATURES = list(ConfigSampler.CONFIG_VARS.keys())
BOUNDS = ConfigSampler.CONFIG_VARS  # {feature: (lo, hi)}


# ---------------------------------------------------------------------------
# Safety oracle
# ---------------------------------------------------------------------------

def load_tree(path):
    with open(path) as f:
        return json.load(f)


def safety_oracle(node, config):
    """Traverse the decision tree. Returns True = safe, False = unsafe."""
    while node.get("children") is not None:
        node = node["children"][0 if config[node["attribute"]] < node["cut"] else 1]
    return bool(node["classification"])


# ---------------------------------------------------------------------------
# PPL components
# ---------------------------------------------------------------------------

class UniformGroundTruthPrior(language.SamplingProgram):
    """
    Uniform prior over the full CONFIG_VARS operational domain.
    Used as the inner-level prior over ground truths (1st-order inference).
    contingency_variables is ignored (prior doesn't depend on outer variables).
    """

    _log_vol = -sum(math.log(hi - lo) for lo, hi in BOUNDS.values())

    def sample_batch(self, contingency_variables, num_samples):
        return [
            {f: np.random.uniform(lo, hi) for f, (lo, hi) in BOUNDS.items()}
            for _ in range(num_samples)
        ]

    def get_log_density_batch(self, values, contingency_variables):
        return [
            self._log_vol
            if all(BOUNDS[f][0] <= v[f] <= BOUNDS[f][1] for f in FEATURES)
            else float("-inf")
            for v in values
        ]


# Unsafe subspace for tree_3: precipitation >= 65 AND npc_speed < 2.9.
# Sampling directly from this region avoids the ~5.8% hit rate of a uniform
# prior, which would require O(1000) outer samples to reliably get finite weights.
_UNSAFE_BOUNDS = {
    **BOUNDS,
    "precipitation": (65.0, 100.0),
    "npc_speed":     (ConfigSampler.CONFIG_VARS["npc_speed"][0], 2.9),
}


class Tree3UnsafeRegionSampler(language.SamplingProgram):
    """
    Samples uniformly from the unsafe region of tree_3.
    Used as the outer-level (3rd-order) sampler so every outer sample is unsafe,
    directly computing E[P(monitor says safe | unsafe true_gt)].
    """

    _log_vol = -sum(math.log(hi - lo) for lo, hi in _UNSAFE_BOUNDS.values())

    def sample_batch(self, contingency_variables, num_samples):
        return [
            {f: np.random.uniform(lo, hi) for f, (lo, hi) in _UNSAFE_BOUNDS.items()}
            for _ in range(num_samples)
        ]

    def get_log_density_batch(self, values, contingency_variables):
        return [
            self._log_vol
            if all(_UNSAFE_BOUNDS[f][0] <= v[f] <= _UNSAFE_BOUNDS[f][1] for f in FEATURES)
            else float("-inf")
            for v in values
        ]


class MeasurementSampler(language.SamplingProgram):
    """
    Middle-level sampling: measured ~ N(true_gt, sigma^2) per feature.
    contingency_variables = true_gt dict (set by middle program's run_inference call).
    """

    def __init__(self, noise_stds):
        self.noise_stds = noise_stds

    def sample_batch(self, contingency_variables, num_samples):
        true_gt = contingency_variables
        return [
            {f: true_gt[f] + np.random.normal(0.0, self.noise_stds[f]) for f in FEATURES}
            for _ in range(num_samples)
        ]

    def get_log_density_batch(self, values, contingency_variables):
        true_gt = contingency_variables
        return [
            sum(
                -0.5 * ((v[f] - true_gt[f]) / self.noise_stds[f]) ** 2
                - math.log(self.noise_stds[f])
                - 0.5 * math.log(2 * math.pi)
                for f in FEATURES
            )
            for v in values
        ]


class InnerForwardProgram(language.WeightingForwardProgram):
    """
    1st-order forward program:
      sample_batch       = sampled ground truths from UniformGroundTruthPrior
      contingency_variables = measured feature values
      forward            = SafetyOracle(gt) in {0.0, 1.0}
      log_weight         = log P(measured | gt)  [Gaussian likelihood per feature]
    """

    def __init__(self, tree, noise_stds):
        self.tree = tree
        self.noise_stds = noise_stds

    def execute_forward_batch(self, sample_batch):
        return [1.0 if safety_oracle(self.tree, gt) else 0.0 for gt in sample_batch]

    def execute_log_weight_batch(self, sample_batch, contingency_variables):
        measured = contingency_variables
        log_w = np.zeros(len(sample_batch))
        for i, gt in enumerate(sample_batch):
            for f in FEATURES:
                sigma = self.noise_stds[f]
                log_w[i] -= 0.5 * ((measured[f] - gt[f]) / sigma) ** 2
        return log_w


class MiddleForwardProgram(language.WeightingForwardProgram):
    """
    2nd-order forward program:
      sample_batch       = sampled measurements from MeasurementSampler
      contingency_variables = true_gt (not used here; already baked into samples)
      forward            = 1.0 if E[inner_dist] > threshold else 0.0
      log_weight         = 0  (no additional observations at this level)
    """

    def __init__(self, inner_program, threshold=0.5):
        self.inner_program = inner_program
        self.threshold = threshold

    def execute_forward_batch(self, sample_batch):
        results = []
        for measured in sample_batch:
            inner_dist = self.inner_program.run_inference(measured)
            p_safe = Expectation().compute(inner_dist.dataset)
            results.append(1.0 if p_safe > self.threshold else 0.0)
        return results

    def execute_log_weight_batch(self, sample_batch, contingency_variables):
        return np.zeros(len(sample_batch))


class OuterForwardProgram(language.WeightingForwardProgram):
    """
    3rd-order forward program:
      sample_batch  = true ground truths from Tree3UnsafeRegionSampler (always unsafe)
      forward       = E[middle_dist] = P(monitor says safe | true_gt)
      log_weight    = 0  (all samples are already unsafe by construction)
    """

    def __init__(self, middle_program):
        self.middle_program = middle_program

    def execute_forward_batch(self, sample_batch):
        results = []
        for true_gt in sample_batch:
            middle_dist = self.middle_program.run_inference(true_gt)
            p_monitor_safe = Expectation().compute(middle_dist.dataset)
            results.append(p_monitor_safe)
        return results

    def execute_log_weight_batch(self, sample_batch, contingency_variables):
        return np.zeros(len(sample_batch))


# ---------------------------------------------------------------------------
# Program construction
# ---------------------------------------------------------------------------

def build_third_order_program(noise_stds, tree, inner_n, middle_n, outer_n, threshold=0.5):
    """
    Builds the full 3rd-order program.
    Returns an InferenceProgram whose expectation is:
      P(monitor falsely says safe | true ground truth is unsafe)
    """
    inner_program = language.InferenceProgram(
        UniformGroundTruthPrior(),
        InnerForwardProgram(tree, noise_stds),
        "naive_sampling",
        {"num_samples": inner_n, "num_workers": 1},
    )

    middle_program = language.InferenceProgram(
        MeasurementSampler(noise_stds),
        MiddleForwardProgram(inner_program, threshold),
        "naive_sampling",
        {"num_samples": middle_n, "num_workers": 1},
    )

    outer_program = language.InferenceProgram(
        Tree3UnsafeRegionSampler(),
        OuterForwardProgram(middle_program),
        "naive_sampling",
        {"num_samples": outer_n, "num_workers": 1},
    )

    return outer_program


# ---------------------------------------------------------------------------
# Heatmap experiment
# ---------------------------------------------------------------------------

def run_heatmap(base_noise, feature_x, sigma_x_vals, feature_y, sigma_y_vals,
                tree, inner_n, middle_n, outer_n):
    """
    Sweeps sigma_{feature_x} x sigma_{feature_y} and measures the false-safe rate.
    Returns grid[i, j] for sigma_y=sigma_y_vals[i], sigma_x=sigma_x_vals[j].
    """
    grid = np.zeros((len(sigma_y_vals), len(sigma_x_vals)))
    total = len(sigma_y_vals) * len(sigma_x_vals)
    done = 0
    t0 = time.perf_counter()

    for i, s_y in enumerate(sigma_y_vals):
        for j, s_x in enumerate(sigma_x_vals):
            noise = dict(base_noise)
            noise[feature_x] = s_x
            noise[feature_y] = s_y

            prog = build_third_order_program(noise, tree, inner_n, middle_n, outer_n)
            dist = prog.run_inference(None)
            fpr = Expectation().compute(dist.dataset)
            grid[i, j] = fpr

            done += 1
            elapsed = time.perf_counter() - t0
            eta = (elapsed / done) * (total - done)
            print(
                f"  [{done:2d}/{total}]  σ_{feature_x}={s_x:5.1f}  "
                f"σ_{feature_y}={s_y:5.1f}  false_safe_rate={fpr:.3f}  "
                f"(elapsed={elapsed:.0f}s  eta={eta:.0f}s)"
            )

    return grid


def plot_heatmap(grid, sigma_x_vals, sigma_y_vals, xlabel, ylabel, title, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(
        grid,
        origin="lower",
        aspect="auto",
        vmin=0.0,
        vmax=1.0,
        extent=[
            sigma_x_vals[0], sigma_x_vals[-1],
            sigma_y_vals[0], sigma_y_vals[-1],
        ],
        cmap="RdYlGn_r",
    )
    plt.colorbar(im, ax=ax, label="P(false safe assignment | unsafe scenario)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def main():
    tree = load_tree("safe_regions/tree_3.json")
    # tree_3: UNSAFE iff precipitation >= 65.0 AND npc_speed < 2.9

    # Sweep 1: the two features tree_3 actually uses (oracle-relevant)
    sigma_precip_vals = [2.0, 5.0, 10.0, 15.0, 20.0, 30.0]
    sigma_speed_vals  = [0.2, 0.5,  1.0,  1.5,  2.0,  3.0]

    # Sweep 2: two features tree_3 ignores (oracle-irrelevant)
    sigma_fog_vals = [2.0, 5.0, 10.0, 20.0, 35.0, 50.0]
    sigma_sun_vals = [2.0, 5.0, 10.0, 20.0, 35.0, 50.0]

    # Two base noise configurations for the non-swept features.
    # "low_base": precise sensors for fog/sun/cloudiness
    # "high_base": noisy sensors for fog/sun/cloudiness
    base_noise_configs = {
        "low_base_noise": {
            "fog_density": 5.0, "cloudiness": 5.0,
            "sun_altitude_angle": 8.0, "sun_azimuth_angle": 15.0,
            "precipitation": 10.0,
            "npc_speed": 1.0,
        },
        "high_base_noise": {
            "fog_density": 20.0, "cloudiness": 20.0,
            "sun_altitude_angle": 25.0, "sun_azimuth_angle": 50.0,
            "precipitation": 10.0,
            "npc_speed": 1.0,
        },
    }

    os.makedirs("demos/figures", exist_ok=True)

    # sample counts — tune these for speed vs accuracy
    inner_n  = 200   # gt samples per measurement (1st-order)
    middle_n = 60    # measurement samples per true_gt (2nd-order)
    outer_n  = 40    # true_gt samples (3rd-order, conditioned on unsafe)

    for config_name, base_noise in base_noise_configs.items():
        # --- Heatmap A: oracle-relevant sensors (precipitation × npc_speed) ---
        print(f"\n── Heatmap A (oracle-relevant): {config_name} ──")
        grid_relevant = run_heatmap(
            base_noise,
            "precipitation", sigma_precip_vals,
            "npc_speed",     sigma_speed_vals,
            tree, inner_n, middle_n, outer_n,
        )
        plot_heatmap(
            grid_relevant,
            sigma_precip_vals, sigma_speed_vals,
            xlabel="σ_precipitation  (sensor noise, [0–100] scale)",
            ylabel="σ_npc_speed  (sensor noise, m/s)",
            title=(
                f"3rd-Order False Safe Rate — oracle-relevant sensors\n"
                f"{config_name}  |  tree_3  |  threshold=0.5  |  "
                f"inner={inner_n}  mid={middle_n}  outer={outer_n}"
            ),
            path=f"demos/figures/av_fpr_relevant_{config_name}.png",
        )

        # --- Heatmap B: oracle-irrelevant sensors (fog × sun) ---
        print(f"\n── Heatmap B (oracle-irrelevant): {config_name} ──")
        grid_irrelevant = run_heatmap(
            base_noise,
            "fog_density",       sigma_fog_vals,
            "sun_altitude_angle", sigma_sun_vals,
            tree, inner_n, middle_n, outer_n,
        )
        plot_heatmap(
            grid_irrelevant,
            sigma_fog_vals, sigma_sun_vals,
            xlabel="σ_fog_density  (sensor noise, [0–100] scale)",
            ylabel="σ_sun_altitude_angle  (sensor noise, degrees)",
            title=(
                f"3rd-Order False Safe Rate — oracle-irrelevant sensors\n"
                f"{config_name}  |  tree_3  |  threshold=0.5  |  "
                f"inner={inner_n}  mid={middle_n}  outer={outer_n}"
            ),
            path=f"demos/figures/av_fpr_irrelevant_{config_name}.png",
        )


if __name__ == "__main__":
    main()
