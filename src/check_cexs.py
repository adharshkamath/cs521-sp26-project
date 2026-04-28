import ast
import contextlib
import io
import json
import sys

from conflict_resolver import ConflictResolver
from config_sampler import ConfigSampler
from dtree_learner import DTreeLearner
from dtree_tester import CONFIG_EPSILONS

log_file = "dataset_log.json"

sampler = ConfigSampler()
learner = DTreeLearner(base_features=list(sampler.config_subspace.keys()))


def _fmt_tree(node, indent=0):
    pad = "  " * indent
    if node["children"] is None:
        return f"{pad}{'T' if node['classification'] else 'F'}"
    var, cut = node["attribute"], node["cut"]
    left  = _fmt_tree(node["children"][0], indent + 1)
    right = _fmt_tree(node["children"][1], indent + 1)
    return f"{pad}{var} <= {cut}:\n{left}\n{pad}{var} > {cut}:\n{right}"


def _in_path(path, point):
    return all(
        (point[var] <= cut if op == "<=" else point[var] > cut)
        for var, op, cut in path
    )


def _get_path_bounds(path):
    """Return two-sided {var: [lb, ub]} bounds for a path, filling missing vars with global bounds."""
    pbounds = {v: list(sampler.config_subspace[v]) for v in sampler.config_subspace}
    for var, op, cut in path:
        if op == "<=":
            pbounds[var][1] = min(pbounds[var][1], cut)
        else:
            pbounds[var][0] = max(pbounds[var][0], cut)
    return pbounds


def check_safety_cex(bounds, point):
    """A safety cex must lie inside the bounds of some True-labeled path."""
    for path, label in bounds.items():
        if label and _in_path(path, point):
            return True
    return False


def check_maximality_cex(bounds, point):
    """
    A maximality cex must be:
      1. Outside every True-labeled path, and
      2. Within one CONFLICT_BUCKET of a True path boundary for at least one variable
         (while other path-constrained variables remain within their path bounds).
    """
    # Condition 1: outside the dtree
    for path, label in bounds.items():
        if label and _in_path(path, point):
            path_str = " AND ".join(f"{var} {op} {cut}" for var, op, cut in path)
            return False, f"point is inside True path [{path_str}]"

    # Condition 2: within a bucket of some True path boundary
    for path, label in bounds.items():
        if not label:
            continue

        pbounds = _get_path_bounds(path)
        path_vars = {var for var, _, _ in path}

        for var, (lb, ub) in pbounds.items():
            eps = CONFIG_EPSILONS[var]
            delta = ConflictResolver.CONFLICT_BUCKET[var]
            glb, gub = sampler.config_subspace[var]

            # Near the lower bound of the path: (lb - delta, lb - eps]
            if lb > glb:
                blb = max(lb - delta, glb)
                bub = min(lb - eps, gub)
                if blb < bub and blb <= point[var] <= bub:
                    if all(
                        pbounds[v][0] <= point[v] <= pbounds[v][1]
                        for v in path_vars
                        if v != var
                    ):
                        return True, None

            # Near the upper bound of the path: [ub + eps, ub + delta)
            if ub < gub:
                blb = max(ub + eps, glb)
                bub = min(ub + delta, gub)
                if blb < bub and blb <= point[var] <= bub:
                    if all(
                        pbounds[v][0] <= point[v] <= pbounds[v][1]
                        for v in path_vars
                        if v != var
                    ):
                        return True, None

    return False, "not within any bucket near a True path boundary"


def check_cexs(dtree_str, cexs):
    """
    Check safety and maximality candidate counterexamples against the given dtree.

    Returns (safety_results, maximality_results) where each entry is:
      safety:     (config, label, valid)
      maximality: (config, label, valid, reason_if_invalid)
    """
    dtree = ast.literal_eval(dtree_str)
    with contextlib.redirect_stdout(io.StringIO()):
        bounds = learner.get_bounds(dtree)

    safety_results = [
        (cfg, lbl, check_safety_cex(bounds, cfg))
        for cfg, lbl in cexs.get("safety", [])
    ]
    maximality_results = [
        (cfg, lbl) + check_maximality_cex(bounds, cfg)
        for cfg, lbl in cexs.get("maximality", [])
    ]
    return safety_results, maximality_results


if __name__ == "__main__":
    log_path = sys.argv[1] if len(sys.argv) > 1 else log_file
    with open(log_path) as f:
        log = json.load(f)

    all_valid = True
    for iter_key, iter_data in log.items():
        print(f"\n=== Iteration {iter_key} ===")
        dtree_str = iter_data.get("dtree")
        candidate_cexs = iter_data.get("candidate_cexs")
        if not dtree_str or not candidate_cexs:
            print("  Skipping (missing dtree or candidate_cexs).")
            continue

        dtree = ast.literal_eval(dtree_str)
        print(_fmt_tree(dtree, indent=1))

        safety_results, maximality_results = check_cexs(dtree_str, candidate_cexs)

        print(f"  Safety cexs ({len(safety_results)}):")
        for cfg, lbl, valid in safety_results:
            status = "OK" if valid else "FAIL"
            if not valid:
                print(f"    [FAIL] label={lbl}  {cfg} (not inside any True path)")
            # print(f"    [{status}] label={lbl}  {cfg}")
            all_valid = all_valid and valid

        print(f"  Maximality cexs ({len(maximality_results)}):")
        for entry in maximality_results:
            cfg, lbl, valid, reason = entry
            status = "OK" if valid else f"FAIL ({reason})"
            if not valid:
                print(f"    [FAIL] label={lbl}  {cfg} ({reason})")
            # print(f"    [{status}] label={lbl}  {cfg}")
            all_valid = all_valid and valid

    print("\n" + ("All checks passed!" if all_valid else "Some checks FAILED!"))
    sys.exit(0 if all_valid else 1)
