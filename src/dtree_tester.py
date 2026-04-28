import os
import sys
import numpy as np
from config_sampler import ConfigSampler
import z3
import gurobipy as gp
from gurobipy import GRB
import json
from typing import Callable as function
import itertools
from copy import deepcopy as copy

# from dtree_learner import DTreeLearner
from config_tester import ConfigTester
from conflict_resolver import ConflictResolver

# from sample_configs import r_uniform

np.random.seed(42)

CONFIG_EPSILONS = {
    "fog_density": 15.0,
    "npc_speed": 0.5,
    "cloudiness": 15.0,
    "sun_altitude_angle": 15.0,
    "precipitation": 15.0,
    "sun_azimuth_angle": 15.0,
}
MINUS_INF = -1e10
PLUS_INF = 1e10
MAX_REJECTION_ATTEMPTS_FACTOR = 20


class DTreeTester:
    def __init__(self, config_sampler: ConfigSampler = None, precision: int = 1):
        self.config_sampler = config_sampler
        self.precision = precision

    def candidate_to_conjuncts(self, candidate: z3.BoolRef):
        init_path = [candidate]
        stack = [init_path]
        while stack:
            curr_path = stack.pop()  # remove this path
            curr_node = curr_path.pop()  # remove last node in this path
            if z3.is_false(curr_node):
                # the leaf node in this path is false. Skip
                continue
            elif z3.is_true(curr_node):
                if not curr_path:
                    yield z3.BoolVal(True)
                else:
                    yield z3.And(*curr_path)
            elif (
                z3.is_gt(curr_node)
                or z3.is_ge(curr_node)
                or z3.is_lt(curr_node)
                or z3.is_le(curr_node)
            ):
                yield z3.And(*curr_path, curr_node)
            elif z3.is_app_of(curr_node, z3.Z3_OP_ITE):
                cond, left, right = curr_node.children()
                l_path = curr_path.copy()
                l_path.extend([cond, left])

                r_path = curr_path.copy()
                assert len(cond.children()) == 2
                lhs, rhs = cond.children()
                if z3.is_le(cond):
                    not_cond = lhs > rhs
                elif z3.is_ge(cond):
                    not_cond = lhs < rhs
                else:
                    raise RuntimeError(f"Unexpected condition {cond} for ITE")
                r_path.extend([not_cond, right])

                stack.append(r_path)
                stack.append(l_path)
            else:
                raise RuntimeError(
                    f"Candidate formula {curr_node} should have been converted to DNF."
                )

    def is_in_dtree(self, config, dtree):
        """
        Check if a configuration is classified as positive by the decision tree.
        dtree is a z3 expression. substitute config values into dtree and evaluate.
        """
        substitutions = []
        for var in self.config_sampler.config_subspace:
            substitutions.append((z3.Real(var), z3.RealVal(config[var])))
        substituted_dtree = z3.substitute(dtree, substitutions)
        simplified = z3.simplify(substituted_dtree)
        if z3.is_true(simplified):
            return True
        elif z3.is_false(simplified):
            return False
        else:
            raise RuntimeError(f"Could not evaluate dtree on config {config}")

    def z3_to_gurobi(self, conjunct: z3.BoolRef, model: gp.Model, var_map: dict):
        """
        Each clause must be a linear comparison (<=, >=, <, >, =).
        """

        def to_float(num: z3.ArithRef) -> float:
            if z3.is_int_value(num):
                return float(num.as_long())
            if z3.is_rational_value(num):
                return float(num.numerator_as_long()) / float(num.denominator_as_long())
            try:
                return float(str(num))
            except Exception:
                return float(num.as_decimal(10).rstrip("?"))

        def encode_expr(expr: z3.ArithRef):
            if z3.is_add(expr):
                return gp.quicksum(encode_expr(c) for c in expr.children())

            elif z3.is_sub(expr):
                a, b = expr.children()
                return encode_expr(a) - encode_expr(b)

            elif z3.is_mul(expr):
                a, b = expr.children()
                # Only one term can be numeric in linear exprs
                if z3.is_int_value(a) or z3.is_rational_value(a):
                    return to_float(a) * encode_expr(b)
                elif z3.is_int_value(b) or z3.is_rational_value(b):
                    return to_float(b) * encode_expr(a)
                else:
                    raise RuntimeError(f"Nonlinear term {expr}")

            elif z3.is_const(expr):
                name = expr.decl().name()
                if name in var_map:
                    return var_map[name]
                else:
                    # a numeric constant disguised as const
                    return to_float(expr)

            elif z3.is_int_value(expr) or z3.is_rational_value(expr):
                return to_float(expr)

            else:
                raise RuntimeError(f"Unsupported arithmetic expr: {expr}")

        def encode_clause(clause: z3.BoolRef):
            """Encode one linear comparison."""
            if (
                z3.is_le(clause)
                or z3.is_lt(clause)
                or z3.is_ge(clause)
                or z3.is_gt(clause)
                or z3.is_eq(clause)
            ):
                lhs, rhs = clause.children()
                lhs_expr = encode_expr(lhs)
                rhs_expr = encode_expr(rhs)
                eps = 1e-2  # for strict inequalities

                if z3.is_le(clause):
                    model.addConstr(lhs_expr <= rhs_expr, name=f"le_{lhs}_{rhs}")
                elif z3.is_lt(clause):
                    model.addConstr(lhs_expr <= rhs_expr - eps, name=f"lt_{lhs}_{rhs}")
                elif z3.is_ge(clause):
                    model.addConstr(lhs_expr >= rhs_expr, name=f"ge_{lhs}_{rhs}")
                elif z3.is_gt(clause):
                    model.addConstr(lhs_expr >= rhs_expr + eps, name=f"gt_{lhs}_{rhs}")
                elif z3.is_eq(clause):
                    model.addConstr(lhs_expr == rhs_expr, name=f"eq_{lhs}_{rhs}")
            elif z3.is_and(clause):
                for child in clause.children():
                    encode_clause(child)
            else:
                raise RuntimeError(f"Unsupported clause: {clause}")

        # Start encoding
        if z3.is_true(conjunct):
            return
        elif z3.is_false(conjunct):
            # infeasible path, skip
            model.addConstr(1 == 0)
            return
        elif z3.is_and(conjunct):
            for c in conjunct.children():
                encode_clause(c)
        else:
            encode_clause(conjunct)

        # dump model to file for debugging
        model.write("gurobi_model.lp")

    def compute_feasible_bounds(self, conjunct: z3.BoolRef):
        bounds = {}
        # TODO
        # for now dumping formula to gurobi, but can be computed without a solver
        # since conjuncts are of the form \wedge ((x_i <= hi) \land (x_j >= lo))
        model = gp.Model("feasible_bounds")
        var_map = {
            var: model.addVar(
                lb=self.config_sampler.config_subspace[var][0],
                ub=self.config_sampler.config_subspace[var][1],
                name=var,
            )
            for var in self.config_sampler.config_subspace
        }
        model.update()
        self.z3_to_gurobi(conjunct, model, var_map)
        model.setParam("OutputFlag", 0)
        # dump model to file for debugging
        model.write("feasible_bounds.lp")
        for name, var in var_map.items():
            # minimize var
            model.setObjective(var, GRB.MINIMIZE)
            model.optimize()
            lb = var.X if model.status == GRB.OPTIMAL else None
            if model.status == GRB.INFEASIBLE:
                model.computeIIS()
                model.write("infeasible.ilp")
            # maximize var
            model.setObjective(var, GRB.MAXIMIZE)
            model.optimize()
            ub = var.X if model.status == GRB.OPTIMAL else None
            if model.status == GRB.INFEASIBLE:
                model.computeIIS()
                model.write("infeasible.ilp")
            ub = ub if ub is None else round(ub, self.precision)
            lb = lb if lb is None else round(lb, self.precision)
            bounds[name] = (lb, ub)
        return bounds

    def get_candidate_cexs(
        self, dtree: z3.BoolRef, num_maximality_cexs=2, num_safety_cexs=2
    ):
        conjuncts = list(self.candidate_to_conjuncts(dtree))
        if len((conjuncts)) == 0 and z3.is_false(z3.simplify(dtree)):
            # If the dtree is always False, there are no configs
            # in the dtree. So we only sample maximality cexs from full bounds
            cexs = {"maximality": [], "safety": []}
            maximality_cex = self.get_maximality_cex(
                self.config_sampler.config_subspace,
                num=1,
            )
            for cex in maximality_cex:
                in_dtree = self.is_in_dtree(cex, dtree)
                cexs["maximality"].append((cex, in_dtree))
            return cexs

        cexs = {"maximality": [], "safety": []}
        for conjunct in conjuncts:
            feasible_bounds = self.compute_feasible_bounds(conjunct)
            if any(lb is None or ub is None for lb, ub in feasible_bounds.values()):
                print(f"Conjunct {conjunct} is too tight. Skipping.")
                continue
            print(
                f"Feasible bounds for conjunct {conjunct}: {feasible_bounds}"
            )  # Debug print
            maximality_cexs = self.get_maximality_cex(
                feasible_bounds, num=num_maximality_cexs
            )
            for cex in maximality_cexs:
                in_dtree = self.is_in_dtree(cex, dtree)
                cexs["maximality"].append((cex, in_dtree))
            safety_cexs = self.get_safety_cex(feasible_bounds, num=num_safety_cexs)
            for safety_cex in safety_cexs:
                in_dtree = self.is_in_dtree(safety_cex, dtree)
                print(
                    f"Safety cex {safety_cex} is classified as {'positive' if in_dtree else 'negative'} by the dtree."
                )
                if not in_dtree:
                    print(f"Conjunct: {conjunct}")
                    print(f"Feasible bounds: {feasible_bounds}")
                    print(
                        f"Safety counterexample {safety_cex} is outside the dtree, which is unexpected."
                    )
                assert in_dtree == True, "Safety counterexample should be in the dtree."
                cexs["safety"].append((safety_cex, in_dtree))
        return cexs

    def get_maximality_cex(self, feasible_bounds: dict, num=1):
        maximality_cexs = []
        # for _ in range(num):

        maximality_cex = {}
        for var in self.config_sampler.config_subspace:
            samples = []
            # the feasible bound may coincide with the variable bound,
            # in which case we only sample just around the feasible bound
            # on the side that is not clipped by the variable bound
            sample = self.config_sampler.uniform_sample(
                max(
                    feasible_bounds[var][0] - CONFIG_EPSILONS[var],
                    self.config_sampler.config_subspace[var][0],
                ),
                feasible_bounds[var][0],
            )
            samples.append(sample)
            sample = self.config_sampler.uniform_sample(
                feasible_bounds[var][1],
                min(
                    feasible_bounds[var][1] + CONFIG_EPSILONS[var],
                    self.config_sampler.config_subspace[var][1],
                ),
            )
            samples.append(sample)

            maximality_cex[var] = samples

        combination_cexs = []
        for i in range(2 ** len(self.config_sampler.config_subspace)):
            combination_cex = {}
            for j, var in enumerate(self.config_sampler.config_subspace):
                combination_cex[var] = maximality_cex[var][(i >> j) & 1]
            combination_cexs.append(combination_cex)
        maximality_cexs.extend(combination_cexs)

        if len(maximality_cexs) > num:
            choices = np.random.choice(len(maximality_cexs), num, replace=False)
            maximality_cexs = [maximality_cexs[i] for i in choices]
            # maximality_cexs = maximality_cexs[:num]

        # lower_end_cex = {
        #     var: maximality_cex[var][0]
        #     for var in self.config_sampler.config_subspace
        # }
        # upper_end_cex = {
        #     var: maximality_cex[var][1]
        #     for var in self.config_sampler.config_subspace
        # }
        # maximality_cexs.append(lower_end_cex)
        # maximality_cexs.append(upper_end_cex)
        return maximality_cexs

    def get_safety_cex(self, feasible_bounds: dict, num=1):
        safety_cexs = []
        for _ in range(num):
            safety_cex = {}
            for var in self.config_sampler.config_subspace:
                lb, ub = feasible_bounds[var]
                # check if lb == ub, in which case we return that point
                if np.isclose(lb, ub, atol=1e-2):
                    safety_cex[var] = lb
                    continue
                sample = self.config_sampler.uniform_sample(lb, ub)
                safety_cex[var] = sample
            safety_cexs.append(safety_cex)
        return safety_cexs

    def get_safety_cex_simpl(self, path_bounds, num=1, random=False):
        safety_cexs = []
        for b, label in path_bounds.items():
            if label == False:
                # we only test True paths for safety
                continue
            bounds = copy(self.config_sampler.config_subspace)  # defult bounds
            for var, bound_type, bound_val in b:
                if bound_type == "<=":
                    bounds[var] = (bounds[var][0], min(bounds[var][1], bound_val))
                elif bound_type == ">":
                    bounds[var] = (max(bounds[var][0], bound_val), bounds[var][1])
                else:
                    raise RuntimeError(f"Unexpected bound type {bound_type}")
            print(f"Bounds for safety cex sampling:")
            too_tight = False
            for var in bounds:
                print(f"{var}: ({bounds[var][0]}, {bounds[var][1]}]")
                if bounds[var][0] is not None and bounds[var][1] is not None:
                    if bounds[var][1] - bounds[var][0] < 1e-1:
                        # this is too tight so we skip sampling for this path
                        print(
                            f"Bounds for variable {var} are too tight for sampling. Skipping safety cex sampling for this path."
                        )
                        too_tight = True

            if too_tight:
                continue
            # add epsilons to lower bounds to avoid sampling on the boundary which
            # may end up being a False point
            # for var, bs in bounds.items():
            #     lb, ub = bs
            #     lb = lb + CONFIG_EPSILONS[var] if lb is not None else None
            #     bounds[var] = (lb, ub)

            path_safety_cexs = []
            if random:
                path_safety_cexs = self.config_sampler.get_random_samples(bounds, n=num)
            else:
                path_safety_cexs = self.config_sampler.get_lh_samples(bounds, n=num)
            configs = [
                {
                    var: sample[i]
                    for i, var in enumerate(self.config_sampler.config_subspace)
                }
                for sample in path_safety_cexs
            ]
            safety_cexs.extend(configs)
        return safety_cexs

    def get_maximality_cex_simpl(self, path_bounds, num=1, random=False):
        maximality_cexs = []
        for b in path_bounds:
            bounds = copy(self.config_sampler.config_subspace)
            for var, bound_type, bound_val in b:
                if bound_type == "<=":
                    bounds[var] = (bounds[var][0], min(bounds[var][1], bound_val))
                elif bound_type == ">":
                    bounds[var] = (max(bounds[var][0], bound_val), bounds[var][1])
                else:
                    raise RuntimeError(f"Unexpected bound type {bound_type}")
            print(f"Bounds for maximality cex sampling: {bounds}")
            maximality_bounds = {}
            for var, (lb, ub) in bounds.items():
                if np.isclose(lb, ub, atol=1e-1):
                    maximality_bounds[var] = (lb, ub)
                else:
                    if (
                        lb == self.config_sampler.config_subspace[var][0]
                        and ub == self.config_sampler.config_subspace[var][1]
                    ):
                        maximality_bounds[var] = (lb, ub)
                    elif lb == self.config_sampler.config_subspace[var][0]:
                        # can only sample above ub for maximality cex
                        maximality_bounds[var] = (
                            ub,
                            min(
                                ub + CONFIG_EPSILONS[var],
                                self.config_sampler.config_subspace[var][1],
                            ),
                        )
                    elif ub == self.config_sampler.config_subspace[var][1]:
                        # can only sample below lb for maximality cex
                        maximality_bounds[var] = (
                            max(
                                lb - CONFIG_EPSILONS[var],
                                self.config_sampler.config_subspace[var][0],
                            ),
                            lb,
                        )
                    else:
                        # flip a coin to decide which side to sample for maximality cex
                        if np.random.rand() < 0.5:
                            # sample just above the upper bound
                            maximality_bounds[var] = (
                                ub,
                                min(
                                    ub + CONFIG_EPSILONS[var],
                                    self.config_sampler.config_subspace[var][1],
                                ),
                            )
                        else:
                            # sample just below the lower bound
                            maximality_bounds[var] = (
                                max(
                                    lb - CONFIG_EPSILONS[var],
                                    self.config_sampler.config_subspace[var][0],
                                ),
                                lb,
                            )
            path_maximality_cexs = []
            if random:
                path_maximality_cexs = self.config_sampler.get_random_samples(
                    maximality_bounds, n=num
                )
            else:
                path_maximality_cexs = self.config_sampler.get_lh_samples(
                    maximality_bounds, n=num
                )
            configs = [
                {
                    var: sample[i]
                    for i, var in enumerate(self.config_sampler.config_subspace)
                }
                for sample in path_maximality_cexs
            ]
            maximality_cexs.extend(configs)
        return maximality_cexs

    def get_samples_from_interval(self, bounds, num=1, random=False):
        samples = []
        if random:
            for _ in range(num):
                sample = {}
                for var in self.config_sampler.config_subspace:
                    lb, ub = bounds[var]
                    sample[var] = self.config_sampler.uniform_sample(lb, ub)
                samples.append(sample)
        else:
            lh_samples = self.config_sampler.get_lh_samples(bounds, n=num)
            for lh_sample in lh_samples:
                sample = {
                    var: lh_sample[i]
                    for i, var in enumerate(self.config_sampler.config_subspace)
                }
                samples.append(sample)
        return samples

    def make_path_bounds_two_sided(self, path_bounds):
        new_path_bounds = []
        for b, l in path_bounds.items():
            if l == False:
                # we only test True paths for maximality
                continue
            new_path_bound = {}
            for var, bound_type, bound_val in b:
                if var not in new_path_bound:
                    new_path_bound[var] = [
                        self.config_sampler.config_subspace[var][0],
                        self.config_sampler.config_subspace[var][1],
                    ]
                if bound_type == "<=":
                    new_path_bound[var][1] = min(new_path_bound[var][1], bound_val)
                elif bound_type == ">":
                    new_path_bound[var][0] = max(new_path_bound[var][0], bound_val)
                else:
                    raise RuntimeError(f"Unexpected bound type {bound_type}")
            new_path_bounds.append(
                [
                    (var, new_path_bound[var][0], new_path_bound[var][1])
                    for var in new_path_bound
                ]
            )
        return new_path_bounds

    def make_path_bound_one_sided(self, path_bound):
        new_path_bound = []
        for b in path_bound:
            var, lb, ub = b
            new_path_bound.append((var, "<=", ub))
            new_path_bound.append((var, ">", lb))
        return new_path_bound

    def _already_tested_similar_cex(self, cex_bounds, previous_m_cexs):
        for prev_cex in previous_m_cexs:

            # check if prev_cex is in the same region as cex_bounds and has a different label
            similar = True
            for idx, var in enumerate(self.config_sampler.config_subspace.keys()):
                prev_val = prev_cex[var]
                lb, ub = cex_bounds[var][0], cex_bounds[var][1]
                if not (lb < prev_val <= ub):
                    similar = False
                    break
            if similar:
                print(
                    f"Found similar previous m_cex {prev_cex} with label False for bounds {cex_bounds}"
                )
                return True
        return False

    def _in_dtree_bounds(self, path_bounds_dict, point):
        """Return True if point lies in any True-labeled path in path_bounds_dict."""
        for path, label in path_bounds_dict.items():
            if label and all(
                (point[var] <= cut if op == "<=" else point[var] > cut)
                for var, op, cut in path
            ):
                return True
        return False

    def _sample_outside_dtree(self, sample_bounds, path_bounds_dict, num):
        """Try to sample "num" points uniformly from sample_bounds that lie outside the dtree."""
        valid = []
        attempts = 0
        max_attempts = MAX_REJECTION_ATTEMPTS_FACTOR * num
        while len(valid) < num and attempts < max_attempts:
            point = self.config_sampler.get_random_samples(sample_bounds, n=1)[0]
            point = {
                var: point[idx]
                for idx, var in enumerate(self.config_sampler.config_subspace.keys())
            }
            if not self._in_dtree_bounds(path_bounds_dict, point):
                valid.append(point)
            attempts += 1
        # if len(valid) < num:
        #     print(
        #         f"    Rejection sampling: only {len(valid)}/{num} valid points "
        #         f"after {attempts} attempts (bucket mostly inside dtree, skipping remainder)."
        #     )
        return valid

    def get_m_cex(self, path_bounds, num=1, random=True, previous_m_cexs=[]):
        # a = [la, ua]
        # b = [lb, ub]
        # c = [lc, uc]

        # for a in feat:
        #     new_a_range = [la - eps, la + delta]
        #     m_cex = find point with b, c, and others in the path
        #     if there is a previous m_cex close to m_cex with a in the above range and a diff label: skip the m_cex
        #     else: add m_cex to the list of counterexamples

        # # i think the check is intended to avoid producing cex for maximality if that region was already tested with a different label
        # import pdb; pdb.set_trace()

        path_bounds_dict = path_bounds  # preserve original dict for in-tree checks
        path_bounds = self.make_path_bounds_two_sided(path_bounds)
        print(f"Path bounds for maximality cex sampling: {path_bounds}")
        m_cexs = []
        for path_bound in path_bounds:
            path_m_cexs = []
            for var, lb, ub in path_bound:
                eps = CONFIG_EPSILONS[var]
                delta = ConflictResolver.CONFLICT_BUCKET[var]
                # sample near the lower bound
                if lb > self.config_sampler.config_subspace[var][0]:
                    new_ub = min(lb - eps, self.config_sampler.config_subspace[var][1])
                    new_lb = max(
                        lb - delta, self.config_sampler.config_subspace[var][0]
                    )
                    if new_lb < new_ub:
                        print(
                            f"Sampling near lower bound {lb} for variable {var}: new_lb={new_lb}, new_ub={new_ub}"
                        )
                        # add a new bound tuple to the path bounds for sampling
                        new_path_bound = {x[0]: (x[1], x[2]) for x in path_bound}
                        new_path_bound[var] = (new_lb, new_ub)
                        new_path_bound = {
                            v: (
                                new_path_bound[v]
                                if v in new_path_bound
                                else self.config_sampler.config_subspace[v]
                            )
                            for v in self.config_sampler.config_subspace
                        }
                        # test if the new path bound is similar to any previous m_cex with label False
                        if self._already_tested_similar_cex(
                            new_path_bound, previous_m_cexs
                        ):
                            print(
                                f"Skipping new path bound {new_path_bound} due to similar previous m_cex"
                            )
                            continue
                        new_points = self._sample_outside_dtree(
                            new_path_bound, path_bounds_dict, num
                        )
                        print("==" * 20)
                        print(f"Original path bound: {path_bound}")
                        print(f"Maximality sampling interval: {new_path_bound}")
                        path_m_cexs.extend(new_points)
                # sample near the upper bound
                if ub < self.config_sampler.config_subspace[var][1]:
                    new_ub = min(
                        ub + delta, self.config_sampler.config_subspace[var][1]
                    )
                    new_lb = max(ub + eps, self.config_sampler.config_subspace[var][0])
                    if new_lb < new_ub:
                        # add a new bound tuple to the path bounds for sampling
                        new_path_bound = {x[0]: (x[1], x[2]) for x in path_bound}
                        new_path_bound[var] = (new_lb, new_ub)
                        new_path_bound = {
                            v: (
                                new_path_bound[v]
                                if v in new_path_bound
                                else self.config_sampler.config_subspace[v]
                            )
                            for v in self.config_sampler.config_subspace
                        }
                        # test if the new path bound is similar to any previous m_cex with label False
                        if self._already_tested_similar_cex(
                            new_path_bound, previous_m_cexs
                        ):
                            print(
                                f"Skipping new path bound {new_path_bound} due to similar previous m_cex"
                            )
                            continue
                        new_points = self._sample_outside_dtree(
                            new_path_bound, path_bounds_dict, num
                        )
                        print(f"New points in bound {new_path_bound}: {new_points}")
                        path_m_cexs.extend(new_points)

            if len(path_m_cexs) > num:
                choices = np.random.choice(len(path_m_cexs), num, replace=False)
                path_m_cexs = [path_m_cexs[i] for i in choices]
            m_cexs.extend(path_m_cexs)
        for m_cex in m_cexs:
            print(f"    {m_cex}")
        return m_cexs


def get_bounds(tree):
    # traverse a path and get the bounds for each variable along the path
    branch_to_bounds = {}

    def traverse(node, bounds):
        if node["children"] is None:
            key = tuple(sorted(bounds))
            if key in branch_to_bounds:
                if branch_to_bounds[key] != node["classification"]:
                    raise ValueError(
                        f"Conflict detected for bounds {bounds}: existing classification {branch_to_bounds[key]}, new classification {node['classification']}"
                    )
            branch_to_bounds[key] = node["classification"]
            return
        elif len(node["children"]) == 2:
            # each node is of the form (var, cut)
            var = node["attribute"]
            cut = node["cut"]
            # traverse left child with var <= cut
            bounds_l = bounds + [(var, "<=", cut)]
            clb = max(
                [b[2] for b in bounds_l if b[0] == var and b[1] == ">"],
                default=None,
            )
            cub = min(
                [b[2] for b in bounds_l if b[0] == var and b[1] == "<="],
                default=None,
            )
            if (
                clb is not None
                and cub is not None
                and np.isclose(clb, cub, atol=10 ** (-1))
            ):
                print(
                    f"Warning: bounds for variable {var} are very close: ({clb}, {cub}), precision: {1}"
                )
            # else:
            bounds_l = [b for b in bounds_l if b[0] != var]
            if clb is not None:
                bounds_l.append((var, ">", clb))
            if cub is not None:
                bounds_l.append((var, "<=", cub))
            print(
                f"At node {var} with cut {cut}, bounds so far: {bounds}, current bounds: ({clb}, {cub})"
            )
            traverse(node["children"][0], bounds_l)
            # traverse right child with var > cut
            bounds_r = bounds + [(var, ">", cut)]
            clb = max(
                [b[2] for b in bounds_r if b[0] == var and b[1] == ">"],
                default=None,
            )
            cub = min(
                [b[2] for b in bounds_r if b[0] == var and b[1] == "<="],
                default=None,
            )
            if (
                clb is not None
                and cub is not None
                and np.isclose(clb, cub, atol=10 ** (-1))
            ):
                print(
                    f"Warning: bounds for variable {var} are very close: ({clb}, {cub}), precision: {1}"
                )
            # else:
            bounds_r = [b for b in bounds_r if b[0] != var]
            if clb is not None:
                bounds_r.append((var, ">", clb))
            if cub is not None:
                bounds_r.append((var, "<=", cub))
            print(
                f"At node {var} with cut {cut}, bounds so far: {bounds}, current bounds: ({clb}, {cub})"
            )
            traverse(node["children"][1], bounds_r)
        else:
            raise ValueError("error parsing the json object as a binary decision tree)")

    traverse(tree, [])
    return branch_to_bounds


if __name__ == "__main__":
    config_sampler = ConfigSampler()
    tester = DTreeTester(config_sampler)

    # load dtree
    with open("expts/expt_20260424_092024/dataset_approx.json", "r") as f:
        dtree = json.load(f)

    bounds = get_bounds(dtree)
    print(bounds)
    m_cex = tester.get_m_cex(bounds, num=5, random=True)
    with open("maximality_cex.json", "w") as f:
        json.dump(m_cex, f, indent=4)

    exit(0)

# if __name__ == "__main__":
#     # Example usage
#     dataset_path = sys.argv[1]
#     dtree_learner = DTreeLearner(base_features=CONFIG_VARS)
#     dtree = dtree_learner.learn(dataset_path)
#     dtree_tester = DTreeTester(dtree)
#     print("DTree Tester initialized.")
#     conjuncts = list(dtree_tester.candidate_to_conjuncts(dtree))
#     print(f"Extracted {len(conjuncts)} conjuncts from the decision tree.")
#     counterexamples = []
#     for i, conjunct in enumerate(conjuncts):
#         print(f"Conjunct {i+1}: {conjunct}")
#         maximality_cex, in_dtree = dtree_tester.get_maximality_cex(
#             conjunct, sampler=np.random.uniform
#         )
#         if maximality_cex is not None:
#             print(f"Maximality counterexample: {maximality_cex}")
#             counterexamples.append(maximality_cex)
#         else:
#             print("No maximality counterexample found.")
#         safety_cex = dtree_tester.get_safety_cex(conjunct, sampler=np.random.uniform)
#         if safety_cex is not None:
#             print(f"Safety counterexample: {safety_cex}")
#             counterexamples.append(safety_cex)
#         else:
#             print("No safety counterexample found.")
#     configtester = ConfigTester()
#     for i, cex in enumerate(counterexamples):
#         print(f"Testing counterexample {i+1}: {cex}")
#         success, dataset = configtester.test_config(cex)
#         if success:
#             print(f"Counterexample {i+1} succeeded with dataset.")
#         else:
#             print(f"Counterexample {i+1} failed or did not run the simulation.")

if __name__ == "__main__":
    # Deferred import to avoid circular import (check_cexs imports CONFIG_EPSILONS from here)
    from check_cexs import check_maximality_cex

    bounds = {
        (("npc_speed", "<=", 1.5),): False,
        (
            ("cloudiness", "<=", 28.0),
            ("npc_speed", "<=", 1.9),
            ("npc_speed", ">", 1.5),
        ): False,
        (
            ("fog_density", ">", 58.0),
            ("npc_speed", "<=", 1.9),
            ("npc_speed", ">", 1.5),
        ): True,
        (("npc_speed", ">", 1.9),): True,
    }

    sampler = ConfigSampler()
    dtree_tester = DTreeTester(sampler)

    print("Generating maximality cexs...")
    m_cexs = dtree_tester.get_m_cex(bounds, num=5)

    print(f"\n{'='*60}")
    print(f"Checking {len(m_cexs)} maximality cexs:")
    all_valid = True
    for cex in m_cexs:
        valid, reason = check_maximality_cex(bounds, cex)
        status = "OK" if valid else f"FAIL ({reason})"
        print(f"  [{status}]  {cex}")
        all_valid = all_valid and valid

    print(
        "\n"
        + (
            "All maximality cexs valid!"
            if all_valid
            else "Some maximality cexs FAILED!"
        )
    )
