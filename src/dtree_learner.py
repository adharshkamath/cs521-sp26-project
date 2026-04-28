import z3
import json
import itertools
import subprocess
import pandas as pd
import numpy as np
import pickle
import os
from config_sampler import ConfigSampler
from conflict_resolver import ConflictResolver
from sklearn.tree import DecisionTreeClassifier, export_text, export_graphviz
from dtree_tester import DTreeTester
import datetime

RANDOM_SEED = 42


class DTreeLearner:
    def __init__(self, base_features=[], path_to_c5="./c50exact/c5.0dbg"):
        script_path = os.path.dirname(os.path.abspath(__file__))
        path_to_c5 = os.path.abspath(os.path.join(script_path, path_to_c5))
        self.cmd = f"{path_to_c5} -I 1 -m 1 -f "
        self.base_features = base_features
        self.derived_feature_map = {}
        self._var_coeff_map = {}
        self.precision = 1

    def normalize(self, var, value):
        lower, upper = ConfigSampler.CONFIG_VAR_BOUNDS[var]
        return (value - lower) / (upper - lower)

    def _generate_derived_features(self, k=2):
        res = []
        for var in self.base_features:
            var_coeff_map = {var: -1}
            expr = f"(-1*{var})"
            name = expr
            res.append((name, (var_coeff_map, expr)))

        if len(self.base_features) < k:
            return res

        coeff_combinations = list(itertools.product([-1, 1], repeat=k))
        var_id_iter = range(len(self.base_features))
        for selected_var_ids in itertools.combinations(var_id_iter, k):
            for coeff in coeff_combinations:
                var_coeff_map = {
                    self.base_features[i]: c for c, i in zip(coeff, selected_var_ids)
                }
                expr = " + ".join(
                    f"({c}*{self.base_features[i]})"
                    for c, i in zip(coeff, selected_var_ids)
                )
                name = f"({expr})"
                res.append((name, (var_coeff_map, expr)))
        return res

    def generate_features(self):
        # for k in range(2, len(self.base_features) + 1):
        #     self.derived_feature_map.update(self._generate_derived_features(k))

        self._var_coeff_map.update([(var, {var: 1}) for var in self.base_features])
        self._var_coeff_map.update(
            [
                (var, coeff_map)
                for var, (coeff_map, _) in self.derived_feature_map.items()
            ]
        )

    def write_features(self, path):
        file_lines = (
            ["precondition."]
            + [f"{var}:  continuous." for var in self.base_features]
            + [
                f"{var} := {expr}."
                for var, (_, expr) in self.derived_feature_map.items()
            ]
            + ["precondition:  True, false."]
        )
        with open(path + ".names", "w") as f:
            f.write("\n".join(file_lines))

    def read_dataset(self, path):
        df = pd.read_csv(path, header=None)
        dataset = []
        for _, row in df.iterrows():
            # print(row)
            data_point = {}
            for i, var in enumerate(self.base_features):
                data_point[var] = float(row[i])
            label = row[len(self.base_features)]
            if isinstance(label, str):
                label = label.strip().lower() == "true"
            data_point["label"] = True if label == True else False
            dataset.append(data_point)
        return dataset

    def learn(self, dataset_name="dataset/dataset", z3_expr=False):
        self.generate_features()
        self.write_features(dataset_name)
        dataset = self.read_dataset(dataset_name + ".data")
        with open(dataset_name + ".data", "w") as f:
            for data_point in dataset:
                line = (
                    ",".join(str(data_point[var]) for var in self.base_features)
                    + f",{str(data_point['label']).lower()}\n"
                )
                f.write(line)
        proc = subprocess.Popen(self.cmd + dataset_name, shell=True)
        _, error = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"Error running C5.0: {error}")

        if z3_expr:
            return self.get_pre_from_json(f"{dataset_name}.json")
        else:
            with open(f"{dataset_name}.json") as json_file:
                tree = json.load(json_file)
                return tree

    def get_pre_from_json(self, path, flip=False):
        try:
            with open(path) as json_file:
                tree = json.load(json_file)
                return self.parse_tree(tree, flip=flip)
        except json.JSONDecodeError:
            raise ValueError(f"Cannot parse {path} as a JSON file")

    def parse_tree(self, tree, flip=False) -> z3.BoolRef:
        if tree["children"] is None:
            # At a leaf node, return the clause
            if tree["classification"]:
                if flip:
                    return z3.BoolVal(False)  # False leaf node
                return z3.BoolVal(True)  # True leaf node
            else:
                if flip:
                    return z3.BoolVal(True)  # True leaf node
                return z3.BoolVal(False)  # False leaf node
        elif len(tree["children"]) == 2:
            # Post-order traversal
            left = self.parse_tree(tree["children"][0], flip=flip)
            right = self.parse_tree(tree["children"][1], flip=flip)
            # Create an ITE expression tree
            z3_expr = z3.Sum(
                *(
                    coeff * z3.Real(base_fvar)
                    for base_fvar, coeff in self._var_coeff_map[
                        tree["attribute"]
                    ].items()
                )
            )
            z3_cut = z3.RealVal(tree["cut"])
            if z3.is_true(left):
                if z3.is_true(right):
                    return z3.BoolVal(True)
                elif z3.is_false(right):
                    return z3_expr <= z3_cut
            if z3.is_false(left):
                if z3.is_true(right):
                    return z3_expr > z3_cut
                elif z3.is_false(right):
                    return z3.BoolVal(False)
            # else:
            return z3.If((z3_expr <= z3_cut), left, right)
        else:
            raise ValueError("error parsing the json object as a binary decision tree)")

    def get_bounds(self, tree):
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
                    and np.isclose(clb, cub, atol=10 ** (-self.precision))
                ):
                    print(
                        f"Warning: bounds for variable {var} are very close: ({clb}, {cub}), precision: {self.precision}"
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
                    and np.isclose(clb, cub, atol=10 ** (-self.precision))
                ):
                    print(
                        f"Warning: bounds for variable {var} are very close: ({clb}, {cub}), precision: {self.precision}"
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
                raise ValueError(
                    "error parsing the json object as a binary decision tree)"
                )

        traverse(tree, [])
        return branch_to_bounds

    def in_dtree(self, tree, point):
        if tree["children"] is None:
            return tree["classification"]
        var = tree["attribute"]
        cut = tree["cut"]
        if point[var] <= cut:
            return self.in_dtree(tree["children"][0], point)
        else:
            return self.in_dtree(tree["children"][1], point)

    def is_safe(self, bounds, point):
        for path, label in bounds.items():
            in_path = True
            for b in path:
                print(
                    f"Checking bound {b} for variable {b[0]} with value {point[b[0]]}"
                )
                var, op, cut = b
                if op == "<=":
                    if not point[var] <= cut:
                        in_path = False
                        break
                elif op == ">":
                    if not point[var] > cut:
                        in_path = False
                        break
                else:
                    raise ValueError(f"Invalid operator {op} in bounds")
            if in_path:
                print(f"Point {point} is in path {path} with label {label}")
                return label
            else:
                print(f"Point {point} is not in path {path}")
        raise ValueError(f"Point {point} does not satisfy any path in bounds")

    def learn_best_tree(self, X, y):
        weights = [{0: i, 1: 1} for i in range(2, 10)]

        best_tree = None
        best_alpha = None
        best_weight = None
        best_safe_in_unsafe = float("inf")

        for w in weights:
            # get all meaningful alphas for this weight
            clf = DecisionTreeClassifier(
                random_state=RANDOM_SEED,
                class_weight=w,
            )
            clf.fit(X, y)
            path = clf.cost_complexity_pruning_path(X, y)
            alphas = path.ccp_alphas

            for alpha in alphas:
                clf = DecisionTreeClassifier(
                    random_state=RANDOM_SEED,
                    class_weight=w,
                    ccp_alpha=alpha,
                )
                clf.fit(X, y)

                preds = clf.predict(X)
                unsafe_in_safe = sum(1 for p, a in zip(preds, y) if p and not a)
                safe_in_unsafe = sum(1 for p, a in zip(preds, y) if not p and a)

                if unsafe_in_safe > 0:
                    continue

                if safe_in_unsafe <= best_safe_in_unsafe:
                    best_safe_in_unsafe = safe_in_unsafe
                    best_tree = clf
                    best_alpha = alpha
                    best_weight = w

        return best_tree, best_alpha, best_weight

    def learn_dtree_scikit(self, dataset_name="dataset/dataset"):
        # learn a scikit learn decision tree and convert it
        # to the same json format as the C5.0 tree
        ds = pd.read_csv(dataset_name + ".data", header=None)
        X = ds.iloc[:, :-1].values
        y = ds.iloc[:, -1].values
        # best_tree, best_alpha, best_weight = self.learn_best_tree(X, y)
        clf = DecisionTreeClassifier(
            max_depth=5, random_state=RANDOM_SEED, class_weight={0: 10, 1: 1}
        )
        clf.fit(X, y)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        export_graphviz(
            clf,
            out_file=f"tree{timestamp}.dot",
            feature_names=self.base_features,
            class_names=["False", "True"],
            filled=True,
        )
        # Doing post-pruning using cost complexity pruning
        # because I observed some splits leading to same classification,
        # path = clf.cost_complexity_pruning_path(X, y)
        # pruning_alpha = path.ccp_alphas[2]
        # clf = DecisionTreeClassifier(
        #     max_depth=5, random_state=RANDOM_SEED, class_weight={0: 10, 1: 1}, ccp_alpha=pruning_alpha
        # )
        # clf.fit(X, y)

        best_tree = clf
        tree = {}

        t = clf.tree_
        left, right = t.children_left, t.children_right
        feat, thresh = t.feature, t.threshold

        # traverse the tree and convert it
        def traverse(node):
            if left[node] == -1 and right[node] == -1:
                return {
                    "classification": bool(
                        best_tree.classes_[np.argmax(t.value[node])]
                    ),
                    "children": None,
                }
            else:
                return {
                    "attribute": self.base_features[feat[node]],
                    "cut": float(round(thresh[node], 2)),
                    "children": [traverse(left[node]), traverse(right[node])],
                }

        tree = traverse(0)
        with open(f"{dataset_name}_approx.json", "w") as f:
            json.dump(tree, f, indent=4)
        return tree

    def create_config_dataset(
        positive_dataset,
        negative_dataset,
        output_path,
    ):
        # unpickle datasets
        with open(positive_dataset, "rb") as f:
            positive_datasets = pickle.load(f)
        with open(negative_dataset, "rb") as f:
            negative_datasets = pickle.load(f)

        positive_configs = []
        for config, dataset in positive_datasets:
            config["label"] = "true"
            positive_configs.append(config)

        negative_configs = []
        for config, dataset in negative_datasets:
            config["label"] = "false"
            negative_configs.append(config)

        # print stats about datasets
        print(f"Number of positive configs: {len(positive_configs)}")
        print(f"Number of negative configs: {len(negative_configs)}")

        dataset = positive_configs + negative_configs
        # dump to csv file
        df = pd.DataFrame(dataset)
        df.to_csv(output_path, index=False, header=False, float_format="%.6f")
        print(f"Config dataset saved to {output_path}")


class ScikitLearnDTreeLearner:
    def __init__(self, base_features=[], **kwargs):
        self.bfeats = base_features
        self.learner_args = kwargs
        self.leaf_to_class = {}

    def learn(self, dataset_path):
        dataset = pd.read_csv(dataset_path, header=None)
        X = dataset.iloc[:, :-1].values
        y = dataset.iloc[:, -1].values
        # preprocessing X
        # round it into its bucket according to ConflictResolver.CONFLICT_BUCKETS
        # round(val / bucket) * bucket
        buckets = np.array(list(ConflictResolver.CONFLICT_BUCKET.values()))
        print(buckets)
        print(X.shape, buckets.shape)
        X = X / buckets
        X = np.round(X) * buckets
        with open("normalized_dataset.csv", "w") as f:
            for i in range(X.shape[0]):
                line = (
                    ",".join(str(X[i, j]) for j in range(X.shape[1]))
                    + f",{str(y[i]).lower()}\n"
                )
                f.write(line)

        clf = DecisionTreeClassifier(**self.learner_args)
        clf.fit(X, y)
        export_graphviz(
            clf,
            out_file="tree1.dot",
            feature_names=self.bfeats,
            class_names=["False", "True"],
            filled=True,
        )
        # tree = self._extract_tree(clf.tree_)
        self.leaf_to_class = {
            i: bool(clf.classes_[np.argmax(clf.tree_.value[i])])
            for i in range(clf.tree_.node_count)
            if clf.tree_.children_left[i] == -1 and clf.tree_.children_right[i] == -1
        }
        ccp_values = clf.cost_complexity_pruning_path(X, y)
        print(f"CCP values: {ccp_values}")
        return clf

    def get_bounds(self, tree):
        t = tree.tree_
        left, right = t.children_left, t.children_right
        feat, thresh = t.feature, t.threshold

        bounds = {}

        def traverse(node, path):
            var = feat[node]
            cut = thresh[node]
            if var != -2:  # not a leaf node
                traverse(
                    left[node],
                    path + [(self.bfeats[int(var)], "<=", float(round(cut, 2)))],
                )
                traverse(
                    right[node],
                    path + [(self.bfeats[int(var)], ">", float(round(cut, 2)))],
                )
            else:
                bounds[tuple(path)] = bool(tree.classes_[np.argmax(t.value[node])])

        traverse(0, [])
        return bounds

    def is_in_tree(self, tree, point):
        leaf = tree.apply([list(point[var] for var in self.bfeats)])[0]
        return self.leaf_to_class[leaf]


if __name__ == "__main__":
    learner = DTreeLearner(base_features=list(DISCRETIZATION_BUCKETS.keys()))

    tree = {
        "attribute": "npc_speed",
        "cut": 1.35,
        "children": [
            {
                "attribute": "fog_density",
                "cut": 7.5,
                "children": [
                    {"classification": True, "children": None},
                    {
                        "attribute": "sun_altitude_angle",
                        "cut": -88.0,
                        "children": [
                            {"classification": True, "children": None},
                            {
                                "attribute": "npc_speed",
                                "cut": 1.25,
                                "children": [
                                    {"classification": False, "children": None},
                                    {
                                        "attribute": "precipitation",
                                        "cut": 51.0,
                                        "children": [
                                            {"classification": True, "children": None},
                                            {"classification": False, "children": None},
                                        ],
                                    },
                                ],
                            },
                        ],
                    },
                ],
            },
            {"classification": True, "children": None},
        ],
    }
    bounds = learner.get_bounds(tree)
    for b in bounds:
        print(b, bounds[b])
    tester = DTreeTester(ConfigSampler())
    safety_cexs = tester.get_safety_cex_simpl(bounds, num=10, random=False)
    print("Safety cexs:")
    for cex in safety_cexs:
        print(cex)
    exit(0)
    tree = learner.learn_dtree_scikit("expts/expt_20260324_010636/dataset")
    print(tree)
    bounds = learner.get_bounds(tree)
    print(bounds)
    dp = {
        "fog_density": 0.5,
        "npc_speed": 0.5,
        "cloudiness": 0.5,
        "sun_altitude_angle": 0.5,
        "precipitation": 0.5,
    }
    print(learner.in_dtree(tree, dp))

    exit(0)
    sampler = ConfigSampler(seed=42)
    tester = DTreeTester(sampler)
    conjuncts = tester.candidate_to_conjuncts(tree)
    for c in conjuncts:
        print(c)
