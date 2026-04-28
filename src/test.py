import json

from config_sampler import ConfigSampler
from dtree_learner import DTreeLearner
from dtree_tester import DTreeTester

config_sampler = ConfigSampler()
learner = DTreeLearner(base_features=list(config_sampler.config_subspace.keys()))
learner.generate_features()
tester = DTreeTester(config_sampler)

parsed_tree = learner.get_pre_from_json("expts/expt_20260222_123230/dataset.json")
print("Parsed decision tree:")
print(parsed_tree)

safety_cexs = tester.get_candidate_cexs(parsed_tree, num_maximality_cexs=7, num_safety_cexs=3)
print("Maximality counterexamples:")
for cex in safety_cexs["maximality"]:
    print(cex)

print("\nSafety counterexamples:")
for cex in safety_cexs["safety"]:
    print(cex)


