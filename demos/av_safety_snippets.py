# Snippet A. Order-1: given a sensor reading, infer P(safe | measured)
#
# safety_distribution = infer_distribution {
#     ground_truth ~ GroundTruthPrior();
#     observe measured_values ~ SensingModel(ground_truth);
#     safety = SafetyOracle(ground_truth);
#     return safety;
# };
# probably_safe = Expectation(safety_distribution == Safe) > 0.5;


# Snippet B. Order-2: given a true ground truth, what fraction of sensor
# readings lead the monitor to a correct decision?
#
# true_ground_truth = input();
# monitor_decision = infer_distribution {
#     measured_values ~ SensingModel(true_ground_truth);
#     safety_distribution = infer_distribution {
#         ground_truth ~ GroundTruthPrior();
#         observe measured_values ~ SensingModel(ground_truth);
#         safety = SafetyOracle(ground_truth);
#         return safety;
#     };
#     probably_safe = Expectation(safety_distribution == Safe) > 0.5;
#     return probably_safe;
# };
# false_negative_rate = Expectation(monitor_decision == Safe);


# Snippet C. Order-3: false negative rate integrated over the unsafe region
#
# false_negative_distribution = infer_distribution {
#     true_ground_truth ~ UnsafeRegionPrior();
#     monitor_decision = infer_distribution {
#         measured_values ~ SensingModel(true_ground_truth);
#         safety_distribution = infer_distribution {
#             ground_truth ~ GroundTruthPrior();
#             observe measured_values ~ SensingModel(ground_truth);
#             safety = SafetyOracle(ground_truth);
#             return safety;
#         };
#         probably_safe = Expectation(safety_distribution == Safe) > 0.5;
#         return probably_safe;
#     };
#     return Expectation(monitor_decision == Safe);
# };
# false_negative_rate = Expectation(false_negative_distribution);
