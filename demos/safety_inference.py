
"""
fog: [0, 100]
sunlight: [-90, +90]
rain: [0, 100]
sun: [0, 360]
speed: [0, 10]
"""
from src.ppl.language import SamplingProgram, WeightingForwardProgram
import numpy as np


class EnvironmentPrior(SamplingProgram):
    def sample_batch(self, contingency_variables, num_samples):
    
    

class SensingModel:


class SafetyInference:
    def __init__(self, safety_oracle, inference_method, inference_method_args):
        self.safety_oracle = safety_oracle
        self.inference_method = inference_method
        self.inference_method_args = inference_method_args
    
    def construct_sensing_model(self):
