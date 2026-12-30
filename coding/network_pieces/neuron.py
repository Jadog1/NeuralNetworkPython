import numpy as np
from .computation import Computation
class seed_handler:
    def __init__(self):
        self.seed = 42
        self.gen = np.random.default_rng(42)
    def init_random(self)->float:
        return self.gen.normal(0, 0.5)
    def update_seed(self, seed: int):
        self.gen = np.random.default_rng(seed)
        self.seed = seed

seeder = seed_handler()

class Neuron():
    def __init__(self):
        self.weights = []
        self.bias = Computation(seeder.init_random())
    def compute(self, inputs: list[Computation])->Computation:
        if not self.weights:
            self.weights = [Computation(seeder.init_random()) for _ in range(len(inputs))]
        result = self.weights[0] * inputs[0]
        for i in range(1, len(inputs)):
            result += (self.weights[i] * inputs[i])
        return result + self.bias
    def parameters(self)->list[Computation]:
        return self.weights + [self.bias]