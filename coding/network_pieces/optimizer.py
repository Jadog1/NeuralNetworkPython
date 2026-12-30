from .computation import Computation

class Optimizer():
    def __init__(self, parameters: list[Computation], lr=0.01):
        self.parameters = parameters
        self.lr=lr
    def step(self):
        for parameter in self.parameters:
            parameter.value = parameter.value - (self.lr * parameter.gradient)