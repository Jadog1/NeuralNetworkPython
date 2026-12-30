from typing import Callable
from .neuron import Computation, Neuron


class LinearLayer():
    def __init__(self, neuron_count: int):
        self.neurons = [Neuron() for _ in range(neuron_count)]
    def compute(self, inputs: list[Computation])->list[Computation]:
        outputs = []
        for neuron in self.neurons:
            outputs.append(neuron.compute(inputs))
        return outputs
    def parameters(self)->list[Computation]:
        parameters = []
        for neuron in self.neurons:
            parameters.extend(neuron.parameters())
        return parameters

type activation_func = Callable[[Computation], Computation]
class ActivationLayer():
    def __init__(self, activation_func: activation_func):
        self.activation_func=activation_func
    def compute(self, inputs: list[Computation])->list[Computation]:
        outputs = []
        for input in inputs:
            outputs.append(self.activation_func(input))
        return outputs
    def parameters(self)->list[Computation]:
        return []
    @staticmethod
    def Relu(leaky = 0.2)->"ActivationLayer":
        return ActivationLayer(lambda c: c if c >= 0 else c * leaky)
    @staticmethod
    def Sigmoid()->"ActivationLayer":
        return ActivationLayer(lambda c: 1 / (1 + Computation.exp(-1 * c)))
    # TODO: If we want to implement something like softmax, we will need to support accepting a list of computation