from typing import Protocol
from .computation import Computation
from .neuron import Neuron

class Layer(Protocol):
    neurons: list[Neuron] = []
    def compute(self, inputs: list[Computation])->list[Computation]:
        ...
    def parameters(self)->list[Computation]:
        ...

class Model():
    def __init__(self, layers: list[Layer]):
        self.layers = layers
        if len(layers) == 0:
            raise Exception("Expected more than 0 layers")
    def compute(self, inputs: list[float])->Computation:
        
        # if len(inputs) != len(self.layers[0].neurons):
        #     raise Exception("Inputs should match the size of the first layer")

        inputComp = [Computation(inp) for inp in inputs]
        for layer in self.layers:
            inputComp = layer.compute(inputComp)
        return inputComp
    def parameters(self)->list[Computation]:
        parameters = []
        for layer in self.layers:
            parameters.extend(layer.parameters())
        return parameters 