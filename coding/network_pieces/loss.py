
from typing import Callable
from .neuron import Computation


type loss_func = Callable[[list[Computation], float], float]
class Loss():
    def __init__(self, loss_func: loss_func):
        self.loss_func = loss_func
    def compute(self, outputs: list[Computation], y: float)->Computation:
        return self.loss_func(outputs, y)
    @staticmethod
    def MSE()->"Loss":
        def mse(outputs: list[Computation], y: float)->Computation:
            if len(outputs) != 1:
                raise Exception("More than 1 output not supported")
            prediction = outputs[0]
            return (prediction - y)**2
        return Loss(mse)
    def BinaryCrossEntropy() -> "Loss":
        def bse(outputs: list[Computation], y: float)->Computation:
            if len(outputs) != 1:
                raise Exception("More than 1 output not supported")
            prediction = outputs[0]
            y = Computation(y)
            return -1 * ((y*Computation.log(prediction)) + ((1-y)*Computation.log(1-prediction)))
        return Loss(bse)