import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

gen = np.random.default_rng(42)

class LinearRegressionScratch():
    def __init__(self, tol = 0.001, lr = 0.01, max_iter = 500):
        self.tol = tol
        self.max_iter = max_iter
        self.lr = lr
        self.iter = 0
        self.iter_tol = None
        

    def fit(self, X: np.ndarray, y: np.ndarray):
        weights = np.ones(X.shape[1])
        bias = 1
        prev_pred = X @ weights + bias
        batch_size = len(y)

        for _ in range(self.max_iter):
            grad = (y - prev_pred) @ X
            # display(grad)
            weights += (grad * (self.lr/batch_size)) 
            bias += self.lr * np.mean(y - prev_pred)
            pred = X @ weights + bias

            self.iter+=1
            self.iter_tol = np.max(np.abs(pred - prev_pred))
            if self.iter_tol <= self.tol:
                break
            prev_pred = pred
        self.weights = weights
        self.bias = bias

    def predict(self, X:np.ndarray):
        return (self.weights * X).sum(axis=1) + self.bias

def gen_samples(x_weights: list[float], bias: float, error=0.5, samples=100):
    X = gen.uniform(-1*samples*3, samples*3, (samples, len(x_weights)))
    return  X, (X @ np.asarray(x_weights)) + gen.uniform(0, error, samples) + bias