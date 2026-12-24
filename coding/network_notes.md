# DIY Neural Net

## Main Parts

### Neuron

A neuron will need access to:
- Computation Graph
- Backwards propagation
- Forward propagation

Need to be a custom "Tensor" class to implement operations to propagate things like computation graph

### Activation func

Likely needs to implement some base class in similar fashion to a neuron operation. To capture this in the computation network,
it sounds like we will need to rethink our base units. We might need something smaller than a neuron. Maybe a neuron is composed of other
units that represent a variable/constant? Maybe a base class for numerical, and one can be constant and one variable?

### Layer

Need access to many neurons

### Network

Establish parent/child relationships between layers

### Computational Graph

For a computational graph, we can create our own class that track operations. This will rely on that.
Whatever that grouping looks like, it will reuse existing objects so that the optimizer can interact.

Will need to support up to N children and M parents

Satisfies auto diff

### Loss function

Using MSE keeps things simple

### Optimizer

As a basic optimizer, we can just use:

`w_i = w_i - n \frac{\partial L}{\partial w_i}

## Proposed order

1. Scalar arithmetic and computational relationships.
2. Automatic differentiation of a simple mathematical expression.
3. Expressions with branching computational paths.
4. A single neuron.
5. Multiple neurons and layers.
6. Loss computation and optimization.
7. Tensor operations and vectorization.
