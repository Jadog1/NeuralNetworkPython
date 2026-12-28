from dataclasses import dataclass
from typing import Callable
import math
from computation import Computation, traverse

@dataclass
class Case:
    eq: Callable[
        [Computation, Computation, Computation],
        tuple[Computation, dict[Computation, float]]
    ]

cases = [
    Case(lambda a, b, c: (a * b, {a: -32, b: -16})),
    # Variations of multiplication
    Case(lambda a, b, c: ((a * b)*(a * b), {a: -96, b: -48})), # -12
    Case(lambda a, b, c: ((a * b)**2, {a: -96, b: -48})), # -12
    Case(lambda a, b, c: ((d := a * b) * d, {a: -96, b: -48, d: -48})),
    # Division
    Case(lambda a, b, c: (1/b, {b: 4.75})),
    Case(lambda a, b, c: (b/2, {b: -9})),
    Case(lambda a, b, c: (3/b, {b: 12.75})),
    Case(lambda a, b, c: (c/b, {b: 12.75, c: -8.5})),
    
    # Subtraction
    Case(lambda a, b, c: (a - b, {a: -22, b: 22})),
    Case(lambda a, b, c: (b - a, {a: 18, b: -18})),
    Case(lambda a, b, c: (2 - a, {a: 18})),
    Case(lambda a, b, c: (a - a, {a: 0})),
    # ln
    Case(lambda a, b, c: (Computation.log(b), {b: -9.30})),
    Case(lambda a, b, c: (Computation.log(2*b), {b: -8.613})),
    # exp
    Case(lambda a, b, c: (Computation.exp(b), {b: -38.58})),
    Case(lambda a, b, c: (Computation.exp(2*b), {b: 9739.91})),

    Case(lambda a, b, c: (a * b * c, {a: -48, b: -24, c: -16})),
    Case(lambda a, b, c: (a + b, {a: -14, b: -14})),
    Case(lambda a, b, c: (a + b + c, {a: -8, b: -8, c: -8})),
    Case(lambda a, b, c: ((a + b) + c, {a: -8, b: -8, c: -8})),
    Case(lambda a, b, c: (a * b + c, {a: -20, b: -10, c: -10})),
    Case(lambda a, b, c: (b**3, {b: -48})), # -4 * (3 * 2^2)
    Case(lambda a, b, c: (c**c, {c: 1926.44})), # 34 * ((3 * 3^2) + (3^3 * ln(3)))
    Case(lambda a, b, c: (3**c, {c: 1004.44})), # 34 * (3^3 * ln(3)) = 34 * 29.66
]

for case in cases:
    a, b, c = Computation(1), Computation(2), Computation(3)

    eq, expected = case.eq(a, b, c)

    loss_grad = 2 * (eq.value - 10)
    eq.backpropagate(loss_grad)

    try:
        for comp, gradient in expected.items():
            assert math.isclose(comp.gradient, gradient, abs_tol=0.5), (
                f"Expected {gradient}, got {comp.gradient} "
                f"on {comp.value}"
            )

        print("Test passed!")

    except AssertionError as e:
        print(f"Test failed: {e}")
        traverse(eq)