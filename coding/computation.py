from typing import Callable
import graphviz
from IPython.display import display
import math

class Computation:
    def __init__(self, value: int | float | None, is_constant=False, label=None, partials=(None, None), link=(None,None)):
        self.value = value
        self.label = round(value, 3) if label is None else label
        self.gradient = None
        self.link = link
        self.partials = partials
        self.parents = []
        self.is_constant = is_constant

    def backpropagate(self, loss_grad: float):
        def _backpropagate(comp: Computation, last_grad: float, partial: float):
            contribution = last_grad * partial
            if comp.gradient is None:
                comp.gradient = contribution
            else:
                comp.gradient += contribution

            for i in range(len(comp.link)):
                if comp.link[i] is not None:
                    _backpropagate(comp.link[i], contribution, comp.partials[i])
        _backpropagate(self, loss_grad, 1)
        
    def zero_grad(self):
        for comp in find_outputs(self)[1]:
            comp.gradient = None

    def _manage_relationship(self, other, op: str, parent_val: Callable[["Computation", "Computation"],[]], partials: Callable[["Computation", "Computation"], [tuple]]):
        if (not isinstance(other, Computation)):
            other = Computation(other, is_constant=True)
        parent = Computation(parent_val(self, other), label=op, link=(self, other), partials=partials(self, other))
        self.parents.append(parent)
        other.parents.append(parent)
        return parent
    
    def __str__(self):
        return str(self.value)
    
    def __add__(self, other):
        deriv = lambda x: 0 if x.is_constant else 1
        parent = self._manage_relationship(other, "+", lambda x,y: x.value + y.value, lambda x,y: (deriv(x),deriv(y)))
        return parent
    __radd__ = __add__

    def __sub__(self, other):
        deriv = lambda x,y: 0 if x.is_constant else 1
        parent = self._manage_relationship(other, "-", lambda x,y: x.value - y.value, lambda x,y: (deriv(x,y),-1*deriv(y,x)))
        return parent
    def __rsub__(self, base):
        if not isinstance(base, Computation):
            base = Computation(base, is_constant=True)
        return base.__sub__(self)

    def __mul__(self, other):
        parent = self._manage_relationship(other, "*", lambda x,y: x.value * y.value, lambda x,y: (y.value,x.value))
        return parent
    __rmul__ = __mul__

    def __truediv__(self, other):
        deriv_num = lambda x,y: 0 if x.is_constant else y.value / (y.value ** 2)
        deriv_den = lambda x,y: 0 if y.is_constant else x.value / (y.value ** 2)
        parent = self._manage_relationship(other, "/", lambda x,y: x.value / y.value, lambda x,y: (deriv_num(x,y),-1*deriv_den(x,y)))
        return parent
    def __rtruediv__(self, base):
        if not isinstance(base, Computation):
            base = Computation(base, is_constant=True)
        return base.__truediv__(self)

    def __pow__(self, exponent):
        deriv_base = lambda x,y: 0 if x.is_constant else y.value * (x.value ** (y.value-1))
        deriv_exp = lambda x,y: 0 if y.is_constant else (x.value ** y.value) * math.log(x.value)
        parent = self._manage_relationship(exponent, "**", lambda x,y: x.value ** y.value, lambda x,y: (deriv_base(x,y), deriv_exp(x,y)))
        return parent
    def __rpow__(self, base):
        if not isinstance(base, Computation):
            base = Computation(base, is_constant=True)
        return base.__pow__(self)
    @staticmethod
    def log(exponent):
        base = Computation(None, label="ln", is_constant=True)
        parent = base._manage_relationship(exponent, "log", lambda x,y: math.log(y.value), lambda x,y: (0, 1 / y.value))
        return parent
    @staticmethod
    def exp(exponent):
        base = Computation(None, label="exp", is_constant=True)
        parent = base._manage_relationship(exponent, "exp", lambda x,y: math.exp(y.value), lambda x,y: (0, math.exp(y.value)))
        return parent

    def _val(self, other):
        return other.value if isinstance(other, Computation) else other if isinstance(other, (int, float)) else NotImplemented

    def __eq__(self, other): return self.value == v if (v := self._val(other)) is not NotImplemented else NotImplemented
    def __ne__(self, other): return self.value != v if (v := self._val(other)) is not NotImplemented else NotImplemented
    def __lt__(self, other): return self.value <  v if (v := self._val(other)) is not NotImplemented else NotImplemented
    def __le__(self, other): return self.value <= v if (v := self._val(other)) is not NotImplemented else NotImplemented
    def __gt__(self, other): return self.value >  v if (v := self._val(other)) is not NotImplemented else NotImplemented
    def __ge__(self, other): return self.value >= v if (v := self._val(other)) is not NotImplemented else NotImplemented
    def __hash__(self): return id(self)

def find_outputs(start: Computation) -> tuple[list[Computation], list[Computation]]:
    """Walk both directions from any node and return the final results.
    Created with AI to help with visualization and debugging
    """
    seen: set[Computation] = set()
    stack: list[Computation] = [start]
    outputs: list[Computation] = []

    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)

        if not node.parents:
            outputs.append(node)

        stack.extend(node.parents)
        stack.extend(child for child in node.link if child is not None)

    return outputs, list(seen)
def traverse(start: Computation) -> None:
    """
    Created with AI to help with visualization
    """
    graph = graphviz.Digraph()
    graph.attr(rankdir="BT")
    seen = set()

    def visit(node: Computation):
        if node in seen:
            return

        seen.add(node)
        node_id = str(id(node))

        is_op = isinstance(node.label, str)
        label = f"{node.label} {"\ngrad:" + str(round(node.gradient, 1)) if node.gradient is not None else ""}"

        graph.node(
            node_id,
            label=label,
            shape="ellipse" if is_op else "box",
            style="dashed" if node.is_constant else "solid"
        )

        for child in node.link:
            if child is not None:
                visit(child)
                graph.edge(str(id(child)), node_id)

    for output in find_outputs(start)[0]:
        visit(output)

    display(graph)