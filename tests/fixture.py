# shared by the newer fixture scripts: finds macrograd (next to this repo, or the path given
# as the first argument) and writes arrays for kernels/check.h to read, one per line: a name,
# then the values with 17 significant digits
import os
import random
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "macrograd"))
from engine import tensor


def rand(*shape, low=-2.0, high=2.0):
    n = 1
    for d in shape:
        n *= d
    return tensor([random.uniform(low, high) for _ in range(n)], shape=shape)


class writer:
    def __init__(self, name):
        self.path = os.path.join(here, name + "_macrograd.txt")
        self.lines = []

    def put(self, name, values):
        self.lines.append(" ".join([name] + [f"{v:.17g}" for v in values]))

    def case(self, name, f, **inputs):
        # runs f on the inputs and backward on sum(out * dy), and writes the inputs, dy, y
        # and each input's grad: name.x, name.dy, name.y, name.dx for an input called x
        y = f(*inputs.values())
        dy = rand(*y.shape)
        (y * dy).sum().backward()
        for k, t in inputs.items():
            self.put(f"{name}.{k}", t.data)
            self.put(f"{name}.d{k}", t.grad)
        self.put(f"{name}.dy", dy.data)
        self.put(f"{name}.y", y.data)

    def save(self):
        with open(self.path, "w") as f:
            f.write("\n".join(self.lines) + "\n")
        print("wrote", os.path.basename(self.path))
