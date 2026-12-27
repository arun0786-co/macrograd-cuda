# writes tests/binary_macrograd.txt for kernels/binary.cu. run it from the repo root:
#   python3 tests/make_binary_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer
from engine import tensor, where

random.seed(1)
w = writer("binary")
ops = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "maximum": lambda a, b: a.maximum(b),
    "minimum": lambda a, b: a.minimum(b),
}
# equal shapes, b repeated, and both repeated along different dims
shapes = {"": [(2, 3, 4), (2, 3, 4)], "_b": [(2, 3, 4), (3, 1)], "_a": [(3, 1), (2, 1, 4)]}


def quarters(shape):
    # from a few values, so maximum and minimum see ties
    t = rand(*shape)
    return tensor([random.choice([-1.5, -0.75, 0.5, 1.25]) for _ in t.data], shape=shape)


for name, f in ops.items():
    for suffix, (sa, sb) in shapes.items():
        w.case(name + suffix, f, a=quarters(sa), b=quarters(sb))

c = tensor([random.choice([0.0, 1.0, -2.0]) for _ in range(8)], shape=(2, 1, 4))
w.put("where.c", c.data)
w.case("where", lambda a, b: where(c, a, b), a=rand(2, 3, 4), b=rand(3, 1))
w.save()
