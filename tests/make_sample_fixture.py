# writes tests/sample_macrograd.txt, for kernels/sample.cu: macrograd's picks for given scores
# and uniform numbers, with temperature, top_k and top_p.
#   python3 tests/make_sample_fixture.py [path/to/macrograd]
import random
import struct

from fixture import tensor, writer
from nn import sample


class given:
    # hands out these numbers instead of random ones
    def __init__(self, us):
        self.us = iter(us)

    def random(self):
        return next(self.us)


def f32(v):
    # the GPU's scores are floats, so macrograd gets the same rounded values
    return struct.unpack("f", struct.pack("f", v))[0]


random.seed(0)
w = writer("sample")
inf = float("inf")
count = 0


def add(rows, temperature, top_k, top_p, us=None):
    global count
    us = us or [random.random() for _ in rows]
    V = len(rows[0])
    picks = sample(tensor(rows), temperature, top_k, top_p, rng=given(us))
    name = f"c{count}"
    count += 1
    w.put(name + ".args", [V, temperature, top_k or 0, 1.0 if top_p is None else top_p])
    w.put(name + ".x", [v for row in rows for v in row])
    w.put(name + ".u", us)
    w.put(name + ".picks", picks)


# not top_p 0.8 with top_k 10: ten tied scores have 0.1 each, and eight of those add up to
# 0.7999999999999999, so rounding would decide whether a ninth is kept
for temperature in (1.0, 0.8, 0.3, 2.0, 0.0):
    for top_k, top_p in [(None, None), (1, None), (5, None), (100, None), (None, 0.5), (None, 0.9), (None, 0.05), (10, 0.85)]:
        rows = [[f32(random.gauss(0.0, 2.0)) for _ in range(65)] for _ in range(12)]
        rows += [[float(random.randint(-2, 2)) for _ in range(65)] for _ in range(12)]
        add(rows, temperature, top_k, top_p)
# four equal scores have probability exactly 1/4 each: top_p 0.5 keeps the first two, and u
# on a border belongs to the next id
flat = [0.0, 0.0, 0.0, 0.0]
us = [0.0, 0.25, 0.4999, 0.5, 0.75, 0.9999]
for top_k, top_p in [(None, None), (None, 0.5), (None, 0.51), (2, None), (3, 0.5)]:
    add([flat] * len(us), 1.0, top_k, top_p, us)
# -0 and 0 tie, and -inf is never picked
signs = [-0.0, 0.0, -0.0, -1.0]
add([signs] * len(us), 1.0, 1, None, us)
add([signs] * len(us), 1.0, None, 0.6, us)
add([signs] * len(us), 0.0, None, None, us)
holes = [-inf, 1.0, -inf, 0.5, -inf]
add([holes] * len(us), 1.0, None, None, us)
add([holes] * len(us), 1.0, 4, 0.99, us)
w.save()
print(count, "cases")
