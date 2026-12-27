# writes tests/pool2d_macrograd.txt for kernels/pool2d.cu. run it from the repo root:
#   python3 tests/make_pool2d_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer
from engine import tensor

w = writer("pool2d")
random.seed(6)
values = rand(2, 2, 6, 7).data
for k, s in [(2, 2), (3, 1), (2, 3)]:
    for name in ["max", "avg"]:
        random.seed(k * 10 + s)  # the same dy for both ops
        x = tensor(values, shape=(2, 2, 6, 7))
        w.case(f"{name}_k{k}s{s}", lambda x: getattr(x, name + "_pool2d")(k, s), x=x)
w.save()
