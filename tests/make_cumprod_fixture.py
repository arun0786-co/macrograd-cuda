# writes tests/cumprod_macrograd.txt for kernels/cumprod.cu. run it from the repo root:
#   python3 tests/make_cumprod_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer

random.seed(4)
w = writer("cumprod")
for name in ["cumprod", "prod"]:
    for axis in range(3):
        w.case(f"{name}_{axis}", lambda x: getattr(x, name)(axis), x=rand(2, 3, 4))
        x = rand(2, 3, 4)
        for i in [1, 6, 9, 22]:
            x.data[i] = 0.0
        w.case(f"{name}z_{axis}", lambda x: getattr(x, name)(axis), x=x)
w.save()
