# writes tests/reduce_axis_macrograd.txt for kernels/reduce_axis.cu. run it from the repo root:
#   python3 tests/make_reduce_axis_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer

random.seed(2)
w = writer("reduce_axis")
for name in ["sum", "mean", "var", "std", "norm", "logsumexp", "max", "min"]:
    for axis in [0, 1, 2, None]:
        if name == "std" and axis is not None:
            continue  # macrograd's std reduces everything
        case = f"{name}_{'all' if axis is None else axis}"
        x = rand(2, 3, 4)
        w.case(case, lambda x: x.std() if name == "std" else getattr(x, name)(axis), x=x)
        if name in ("max", "min"):
            w.put(case + ".arg", getattr(x, "arg" + name)(axis).data)
w.save()
