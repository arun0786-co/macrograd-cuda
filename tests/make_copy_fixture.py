# writes tests/copy_macrograd.txt for kernels/copy.cu. run it from the repo root:
#   python3 tests/make_copy_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer
from engine import concat, stack

random.seed(3)
w = writer("copy")
ops = {
    "permute": lambda x: x.permute(2, 0, 1),
    "transpose": lambda x: x.transpose(1, 2),
    "flip": lambda x: x.flip(0, 2),
    "slice": lambda x: x[:, :, 1::2],
    "roll": lambda x: x.roll(-5, 1),
    "repeat": lambda x: x.repeat(2, 1, 3),
    "pad": lambda x: x.pad([(1, 0), (2, 1)], value=0.5),
    "tril": lambda x: x.tril(-1),
    "triu": lambda x: x.triu(-1),
}
for name, f in ops.items():
    w.case(name, f, x=rand(2, 3, 4))
w.case("expand", lambda x: x.expand((2, 3, 4)), x=rand(1, 3, 1))
w.case("concat", lambda a, b: concat([a, b], axis=1), a=rand(2, 3, 4), b=rand(2, 2, 4))
w.case("stack", lambda a, b: stack([a, b], axis=1), a=rand(3, 4), b=rand(3, 4))
w.save()
