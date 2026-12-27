# writes tests/einsum_macrograd.txt for kernels/einsum.cu. run it from the repo root:
#   python3 tests/make_einsum_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer
from engine import einsum

random.seed(11)
w = writer("einsum")
# the same list as in kernels/einsum.cu
cases = [
    ("ij,jk->ik", (2, 3), (3, 4)),
    ("bij,bjk->bik", (2, 3, 4), (2, 4, 2)),
    ("i,j->ij", (3,), (4,)),
    ("ii->", (3, 3)),
    ("ii->i", (3, 3)),
    ("ij->ji", (2, 3)),
    ("cb,ab", (4, 3), (2, 3)),
    ("ijk->j", (2, 3, 4)),
    ("i,ij,j->", (3,), (3, 4), (4,)),
    ("iij,jk->ki", (3, 3, 2), (2, 4)),
]
for i, (equation, *shapes) in enumerate(cases):
    w.case(f"case{i}", lambda *x: einsum(equation, *x), **{n: rand(*s) for n, s in zip("abc", shapes)})
w.save()
