# writes tests/swiglu_macrograd.txt: macrograd's silu(a) * b, the gate inside swiglu, and
# its backward, for kernels/swiglu.cu to compare against. run it from the repo root with
# macrograd next to this repo, or give its path:
#   python3 tests/make_swiglu_fixture.py [path/to/macrograd]
#
# the file has n on the first line, then a, b, dout, out, da, db, one line each, 17
# significant digits. macrograd gets da and db by running backward on sum(out * dout)
import os
import random
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "macrograd"))
from engine import tensor

N = 40
random.seed(0)
a = tensor([random.uniform(-6, 6) for _ in range(N)])
b = tensor([random.uniform(-1, 1) for _ in range(N)])
dout = tensor([random.uniform(-1, 1) for _ in range(N)])
out = a.silu() * b
(out * dout).sum().backward()
lines = [str(N)]
for values in [a.data, b.data, dout.data, out.data, a.grad, b.grad]:
    lines.append(" ".join(f"{v:.17g}" for v in values))
with open(os.path.join(here, "swiglu_macrograd.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote silu(a) * b on {N} values")
