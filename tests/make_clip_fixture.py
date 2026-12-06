# writes tests/clip_macrograd.txt: macrograd's clip_grad_norm on the gradients of three
# tensors, for kernels/clip_grad_norm.cu to compare against. needs macrograd next to this
# repo, or its path:
#   python3 tests/make_clip_fixture.py [path/to/macrograd]
#
# the gradients are rounded to float first, so both sides start from the same numbers.
# the file has the count and the gradients (all tensors one after another), then for a
# max_norm under the norm and one over it: max_norm, the norm macrograd returns, and the
# gradients after clipping
import os
import random
import struct
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "macrograd"))
from engine import tensor
from optim import clip_grad_norm


def to_float(x):
    return struct.unpack("f", struct.pack("f", x))[0]


random.seed(0)
sizes = [12, 1, 30]
grads = [[to_float(random.uniform(-2, 2)) for _ in range(n)] for n in sizes]
flat = [g for gs in grads for g in gs]
lines = [str(len(flat)), " ".join(f"{g:.9g}" for g in flat)]
norm = sum(g * g for g in flat) ** 0.5
for max_norm in (to_float(norm / 3), to_float(norm * 2)):
    params = [tensor([0.0] * n) for n in sizes]
    for p, gs in zip(params, grads):
        p.grad = list(gs)
    total = clip_grad_norm(params, max_norm)
    lines.append(f"{max_norm:.9g} {total:.17g}")
    lines.append(" ".join(f"{g:.17g}" for p in params for g in p.grad))
    print(f"max_norm {max_norm:.4f}: norm {total:.6f}")
with open(os.path.join(here, "clip_macrograd.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
