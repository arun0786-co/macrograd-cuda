# writes tests/optim_more_macrograd.txt for kernels/optim_more.cu: the weights after each of
# five steps of every optimizer, on the same gradients. run it from the repo root:
#   python3 tests/make_optim_more_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer
from engine import tensor
from nn import module
from optim import EMA, SGD, Adagrad, Lion, RMSprop

random.seed(9)
N, STEPS = 37, 5
w = writer("optim_more")
w0 = rand(N, low=-1.0, high=1.0).data
grads = [rand(N, low=-1.0, high=1.0).data for _ in range(STEPS)]
for g in grads:
    g[3] = 0.0  # a weight that never gets a grad
w.put("w", w0)
for t, g in enumerate(grads, 1):
    w.put(f"grad{t}", g)

optimizers = {
    "nesterov": lambda p: SGD([p], lr=0.1, momentum=0.9, weight_decay=0.01, nesterov=True),
    "adagrad": lambda p: Adagrad([p], lr=0.1),
    "rmsprop": lambda p: RMSprop([p], lr=0.01),
    "lion": lambda p: Lion([p], lr=0.01, weight_decay=0.1),
}
for name, make in optimizers.items():
    p = tensor(w0[:])
    opt = make(p)
    for t, g in enumerate(grads, 1):
        p.grad = g[:]
        opt.step()
        w.put(f"{name}{t}", p.data)


class one_weight(module):
    def __init__(self):
        super().__init__()
        self.w = tensor(w0[:])


# the weights jump to the values of grads[t], and the average follows
model = one_weight()
ema = EMA(model, decay=0.9)
for t, g in enumerate(grads, 1):
    model.w.data[:] = g
    ema.update()
    w.put(f"ema{t}", ema.average["w"])
w.save()
