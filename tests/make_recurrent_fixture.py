# writes tests/recurrent_macrograd.txt for kernels/recurrent.cu: one step and three steps of
# each cell, and backward from the last state. run it from the repo root:
#   python3 tests/make_recurrent_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer
from engine import tensor
from nn import gru_cell, lstm_cell, rnn_cell

random.seed(10)
N, I, H = 4, 3, 5
w = writer("recurrent")
for name, make in {"rnn": rnn_cell, "lstm": lstm_cell, "gru": gru_cell}.items():
    for steps in [1, 3]:
        cell = make(I, H)
        xs = [rand(N, I) for _ in range(steps)]
        h0, c0 = rand(N, H), rand(N, H) if name == "lstm" else tensor([0.0] * (N * H), shape=(N, H))
        # the biases start at fixed values, random ones test more
        for p in [cell.b, None] if name != "gru" else [cell.b_x, cell.b_h]:
            if p is not None:
                p.data[:] = rand(*p.shape).data
        gh, gc = rand(N, H), rand(N, H) if name == "lstm" else tensor([0.0] * (N * H), shape=(N, H))
        h, c = h0, c0
        for x in xs:
            if name == "lstm":
                h, c = cell(x, (h, c))
            else:
                h = cell(x, h)
        ((h * gh).sum() + (c * gc).sum()).backward()

        key = f"{name}{steps}."
        w.put(key + "x", [v for x in xs for v in x.data])
        w.put(key + "dx", [v for x in xs for v in x.grad])
        w.put(key + "hT", h.data)
        w.put(key + "cT", c.data)
        w.put(key + "gh", gh.data)
        w.put(key + "gc", gc.data)
        b, bh = (cell.b_x, cell.b_h) if name == "gru" else (cell.b, tensor([0.0] * cell.b.shape[1]))
        for k, t in [("h", h0), ("c", c0), ("wx", cell.w_x), ("wh", cell.w_h), ("b", b), ("bh", bh)]:
            w.put(key + k, t.data)
            w.put(key + "d" + k, t.grad)
w.save()
