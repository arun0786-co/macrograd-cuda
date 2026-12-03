# writes tests/gpt_macrograd.txt, for gpt/train_gpt.cu --check: macrograd's LLaMA-style char
# GPT (train_gpt.py with POSITIONS = "rope", NORM = "rms", MLP = "swiglu") on its first
# training steps. needs macrograd next to this repo, or its path, and its tiny shakespeare
# file (datasets/tinyshakespeare.txt there, downloaded by its train_gpt.py):
#   python3 tests/make_gpt_fixture.py [path/to/macrograd]
#
# the model is built the way train_gpt.py builds it, after random.seed(0), so the weights
# are the ones a run of train_gpt.py starts from. the CUDA side makes the same weights and
# batches with its own copy of python's random module, and this file checks that too:
#   seeds      the first batch starts from random.Random(2) (training) and Random(1) (val)
#   weights    for every tensor its size, sum, sum of squares and first 3 values
#   steps      the loss of each of the first STEPS steps, before that step's update
#   lr         the lr the schedule gives a few steps of the full 1500-step run
#   grads      for every tensor after the first backward, sqrt(sum g^2) and sum g * h(i),
#              h(i) = (i * 2654435761 mod 2^32) / 2^32 - 0.5, a fixed mix of all the values
import math
import os
import random
import sys

here = os.path.dirname(os.path.abspath(__file__))
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "macrograd")
sys.path.insert(0, root)
from engine import tensor
from nn import embedding, transformer_block, rms_norm, linear
from optim import AdamW, CosineAnnealingLR

CONTEXT, DIM, HEADS, BATCH, STEPS, TOTAL_STEPS = 16, 32, 4, 8, 10, 1500

random.seed(0)
with open(os.path.join(root, "datasets", "tinyshakespeare.txt")) as f:
    text = f.read()
split = int(0.9 * len(text))
chars = sorted(set(text))
ids = {c: i for i, c in enumerate(chars)}
train_data = [ids[c] for c in text[:split]]
val_data = [ids[c] for c in text[split:]]

# char_gpt.__init__ with positions="rope", norm="rms", mlp="swiglu", one layer
tok = embedding(len(chars), DIM)
block = transformer_block(DIM, HEADS, norm="rms", mlp="swiglu", rope=True)
ln = rms_norm(DIM)
head = linear(DIM, len(chars))
a, m = block.attn, block.mlp
named = [("tok", tok.weight), ("ln1", block.ln1.gamma),
         ("wq", a.q_proj.w), ("bq", a.q_proj.b), ("wk", a.k_proj.w), ("bk", a.k_proj.b),
         ("wv", a.v_proj.w), ("bv", a.v_proj.b), ("wo", a.out_proj.w), ("bo", a.out_proj.b),
         ("ln2", block.ln2.gamma), ("wg", m.gate.w), ("bg", m.gate.b), ("wu", m.up.w), ("bu", m.up.b),
         ("wd", m.down.w), ("bd", m.down.b), ("lnf", ln.gamma), ("wh", head.w), ("bh", head.b)]
params = [p for _, p in named]


def model(inputs):
    x = tok(tensor(inputs))
    x = block(x, True)
    return head(ln(x))


def batch(data, rng):
    starts = [rng.randrange(len(data) - CONTEXT) for _ in range(BATCH)]
    return starts, [data[s:s + CONTEXT] for s in starts], [c for s in starts for c in data[s + 1:s + CONTEXT + 1]]


def h(i):
    return ((i * 2654435761) % 2**32) / 2**32 - 0.5


lines = [f"vocab {len(chars)} train {len(train_data)} val {len(val_data)}"]
lines.append("train_starts " + " ".join(str(s) for s in batch(train_data, random.Random(2))[0]))
lines.append("val_starts " + " ".join(str(s) for s in batch(val_data, random.Random(1))[0]))
for name, p in named:
    d = p.data
    lines.append(f"weights {name} {len(d)} {sum(d):.17g} {sum(v * v for v in d):.17g} "
                 + " ".join(f"{v:.17g}" for v in d[:3]))

optimizer = AdamW(params, lr=0.01, weight_decay=0.01)
schedule = CosineAnnealingLR(optimizer, T_max=TOTAL_STEPS)
for step in (1, 2, 3, 100, 750, 1499, 1500):
    lines.append(f"lr {step} {schedule.lr_at(step - 1):.17g}")
rng = random.Random(2)
for step in range(1, STEPS + 1):
    _, inputs, targets = batch(train_data, rng)
    loss = model(inputs).reshape(BATCH * CONTEXT, -1).log_softmax().nll_loss(targets)
    optimizer.zero_grad()
    loss.backward()
    if step == 1:
        for name, p in named:
            g = p.grad
            lines.append(f"grads {name} {math.sqrt(sum(v * v for v in g)):.17g} "
                         f"{sum(v * h(i) for i, v in enumerate(g)):.17g}")
    optimizer.step()
    schedule.step()
    lines.append(f"step {step} {loss.data[0]:.17g}")
    print(f"step {step}: loss {loss.data[0]:.6f}")

with open(os.path.join(here, "gpt_macrograd.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote {len(lines)} lines to tests/gpt_macrograd.txt")
