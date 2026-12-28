# writes tests/gpt_macrograd.txt, for gpt/train_gpt.cu --check: macrograd's LLaMA-style char
# GPT (train_gpt.py with POSITIONS = "rope", NORM = "rms", MLP = "swiglu") on its first
# training steps. needs macrograd next to this repo, or its path, and its tiny shakespeare
# file (datasets/tinyshakespeare.txt there, downloaded by its train_gpt.py):
#   python3 tests/make_gpt_fixture.py [path/to/macrograd] [--defaults] [--layers n] [--kv-heads n]
#
# --defaults does the same for train_gpt.py's own defaults (learned positions, layer norm,
# gelu MLP) and writes tests/gpt_defaults_macrograd.txt instead. --layers n stacks n
# LLaMA-style blocks and writes tests/gpt_<n>layers_macrograd.txt, the blocks' tensors
# named 0.wq, 1.wq and so on. --kv-heads n is grouped-query attention with n key and value
# heads in the one-layer LLaMA-style model, and writes tests/gpt_<n>kvheads_macrograd.txt.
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
#   write      after the steps, train_gpt.py's generate fed the val text from its start
#              instead of drawn characters: for each of WRITE steps, the characters fed so
#              far and the scores' sqrt(sum s^2) and sum s * h(i)
import math
import os
import random
import sys

here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
defaults = "--defaults" in args
layers = int(args[args.index("--layers") + 1]) if "--layers" in args else 1
kv_heads = int(args[args.index("--kv-heads") + 1]) if "--kv-heads" in args else None
if defaults and layers != 1:
    sys.exit("--defaults is for one layer")
if kv_heads and (defaults or layers != 1):
    sys.exit("--kv-heads is for the one-layer LLaMA-style model")
paths = [a for k, a in enumerate(args) if a not in ("--defaults", "--layers", "--kv-heads")
         and (k == 0 or args[k - 1] not in ("--layers", "--kv-heads"))]
root = paths[0] if paths else os.path.join(here, "..", "..", "macrograd")
sys.path.insert(0, root)
from engine import tensor, no_grad
from nn import embedding, transformer_block, rms_norm, layer_norm, linear
from optim import AdamW, CosineAnnealingLR

CONTEXT, DIM, HEADS, BATCH, STEPS, TOTAL_STEPS = 16, 32, 4, 8, 10, 1500
PROMPT, WRITE = 7, 40

random.seed(0)
with open(os.path.join(root, "datasets", "tinyshakespeare.txt")) as f:
    text = f.read()
split = int(0.9 * len(text))
chars = sorted(set(text))
ids = {c: i for i, c in enumerate(chars)}
train_data = [ids[c] for c in text[:split]]
val_data = [ids[c] for c in text[split:]]

# char_gpt.__init__, one layer: with positions="rope", norm="rms", mlp="swiglu", or with
# --defaults positions="learned", norm="layer", mlp="gelu"
tok = embedding(len(chars), DIM)
if defaults:
    pos = embedding(CONTEXT, DIM)
    blocks = [transformer_block(DIM, HEADS)]
    ln = layer_norm(DIM)
else:
    blocks = [transformer_block(DIM, HEADS, norm="rms", mlp="swiglu", rope=True, num_kv_heads=kv_heads) for _ in range(layers)]
    ln = rms_norm(DIM)
head = linear(DIM, len(chars))
named = [("tok", tok.weight)] + ([("pos", pos.weight)] if defaults else [])
for l, block in enumerate(blocks):
    a, m = block.attn, block.mlp
    tensors = [("ln1", block.ln1.gamma)] + ([("ln1b", block.ln1.beta)] if defaults else []) + [
        ("wq", a.q_proj.w), ("bq", a.q_proj.b), ("wk", a.k_proj.w), ("bk", a.k_proj.b),
        ("wv", a.v_proj.w), ("bv", a.v_proj.b), ("wo", a.out_proj.w), ("bo", a.out_proj.b), ("ln2", block.ln2.gamma)]
    if defaults:
        tensors += [("ln2b", block.ln2.beta), ("w1", m.layers[0].w), ("b1", m.layers[0].b),
                    ("w2", m.layers[1].w), ("b2", m.layers[1].b)]
    else:
        tensors += [("wg", m.gate.w), ("bg", m.gate.b), ("wu", m.up.w), ("bu", m.up.b), ("wd", m.down.w), ("bd", m.down.b)]
    named += [(name if layers == 1 else f"{l}.{name}", t) for name, t in tensors]
named += [("lnf", ln.gamma)] + ([("lnfb", ln.beta)] if defaults else []) + [("wh", head.w), ("bh", head.b)]
params = [p for _, p in named]


def model(inputs, caches=None):
    x = tok(tensor(inputs))
    if defaults:
        x = x + pos(tensor(list(range(len(inputs[0])))))
    for block, cache in zip(blocks, caches or [None] * len(blocks)):
        x = block(x, True, cache)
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

# generate's two ways, with the characters given: the rope models read the prompt once, then
# one character at a time with each block's keys and values cut to the last CONTEXT - 1
# positions; the default model reads the last CONTEXT characters each time. the window
# starts sliding after CONTEXT - PROMPT steps
feed = val_data[:PROMPT + WRITE - 1]
with no_grad():
    if defaults:
        rows = [model([feed[max(0, n - CONTEXT):n]])[:, -1] for n in range(PROMPT, PROMPT + WRITE)]
    else:
        caches = [{} for _ in blocks]
        rows = [model([feed[:PROMPT]], caches)[:, -1]]
        for n in range(PROMPT, PROMPT + WRITE - 1):
            for cache in caches:
                cache["k"], cache["v"] = cache["k"][:, :, 1 - CONTEXT:], cache["v"][:, :, 1 - CONTEXT:]
            rows.append(model([feed[n:n + 1]], caches)[:, -1])
for n, row in enumerate(rows):
    s = row.data
    lines.append(f"write {PROMPT + n} {math.sqrt(sum(v * v for v in s)):.17g} {sum(v * h(i) for i, v in enumerate(s)):.17g}")

name = "gpt_defaults_macrograd.txt" if defaults else "gpt_macrograd.txt" if layers == 1 else f"gpt_{layers}layers_macrograd.txt"
if kv_heads:
    name = f"gpt_{kv_heads}kvheads_macrograd.txt"
with open(os.path.join(here, name), "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"wrote {len(lines)} lines to tests/{name}")
