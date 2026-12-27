# writes tests/losses_macrograd.txt for kernels/losses.cu. run it from the repo root:
#   python3 tests/make_losses_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer
from engine import cosine_similarity

random.seed(8)
w = writer("losses")
probs = lambda: rand(5, 6).softmax()  # rows that add up to 1
w.case("mse", lambda x, t: x.mse_loss(t), x=rand(5, 6), t=rand(5, 6))
w.case("l1", lambda x, t: x.l1_loss(t), x=rand(5, 6), t=rand(5, 6))
w.case("huber", lambda x, t: x.huber_loss(t, 0.75), x=rand(5, 6), t=rand(5, 6))
w.case("bce", lambda x, t: x.binary_cross_entropy_with_logits(t), x=rand(5, 6), t=rand(5, 6, low=0.0, high=1.0))
t = rand(5, 6).softmax()
t._prev, t._backward = set(), lambda: None  # a plain target, not part of the graph
w.case("kl_div", lambda x, t: x.kl_div(t), x=rand(5, 6), t=t)
w.case("log_softmax", lambda x: x.log_softmax(), x=rand(5, 6))
labels = [2, 0, 5, 3, 3]
w.put("labels", labels)
w.case("nll", lambda x: x.nll_loss(labels), x=rand(5, 6))
w.case("nll_smooth", lambda x: x.nll_loss(labels, label_smoothing=0.1), x=rand(5, 6))
w.case("cosine", lambda a, b: cosine_similarity(a, b), a=rand(5, 6), b=rand(5, 6))
x = rand(5, 6)
x.data[2] = x.data[18 + 3] = 9.0  # rows 0 and 3 are right
w.put("accuracy.x", x.data)
w.put("accuracy.y", [x.accuracy(labels)])
w.save()
