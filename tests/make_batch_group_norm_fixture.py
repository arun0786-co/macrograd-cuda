# writes tests/batch_group_norm_macrograd.txt for kernels/batch_group_norm.cu. run it from the
# repo root:
#   python3 tests/make_batch_group_norm_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer
from nn import batch_norm, group_norm

random.seed(7)
w = writer("batch_group_norm")


def case(name, layer, x):
    C = layer.gamma.shape[0]

    def f(x, gamma, beta):
        layer.gamma, layer.beta = gamma, beta
        return layer(x)

    w.case(name, f, x=x, gamma=rand(C, low=0.5), beta=rand(C))


layer = batch_norm(5)
case("batch", layer, rand(6, 5))
w.put("batch.mean", layer.running_mean.data)
w.put("batch.var", layer.running_var.data)
layer.eval()
case("eval", layer, rand(6, 5))
for groups in [1, 2, 4]:
    case(f"group{groups}", group_norm(groups, 4), rand(3, 4, 2, 3))
w.save()
