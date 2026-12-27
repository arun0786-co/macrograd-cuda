# writes tests/indexing_macrograd.txt for kernels/indexing.cu. run it from the repo root:
#   python3 tests/make_indexing_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer
from engine import one_hot, tensor

random.seed(5)
w = writer("indexing")


def indices(shape, size):
    n = shape[0] * shape[1] * shape[2]
    return tensor([random.randrange(size) for _ in range(n)], shape=shape)


index = indices((2, 5, 4), 3)
w.put("gather.index", index.data)
w.case("gather", lambda x: x.gather(1, index), x=rand(2, 3, 4))
index = indices((2, 5, 4), 3)
w.put("scatter.index", index.data)
w.case("scatter", lambda x, src: x.scatter_add(1, index, src), x=rand(2, 3, 4), src=rand(2, 5, 4))
ids = [3, 0, 4, 4, 1]
w.put("one_hot.ids", ids)
w.put("one_hot.y", one_hot(ids, 5).data)


def halves():
    # from a few values, so there are ties
    return tensor([random.choice([-1.0, -0.5, 0.0, 0.5, 1.0]) for _ in range(42)], shape=(2, 7, 3))


for name, f in {
    "sort": lambda x: x.sort(1),
    "sort_desc": lambda x: x.sort(1, descending=True),
    "topk": lambda x: x.topk(3, 1),
    "topk_smallest": lambda x: x.topk(3, 1, largest=False),
}.items():
    x = halves()
    w.put(name + ".index", f(x)[1].data)
    w.case(name, lambda x: f(x)[0], x=x)
w.save()
