# writes tests/unary_macrograd.txt for kernels/unary.cu. run it from the repo root:
#   python3 tests/make_unary_fixture.py [path/to/macrograd]
import random
from fixture import rand, writer

random.seed(0)
w = writer("unary")
N = 40
w.case("exp", lambda x: x.exp(), x=rand(N))
w.case("log", lambda x: x.log(), x=rand(N, low=0.05, high=9.0))
w.case("sin", lambda x: x.sin(), x=rand(N, low=-9.0, high=9.0))
w.case("cos", lambda x: x.cos(), x=rand(N, low=-9.0, high=9.0))
w.case("abs", lambda x: x.abs(), x=rand(N))
w.case("pow", lambda x: x ** 3, x=rand(N))
w.case("pow_half", lambda x: x ** -0.5, x=rand(N, low=0.2, high=9.0))
w.case("leaky_relu", lambda x: x.leaky_relu(0.7), x=rand(N))
w.case("elu", lambda x: x.elu(0.7), x=rand(N))
w.case("softplus", lambda x: x.softplus(), x=rand(N, low=-9.0, high=9.0))
w.case("clamp", lambda x: x.clamp(-0.5, 1.25), x=rand(N))
w.save()
