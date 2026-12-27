// einsum with macrograd's rules: one letter per dim, letters that aren't in the output are
// summed over, a letter used twice in one tensor takes its diagonal, and without "->" the
// output is the letters used once, in alphabetical order. up to 3 tensors and 8 letters.
//
// the letters are put in one list, the output's first and then the summed ones. a tensor's
// position is the sum of index * stride over the letters, where a letter it doesn't have has
// stride 0 and one it has twice has both strides added, which is the diagonal.
//   forward:  one thread per output value, which loops over the summed letters
//   backward: one thread per combination of all letters. it adds dy times the product of the
//             other tensors to each tensor's grad, with atomicAdd since many combinations
//             share a value
// this runs any equation and is slow for the ones that are a matmul: use linear.cu's kernels
// for those.
//
// checked against macrograd (tests/einsum_macrograd.txt, from tests/make_einsum_fixture.py)
// and on bigger shapes against plain loops on whole numbers, to the bit.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/einsum.cu -o build/einsum && ./build/einsum

#include "check.h"

const int LETTERS = 8, TENSORS = 3;
typedef std::vector<int> Dims;

struct Plan {
    int tensors, letters, out_letters;
    int size[LETTERS];
    size_t stride[TENSORS][LETTERS];
    size_t outputs, sums;  // how many output values, and how many combinations go into each

    // the position in tensor t for output i and combination s of the summed letters
    __host__ __device__ size_t at(int t, size_t i, size_t s) const {
        size_t p = 0;
        for (int k = letters - 1; k >= out_letters; k--) {
            p += s % size[k] * stride[t][k];
            s /= size[k];
        }
        for (int k = out_letters - 1; k >= 0; k--) {
            p += i % size[k] * stride[t][k];
            i /= size[k];
        }
        return p;
    }
};

void fail(const std::string &equation, const char *why) {
    fprintf(stderr, "einsum %s: %s\n", equation.c_str(), why);
    exit(1);
}

Plan parse(const std::string &equation, const std::vector<Dims> &shapes) {
    size_t arrow = equation.find("->");
    std::vector<std::string> terms(1);
    for (char c : equation.substr(0, arrow)) {
        if (c == ',') terms.push_back("");
        else terms.back() += c;
    }
    if (terms.size() != shapes.size() || terms.size() > (size_t)TENSORS) fail(equation, "wrong number of tensors");
    std::map<char, int> size, uses;
    for (size_t t = 0; t < terms.size(); t++) {
        if (terms[t].size() != shapes[t].size()) fail(equation, "wrong number of dims");
        for (size_t k = 0; k < terms[t].size(); k++) {
            char c = terms[t][k];
            if (size.count(c) && size[c] != shapes[t][k]) fail(equation, "a letter has two sizes");
            size[c] = shapes[t][k];
            uses[c]++;
        }
    }
    std::string order;
    if (arrow != std::string::npos) {
        order = equation.substr(arrow + 2);
    } else {
        for (auto &u : uses) if (u.second == 1) order += u.first;  // a map goes in alphabetical order
    }
    Plan p = {};
    p.tensors = terms.size();
    p.out_letters = order.size();
    for (size_t k = 0; k < order.size(); k++) {
        if (!size.count(order[k]) || order.find(order[k]) != k) fail(equation, "bad output letters");
    }
    for (auto &s : size) if (order.find(s.first) == std::string::npos) order += s.first;
    p.letters = order.size();
    if (p.letters > LETTERS) fail(equation, "too many letters");
    p.outputs = p.sums = 1;
    for (int k = 0; k < p.letters; k++) {
        p.size[k] = size[order[k]];
        (k < p.out_letters ? p.outputs : p.sums) *= p.size[k];
    }
    for (int t = 0; t < p.tensors; t++) {
        size_t stride = 1;
        for (int k = (int)terms[t].size() - 1; k >= 0; k--) {
            p.stride[t][order.find(terms[t][k])] += stride;
            stride *= shapes[t][k];
        }
    }
    return p;
}

__global__ void einsum_forward(const float *a, const float *b, const float *c, float *y, Plan p) {
    const float *x[TENSORS] = {a, b, c};
    GRID_STRIDE(i, p.outputs) {
        float total = 0.0f;
        for (size_t s = 0; s < p.sums; s++) {
            float v = 1.0f;
            for (int t = 0; t < p.tensors; t++) {
                v *= x[t][p.at(t, i, s)];
            }
            total += v;
        }
        y[i] = total;
    }
}

__global__ void einsum_backward(const float *a, const float *b, const float *c, const float *dy, float *da, float *db,
                                float *dc, Plan p, size_t n) {
    const float *x[TENSORS] = {a, b, c};
    float *dx[TENSORS] = {da, db, dc};
    GRID_STRIDE(q, n) {
        size_t i = q / p.sums, s = q % p.sums, at[TENSORS];
        for (int t = 0; t < p.tensors; t++) {
            at[t] = p.at(t, i, s);
        }
        for (int t = 0; t < p.tensors; t++) {
            float g = dy[i];
            for (int u = 0; u < p.tensors; u++) {
                if (u != t) g *= x[u][at[u]];
            }
            atomicAdd(dx[t] + at[t], g);
        }
    }
}

// x and dx hold one pointer per tensor, and null for the ones the equation doesn't have
void einsum(const Plan &p, float *const x[TENSORS], float *y) {
    einsum_forward<<<blocks_for(p.outputs), THREADS>>>(x[0], x[1], x[2], y, p);
}

void einsum_back(const Plan &p, float *const x[TENSORS], const float *dy, float *const dx[TENSORS]) {
    size_t n = p.outputs * p.sums;
    einsum_backward<<<blocks_for(n), THREADS>>>(x[0], x[1], x[2], dy, dx[0], dx[1], dx[2], p, n);
}

#ifndef MACROGRAD_NO_MAIN
#include <memory>

double run(const Plan &p, const std::vector<Vec> &x, const Vec &dy, const Ref &y, const std::vector<Ref> &dx) {
    std::vector<std::unique_ptr<Gpu>> gx, gdx;
    float *px[TENSORS] = {}, *pdx[TENSORS] = {};
    for (size_t t = 0; t < x.size(); t++) {
        gx.emplace_back(new Gpu(x[t]));
        gdx.emplace_back(new Gpu(ones(x[t].size())));
        px[t] = *gx[t], pdx[t] = *gdx[t];
    }
    Gpu gy(p.outputs), gdy(dy);
    einsum(p, px, gy);
    einsum_back(p, px, gdy, pdx);
    double e = worst(gy.get(), y);
    for (size_t t = 0; t < x.size(); t++) e = std::max(e, worst(minus_one(gdx[t]->get()), dx[t]));
    return e;
}

int main() {
    print_gpu();
    Fixture fx("tests/einsum_macrograd.txt");
    bool ok = true;
    // the fixture's equations and shapes, and a bigger size per letter for the CPU check
    struct { const char *equation; std::vector<Dims> shapes, big; } cases[] = {
        {"ij,jk->ik", {{2, 3}, {3, 4}}, {{70, 33}, {33, 41}}},
        {"bij,bjk->bik", {{2, 3, 4}, {2, 4, 2}}, {{5, 40, 17}, {5, 17, 31}}},
        {"i,j->ij", {{3}, {4}}, {{301}, {257}}},
        {"ii->", {{3, 3}}, {{300, 300}}},
        {"ii->i", {{3, 3}}, {{300, 300}}},
        {"ij->ji", {{2, 3}}, {{70, 90}}},
        {"cb,ab", {{4, 3}, {2, 3}}, {{70, 33}, {41, 33}}},
        {"ijk->j", {{2, 3, 4}}, {{21, 50, 40}}},
        {"i,ij,j->", {{3}, {3, 4}, {4}}, {{90}, {90, 120}, {120}}},
        {"iij,jk->ki", {{3, 3, 2}, {2, 4}}, {{40, 40, 12}, {12, 50}}},
    };
    printf("%-14s %-10s %-9s\n", "equation", "macrograd", "cpu err");
    int number = 0;
    for (auto &c : cases) {
        std::string k = "case" + std::to_string(number++) + ".";
        const char *names[] = {"a", "b", "c"};
        std::vector<Vec> x;
        std::vector<Ref> dx;
        for (size_t t = 0; t < c.shapes.size(); t++) {
            x.push_back(fx.vec(k + names[t]));
            dx.push_back(fx.ref(k + "d" + names[t]));
        }
        double f = run(parse(c.equation, c.shapes), x, fx.vec(k + "dy"), fx.ref(k + "y"), dx);

        // the big ones: every tensor's value comes from its letters, one index per letter
        Plan p = parse(c.equation, c.big);
        std::string eq = c.equation, in = eq.substr(0, eq.find("->"));
        std::vector<std::string> terms(1);
        std::map<char, int> size, index;
        for (char ch : in) {
            if (ch == ',') terms.push_back("");
            else terms.back() += ch;
        }
        for (size_t t = 0; t < terms.size(); t++) for (size_t d = 0; d < terms[t].size(); d++) size[terms[t][d]] = c.big[t][d];
        std::string out = eq.find("->") == std::string::npos ? "ac" : eq.substr(eq.find("->") + 2);
        auto position = [&](const std::string &letters) {
            size_t q = 0;
            for (char ch : letters) q = q * size[ch] + index[ch];
            return q;
        };
        for (size_t t = 0; t < terms.size(); t++) {
            size_t n = 1;
            for (int d : c.big[t]) n *= d;
            Vec v = uniform(n, -3, 3, 10 + t);
            for (float &a : v) a = roundf(a);
            if (t == 0) x.clear(), dx.clear();
            x.push_back(v);
            dx.push_back(Ref(n, 0.0));
        }
        Vec dy = uniform(p.outputs, -3, 3, 20);
        for (float &a : dy) a = roundf(a);
        Ref y(p.outputs, 0.0);
        std::string all;
        for (auto &s : size) all += s.first, index[s.first] = 0;
        for (bool more = true; more;) {
            size_t o = position(out);
            double v = 1;
            for (size_t t = 0; t < terms.size(); t++) v *= x[t][position(terms[t])];
            y[o] += v;
            for (size_t t = 0; t < terms.size(); t++) {
                double g = dy[o];
                for (size_t u = 0; u < terms.size(); u++) if (u != t) g *= x[u][position(terms[u])];
                dx[t][position(terms[t])] += g;
            }
            more = false;
            for (char ch : all) {
                if (++index[ch] < size[ch]) {
                    more = true;
                    break;
                }
                index[ch] = 0;
            }
        }
        double e = run(p, x, dy, y, dx);
        bool good = f < 1e-6 && e == 0.0;
        printf("%-14s %-10.1e %-9.1e %s\n", c.equation, f, e, good ? "" : "MISMATCH");
        ok &= good;
    }
    Plan p = parse("ij,jk->ik", {{1024, 1024}, {1024, 1024}});
    size_t n = 1024 * 1024;
    Gpu a(uniform(n, -1, 1, 1)), b(uniform(n, -1, 1, 2)), y(n), dy(uniform(n, -1, 1, 3)), da(ones(n)), db(ones(n));
    float *x[] = {a, b, nullptr}, *dx[] = {da, db, nullptr};
    float f = time_ms([&] { einsum(p, x, y); }, 3), g = time_ms([&] { einsum_back(p, x, dy, dx); }, 1);
    printf("\nij,jk->ik with 1024 each: forward %.1f ms, %.1f GFLOPS, backward %.1f ms\n", f, 2e-6 * n * 1024 / f, g);
    printf("%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
