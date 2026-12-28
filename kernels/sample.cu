// macrograd's sample: picks one id per row of scores, for writing text. x is (rows, V), and
// each row becomes p = softmax(x / temperature). temperature 0 takes the top score. top_k
// keeps the k highest scores, top_p the fewest top ids whose probabilities add up to at
// least top_p of what top_k left. on ties the lower id goes first. then the kept
// probabilities are laid end to end in the order of their ids, and the pick is the id that
// u * (their total) lands in, with u a uniform number in [0, 1) for each row.
//
// macrograd sorts each row to find what to keep. here there's no sort. every id gets a
// 64-bit key with its score in the high half and the id, flipped, in the low half, so keys
// are all different and a bigger key means earlier in the sorted row. what's kept is then
// always "every key >= t", and t can be found bit by bit from the top: set a bit, count the
// keys >= t (top_k) or add up their probabilities (top_p), and leave the bit set if that's
// still enough. that's 64 passes over the row whatever V, k and p are.
//
// one block per row. the probabilities are doubles in tmp (rows * V of them), as macrograd's
// are, and sums go in a fixed order, so the picks don't change from run to run. top_k = 0
// and top_p = 1 turn those off. a row with no score above -inf, where macrograd raises an
// error, gets -1. there's no backward, as in macrograd.
//
// checked against macrograd's picks for the same scores and uniform numbers
// (tests/sample_macrograd.txt, from tests/make_sample_fixture.py) and on bigger rows against
// a CPU version that sorts.
//
// build and run from the repo root:
//   nvcc -O3 -arch=native -std=c++17 kernels/sample.cu -o build/sample && ./build/sample

#include <cstdint>
#include <numeric>
#include "check.h"

const int SAMPLE_THREADS = 256;

// the score's bits, changed so that they sort as unsigned ints like the floats do (negative
// ones flipped whole, the others with the sign bit set), above the flipped id. -0 is 0
__device__ uint64_t sample_key(float z, int i) {
    uint32_t b = z == 0.0f ? 0u : __float_as_uint(z);
    b = b >> 31 ? ~b : b | 0x80000000u;
    return (uint64_t)b << 32 | (uint32_t)~i;
}

// every thread's x put together with op, the same in all threads: pairs, then pairs of pairs
template <typename T, typename Op>
__device__ T combine(T x, T *s, Op op) {
    int me = threadIdx.x;
    s[me] = x;
    __syncthreads();
    for (int half = SAMPLE_THREADS / 2; half > 0; half /= 2) {
        if (me < half) s[me] = op(s[me], s[me + half]);
        __syncthreads();
    }
    T all = s[0];
    __syncthreads();
    return all;
}
__device__ double block_total(double x, double *s) {
    return combine(x, s, [](double a, double b) { return a + b; });
}

__global__ void sample_kernel(const float *x, const double *u, int *picks, double *tmp, int V, double temperature,
                              int top_k, double top_p) {
    __shared__ double s[SAMPLE_THREADS];
    __shared__ int first, last;
    const float *z = x + (size_t)blockIdx.x * V;
    double *p = tmp + (size_t)blockIdx.x * V;
    // thread t has ids t * size .. (t + 1) * size - 1
    int size = (V + SAMPLE_THREADS - 1) / SAMPLE_THREADS;
    int lo = min(V, (int)threadIdx.x * size), hi = min(V, lo + size);

    // the largest t with at least want keys >= t, or at least want of p there
    auto find = [&](bool count, double want) {
        uint64_t t = 0;
        for (int bit = 63; bit >= 0; bit--) {
            uint64_t next = t | 1ull << bit;
            double mine = 0.0;
            for (int i = lo; i < hi; i++) {
                if (sample_key(z[i], i) >= next) mine += count ? 1.0 : p[i];
            }
            if (block_total(mine, s) >= want) t = next;
        }
        return t;
    };

    // the key of the first id in sorted order
    uint64_t top = 0;
    for (int i = lo; i < hi; i++) top = max(top, sample_key(z[i], i));
    top = combine(top, (uint64_t *)s, [](uint64_t a, uint64_t b) { return max(a, b); });
    int best = ~(uint32_t)top;
    if (z[best] == -INFINITY || temperature == 0.0) {
        if (threadIdx.x == 0) picks[blockIdx.x] = z[best] == -INFINITY ? -1 : best;
        return;
    }
    uint64_t t = top_k > 0 && top_k < V ? find(true, top_k) : 0;
    double m = z[best] / temperature, mine = 0.0;
    for (int i = lo; i < hi; i++) {
        p[i] = sample_key(z[i], i) >= t ? exp(z[i] / temperature - m) : 0.0;
        mine += p[i];
    }
    double total = block_total(mine, s);
    if (top_p < 1.0) {
        t = find(false, top_p * total);
        mine = 0.0;
        for (int i = lo; i < hi; i++) {
            if (sample_key(z[i], i) < t) p[i] = 0.0;
            mine += p[i];
        }
        total = block_total(mine, s);
    }

    // the draw: every thread starts from the total of the threads before it, and the lowest
    // id whose end is past u * total wins. rounding can leave every end short of it, and
    // then it's the last id that can be picked
    s[threadIdx.x] = mine;
    if (threadIdx.x == 0) first = V, last = -1;
    __syncthreads();
    double end = 0.0, target = u[blockIdx.x] * total;
    for (int j = 0; j < (int)threadIdx.x; j++) end += s[j];
    int hit = V, seen = -1;
    for (int i = lo; i < hi; i++) {
        end += p[i];
        if (p[i] > 0.0) {
            seen = i;
            if (hit == V && target < end) hit = i;
        }
    }
    atomicMin(&first, hit);
    atomicMax(&last, seen);
    __syncthreads();
    if (threadIdx.x == 0) picks[blockIdx.x] = first < V ? first : last;
}

// tmp has room for rows * V doubles
void sample(const float *x, const double *u, int *picks, double *tmp, int rows, int V, double temperature = 1.0,
            int top_k = 0, double top_p = 1.0) {
    sample_kernel<<<rows, SAMPLE_THREADS>>>(x, u, picks, tmp, V, temperature, top_k, top_p);
}

// the same for one row on the CPU, the way macrograd does it, with a sort
int cpu_sample(const float *z, double u, int V, double temperature, int top_k, double top_p) {
    std::vector<int> order(V);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return z[a] > z[b]; });
    if (z[order[0]] == -INFINITY) return -1;
    if (temperature == 0.0) return order[0];
    if (top_k > 0 && top_k < V) order.resize(top_k);
    std::vector<double> p(V, 0.0);
    double total = 0.0, kept = 0.0;
    for (int i : order) total += (p[i] = exp(z[i] / temperature - z[order[0]] / temperature));
    size_t n = 0;
    while (n < order.size() && (top_p >= 1.0 || n == 0 || kept < top_p * total)) kept += p[order[n++]];
    for (; n < order.size(); n++) p[order[n]] = 0.0;
    double end = 0.0;
    int pick = -1;
    for (int i = 0; i < V; i++) {
        end += p[i];
        if (p[i] > 0.0) pick = i;
        if (u * kept < end) return i;
    }
    return pick;
}

#ifndef MACROGRAD_NO_MAIN
template <typename T>
T *on_gpu(const std::vector<T> &v) {
    T *p;
    CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// runs sample with marked values behind picks and tmp, and checks they're still there
std::vector<int> run(const Vec &x, const Ref &u, int V, double temperature, int top_k, double top_p) {
    const int PAST = 64;
    int rows = u.size();
    Gpu tx(x);
    double *tu = on_gpu(u), *tmp = on_gpu(Ref(x.size() + PAST, -7.0));
    int *tp = on_gpu(std::vector<int>(rows + PAST, -7));
    sample(tx, tu, tp, tmp, rows, V, temperature, top_k, top_p);
    CUDA_CHECK(cudaGetLastError());
    std::vector<int> picks(rows + PAST);
    Ref after(PAST);
    CUDA_CHECK(cudaMemcpy(picks.data(), tp, picks.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(after.data(), tmp + x.size(), PAST * sizeof(double), cudaMemcpyDeviceToHost));
    for (int i = 0; i < PAST; i++) {
        if (picks[rows + i] != -7 || after[i] != -7.0) {
            printf("MISMATCH: sample wrote past the end\n");
            exit(1);
        }
    }
    CUDA_CHECK(cudaFree(tu));
    CUDA_CHECK(cudaFree(tmp));
    CUDA_CHECK(cudaFree(tp));
    picks.resize(rows);
    return picks;
}

int main() {
    print_gpu();
    bool ok = true;
    auto report = [&](const std::string &name, size_t wrong, size_t n) {
        printf("%-44s %zu of %zu picks differ%s\n", name.c_str(), wrong, n, wrong ? "  MISMATCH" : "");
        ok = ok && wrong == 0;
    };
    auto differ = [](const std::vector<int> &got, const std::vector<int> &want) {
        size_t wrong = got.size() != want.size();
        for (size_t i = 0; i < std::min(got.size(), want.size()); i++) wrong += got[i] != want[i];
        return wrong;
    };

    // macrograd's picks. every case has its scores (rows, V), one u a row, and V,
    // temperature, top_k, top_p in .args
    Fixture f("tests/sample_macrograd.txt");
    size_t wrong = 0, cpu_wrong = 0, n = 0;
    int cases = 0;
    for (auto &[key, args] : f.arrays) {
        size_t dot = key.find(".args");
        if (dot == std::string::npos) continue;
        std::string c = key.substr(0, dot);
        const Ref &p = f.ref(c + ".picks");
        std::vector<int> want(p.begin(), p.end());
        Vec x = f.vec(c + ".x");
        for (size_t r = 0; r < want.size(); r++) {
            cpu_wrong += want[r] != cpu_sample(&x[r * (size_t)args[0]], f.ref(c + ".u")[r], (int)args[0], args[1],
                                               (int)args[2], args[3]);
        }
        size_t w = differ(run(x, f.ref(c + ".u"), (int)args[0], args[1], (int)args[2], args[3]), want);
        if (w) printf("  %s: %zu differ\n", c.c_str(), w);
        wrong += w, n += want.size(), cases++;
    }
    report("macrograd, " + std::to_string(cases) + " cases", wrong, n);
    report("macrograd against the cpu version", cpu_wrong, n);

    // bigger rows against the CPU. scores rounded to 1/8 have many ties
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> uniform01(0.0, 1.0);
    std::normal_distribution<float> normal(0.0f, 2.0f);
    for (int V : {1, 255, 256, 257, 1000, 50257}) {
        int rows = V > 5000 ? 24 : 200;
        Vec x((size_t)rows * V);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = normal(rng);
            if (i / V % 2) x[i] = std::round(x[i] * 8.0f) / 8.0f;
        }
        Ref u(rows);
        for (double &v : u) v = uniform01(rng);
        wrong = n = 0;
        struct { double temperature; int k; double p; } settings[] = {
            {1.0, 0, 1.0}, {0.0, 0, 1.0}, {0.7, 40, 1.0}, {1.0, 0, 0.9}, {1.5, 100, 0.8}, {1.0, V, 0.3}};
        for (auto &c : settings) {
            std::vector<int> want(rows);
            for (int r = 0; r < rows; r++) want[r] = cpu_sample(&x[(size_t)r * V], u[r], V, c.temperature, c.k, c.p);
            wrong += differ(run(x, u, V, c.temperature, c.k, c.p), want), n += rows;
        }
        report("cpu, V " + std::to_string(V) + ", 6 settings", wrong, n);
    }

    // a row with nothing to pick gets -1, and its neighbours don't notice
    {
        Vec x(3 * 5, -INFINITY);
        x[2] = 1.0f, x[14] = -3.0f;
        report("a row of -inf", differ(run(x, {0.5, 0.5, 0.5}, 5, 1.0, 2, 0.9), {2, -1, 4}), 3);
    }

    // how often each id comes up in 2^20 draws from one row, against p, in standard deviations
    {
        const int V = 6, rows = 1 << 20;
        float z[V] = {1.0f, 2.0f, -1.0f, 0.5f, 0.0f, 2.0f};
        Vec x;
        for (int r = 0; r < rows; r++) x.insert(x.end(), z, z + V);
        Ref u(rows), want(V);
        for (double &v : u) v = uniform01(rng);
        double total = 0.0, off = 0.0;
        for (int i = 0; i < V; i++) total += (want[i] = exp(z[i]));
        std::vector<int> count(V, 0);
        for (int id : run(x, u, V, 1.0, 0, 1.0)) count[id]++;
        for (int i = 0; i < V; i++) {
            double p = want[i] / total;
            off = std::max(off, fabs(count[i] - p * rows) / sqrt(rows * p * (1 - p)));
        }
        printf("2^20 draws, counts at most %.1f standard deviations off%s\n", off, off < 4.0 ? "" : "  MISMATCH");
        ok = ok && off < 4.0;
    }

    printf("\n| rows | V | plain | top_k 40 | top_p 0.9 | both |\n|---|---|---|---|---|---|\n");
    int sizes[][2] = {{1, 65}, {1, 50257}, {64, 50257}};
    for (auto &s : sizes) {
        int rows = s[0], V = s[1];
        Vec x((size_t)rows * V);
        for (float &v : x) v = normal(rng);
        Gpu tx(x);
        double *tu = on_gpu(Ref(rows, 0.5)), *tmp = on_gpu(Ref(x.size()));
        int *tp = on_gpu(std::vector<int>(rows));
        printf("| %d | %d |", rows, V);
        struct { int k; double p; } settings[] = {{0, 1.0}, {40, 1.0}, {0, 0.9}, {40, 0.9}};
        for (auto &c : settings) {
            printf(" %.3f ms |", time_ms([&] { sample(tx, tu, tp, tmp, rows, V, 0.8, c.k, c.p); }, 20));
        }
        printf("\n");
        CUDA_CHECK(cudaFree(tu));
        CUDA_CHECK(cudaFree(tmp));
        CUDA_CHECK(cudaFree(tp));
    }
    printf("\n%s\n", ok ? "all match" : "MISMATCH");
    return ok ? 0 : 1;
}
#endif
