# macrograd-cuda

CUDA kernels for the ops in [macrograd](https://github.com/arun0786-co/macrograd), written from scratch. Every kernel is checked against a CPU reference (macrograd computes the same op in plain Python) and timed against cuBLAS or PyTorch on the same GPU.

macrograd shows how each op and its gradient work. This repo makes those ops fast on a GPU and measures how fast they are.

## Plan

### 1. Kernels

Each kernel gets a CPU reference, a correctness test and a timing.

- [x] vector add
- [x] elementwise ops with their backward: relu, tanh, sigmoid, gelu, silu
- [x] sum reduction: naive, shared memory, warp shuffle
- [x] softmax per row, with its backward
- [x] matmul: naive
- [x] matmul: tiled with shared memory
- [x] matmul: register blocking
- [x] the rest of the one-input ops: exp, log, sin, cos, abs, pow, leaky_relu, elu, softplus, clamp
- [x] two-input ops with broadcasting: add, sub, mul, div, maximum, minimum, where
- [x] reductions over an axis: sum, mean, var, std, norm, logsumexp, max, min, argmax, argmin
- [x] cumprod and prod, with zeros in the input
- [x] ops that move values: permute, flip, slice, concat, stack, pad, roll, expand, repeat, tril, triu
- [x] gather, scatter_add, one_hot, sort, argsort, topk
- [x] max_pool2d and avg_pool2d
- [x] batch norm and group norm
- [x] mse, l1, huber, bce, kl_div, nll with label smoothing, log_softmax, cosine_similarity, accuracy
- [x] nesterov, Adagrad, RMSprop, Lion and EMA
- [x] rnn, lstm and gru cells
- [x] einsum
- [x] grouped-query attention
- [x] sampling with temperature, top-k and top-p

### 2. Train an MLP on MNIST

Forward and backward written by hand for each layer, no autograd.

- [x] linear layer forward and backward
- [x] cross entropy forward and backward
- [x] SGD and Adam update kernels
- [x] full training loop on the GPU, matching macrograd's loss on a small model with the same weights

### 3. Results

- [x] GFLOPS for each matmul version vs cuBLAS at a few sizes
- [ ] Nsight Compute numbers that explain each speedup (memory throughput, occupancy). The cluster GPU doesn't allow the performance counters, so for now there are the compiler's and the occupancy calculator's numbers instead
- [x] MNIST time per epoch and test accuracy

## Which kernel has which macrograd op

The two repos are kept at the same set of ops. This is where each part of macrograd is here:

| macrograd | here |
|---|---|
| `+ - * /`, `maximum`, `minimum`, `where`, broadcasting | `binary.cu` |
| `**`, `exp`, `log`, `sin`, `cos`, `abs`, `clamp`, `leaky_relu`, `elu`, `softplus` | `unary.cu` |
| `relu`, `tanh`, `sigmoid`, `gelu`, `silu` | `elementwise.cu` |
| `@` | `matmul_*.cu`, `linear.cu` |
| `einsum` | `einsum.cu` |
| `sum`, `mean`, `var`, `std`, `norm`, `logsumexp`, `max`, `min`, `argmax`, `argmin` | `reduce_axis.cu`, `reduction.cu` for a full sum |
| `prod`, `cumprod`, `cumsum` | `cumprod.cu`, `cumsum.cu` (last axis) |
| `transpose`, `permute`, `flip`, slices, `split`, `chunk`, `concat`, `stack`, `pad`, `roll`, `expand`, `repeat`, `tril`, `triu` | `copy.cu`, `transpose.cu` for 2-d |
| `gather`, `scatter_add`, `one_hot`, `sort`, `argsort`, `topk` | `indexing.cu` |
| `softmax`, `log_softmax` | `softmax.cu`, `losses.cu` |
| losses, `cosine_similarity`, `accuracy` | `cross_entropy.cu`, `losses.cu` |
| `layer_norm`, `rms_norm`, `batch_norm`, `group_norm` | `layer_norm.cu`, `rms_norm.cu`, `batch_group_norm.cu` |
| `conv2d`, `max_pool2d`, `avg_pool2d` | `conv2d.cu`, `pool2d.cu` |
| `linear`, `dropout`, `embedding`, `swiglu` | `linear.cu`, `dropout.cu`, `embedding.cu`, `swiglu.cu` |
| attention, `rotary_embedding` | `attention*.cu`, `rope.cu` |
| `num_kv_heads` (grouped-query attention) | `attention_small.cu`, `--kv-heads` in `gpt/train_gpt.cu` |
| `sample` with `temperature`, `top_k`, `top_p` | `sample.cu` |
| `rnn_cell`, `lstm_cell`, `gru_cell` | `recurrent.cu` |
| `SGD`, `Adam`, `AdamW`, `Adagrad`, `RMSprop`, `Lion`, `EMA`, `clip_grad_norm` | `optim.cu`, `optim_more.cu`, `clip_grad_norm.cu` |

`reshape`, `squeeze`, `unsqueeze` and `flatten` don't touch the values, and the lr schedules, weight init and `gradcheck` run on the CPU, so they have no kernel.

## Layout

```
kernels/   one .cu file per op
tests/     correctness checks against the CPU reference
bench/     timing
mnist/     training
```

## Running

CUDA needs an NVIDIA GPU, so this doesn't run on a Mac. Use Google Colab (Runtime > Change runtime type > T4 GPU), Kaggle, or a cluster. Colab already has `nvcc`.

```
!nvidia-smi
!git clone https://github.com/arun0786-co/macrograd-cuda.git
%cd macrograd-cuda
!nvcc -O3 -arch=native kernels/vector_add.cu -o run && ./run
```

## Results

All on an NVIDIA GeForce GTX 1080 Ti with CUDA 12.4 (12.9 for register blocking), built with `nvcc -O3 -arch=native`. Times are the mean of 100 launches after a warmup.

### Vector add

n = 16,777,223 floats (2^24 + 7, so the last block is only partly used). Each launch reads `a` and `b` and writes `c`, 12 bytes per element.

| | Time | Bandwidth | Max diff vs CPU |
|---|---|---|---|
| vector add | 0.555 ms | 362.5 GB/s | 0 |

### Elementwise ops

Same n. Forward reads `x` and writes `y`, 8 bytes per element. Backward adds `dy * f'(x)` into `dx`, reading one of `x` or `y` (tanh and sigmoid get their slope from `y`), `dy` and `dx` and writing `dx`, 16 bytes per element. The error is the largest `|gpu - ref| / (1 + |ref|)` against a CPU version in double precision. Inputs are uniform in [-6, 6] plus 0, tiny values and values up to ±100.

| Op | Forward | Backward | Max error (forward / backward) |
|---|---|---|---|
| relu | 0.371 ms, 361.5 GB/s | 0.741 ms, 362.5 GB/s | 0 / 3.0e-8 |
| tanh | 0.372 ms, 361.2 GB/s | 0.743 ms, 361.2 GB/s | 7.0e-8 / 1.2e-7 |
| sigmoid | 0.371 ms, 361.4 GB/s | 0.741 ms, 362.4 GB/s | 5.0e-8 / 8.4e-8 |
| gelu | 0.371 ms, 361.8 GB/s | 0.740 ms, 362.8 GB/s | 8.3e-8 / 5.3e-7 |
| silu | 0.371 ms, 362.0 GB/s | 0.740 ms, 363.0 GB/s | 9.5e-8 / 4.1e-7 |
| `cudaMemcpy` device to device | 0.378 ms, 354.8 GB/s | | |

All five run at the same speed as vector add and a plain copy, so they're limited by memory, not by the math: gelu's tanh and cubic cost nothing you can measure. The 1080 Ti is rated at 484 GB/s, and these reach about 75% of that. Making them faster would mean moving fewer bytes, for example by doing the activation in the same kernel as the matmul before it.

### Sum reduction

Same n, uniform in [0, 1), so the sum is about 8.4 million. Each version reads every float once, 4 bytes per element. The error is `|gpu - ref| / sum(|x|)` against a CPU sum in double precision. "Same bits" means 6 runs gave exactly the same float.

| Kernel | Time | Bandwidth | Error | Same bits |
|---|---|---|---|---|
| atomic: every thread does `atomicAdd` into one float | 27.4 ms | 2.4 GB/s | 1.3e-4 | no |
| shared memory: a tree per block of 256, run again on the partials (4 launches) | 0.520 ms | 129.1 GB/s | 3.2e-9 | yes |
| warp shuffle: grid-stride loop, `__shfl_down_sync` in each warp, 224 blocks then 1 | 0.191 ms | 351.0 GB/s | 3.2e-9 | yes |
| `cub::DeviceReduce::Sum` | 0.186 ms | 361.2 GB/s | 3.2e-9 | yes |

- The atomic version is about 140 times slower than the others because 16.7 million adds to one address happen one at a time. It is also the least accurate: once the total is in the millions, a float can only change in steps of 0.5 or 1, so each small value added loses its low bits. The order of the adds changes from run to run, and so does the answer.
- The shared memory version adds in a fixed tree, so it is accurate and gives the same answer every time. It reads only 256 floats per block before a long chain of `__syncthreads` steps, and it needs four launches, so it reaches about a third of the memory bandwidth.
- The warp shuffle version has each thread add about 290 floats in a register first, then the warp adds its 32 sums by passing registers, with no shared memory until the last 8 values. It runs at 97% of CUB's speed and at the same speed as a plain copy, so it is limited by memory.

The test also checks sizes from 1 to 65,793 (around the block size and the edges of each pass), and runs the shuffle version with 1 and 1024 blocks so every warp of its second pass gets data. I put 9 deliberate bugs into copies of the file and 8 fail the test. The one that passes makes the shared memory version write its partials into the buffer it is reading from. That is a race, but on this GPU the blocks run in order and read their values before a later block overwrites them, so the answer comes out right anyway.

### Softmax per row

The same 2^24 floats as a tall, a square and a wide matrix, softmax over each row. Forward reads `x` and writes `y`, 8 bytes per value; backward adds `y * (dy - sum(dy * y))` into `dx`, reading `y`, `dy` and `dx` and writing `dx`, 16 bytes per value. GB/s counts only those bytes, so a kernel that reads a row more than once gets no credit for it. Inputs are uniform in [-10, 10], with some rows shifted by +1000 or -1000 and some with every third value set to -inf like an attention mask. The forward error is the largest `|gpu - ref| / ref` against a CPU version in double precision; the backward error is relative to the size of the terms that went into each value.

| Kernel | 65536 x 256 | 4096 x 4096 | 256 x 65536 | Max error |
|---|---|---|---|---|
| naive: one thread per row, three passes | 20.7 ms, 6.5 GB/s | 3.15 ms, 42.6 GB/s | 49.0 ms, 2.7 GB/s | 5.9e-5 |
| block: one block of 256 per row, three passes | 0.646 ms, 207.8 GB/s | 0.769 ms, 174.6 GB/s | 0.999 ms, 134.4 GB/s | 1.4e-6 |
| online: one block per row, max and sum in one pass | 1.174 ms, 114.4 GB/s | 0.580 ms, 231.3 GB/s | 0.789 ms, 170.2 GB/s | 1.4e-6 |
| backward: one block per row | 0.745 ms, 360.2 GB/s | 1.138 ms, 235.9 GB/s | 1.216 ms, 220.9 GB/s | 1.4e-7 |
| `cudaMemcpy` device to device | 0.378 ms, 354.8 GB/s | | | |

- The naive version is slow at every shape. With 256 rows it has only 256 threads, one block on one of the 28 SMs. With 65536 rows it has enough threads, but neighbouring threads read floats a whole row apart, so each load of a warp touches 32 places in memory. Its error is the largest because one thread adds a whole row into one running float: 5.9e-5 at 65536 columns, against 2.2e-6 at 256.
- The online version reads each row twice instead of three times, and takes 25% less time than the block version on the square matrix and 21% less on the wide one. On rows of 256 it is slower: each thread has a single value, so there is no pass to save, and combining two (max, sum) pairs costs two `exp` calls at every shuffle step. Across three runs the block version took 0.65 to 0.72 ms on this shape and the online version 1.11 to 1.17 ms.
- On the wide matrix, at most 8 blocks of 256 threads fit on an SM, so 224 of the 256 rows run at once and the last 32 run in a second round with most of the GPU idle.
- The backward at 256 columns runs at copy speed. A row is 1 KB, so its second pass over `y` and `dy` comes from cache. On longer rows it drops to about 230 GB/s.
- No forward version reaches copy speed. The next step would be to keep the row in registers or shared memory, so `x` is read from memory once.

The test also checks the backward formula against finite differences, and 30 small shapes: 1 to 4097 columns (around a warp and a block) and 1 to 257 rows (around the naive version's block). I put 14 deliberate bugs into copies of the file and 13 fail the test. The one that passes removes the `__syncthreads` before a block reduction writes its per-warp results, so a warp can overwrite a value another warp is still reading from the previous reduction. That is a race, but it didn't show up in these runs on this GPU.

### Transpose

`kernels/transpose.cu` turns `in (R, C)` into `out (C, R)` three ways, all on 32 x 32 tiles with blocks of 32 x 8 threads that move 4 values each. Naive reads along rows of `in` and writes down columns of `out`. Tiled goes through shared memory, so both the reads and the writes run along rows. Padded is tiled with the tile 33 floats wide, so reading down a column of it touches 32 different banks instead of one. Every value is checked exactly on 12 shapes, from 1 x 1 to 4097 x 3, with nothing written past the end. GB/s counts 8 bytes per value.

| Rows x cols | Naive | Tiled | Padded |
|---|---|---|---|
| 4096 x 4096 | 1.109 ms, 121.1 GB/s | 0.411 ms, 326.8 | 0.388 ms, 346.1 |
| 16384 x 1024 | 1.002 ms, 133.9 | 0.399 ms, 336.3 | 0.392 ms, 342.8 |
| 1024 x 16384 | 0.882 ms, 152.2 | 0.419 ms, 320.2 | 0.425 ms, 315.7 |
| 4000 x 4000 | 0.895 ms, 143.0 | 0.416 ms, 307.7 | 0.410 ms, 312.0 |

`cudaMemcpy` does 356.1 GB/s.

- Going through shared memory makes it 2.1 to 2.7 times faster, and the padded version reaches 97% of copy speed at 4096 x 4096.
- The padding itself does little: 6% at 4096 x 4096, 1 to 2% at the others, and 1% slower at 1024 x 16384. A warp's column read has 32-way bank conflicts without it, but the kernel waits on DRAM, so shared memory has time to spare.

I put 7 deliberate bugs into copies of the file and 6 fail the test. The one that passes removes the column check when loading the tile, which only fills tile slots that go to rows of `out` past the end, which are never written.

### Layer norm

`kernels/layer_norm.cu` is macrograd's `layer_norm` with `gamma` and `beta`: `y = gamma * (x - mean) / sqrt(var + eps) + beta` over each row, and its backward, `dx += rstd * (g - mean(g) - x_hat * mean(g * x_hat))` with `g = dy * gamma`, plus `dgamma` and `dbeta` summed over the rows. Rows go to a warp up to 1024 columns and to a block of 256 above that. The forward saves each row's mean and `1 / std` for the backward. `dgamma` and `dbeta` are column sums: each block takes 32 columns and one part of the rows, and a second kernel adds the parts in a fixed order, so a tall matrix still has enough blocks.

The first version worked out the mean as a float, and for a row near 1000 a float mean is off by up to 3e-5, which every `x - mean` in the row inherited. Now each row has its first value `x_0` subtracted first, which is exact for nearby floats, and the kernels only hold `mean(x - x_0)`. The largest error on `y` went from 2.6e-5 to 4.5e-7.

- Against macrograd on the same numbers, with one constant row (variance 0, so `1 / std` is 316): within 2.3e-5 on values up to 323, which is 7e-8 of their size.
- 46 shapes against a CPU version in double, from 1 x 1 to 20000 x 16 and 1000 x 3000, with rows shifted by 1000 and constant rows, gradients that start at random values, and nothing written past the end of `y`. Largest errors relative to the size of what went in: 4.5e-7 for `y`, 1.4e-7 for `dx`, 2.2e-7 for `dgamma` and 1.4e-7 for `dbeta`.

| Rows x cols | Forward | `dx` | `dgamma`, `dbeta` |
|---|---|---|---|
| 65536 x 256 | 0.962 ms, 139.5 GB/s | 1.681 ms, 159.7 GB/s | 0.440 ms, 304.7 GB/s |
| 16384 x 1024 | 0.762 ms, 176.1 | 1.172 ms, 229.0 | 0.411 ms, 326.6 |
| 4096 x 4096 | 0.648 ms, 207.2 | 1.148 ms, 233.7 | 0.416 ms, 322.6 |
| 1024 x 16384 | 0.773 ms, 173.6 | 1.145 ms, 234.5 | 0.456 ms, 294.1 |

GB/s counts each value once: 8 bytes for the forward (read `x`, write `y`), 16 for `dx` (read `x`, `dy`, `dx`, write `dx`) and 8 for the parameter gradients (read `x` and `dy`). `cudaMemcpy` does 356 GB/s.

- The forward reads each row three times (sum, variance, write) and `dx` twice, so neither gets near copy speed. Keeping the row in registers (a warp's 32 lanes hold 1024 floats in 32 registers each) would read it once.
- The parameter gradients read everything once and run at 83 to 92% of copy speed.

I put 15 deliberate bugs into copies of the file and 14 fail the test. The one that passes uses a warp per row for every width, which is still right, just slower. One more passed at first: without the check for rows past the end, the forward wrote past the end of `y`, which the test didn't look at. It does now.

### RMS norm

`kernels/rms_norm.cu` is macrograd's `rms_norm`, the norm LLaMA uses: `y = gamma * x / sqrt(mean(x^2) + eps)`, its backward `dx += rstd * (g - x_hat * mean(g * x_hat))` with `g = dy * gamma`, and `dgamma`. It's the layer norm kernels without the mean, the `mean(g)` term and `beta`. A sum of squares has nothing to cancel, so it doesn't need the first-value shift either. The layouts are the same: a warp or a block per row, and `dgamma` summed over parts of the rows and added in a fixed order.

- Against macrograd with an all-zero row (so `1 / rms` is 316): within 2.1e-5 on values up to 442, 5e-8 of their size.
- The same 46 shapes as layer norm, with rows near 1000 and all-zero rows: largest errors 2.3e-7 for `y`, 2.4e-7 for `dx` and 1.7e-7 for `dgamma`.

| Rows x cols | Forward | `dx` | `dgamma` |
|---|---|---|---|
| 65536 x 256 | 0.886 ms, 151.5 GB/s | 1.670 ms, 160.8 GB/s | 0.410 ms, 327.6 GB/s |
| 16384 x 1024 | 0.576 ms, 232.9 | 1.172 ms, 229.1 | 0.402 ms, 334.0 |
| 4096 x 4096 | 0.542 ms, 247.4 | 1.145 ms, 234.4 | 0.389 ms, 344.7 |
| 1024 x 16384 | 0.584 ms, 229.7 | 1.155 ms, 232.5 | 0.465 ms, 288.5 |

The forward reads each row twice instead of three times and is 8 to 32% faster than layer norm's. All 11 deliberate bugs I put into copies of the file fail the test.

### Embedding

`kernels/embedding.cu` is macrograd's `embedding`: `out[n] = table[ids[n]]`, and the backward `dtable[ids[n]] += dout[n]`. The forward is a gather with one thread per value, and an id outside the table gives a row of NaN. The backward is where it gets interesting, since threads that have the same id write to the same row. There are two versions:

1. Atomic: one thread per value of `dout`, each doing `atomicAdd` into the table. The adds to one place happen in whatever order the threads arrive, so the rounding isn't fixed from run to run.
2. Sorted: sort the `(id, n)` pairs with `cub`'s radix sort, which keeps equal ids in order of `n`, find each id's run with `cub`'s run-length encoding and a scan, then one block per distinct id adds up its rows in that order. The result is the same on every run, and the test checks that.

Both match macrograd (with ids repeated up to 4 times) within 8.4e-8, and a CPU version in double on 8 shapes, from 1 id to a 50257-row table, within 1.6e-7 relative to the sum of what went into each row.

65536 ids, rows of 256 (ms):

| Table rows | Forward | Atomic backward | Sorted backward |
|---|---|---|---|
| 10 | 0.414 | 1.195 | 1.244 |
| 100 | 0.412 | 0.624 | 0.304 |
| 1000 | 0.419 | 0.598 | 0.339 |
| 10000 | 0.482 | 0.645 | 0.409 |
| 50257 | 0.492 | 0.647 | 0.723 |

- The sorted backward is faster from 100 to 10000 rows, up to 2 times, though it sorts first. Each block reads its rows and writes the sum once, and the atomics pay for every one of their 16.8M adds.
- With 10 rows, each id is repeated 6500 times. The atomics queue on the same 2560 addresses, and the sorted version has only 10 blocks of work. Both take about 1.2 ms.
- With 50257 rows most ids appear once or twice, so the sort is mostly overhead and atomics win.

I put 9 deliberate bugs into copies of the file and all fail the test. One passed at first: without the check that stops blocks past the number of distinct ids, those blocks read runs left over from an earlier call, and the scratch memory happened to hold zeros, which add nothing. The test now plants a fake run of length 1 there before each call.

### Dropout

`kernels/dropout.cu` is macrograd's `dropout`: each value is kept with probability `1 - p` and scaled by `1 / (1 - p)`, or set to 0, and its backward applies the same mask to `dy`. The random numbers come from Philox-4x32-10 (Salmon et al., 2011), a counter-based generator. Four 32-bit outputs are a fixed scrambling of a 128-bit counter and a 64-bit key, with no state carried from one number to the next. So value `i` of the mask is `philox(counter = i / 4, key = seed)[i % 4]`, which any thread can work out on its own, and the backward makes the mask again from the seed instead of storing it. As in macrograd, a value is kept when `u > p`, with `u` the top 24 bits over 2^24. `p = 1` drops everything, which macrograd doesn't allow.

- The three `philox4x32 10` known-answer vectors in Random123's `tests/kat_vectors` (the reference implementation) all match. I first wrote the third from memory and three of its four words were wrong. The test failed, and the published file settled it.
- The same Philox function runs on the CPU, so the GPU's forward and backward have to match the CPU's bit for bit, on 1 to 2^20 values with `p` from 0 to 1. They do.
- On 2^24 values the kept fraction is within 1.2 standard deviations of `1 - p` for `p` = 0.1, 0.5 and 0.9, and masks from seeds 1 and 2 agree on 49.95% of values at `p = 0.5`, as unrelated masks should.

On 2^24 values the forward takes 0.488 ms (275 GB/s at 8 bytes a value) and the backward 0.590 ms (341 GB/s at 12), against 359 GB/s for `cudaMemcpy`. Each thread does 4 values with one Philox call of 10 rounds, and the forward is the one that runs short of copy speed, so the random numbers cost something there.

I put 8 deliberate bugs into copies of the file and 7 fail the test. The one that passes keeps values with `u >= p` instead of `u > p`, which only differs when `u` equals `p` exactly: a chance of 2^-24 per value at `p = 0.5`.

### Conv2d

`kernels/conv2d.cu` is macrograd's `conv2d` forward: images `(N, C, H, W)`, filters `(O, C, KH, KW)`, stride and zero padding, no bias. It has two versions:

1. Direct: one thread per output value, looping over the `C x KH x KW` taps. The threads of a warp share an image, a filter and an output row, so they read the same filter value at each step.
2. im2col: write every patch of every image out as a column of a matrix with `C x KH x KW` rows and `N x OH x OW` columns, run one matmul (`w @ cols`, the linear layer's kernel), and move the result into `(N, O, OH, OW)` order. It runs at matmul speed, but `cols` holds each image value up to `KH x KW` times.

Both match macrograd within 5.7e-7, with stride 1 and padding 1 and with stride 2 and no padding, and a CPU version in double within 2.4e-7 on 9 shapes. Those shapes include 1 x 1 filters, a filter as big as the image, a stride bigger than the filter and a padding of 2, with NaN after the end of the inputs.

| N, C, H x W -> O, filter, padding | Direct | im2col | `cols` |
|---|---|---|---|
| 64, 1, 28 x 28 -> 32, 3 x 3, 1 | 0.241 ms, 120 GFLOPS | 0.405 ms, 71 GFLOPS | 1.8 MB |
| 64, 32, 28 x 28 -> 64, 3 x 3, 1 | 6.701 ms, 276 | 2.814 ms, 657 | 58 MB |
| 64, 64, 32 x 32 -> 64, 3 x 3, 1 | 13.75 ms, 352 | 6.171 ms, 783 | 151 MB |
| 32, 128, 28 x 28 -> 128, 3 x 3, 1 | 20.88 ms, 354 | 4.533 ms, 1632 | 116 MB |
| 64, 256, 14 x 14 -> 256, 1 x 1, 0 | 11.64 ms, 141 | 0.952 ms, 1726 | 13 MB |

- im2col is 2.2 to 12 times faster from 32 channels up. The direct kernel does one multiply-add per filter value it loads, with no reuse in registers, and the matmul reuses each loaded value many times.
- With one input channel (the first layer of an MNIST CNN) there are only 9 taps per output, the matmul's inner dimension is 9, and the direct kernel is faster.
- The price is memory: 151 MB of `cols` for a 17 MB input at 64 x 64 x 32 x 32. Real libraries do the unfolding tile by tile inside the matmul ("implicit GEMM") so it never all exists at once.

All 8 deliberate bugs I put into copies of the file fail the test.

### Prefix sum (cumsum)

`kernels/cumsum.cu` is macrograd's `cumsum` along the last axis, `out[k] = x[0] + ... + x[k]` on each row, and its backward, the same scan run from the end of the row and added into `dx`. Each thread scans 4 values of its own, the threads' totals are scanned across the block (5 `__shfl_up_sync` steps in each warp, then the same on the warps' totals), and each thread adds the total of everything before it. Two ways to lay it out:

1. Rows: one block per row walks the row 1024 values at a time and carries the total along.
2. Tiles, for a few long rows: one kernel sums each tile of 1024, a second scans the tiles' sums, and a third scans each tile again starting from the sum of the tiles before it. It reads `x` twice, but every SM has work.

`cumsum()` picks rows from 2 rows per SM up, and tiles below that. The test runs every version forward and backward on 13 shapes, from 1 x 1 to 1 x 3000001 and 7 x 100000. With whole numbers from -3 to 3 every partial sum is exact in float, and the GPU matches the CPU bit for bit. With random floats the largest error is 1.2e-7, relative to the sum of `|x|` so far.

| Rows x cols | Rows | Tiles | Backward (auto) |
|---|---|---|---|
| 1 x 16777216 | 22.6 ms, 5.9 GB/s | 0.698 ms, 192.2 GB/s | 0.815 ms, 246.9 GB/s |
| 16 x 1048576 | 1.301 ms, 103.1 | 0.643 ms, 208.8 | 0.793 ms, 253.8 |
| 64 x 262144 | 0.505 ms, 265.7 | 0.644 ms, 208.4 | 0.733 ms, 274.8 |
| 4096 x 4096 | 0.419 ms, 320.3 | 0.680 ms, 197.4 | 0.580 ms, 346.8 |
| 65536 x 256 | 0.496 ms, 270.5 | 1.223 ms, 109.7 | 0.725 ms, 277.6 |

GB/s counts 8 bytes a value for the forward and 12 for the backward, which also reads `dx`. `cub::DeviceScan::InclusiveSum` does one row of 16777216 in 0.380 ms, 353.1 GB/s, and `cudaMemcpy` does 356.0 GB/s.

- One block per row on a single row of 16M puts the whole job on one SM: 22.6 ms. The tiles version spreads it over all of them and is 32 times faster.
- cub is still 1.8 times faster than the tiles on one long row: it reads `x` once. Each block waits for the block before it to publish its total, and looks back over several earlier blocks so the wait is short ("decoupled look-back", Merrill and Garland, 2016).
- With many rows, a block per row runs at 270 to 320 GB/s and the tiles version only adds work.

I put 13 deliberate bugs into copies of the file and 12 fail the test. The one that passes removes the `__syncthreads` before the block scan writes its per-warp totals, so a warp can overwrite a total another warp is still reading from the previous call. That is a race, and it didn't show up on this GPU.

### The rest of the one-input ops

`kernels/unary.cu` has exp, log, sin, cos, abs, pow, leaky_relu, elu, softplus and clamp, one thread per value. Settings like pow's exponent or clamp's bounds are in a small struct passed to the kernel. Checked against macrograd's numbers on small inputs (`tests/unary_macrograd.txt`) and against a CPU version in double on big ones. n = 16,777,223.

| Op | Forward | Backward | Max error (forward / backward) |
|---|---|---|---|
| exp | 0.392 ms | 0.751 ms | 1.5e-7 / 1.9e-7 |
| log | 0.394 ms | 0.763 ms | 5.1e-8 / 1.1e-7 |
| sin | 0.395 ms | 0.765 ms | 5.0e-8 / 7.4e-8 |
| cos | 0.398 ms | 0.766 ms | 5.1e-8 / 7.6e-8 |
| abs | 0.394 ms | 0.756 ms | 0 / 3.0e-8 |
| pow (3) | 0.405 ms | 0.770 ms | 7.2e-8 / 1.7e-7 |
| pow (-0.5) | 0.404 ms | 0.769 ms | 5.3e-8 / 1.1e-7 |
| leaky_relu | 0.394 ms | 0.757 ms | 3.6e-8 / 3.0e-8 |
| elu | 0.400 ms | 0.760 ms | 3.3e-8 / 7.6e-8 |
| softplus | 0.400 ms | 0.767 ms | 6.1e-8 / 8.7e-8 |
| clamp | 0.396 ms | 0.756 ms | 0 / 3.0e-8 |

The slowest forward (pow) takes 3% longer than the fastest (exp), so these are limited by memory too. The largest difference from macrograd is 4.0e-7, for sin.

I put 10 deliberate bugs into copies of the file and all of them fail the test.

### Two-input ops with broadcasting

`kernels/binary.cu` has add, sub, mul, div, maximum, minimum and where. The inputs can have different shapes: each gets a stride per dim, 0 where it is repeated, so nothing is copied. In backward a repeated value collects grads from many threads, with `atomicAdd`. Checked against macrograd's numbers on small inputs (`tests/binary_macrograd.txt`) and against a CPU version in double on big ones. The big inputs are chosen so that every sum is exact in float, up to 210,003 grads into one value, and all results match the CPU to the bit.

Times in ms for (4096, 4096) with an equal shape, and with a row of 4096 repeated:

| Op | Forward | Backward | Forward, row | Backward, row |
|---|---|---|---|---|
| add | 0.568 | 0.973 | 1.398 | 1.411 |
| sub | 0.572 | 0.981 | 1.260 | 1.266 |
| mul | 0.572 | 1.374 | 1.146 | 1.213 |
| div | 0.575 | 1.375 | 1.177 | 1.437 |
| maximum | 0.575 | 1.383 | 1.160 | 1.237 |
| minimum | 0.576 | 1.382 | 1.155 | 1.257 |

The repeated row makes forward 2 to 2.5 times slower although it reads less, probably because turning a position into an index per dim takes 64-bit divisions.

I put 11 deliberate bugs into copies of the file and all of them fail the test.

### Reductions over an axis

`kernels/reduce_axis.cu` has sum, mean, var, std, norm, logsumexp, max and min (with argmax and argmin) over any axis. Every op is a small state that a value can be added to and that two halves can be merged from, so each needs one pass, var and logsumexp included. Two kernels: rows gives each output a block that splits the axis between its threads, columns gives each output one thread. Checked against macrograd's numbers on small inputs (`tests/reduce_axis_macrograd.txt`) and against a CPU version in double on big ones. 

Times in ms for (4096, 4096):

| Op | Last axis, rows | Last axis, columns | First axis, rows | First axis, columns | Backward |
|---|---|---|---|---|---|
| sum | 0.187 | 0.811 | 0.617 | 0.399 | 0.417 |
| mean | 0.186 | 0.790 | 0.570 | 0.537 | 0.407 |
| var | 0.206 | 0.912 | 0.543 | 1.102 | 0.585 |
| std | 0.206 | 0.916 | 0.544 | 1.102 | 0.607 |
| norm | 0.186 | 0.665 | 0.562 | 0.304 | 0.606 |
| logsumexp | 0.239 | 1.146 | 0.547 | 1.301 | 0.593 |
| max | 0.205 | 0.930 | 0.540 | 1.018 | 0.408 |
| min | 0.205 | 0.928 | 0.541 | 1.019 | 0.408 |

- Over the last axis a block per output is 3.6 to 4.8 times faster.
- Over the first axis one thread per output wins for sum, mean and norm, and loses for the others. `reduce()` picks by the shape only, so var, std, logsumexp, max and min over a first axis run at about half the speed they could.
- The largest error on big inputs is 1.1e-5, var over 100,003 values with a single thread. For values around 10000 with a spread of 1, var is within 4.8e-4 of the CPU's.

I put 11 deliberate bugs into copies of the file and all of them fail the test.

### Running products (cumprod and prod)

`kernels/cumprod.cu` has cumprod over an axis, and prod, whose backward needs the running products too. One thread walks each line. Backward is one walk from the far end and never divides, so zeros in the input get the right grad. Checked against macrograd's numbers on small inputs (`tests/cumprod_macrograd.txt`) and against a CPU version in double on big ones. The CPU version multiplies the other values together for every single slope. The largest difference is 9.0e-8 from macrograd and 5.0e-6 from the CPU version.

| (4096, 4096) | cumprod | cumprod backward | prod | prod backward |
|---|---|---|---|---|
| first axis | 1.367 ms | 1.739 ms | 1.371 ms | 1.934 ms |
| last axis | 1.940 ms | 4.953 ms | 2.142 ms | 3.684 ms |

Over the last axis each thread reads its own row, so a warp's 32 reads are far apart, and backward is 1.9 to 2.8 times slower than over the first. `cumsum.cu` splits a row between threads and takes 0.419 ms for the same shape; cumprod doesn't do that yet.

I put 8 deliberate bugs into copies of the file and all of them fail the test.

### Ops that move values

`kernels/copy.cu` has permute, transpose, flip, slices (split and chunk), concat, stack, pad, roll, expand, repeat, tril and triu. All but the triangles are one kernel that copies a box of values with a start and a stride per dim on each side. A flip is a negative stride, an expand a stride of 0, a roll two copies. Backward is the same kernel with the sides swapped, adding. Checked against macrograd's numbers on small inputs (`tests/copy_macrograd.txt`) and against a CPU version in double on big ones. On the big shapes values and grads match to the bit.

| (256, 256, 256) | Forward | Backward |
|---|---|---|
| flip the last dim | 1.297 ms, 103.5 GB/s | 1.307 ms |
| roll the last dim | 1.280 ms, 104.8 GB/s | 1.383 ms |
| permute (2, 0, 1) | 5.901 ms, 22.7 GB/s | 17.123 ms |
| permute (0, 2, 1) | 1.481 ms, 90.6 GB/s | 4.069 ms |
| expand (1, 1, 256) | 1.009 ms, 133.0 GB/s | 4.613 ms |
| `cudaMemcpy` | 0.378 ms, 355.1 GB/s | |

One kernel for everything costs speed: even a flip runs at 29% of a plain copy, and permute (2, 0, 1), where neighbouring threads read 65536 values apart, at 6%. For a 2-d transpose `kernels/transpose.cu` goes through shared memory and reaches 97%.

I put 13 deliberate bugs into copies of the file and all of them fail the test.

### Gather, scatter and sort

`kernels/indexing.cu` has gather, scatter_add, one_hot, sort, argsort and topk over any axis. gather and scatter_add are each other's backward, and backward of sort and topk is a scatter_add at the indices. sort is a bitonic network on (value, index) pairs that runs one step for all lines at once; ties go by index, so equal values keep their order. Checked against macrograd's numbers on small inputs (`tests/indexing_macrograd.txt`) and against a CPU version in double on big ones. The big inputs are whole numbers with many ties, sorted against `std::stable_sort`, and everything matches to the bit.

| Lines x length | Bitonic sort | `cub::DeviceRadixSort` |
|---|---|---|
| 16384 x 64 | 1.080 ms | |
| 1024 x 1024 | 2.656 ms | |
| 1024 x 1024, first axis | 2.649 ms | |
| 1 x 1048576 | 9.387 ms | 0.541 ms |

A line of 1048576 takes 210 steps over the whole array, and cub's radix sort is 17 times faster there. topk sorts everything and keeps the first k, so a small k costs as much as a full sort.

I put 9 deliberate bugs into copies of the file and all of them fail the test.

### Pooling

`kernels/pool2d.cu` has max_pool2d and avg_pool2d with any window and stride. max's forward saves where each maximum was and backward adds the grads there with `atomicAdd`, since windows can overlap. avg's backward has one thread per input value that adds up the windows it is in, so it needs no atomics. Checked against macrograd's numbers on small inputs (`tests/pool2d_macrograd.txt`) and against a CPU version in double on big ones. Windows side by side, overlapping and with gaps, with ties. The largest error is 7.3e-7.

| (64, 64, 64, 64) | max forward | max backward | avg forward | avg backward |
|---|---|---|---|---|
| 2 x 2, stride 2 | 0.394 ms | 0.494 ms | 0.257 ms | 1.276 ms |
| 3 x 3, stride 1 | 1.546 ms | 1.461 ms | 0.853 ms | 1.867 ms |

I put 8 deliberate bugs into copies of the file and all of them fail the test.

### Batch norm and group norm

`kernels/batch_group_norm.cu` has batch norm on (N, C), with the running mean and variance and eval mode, and group norm on (N, C, L). Batch norm has a thread per column, group norm a block per group. Both take the distance from the first value before averaging, so a big common offset doesn't eat the digits. Checked against macrograd's numbers on small inputs (`tests/batch_group_norm_macrograd.txt`) and against a CPU version in double on big ones. The largest difference is 5.8e-7 from macrograd and 7.5e-6 from the CPU version, on values between 99 and 101.

| | Forward | Backward |
|---|---|---|
| batch norm (4096, 4096) | 2.844 ms | 2.208 ms |
| group norm (64, 64, 64, 64), 8 groups | 1.090 ms | 1.904 ms |

Both have 16,777,216 values. Batch norm's forward reads `x` three times, once each for the mean, the variance and the output.

I put 15 deliberate bugs into copies of the file and all of them fail the test.

### The other losses

`kernels/losses.cu` has mse, l1, huber, binary cross entropy with logits, kl_div, nll with label smoothing, log_softmax, cosine_similarity and accuracy. Each loss is added up in double, in blocks of a fixed size, so it's the same every run. Checked against macrograd's numbers on small inputs (`tests/losses_macrograd.txt`) and against a CPU version in double on big ones. Times for 3M values (3000 rows of 1000 for the ones over rows), without the wait for the total to reach the CPU:

| Loss | Forward | Backward | Difference from macrograd | Max error vs CPU |
|---|---|---|---|---|
| mse | 0.073 ms | 0.136 ms | 1.0e-8 | 6.4e-8 |
| l1 | 0.073 ms | 0.137 ms | 1.8e-9 | 1.8e-8 |
| huber | 0.072 ms | 0.136 ms | 4.5e-9 | 3.1e-8 |
| bce with logits | 0.097 ms | 0.139 ms | 8.9e-10 | 3.5e-8 |
| kl_div | 0.126 ms | 0.103 ms | 2.0e-8 | 3.6e-8 |
| log_softmax | 0.122 ms | 0.166 ms | 1.6e-7 | 2.6e-7 |
| nll | 0.116 ms | 0.075 ms | 1.1e-8 | 3.0e-8 |
| nll, smoothing 0.1 | 0.185 ms | 0.074 ms | 1.1e-8 | 3.3e-8 |
| cosine_similarity | 0.382 ms | 0.220 ms | 5.9e-8 | 1.5e-7 |

accuracy matches exactly. It isn't timed.

I put 16 deliberate bugs into copies of the file and all of them fail the test.

### The other optimizers

`kernels/optim_more.cu` has SGD with nesterov momentum, Adagrad, RMSprop, Lion and the EMA of the weights. Each is one formula per weight with one extra float of state, run by the same kernel. Checked against macrograd's numbers on small inputs (`tests/optim_more_macrograd.txt`) and against a CPU version in double on big ones. The macrograd check is five steps on the same gradients. Times for 4,194,307 weights:

| Update | Time | Bandwidth | Difference from macrograd |
|---|---|---|---|
| nesterov | 0.240 ms | 350.1 GB/s | 5.1e-8 |
| Adagrad | 0.240 ms | 349.2 GB/s | 5.4e-8 |
| RMSprop | 0.240 ms | 349.5 GB/s | 1.1e-7 |
| Lion | 0.240 ms | 350.1 GB/s | 6.5e-8 |
| EMA | 0.143 ms | 351.9 GB/s | 7.7e-8 |

All of them run at the speed of a plain copy.

I put 10 deliberate bugs into copies of the file and 9 fail the test. The one that passes works out Lion's `1 - beta2` in float: with beta2 = 0.99 that moves the momentum by about 1e-8, far below the test's tolerance.

### Recurrent cells

`kernels/recurrent.cu` has one step of the rnn, lstm and gru cells, forward and backward. The weights' part is matmuls from `kernels/linear.cu`; the gates are one thread per value of the state. For a sequence, backward runs once per step from the last to the first and the weights' grads add up. Checked against macrograd on one step and on a sequence of 3 (`tests/recurrent_macrograd.txt`), and on N 70, I 67, H 90 against finite differences of a CPU version in double. The largest difference is 3.9e-7 from macrograd and 5.1e-7 from the finite differences.

| N 256, I 256, H 512 | Forward | Backward |
|---|---|---|
| rnn | 0.220 ms | 0.424 ms |
| lstm | 0.618 ms | 1.370 ms |
| gru | 0.393 ms | 0.996 ms |

I put 12 deliberate bugs into copies of the file and all of them fail the test.

### Einsum

`kernels/einsum.cu` runs any equation macrograd's `einsum` takes, up to 3 tensors and 8 letters. Each tensor gets a stride per letter: 0 for a letter it doesn't have, and both strides added for one it has twice, which is the diagonal. Forward is one thread per output value that loops over the summed letters. Backward is one thread per combination of all letters, adding with `atomicAdd`. Checked against macrograd's numbers on small inputs (`tests/einsum_macrograd.txt`) and against a CPU version in double on big ones. Ten equations, among them a batched matmul, a trace, a diagonal and three tensors at once; on the big shapes whole numbers match to the bit, and the largest difference from macrograd is 3.8e-7.

`ij,jk->ik` with 1024 for each letter takes 95.0 ms forward, 22.6 GFLOPS, and 1268.5 ms backward. That is the price of running any equation: for a matmul use the kernels in `linear.cu`.

I put 7 deliberate bugs into copies of the file and all of them fail the test.

### Attention, naive

`kernels/attention.cu` is macrograd's `scaled_dot_product_attention` forward, `softmax(q @ k^T / sqrt(d) + mask) @ v`, for `BH` heads at once. With `causal`, query `i` sees keys up to `T_k - T_q + i`, as macrograd does when there are fewer queries than keys. It runs in three steps that each go through memory: the score matrix `S = q @ k^T` for each head with the linear layer's matmul (reading `k` transposed in place), one kernel that scales, masks and takes the softmax of each row of `S`, and `P @ v` for each head. The same three steps with `cublasSgemmStridedBatched`, all heads in one call, are there to compare against.

- Against macrograd on 4 heads with 5 queries and 7 keys, with and without the mask: within 6.9e-8.
- 8 shapes against a CPU version in double, from 1 query and 1 key to 300 queries, 1000 keys and heads of 128, with and without the mask: largest error 7.5e-7, relative to `sum_j p_j |v_j|`.
- A row where every key past the mask scores far higher than the visible ones, up to 200 against 0. The softmax's max has to leave the masked scores out, and be taken after scaling. Otherwise every `exp` in the row underflows to 0 and the row is 0 / 0. Two deliberate bugs that did exactly this passed the other tests, since softmax gives the same answer for any shift as long as nothing underflows.

16 heads of size 64 with the causal mask. GFLOPS counts the two matmuls, `4 T^2 d` per head, including the masked half:

| T | Naive | cuBLAS matmuls | Score matrix | Softmax alone |
|---|---|---|---|---|
| 256 | 0.633 ms, 424 GFLOPS | 0.140 ms, 1915 | 4.2 MB | 0.056 ms |
| 1024 | 3.158 ms, 1360 | 1.309 ms, 3281 | 67 MB | 0.335 ms |
| 2048 | 11.85 ms, 1450 | 4.457 ms, 3855 | 268 MB | 1.20 ms |
| 4096 | 43.32 ms, 1586 | 20.69 ms, 3322 | 1074 MB | 6.25 ms |

- The score matrix grows with `T^2`: a GB at 4096 for 16 heads, which is written by the first matmul, read and written by the softmax, and read again by the second.
- The softmax alone is 30% of the cuBLAS version's time at 4096. The rest is the matmuls, and cuBLAS does them at 3.3 to 3.9 TFLOPS, well below its 10 for square matrices: one of the two products has an inner dimension of only 64.
- The naive version launches 2 matmuls per head, and its kernel isn't tuned for an inner dimension of 64 either, so it's 2.1 to 4.5 times slower than cuBLAS.

I put 8 deliberate bugs into copies of the file. Five failed the first tests, and the two above failed once the large-score test was added. The one that passes removes a `__syncthreads` in the block sum, a race that didn't show up on this GPU.

### Rotary position embedding

`kernels/rope.cu` is macrograd's `rotary_embedding` for `(..., T, d)`: each pair of features at position `p` is turned by the angle `p * base^(-2i/d)`, and the backward turns each pair's gradient back by the same angle and adds it into `dx`. The angles get large: at position 100,000 the fastest pair has turned 100,000 radians, and a float angle there is off by up to 0.004 radians. So the CPU works out `cos` and `sin` in double for the `T` positions once, and the kernels, one thread per pair, read them from a `(T, d/2)` table.

- Against macrograd starting at position 5: within 7.7e-8.
- 6 shapes against a CPU version in double, from one pair to heads of 128 and a start at position 100,000: largest error 1.2e-7 relative to the pair's size. The backward of the forward gives `x` back within 1.8e-7. Working out the angles in float on the GPU instead fails the test on the late start.
- On 2^24 values the forward takes 0.375 ms (358 GB/s) and the backward 0.563 ms (358 GB/s at 12 bytes a value), both at `cudaMemcpy` speed.

All 7 deliberate bugs I put into copies of the file fail the test.

### SwiGLU

`kernels/swiglu.cu` is the step between the matmuls of macrograd's `swiglu`, LLaMA's feed-forward `down(silu(gate(x)) * up(x))`: `out = silu(a) * b` in one kernel, and its backward `da += dout * b * silu'(a)`, `db += dout * silu(a)`. `silu(x) = x * sigmoid(x)` is also in `kernels/elementwise.cu` now, with its backward.

- Against macrograd's `a.silu() * b`: within 4.2e-7.
- The slope `silu'(x) = s + x s (1 - s)` against finite differences, and 2^24 + 7 values against a CPU version in double: largest errors 1.4e-7 for `out`, 3.9e-7 for `da` and 1.5e-7 for `db`, relative to `1 + |value|`.
- Forward 0.555 ms (363 GB/s at 12 bytes a value), backward 1.293 ms (363 GB/s at 28 bytes), the speed of `cudaMemcpy`.

All 7 deliberate bugs I put into copies of the two files fail the test. The first try missed two of them, the ones that drop the `i < n` check: past the end the buffers held nan, and nan in gives nan out, so the extra threads changed nothing the test could see. Now `a`, `b`, `dout`, `da` and `db` hold a finite marker there, and the test checks that `da` and `db` still hold it.

### Attention backward

`kernels/attention_backward.cu` gives the gradients of `out = P @ v`, `P = softmax(q @ k^T / sqrt(d) + mask)`, added into `dq`, `dk` and `dv`:

```
dv = P^T @ dO
dP = dO @ v^T
dS = P * (dP - rowsum(dP * P)) / sqrt(d)
dq = dS @ k,   dk = dS^T @ q
```

It's the naive version: it makes `P` again with the naive forward, keeps `dP` as a second score matrix, and runs the four products with the linear layer's matmul, which reads the transposes in place. Masked scores have `P = 0`, so they get `dS = 0` and pass nothing back.

- The formulas against finite differences of the forward, in double, with and without the mask: within 1.9e-10.
- Against macrograd's backward, causal with 5 queries and 7 keys: within 9.0e-8.
- 7 shapes with and without the mask against a CPU version in double, with gradients that start at random values: largest error 9.0e-7, relative to the size of what went into each value.

16 heads of 64, causal:

| T | Forward | Backward (forward included) |
|---|---|---|
| 256 | 0.641 ms | 1.853 ms |
| 1024 | 3.153 ms | 8.867 ms |
| 2048 | 12.21 ms | 34.27 ms |

The backward takes 2.8 to 2.9 times the forward. It does the forward's two products again plus four of the same size, and two passes over a score matrix instead of one.

All 8 deliberate bugs I put into copies of the file fail the test.

### Attention, fused

`kernels/attention_fused.cu` gives the same result as the naive version in one kernel that never writes the score matrix to memory, the idea behind flash attention (Dao et al., 2022). A block takes 64 queries of one head, one thread per query, and keeps the query row and the output row in registers. It walks the keys a tile at a time: the block loads the tile's keys and values into shared memory, each thread works out its scores and their max, scales its output row and running sum by `exp(m_old - m_new)` when the max goes up, and adds `exp(s - m) * v` for the tile. At the end it divides by the sum. With the causal mask, tiles past every query of the block are skipped. Head sizes are 16, 32, 64 and 128, with `d = d_v`.

It matches the CPU version on 9 shapes for every head size, with and without the mask, within 1.3e-6, and passes the large-score test.

16 heads, causal (ms; the naive and cuBLAS columns are the versions above):

| d | T | Naive | cuBLAS matmuls | Fused | Score matrix the others store |
|---|---|---|---|---|---|
| 32 | 256 | 0.478 | 0.134 | 0.209 | 4.2 MB |
| 32 | 1024 | 2.589 | 1.290 | 1.909 | 67 MB |
| 32 | 4096 | 38.46 | 20.95 | 19.90 | 1074 MB |
| 64 | 256 | 0.506 | 0.118 | 0.255 | 4.2 MB |
| 64 | 1024 | 2.588 | 1.241 | 2.083 | 67 MB |
| 64 | 4096 | 43.33 | 20.63 | 24.85 | 1074 MB |
| 128 | 1024 | 4.229 | 1.421 | 7.610 | 67 MB |
| 128 | 4096 | 68.19 | 23.84 | 96.61 | 1074 MB |

- It needs no memory beyond its output, where the others need a GB for the scores at 4096. At `d = 32` and `T = 4096` it's also the fastest of the three, and it beats the naive version everywhere except at `d = 128`.
- Mostly it's still slower than the cuBLAS version, though it does half the work by skipping masked tiles. Each thread does one multiply-add per float it reads from shared memory, the same ratio as the tiled matmul, and its blocks are small: 64 threads with 127 to 255 registers each, so an SM holds 4 to 6 warps. At `d = 128` it runs out of registers and spills 120 bytes per thread.
- Flash attention gets its speed from doing the two products the way a fast matmul does: several threads per query and register blocking over both queries and keys. That's the next step.

I put 12 deliberate bugs into copies of the file and 9 fail the test. Two of the three that pass remove checks that can't be hit: the guard for a tile with no key the query may see (a query always sees key 0, so its first tile always has one), and the check for keys past the end (the mask already stops before it). The third removes the `__syncthreads` after loading a tile, a race that didn't show up with 2 warps per block.

### Attention, fused and register blocked

A second fused kernel in `kernels/attention_fused.cu` does the two products the way the 2d blocked matmul does. 128 threads take 64 queries, with key tiles of 32. Each thread works out a 4 x 4 square of scores and owns the same 4 query rows of the output, `4 x d/8` values. So the 8 threads that share 4 rows sit next to each other in a warp, and combine their row max and sum with 3 shuffles. For the scores a thread reads 8 floats from shared memory for 16 multiply-adds, and for the output `4 + d/8` floats for `4 x d/8`. The thread-per-query kernel did 1 for 1. `q` is stored transposed in shared memory, so a warp's reads of its 4 row groups land in different banks. At `d = 128` the tiles don't fit in 48 KB of shared memory, so that size keeps using the thread-per-query kernel.

Both fused kernels are checked on the same shapes, with `NaN` in the memory after `q`, `k` and `v`. One deliberate bug, loading keys past the end without a bounds check, passed until that was added. Those keys get weight 0, and `0 * x` is 0 for any `x` except `NaN`.

16 heads, causal (ms):

| d | T | Naive | cuBLAS matmuls | Fused, thread per query | Fused, blocked |
|---|---|---|---|---|---|
| 32 | 256 | 0.480 | 0.133 | 0.208 | 0.077 |
| 32 | 1024 | 2.580 | 1.289 | 1.841 | 0.504 |
| 32 | 2048 | 11.02 | 4.306 | 5.329 | 1.481 |
| 32 | 4096 | 40.62 | 20.21 | 19.85 | 5.454 |
| 64 | 256 | 0.509 | 0.117 | 0.254 | 0.104 |
| 64 | 1024 | 2.589 | 1.241 | 2.095 | 0.822 |
| 64 | 2048 | 12.02 | 4.449 | 6.891 | 2.859 |
| 64 | 4096 | 46.49 | 20.75 | 24.93 | 10.65 |

- The blocked kernel is the fastest at every size here. At `T = 4096` it's 3.7 times faster than the cuBLAS version at `d = 32` and 1.9 times at `d = 64`, and it still stores nothing but the output.
- Against the thread-per-query kernel it's 2.3 to 3.6 times faster. It uses 89 and 105 registers per thread instead of 127 and 210, and 2 or 3 blocks of 128 threads fit on an SM, 8 or 12 warps, instead of 4 to 6.
- Part of the gain over cuBLAS is skipping the masked half, which cuBLAS computes and the softmax then throws away.

I put 12 deliberate bugs into the blocked kernel and 8 fail the test. Two of the four that pass remove guards for query rows past the end, which are worked out but never stored. The other two remove a `__syncthreads`, races that didn't show up on this GPU.

### Matmul: naive

`C = A @ B` for square matrices, one thread per value of `C`, blocks of 32 x 32 threads. GFLOPS counts a multiply and an add for each of the `n^3` terms. Inputs are uniform in [-1, 1]. The error is `|gpu - ref| / sum_k |A[i][k] B[k][j]|` against a CPU matmul in double precision, over every value up to 1024 x 1024 and over 4100 sampled values above that. The last column is the time of `cublasSgemm` divided by the kernel's time.

| Kernel | 256 | 512 | 1024 | 2048 | 4096 | 4096, of cuBLAS |
|---|---|---|---|---|---|---|
| rows: `threadIdx.x` picks the row of `C` | 48.8 GFLOPS | 59.8 | 66.4 | 75.0 | 52.5 (2617 ms) | 0.5% |
| cols: `threadIdx.x` picks the column of `C` | 277.9 | 346.0 | 370.8 | 487.8 | 468.9 (293 ms) | 4.8% |
| `cublasSgemm` | 3245 | 4428 | 9044 | 10129 | 9849 (13.95 ms) | 100% |

The largest error was 2.9e-7, for cuBLAS too.

- The two kernels do the same arithmetic in the same order. The only difference is which thread gets which value of `C`. With `threadIdx.x` on the row, the 32 threads of a warp read `A` from 32 rows `n` floats apart at every step of `k`, and write `C` the same way. With it on the column, they read 32 neighbouring floats of `B`, which come in one transaction, and all want the same float of `A`, which the hardware sends to all of them at once. That alone makes it 5.6 to 8.9 times faster.
- Even so, it gets less than 5% of cuBLAS. Every multiply-add needs two loads, and nothing a thread loads is reused by the threads next to it except through the cache. The tiled version loads a tile of `A` and of `B` into shared memory once and has the whole block use it.
- cuBLAS reaches 10.1 TFLOPS at 2048, about 90% of the 11.3 TFLOPS the 1080 Ti is rated for at its boost clock. At 256 it gets a third of that, because there isn't enough work to keep all 28 SMs busy.

The test also checks 10 small and odd shapes, from 1 x 1 x 1 to 1000 x 777 x 513, including shapes where the last block is only partly used, single rows and columns, and `K = 1`. `C` is filled with NaN first, so a value that never gets written fails the test. I put 15 deliberate bugs into copies of the file (wrong strides, skipped rows, columns or steps of `k`, swapped grid dimensions) and all 15 fail the test.

### Matmul: tiled with shared memory

Same setup as the naive matmul. Each block of T x T threads walks along `K` one tile at a time: every thread loads one float of a T x T tile of `A` and one of `B` into shared memory, the block waits at `__syncthreads`, then every thread does T multiply-adds from shared memory. Each float loaded from global memory is used T times instead of once.

| Kernel | 256 | 512 | 1024 | 2048 | 4096 | 4096, of cuBLAS |
|---|---|---|---|---|---|---|
| naive, columns across the warp | 279.3 GFLOPS | 348.5 | 409.8 | 476.2 | 457.6 (300 ms) | 4.8% |
| tiled, T = 16 | 939.1 | 1271.7 | 1270.2 | 1395.1 | 1404.8 (97.8 ms) | 14.7% |
| tiled, T = 32 | 904.2 | 1219.3 | 1310.2 | 1598.9 | 1627.9 (84.4 ms) | 17.0% |
| `cublasSgemm` | 3310 | 4490 | 7652 | 9162 | 9586 (14.3 ms) | 100% |

The largest error was 2.9e-7, the same as the naive version, since the adds happen in the same order.

- Tiling with T = 32 makes it 3.6 times faster than the naive version at 4096.
- T = 16 is a little faster up to 512. A 256 x 256 matrix has only 64 tiles of 32 x 32 for the 28 SMs, against 256 tiles of 16 x 16. From 1024 up there is work for every SM either way, and T = 32 wins because each float it loads is used 32 times instead of 16.
- It is still at 17% of cuBLAS. Each multiply-add now reads two floats from shared memory instead of global memory, so shared memory is probably the next limit. The register blocking version has each thread compute several values of `C`, so one float read from shared memory feeds several multiply-adds.

I put 10 deliberate bugs into copies of the file and all 10 fail the test. Two of them only did so after I changed the test. Each removes one bounds check along `K`. That alone gives the right answer, because the other tile still has a 0 there and the product is 0, but it reads past the end of `A` or `B`. The memory there held leftover numbers, and a leftover number times 0 is 0. Now the test fills the buffers with NaN before copying `A` and `B` in, so a read past the end gives NaN times 0, which is NaN, and fails.

### Matmul: register blocking

Same setup as the other matmuls, with CUDA 12.9. Each thread makes several values of `C` and keeps them in registers, so a float read from shared memory feeds several multiply-adds. Both versions walk along `K` 8 columns at a time. These are from one of three runs.

| Kernel | 256 | 512 | 1024 | 2048 | 4096 | 4096, of cuBLAS |
|---|---|---|---|---|---|---|
| tiled, T = 32 | 904.2 GFLOPS | 1221.1 | 1308.8 | 1660.5 | 1641.5 (83.7 ms) | 16.8% |
| 1d: 8 values down a column per thread, blocks of 64 x 64 | 781.8 | 1246.3 | 1819.3 | 2426.6 | 2569.7 (53.5 ms) | 26.3% |
| 2d: 8 x 8 values per thread, blocks of 128 x 128 | 267.3 | 952.4 | 1498.6 | 2913.4 | 3637.3 (37.8 ms) | 37.3% |
| `cublasSgemm` | 3330 | 4512 | 7697 | 9218 | 9763 (14.1 ms) | 100% |

The largest error was 2.9e-7 over the square sizes. The three runs agree within 4% at 4096, but the third was up to 27% faster than the second at 256 to 1024 for every kernel, cuBLAS included, so compare kernels within a run.

- At 4096 the 1d version is 1.6 times faster than the tiled one and the 2d version 2.2 times. The tiled version reads two floats from shared memory per multiply-add, the 1d version 9 for 8 and the 2d version 16 for 64.
- The 2d version is the slowest of the three up to 512. Its blocks are large: a 256 x 256 `C` has only 4 of them and a 512 x 512 one has 16, so most or many of the 28 SMs have nothing to do. It passes the 1d version at 2048.
- The 1d kernel needs `__launch_bounds__`. Left alone it uses 68 registers per thread, so only one block of 512 threads fits on an SM, and it gets 1447 GFLOPS at 4096. Capped at 64 registers, with no spills, two blocks fit.
- It is still at 37% of cuBLAS.

The test also checks that nothing is written up to 128 rows past the end of `C`. I added that after a bug that removed the 2d kernel's row check passed. I put 17 deliberate bugs into copies of the file and 14 fail the test. Two of the three that pass remove a bounds check on the rows of `A` or the columns of `B`. Those values only go into values of `C` outside the matrix, which are never written, though the kernel does read past the end of `A` or into the next row of `B`. The third removes the last `__syncthreads` of the 2d loop, so a thread can load the next tile while another still reads this one. That is a race, but it didn't show up in these runs on this GPU.

### Matmul: 128-bit loads and a transposed A tile

A third version in `kernels/matmul_blocked.cu` keeps the 2d kernel's 128 x 128 blocks and 8 x 8 values per thread, but moves 4 floats at a time: every global load, every shared memory read and the final store are `float4`. The `A` tile is also stored transposed in shared memory, so a thread's 8 values of `A` for one `k` sit next to each other and take 2 reads instead of 8. `float4` needs 16-byte aligned addresses, so it only runs when `K` and `N` are multiples of 4, and falls back to the 2d kernel otherwise. The test has 8 shapes that take the `float4` path, some with `M`, `N` or `K` that don't fill a block or a step of 8.

| Kernel | 256 | 512 | 1024 | 2048 | 4096 | 4096, of cuBLAS |
|---|---|---|---|---|---|---|
| 2d | 262.4 GFLOPS | 933.2 | 1486.1 | 3247.4 | 3615.1 (38.0 ms) | 37.1% |
| 2d, float4 | 570.3 | 2059.9 | 3708.9 | 6622.9 | 6984.9 (19.7 ms) | 71.6% |
| `cublasSgemm` | 3257 | 4410 | 7587 | 9961 | 9749 (14.1 ms) | 100% |

From the second of two runs, which agreed within 2% except cuBLAS at 2048 (2.07 then 1.73 ms). The largest error was 2.9e-7.

- The `float4` version is 1.9 to 2.5 times faster than the 2d one at every size, and reaches 72% of cuBLAS at 4096. That's a lot for the same arithmetic, which says the 2d kernel was limited by the number of load instructions, not by memory or math: per `k` a thread now issues 4 shared memory reads instead of 16.
- It is still slow at 256, where 4 blocks of 128 x 128 leave 24 SMs idle. The split-K layouts from the linear layer would help there.

I put 13 deliberate bugs into the new kernel and 9 fail the test. Two of the four that pass remove the bounds check on the rows of `A` or the columns of `B`, which only changes values of `C` that are never written, as in the other matmuls. One removes the `__syncthreads` at the end of the loop, a race that didn't show up. One gives the threads a different but complete mapping of the `B` tile, which isn't a bug.

### Matmul: what each kernel asks of the GPU

Nsight Compute needs the GPU's performance counters, and the cluster only lets admins read them (`ERR_NVGPUCTRPERM`). `bench/matmul_resources.cu` gets what it can without them: each kernel's registers, shared memory and spills from the compiler, how many blocks fit on an SM from the occupancy calculator, its time at 4096, and from its design, how many floats it must read from global memory. The GPU has 28 SMs, 64 warps, 65,536 registers and 96 KB of shared memory per SM, 11.3 TFLOPS at 1.58 GHz and 484 GB/s.

| Kernel | Threads per block | Registers per thread | Shared memory per block | Blocks per SM | Occupancy | ms at 4096 | % of peak FLOPS | Global reads | Global reads per second |
|---|---|---|---|---|---|---|---|---|---|
| naive rows | 1024 | 32 | 0 | 2 | 100% | 2617.6 | 0.5% | 549.8 GB | 210 GB/s |
| naive cols | 1024 | 32 | 0 | 2 | 100% | 297.8 | 4.1% | 549.8 GB | 1846 GB/s |
| tiled 16 | 256 | 27 | 2 KB | 8 | 100% | 98.8 | 12.3% | 34.4 GB | 348 GB/s |
| tiled 32 | 1024 | 28 | 8 KB | 2 | 100% | 83.6 | 14.5% | 17.2 GB | 206 GB/s |
| 1d, 64 x 64 blocks, 8 per thread | 512 | 64 | 4 KB | 2 | 50% | 54.3 | 22.3% | 8.6 GB | 158 GB/s |
| 2d, 128 x 128 blocks, 8 x 8 per thread | 256 | 120 | 8 KB | 2 | 25% | 38.1 | 31.8% | 4.3 GB | 113 GB/s |
| `cublasSgemm` | | | | | | 15.0 | 80.6% | | |

None of them spill registers. "Global reads" is what the design asks for: 2 floats per multiply-add for the naive kernels, `2 / T` for tiles of `T`, and `1 / BM + 1 / BN` for blocks of `BM x BN`. It isn't what reaches DRAM, which only a counter could tell.

- The naive cols kernel asks for 1846 GB/s, almost 4 times what DRAM can give, so the caches serve most of its reads. A warp's 32 threads share one row of `A`, so they all read the same float of it, and their 32 floats of `B` sit next to each other in memory. The rows kernel asks for the same bytes at a ninth of the speed, because its warps read 32 floats a whole row apart.
- Tiled 16 needs 348 GB/s, 72% of DRAM, so it's close to memory bound. Tiled 32 halves the bytes but is only 18% faster, which points at something else: both read 2 floats from shared memory for every multiply-add.
- Register blocking cuts the shared memory loads per multiply-add from 2 to 1.125 (1d) and 0.25 (2d), and the time falls with them, while occupancy falls from 100% to 50% and 25%. A 2d thread keeps 64 values of `C` plus 16 of `A` and `B` in its 120 registers, so only 512 threads fit on an SM. Few warps are enough when each one has 64 independent multiply-adds per step to keep the cores busy, so occupancy isn't what limits these kernels.
- cuBLAS is 2.5 times faster than the 2d kernel. The usual next steps (Boehm's article) are vectorized 128-bit loads, storing the `A` tile transposed so a thread reads its 8 values in one go, and double buffering the tiles. The counters would show which of these matters on this GPU.

### Linear layer

`kernels/linear.cu` does `y = x @ W + b` and its backward, `dx += dy @ W^T`, `dW += x^T @ dy` and `db +=` the column sums of `dy`. All three matmuls use the 2d blocked kernel. It now takes flags for an `A` or `B` stored transposed, so `W^T` and `x^T` are read in place, and at the end it can add a bias or add into what `C` already holds. `db` is a column sum with 32 x 8 threads per 32 columns. The same layer is also built from `cublasSgemm`, for comparison.

It is checked three ways:

- `tests/make_linear_fixture.py` runs one forward and backward through macrograd's `linear` and saves the numbers. The GPU results are within 2.0e-7 of macrograd's, for both versions.
- Eleven shapes against a CPU version in double, every value checked: one row, one input or one output, shapes that don't fill a 128 block or a step of 8 along the inner dimension, and the MNIST shapes. The gradients start at random values, so the test sees that they are added to.
- Nothing is written in the 1024 floats after the end of any output.

| Rows x in -> out | Blocked forward | Blocked backward | cuBLAS forward | cuBLAS backward |
|---|---|---|---|---|
| 64 x 784 -> 128 | 0.255 ms (50 GFLOPS) | 0.095 ms (270) | 0.014 ms (925) | 0.014 ms (1864) |
| 1024 x 784 -> 128 | 0.392 ms (525) | 0.601 ms (684) | 0.042 ms (4914) | 0.087 ms (4715) |
| 1024 x 1024 -> 1024 | 1.21 ms (1771) | 2.34 ms (1832) | 0.250 ms (8582) | 0.486 ms (8833) |
| 4096 x 4096 -> 4096 | 37.6 ms (3656) | 76.7 ms (3582) | 12.7 ms (10846) | 25.0 ms (10997) |

The backward does two matmuls of the same size as the forward, so it counts twice the flops. A first run was 10% to 28% slower at the three smaller sizes for both versions, cuBLAS included; the table is from the second run.

- At 4096 the blocked layer gets the same speed as the plain blocked matmul, 3.6 TFLOPS forward and backward, about a third of cuBLAS. Reading `W` and `x` transposed in place costs nothing measurable.
- At MNIST sizes it is 18 times slower than cuBLAS going forward. A batch of 64 with 128 outputs is a single 128 x 128 block, so one of the 28 SMs does all of it and walks through the 784 inputs alone. The backward is faster than the forward here because its two matmuls have 7 blocks each. cuBLAS picks smaller tiles or splits the inner dimension for shapes like these. The training loop will need one of those.
- The loads of a transposed `A` are arranged so neighbouring threads read neighbouring floats. Loading it the same way as a plain `A` gave the same times (76.8 ms against 76.7 at 4096), so that arrangement doesn't matter here.

I put 15 deliberate bugs into copies of the file and 12 fail the test. The three that pass are the same kinds that passed for the blocked matmul: one removes the column check when loading `B`, which only changes values of `C` that are never written; one removes the `__syncthreads` at the end of the main loop, a race that didn't show on this GPU; and one is the load arrangement above, which only changes speed.

### Cross entropy

`kernels/cross_entropy.cu` is softmax plus negative log likelihood with integer labels, the mean over rows, and its backward `dloss / R * (softmax(x) - one_hot(label))`, added into `dx`. The forward goes over each row once: the online max and sum from the softmax, then `log(d) + (m - x[label])`, where `m - x` stays exact even for logits near 1000. It saves `m` and `1 / d` for each row, so the backward makes the softmax without another pass. A second small kernel takes the mean in a fixed order, so the loss is the same on every run. A label outside the row gives a NaN loss.

Rows are given to threads three ways: a thread per row, a warp per row, or a block of 256 per row. Same 2^24 logits as different shapes. Forward GB/s counts 4 bytes per logit and backward 12 (read `x` and `dx`, write `dx`):

| Rows x classes | Thread per row | Warp per row | Block per row | Backward |
|---|---|---|---|---|
| 1677721 x 10 | 1.644 ms, 40.8 GB/s | 3.427 ms, 19.6 | 21.09 ms, 3.2 | 0.622 ms, 323.9 |
| 524288 x 32 | 1.215 ms, 55.2 | 0.937 ms, 71.6 | 6.548 ms, 10.2 | 0.578 ms, 348.4 |
| 262144 x 64 | 1.613 ms, 41.6 | 0.523 ms, 128.3 | 3.416 ms, 19.6 | 0.570 ms, 353.5 |
| 65536 x 256 | 3.566 ms, 18.8 | 0.237 ms, 283.0 | 1.176 ms, 57.1 | 0.573 ms, 351.4 |
| 16384 x 1024 | 1.442 ms, 46.5 | 0.202 ms, 331.6 | 0.364 ms, 184.2 | 0.599 ms, 336.2 |
| 4096 x 4096 | 1.411 ms, 47.5 | 0.227 ms, 296.1 | 0.223 ms, 300.6 | 0.585 ms, 344.4 |
| 333 x 50257 | 16.64 ms, 4.0 | 0.534 ms, 125.3 | 0.266 ms, 251.8 | 0.567 ms, 354.4 |

`cudaMemcpy` device to device does 355.8 GB/s. `cross_entropy()` uses a thread per row up to 16 classes, a warp per row up to 1024, and a block per row above that.

- A warp per row is the best from 32 to 1024 classes and close to copy speed at 1024. At 10 classes it's the slowest of the useful versions: 22 of the 32 lanes have nothing, and combining two (max, sum) pairs at each of the 5 shuffle steps costs two `exp` calls, which is more work than the row itself. A thread per row is twice as fast there.
- At 50257 classes there are only 333 rows, so a warp per row runs 333 warps, about 12 per SM. A block per row has 8 times as many threads on the job and is twice as fast.
- The 10-class forward is still far from copy speed. The mean is part of it: one block adds 1.68M row losses, which took 0.43 ms of the 1.64 alone. At an MNIST batch of 64 rows the forward kernel takes 2.8 µs and the mean 3.7 µs, so both are about the cost of a launch.
- The backward runs at 324 to 354 GB/s at every shape, since it is one thread per logit.

The test checks the backward formula against finite differences of the CPU loss (4.9e-11), and 71 shapes against a CPU version in double, with every version: 1 to 2500 rows and 1 to 5000 classes, around a warp, a block and the 1024 switch. Rows are uniform in [-10, 10], some shifted by +1000 or -1000 and some with every fourth logit at -inf, and the labels include the first and last column. The largest error was 3.6e-7 for the loss, relative to `1 + |m|`, and 5.0e-8 for `dx`. I put 18 deliberate bugs into copies of the file and 17 fail the test. The one that passes removes the `__syncthreads` between the steps of the mean's tree sum, a race that didn't show on this GPU.

### SGD and Adam

`kernels/optim.cu` has one-thread-per-weight steps for SGD with momentum and weight decay, and for Adam and AdamW (Adam is AdamW with no weight decay), with the same formulas as macrograd's `optim.py`. The CPU works out the numbers that only depend on the settings and the step, like Adam's bias corrections `1 / (1 - beta^t)`, in double once per step and passes them in. `1 - beta2` is one of those numbers. 0.999 isn't exact in float, and `1.0f - 0.999f` is 0.00099998713, 1.3e-5 away from 0.001. Computed on the GPU, it moved every Adam step by about 6e-6 of its size, 100 times a float rounding, and the test caught it.

- Five steps of each optimizer against macrograd on the same weights and gradients, with one gradient of 1e-7 so Adam's `eps` matters (`tests/make_optim_fixture.py`): largest differences 9.7e-8 for SGD, 1.0e-7 for Adam and 1.3e-7 for AdamW.
- One step against a CPU version in double from random weights, gradients and optimizer state, on 1 to 2^20 + 3 weights and at Adam steps 1, 2 and 1000: largest error 1.3e-7 for SGD and 2.3e-7 for AdamW, relative to the size of what went into each value.
- Nothing is written past the end.

| Weights | SGD | AdamW |
|---|---|---|
| 101,770 (the MNIST MLP) | 0.0031 ms, 665 GB/s | 0.0046 ms, 624 GB/s |
| 2^24 | 0.969 ms, 346 GB/s | 1.436 ms, 327 GB/s |

SGD moves 20 bytes per weight (reads the weight, gradient and velocity, writes the weight and velocity) and AdamW 28. `cudaMemcpy` does 357 GB/s. At 2^24 weights the steps run at 97% and 92% of copy speed, so there is little left to gain. The MNIST-sized steps go faster than memory allows because the 2 to 3 MB they touch stays in the 2.75 MB L2 cache between repeats. In a training loop the forward and backward run in between and push it out.

I put 16 deliberate bugs into copies of the file and 15 fail the test. The one that passes reads `m[i]` back right after writing it, which gives the same number. Two bugs that update one weight past the end passed at first: the memory there was NaN, and an update of NaN writes NaN back. The test now fills the space after the end with 3.0 instead.

### Training an MLP on MNIST

`mnist/train_mlp.cu` trains `linear(784, 128) -> relu -> linear(128, 10) -> cross entropy` on MNIST with the kernels above, all on the GPU. The backward is written out layer by layer, and one SGD launch updates all 101,770 weights, since they sit in one buffer. The images go to the GPU once, and each step gathers its batch there. The kernel files are included whole, each in its own namespace, with `MACROGRAD_NO_MAIN` so their tests are left out, so each file still builds and tests on its own. `python3 mnist/get_mnist.py` downloads the data into `data/` first.

`./build/train_mlp --check` runs the first 20 steps against macrograd: the same model, weights made from a hash of their index (whole numbers times 2^-24 or 2^-22, exact in float and double), batches of 32 in file order, and SGD with lr 0.1 and momentum 0.9 (`tests/make_mnist_fixture.py`). The losses go from 2.2886341 to 1.0357997 on the GPU and to 1.0357998 in macrograd, and the largest difference over the 20 steps is 2.1e-7 with the blocked matmul and 2.3e-7 with cuBLAS.

The full run trains 10 epochs from macrograd's init (uniform in `+-1 / sqrt(inputs)`, biases 0), batch 64, SGD with lr 0.05 and momentum 0.9, once with the blocked matmul and once with cuBLAS from the same starting weights and the same shuffles:

| Matmuls | Time per epoch | Time per step | Test accuracy after 1 / 5 / 10 epochs | Test loss after 10 |
|---|---|---|---|---|
| blocked | 402 ms | 429 µs | 95.73% / 97.38% / 97.67% | 0.084 |
| cuBLAS | 64 ms | 68 µs | 95.80% / 97.54% / 97.91% | 0.079 |

- The two runs drift apart from the first epoch, though they start from the same weights and see the same batches: the sums inside the matmuls are added in a different order, and training makes the small differences grow. Both reach about 97.8%, and 99.7% on the training set, so the model is overfitting by epoch 10.
- The blocked version is 6 times slower, and it's the matmuls. A batch of 64 gives the first layer's forward a single 128 x 128 block, which walks all 784 inputs alone, and its weight gradient 7 blocks, so most of the 28 SMs sit idle (see the linear layer above). cuBLAS picks kernels for shapes like these.
- macrograd takes about 0.7 seconds for one step of 32 images, so an epoch there is about 20 minutes. The GPU does a step of 64 in 68 µs with cuBLAS.

### Matmul: small shapes, split K

The 2d kernel's 128 x 128 blocks are too big for small batches. For a batch of 64 with 128 outputs the first MNIST layer is one block, so one of the 28 SMs does the whole forward. `kernels/linear.cu` now picks a layout by shape. It uses 64 x 64 blocks (4 x 4 values per thread) unless the matmul is big. If those still give fewer than 2 blocks per SM, it also splits `K` into parts: separate blocks work out each part's sum into a scratch buffer, and a second kernel adds the parts in a fixed order and then the bias or what `C` held. `bench/matmul_plan_sweep.cu` timed the choices (ms, `M x N x K`, `C = A @ B`):

| M x N x K | 128 x 128 | 64 x 64 | 64 x 64, 2 parts | 4 parts | 8 parts | 16 parts |
|---|---|---|---|---|---|---|
| 64 x 128 x 784 | 0.321 | 0.147 | 0.078 | 0.043 | 0.026 | 0.018 |
| 784 x 128 x 64 | 0.047 | 0.017 | 0.018 | 0.025 | 0.038 | 0.038 |
| 64 x 784 x 128 | 0.064 | 0.028 | 0.019 | 0.017 | 0.025 | 0.037 |
| 1024 x 128 x 784 | 0.468 | 0.200 | 0.123 | 0.130 | 0.130 | 0.156 |
| 1024 x 784 x 128 | 0.150 | 0.098 | 0.132 | 0.166 | 0.258 | 0.462 |
| 512 x 512 x 512 | 0.259 | 0.118 | 0.129 | 0.135 | 0.154 | 0.200 |
| 1024 x 1024 x 1024 | 1.175 | 0.867 | 0.828 | 0.788 | 0.827 | 1.018 |
| 2048 x 2048 x 2048 | 5.214 | 5.538 | 5.588 | 5.805 | 6.319 | 6.108 |
| 1024 x 4096 x 1024 | 2.663 | 2.915 | 3.072 | 3.360 | 3.593 | 3.926 |
| 4096 x 4096 x 4096 | 38.28 | 43.08 | 43.29 | 44.51 | 47.09 | 52.39 |
| 256 x 256 x 4096 | 1.855 | 0.810 | 0.417 | 0.227 | 0.240 | 0.253 |
| 128 x 128 x 8192 | 3.691 | 1.641 | 0.834 | 0.430 | 0.242 | 0.137 |

- The 128 x 128 blocks only win from 256 of them up. Two of them fit on an SM, and at 1024 x 1024 x 1024 the 64 blocks fill the GPU once and then leave most of it idle for a second round. So they're used from 8 blocks per SM (224) up.
- Splitting `K` pays off when the 64 x 64 blocks are fewer than 2 per SM: 128 x 128 x 8192 goes from 1.64 ms to 0.14 ms with 16 parts. Splitting a matmul that already has enough blocks makes it slower, since every part writes a whole `M x N` partial sum. The rule picks enough parts to make 2 blocks per SM, each part at least 32 long.

The layer now runs at these speeds (ms; the fixed column is the 128 x 128 kernel from before):

| Rows x in -> out | Fixed forward | Forward | Fixed backward | Backward | cuBLAS forward | cuBLAS backward |
|---|---|---|---|---|---|---|
| 64 x 784 -> 128 | 0.332 | 0.018 | 0.123 | 0.039 | 0.018 | 0.017 |
| 64 x 128 -> 10 | 0.068 | 0.010 | 0.074 | 0.022 | 0.007 | 0.011 |
| 1024 x 784 -> 128 | 0.480 | 0.119 | 0.714 | 0.233 | 0.047 | 0.096 |
| 1024 x 1024 -> 1024 | 1.280 | 0.881 | 2.432 | 1.931 | 0.250 | 0.484 |
| 4096 x 4096 -> 4096 | 38.57 | 38.63 | 78.21 | 78.41 | 12.75 | 24.74 |

The first MNIST layer's forward is 18 times faster and level with cuBLAS. Training MNIST with these kernels went from 402 ms per epoch to 85.5 ms (91 µs per step), against 64 ms with cuBLAS. The check against macrograd still passes (1.8e-7), and test accuracy after 10 epochs is 97.75%.

The test now runs every shape three ways: the fixed kernel, the automatic choice, and a forced split into up to 4 parts with 64 x 64 blocks, so the split code is checked on every shape, not only the ones that pick it. I put 11 deliberate bugs into the new code and 5 fail the test. The other 6 don't change any result. Two load up to `K` instead of the end of the block's part, but parts are always whole tile steps long, so no tile crosses one. One doesn't round the parts to whole tile steps, and one doesn't recount the parts, which only makes uneven or empty parts, and an empty part adds 0. One runs the bias step on split launches, which get no bias. One changes the load loop's stride so some floats are loaded twice, with the same values.

### MNIST: a CUDA graph for the training step

A training step is about 15 launches. A CUDA graph records the launches of one step once, and then the whole step goes to the GPU in one call. A recorded graph replays the same arguments every time, so the batch number lives on the GPU: the gather kernel reads it and a one-thread kernel moves it on at the end of the step. Recording needs a stream other than the legacy default one, so `mnist/train_mlp.cu` now builds with `--default-stream per-thread` and gives cuBLAS the same stream. The graph gives exactly the same test loss as plain launches, which the program checks.

| Matmuls | Plain launches | CUDA graph |
|---|---|---|
| blocked | 85.0 ms per epoch | 84.0 ms |
| cuBLAS | 63.8 ms | 66.9 ms |

(epoch 10 of each run; the first epoch of a run with plain launches is up to 20% slower.)

The graph saves 1% with the blocked matmuls and costs 5% with cuBLAS. The CPU wasn't what the step waited for: it queues launches faster than the GPU runs them. Each part of a step timed alone on the GPU (µs, batch 64):

| Part | Blocked | cuBLAS |
|---|---|---|
| gather the batch | 3.7 | 3.6 |
| layer 1 forward | 18.2 | 17.4 |
| relu | 1.7 | 1.8 |
| layer 2 forward | 10.3 | 7.1 |
| loss (2 kernels) | 7.4 | 7.7 |
| zero the gradients (4 memsets) and loss backward | 11.4 | 11.3 |
| layer 2 backward and relu backward | 23.6 | 12.6 |
| layer 1 backward | 21.2 | 10.8 |
| SGD | 3.1 | 3.1 |
| sum | 100.8 | 75.3 |

The parts add up to a bit more than a real step (90 and 68 µs), since each was timed alone. A kernel that does almost nothing still takes 2 to 4 µs on the GPU itself: the relu on 8192 values takes 1.7, and the 4 memsets and one small kernel take 11.4. So at this size the step is set by how many kernels it has, which a graph doesn't change. Doing more in each kernel would: relu inside the first layer's matmul, the loss and its backward in one kernel, and gradients that the first write overwrites instead of adding to zeroed memory.

### MNIST: a fused training step

The breakdown above showed that at batch 64 the step is set by how many kernels it has, so `mnist/train_mlp.cu` now has a fused step with the blocked matmuls:

- The matmul's epilogue takes two more options. It can apply relu, so the first layer writes `h` directly with no `h_pre` and no relu kernel. It can also set a value to 0 wherever a mask is `<= 0`, which is relu's backward: relu's slope can be read from its output, since `h > 0` exactly where `h_pre > 0`.
- One kernel goes from the logits straight to `dlogits = (softmax - one_hot) / B`. Training doesn't look at the loss every step, so the per-row losses and their mean are skipped.
- Every gradient is written instead of added into memory zeroed first, so the 4 memsets go.

At batch 64 that's 14 GPU operations a step instead of 22, counting the memsets and the second kernel of each matmul that splits `K`. Each value is worked out the same way as before, so the program checks that the fused step gives exactly the same test loss as the unfused one. The first try didn't: 4 of the 640 values of `dlogits` in the first batch came out one bit apart, and 10 epochs later the test loss was 0.0789 instead of 0.0813. The compiler had fused the multiply in `p = exp(x - m) / d` with the subtraction of the one-hot in one kernel and not in the other, and a fused multiply-add rounds once instead of twice. Both kernels now round each step on its own with `__fmul_rn`, `__fsub_rn` and `__fadd_rn`, and the runs match to the bit.

| Matmuls | Plain launches | CUDA graph |
|---|---|---|
| blocked | 86.4 ms per epoch | 84.4 ms |
| blocked, fused step | 67.8 ms | 66.7 ms |
| cuBLAS | 64.6 ms | 66.2 ms |

(epoch 10 of each run.) The fused step is 22% faster and within 5% of cuBLAS with the unfused step, all with the kernels in this repo. Test accuracy after 10 epochs is 97.75%, the same as the unfused blocked runs.

### Training macrograd's char GPT

`gpt/train_gpt.cu` trains the LLaMA-style model from macrograd's `train_gpt.py` (`POSITIONS = "rope"`, `NORM = "rms"`, `MLP = "swiglu"`) on tiny shakespeare with the kernels here: embedding, rms norm, linear, rope, causal attention and its backward, the swiglu gate, cross entropy and AdamW with the cosine schedule. It's one layer, dim 32, 4 heads, batches of 8 windows of 16 characters, 16,907 weights. The backward is written out layer by layer. The residual adds are folded into the matmuls, which add into a copy of their input.

To start from the same weights and see the same batches as macrograd's run, the program has its own copy of Python's `random` module: the same Mersenne twister, seeded the same way, with the same formulas for `random()`, `uniform`, `gauss` and `randrange`. `./build/train_gpt --check` compares with `tests/gpt_macrograd.txt`, from `tests/make_gpt_fixture.py`:

- The first batch starts, training and val: the same.
- The starting weights, made in double as in macrograd: within 4.9e-15.
- The lr schedule at 7 steps: the same.
- The first step's gradients, in float: within 1.3e-7 of macrograd's for all 20 tensors (their size, and a fixed mix of all their values).
- The losses of the first 10 steps: within 3.2e-7.

The full 1500-step run on the GPU and macrograd's on the CPU print the same numbers, to the 3 decimals they print:

| Step | Train loss | Val loss (16 batches) |
|---|---|---|
| 100 | 2.746 | 2.564 |
| 500 | 2.316 | 2.285 |
| 1000 | 2.138 | 2.158 |
| 1500 | 2.053 | 2.109 |

A training step takes 1.69 ms on the GPU and 514 ms in macrograd, 304 times as long. At this size the GPU spends its time starting kernels. By my count from the code a step is about 335 GPU operations, and 256 of them are attention's matmuls, two for each of the 32 heads in the forward, and six in the backward, which runs the forward again. With `kernels/attention_small.cu` (next section), which does all heads in one launch, the step takes 0.383 ms and the run prints the same losses; `--naive-attention` goes back to the per-head matmuls, 1.663 ms in the same run. That's 1340 times faster than macrograd. All 9 deliberate bugs I put into copies of the program fail the check (either residual gradient missing, the key layer's gradient not reaching the norm before it, heads put together in the wrong order, no causal mask, a skipped rope backward, gradients not zeroed, `gauss` without its second value, the schedule one step off). The last of these got through at first: one step's shift changes the lr by about 1e-6 of itself in the first 10 steps, too little for the losses to show, so the check now compares the schedule itself.

### Attention for short sequences, all heads at once

`kernels/attention_small.cu` is attention and its backward for short sequences and small heads, with one block per head and the head's `q`, `k`, `v` (and in the backward `dO`, `P` and `dS`) in shared memory. The forward is one launch and the backward is one launch, for all heads. In the backward each thread first takes whole query rows (`P`, `dS` and `dq`), then, after the block has finished those, whole key rows (`dk` and `dv`, sums down a column of `dS` and `P`). No value is added to by two threads, so the backward gives the same bits every run. It needs everything for one head in 48 KB of shared memory: up to `T = 64` with `d = 16`.

- 10 shapes, causal and not, against the CPU versions in double: largest error 4.7e-7. They cover more rows than threads, more keys than queries, `d` different from `dv`, and a single value.
- Inputs are nan past their end, and `dq`, `dk` and `dv` hold a finite marker there that has to survive.

| Heads | T | d | Naive forward | Small forward | Naive backward | Small backward |
|---|---|---|---|---|---|---|
| 32 | 16 | 8 | 348.0 µs | 10.8 µs | 1311.8 µs | 34.7 µs |
| 256 | 16 | 8 | 2739.2 µs | 16.8 µs | 8719.6 µs | 34.2 µs |
| 32 | 64 | 8 | 402.5 µs | 62.4 µs | 1343.8 µs | 134.9 µs |
| 256 | 64 | 8 | 3756.3 µs | 336.2 µs | 12577.6 µs | 680.3 µs |
| 64 | 32 | 16 | 738.3 µs | 62.2 µs | 2753.4 µs | 129.9 µs |

(causal in every row.) The naive versions, from `attention.cu` and `attention_backward.cu`, launch two matmuls per head in the forward and six in the backward, so their time grows with the number of heads. Here 32 and 256 heads of 16 positions take about the same time, since 256 blocks still don't fill the GPU for long. In the char GPT this takes a training step from 1.663 to 0.383 ms.

All 9 deliberate bugs I put into copies of the file fail the test. One got through at first: a backward that loaded only part of `v` still passed, because the forward launched just before it had left the right values in the same spot of shared memory. The test now fills shared memory with nan before every launch.

### Grouped-query attention

With macrograd's `num_kv_heads`, several neighbouring query heads share one key and value head. `attention_small` and its backward take the number of query heads per key head as `group`. The forward still has one block per query head, and block `h` reads key head `h / group`. The backward has one block per key head, which takes its query heads one after another, so `dk` and `dv` are still never added to by two threads.

- 6 shapes with groups of 2, 3, 4 and 8, causal and not, against the CPU in double: largest error 3.9e-7. With `group = 1` the 10 shapes from before give 4.7e-7, as they did.
- `./build/train_gpt --kv-heads 2 --check` matches macrograd's model with `num_kv_heads=2` (`tests/gpt_2kvheads_macrograd.txt`): gradients within 1.2e-7, the first 10 losses within 2.2e-7, and the scores while writing with the cache within 5.6e-7. The four older checks still pass.
- All 26 deliberate bugs fail the tests, 13 in the kernel and 13 in `train_gpt`.

256 query heads, `d = 8`, causal:

| Key heads | T = 16 forward | T = 16 backward | T = 64 forward | T = 64 backward |
|---|---|---|---|---|
| 256 | 14.9 µs | 31.2 µs | 346.9 µs | 605.9 µs |
| 128 | 14.8 µs | 48.9 µs | 346.9 µs | 699.6 µs |
| 64 | 14.9 µs | 89.0 µs | 347.1 µs | 919.4 µs |
| 32 | 14.9 µs | 162.7 µs | 347.1 µs | 923.3 µs |

Fewer key heads mean fewer blocks in the backward, and with less than a few per SM the GPU isn't full, so it gets slower. The char GPT shows the same:

| Key heads | Weights | Val loss at 1500 | ms per step (graph) |
|---|---|---|---|
| 4 | 16,907 | 2.109 | 0.295 |
| 2 | 15,851 | 2.123 | 0.356 |
| 1 | 15,323 | 2.098 | 0.393 |

(one run each.) Part of that is the linears: q's is now wider than k's and v's, so it has its own launches and only those two share. What gets smaller is the cache for writing, by the number of query heads per key head. At 16 cached positions that saves no time: 300 characters take 23.9 ms with 2 key heads and 22.4 with 4.

Only `attention_small` takes `group`. For shapes that don't fit in its shared memory, `copy.cu`'s expand can write each key head out once per query head for the other attention kernels, which is what macrograd does.

### Sampling with top-k and top-p

`kernels/sample.cu` is macrograd's `sample`: one id per row of scores, drawn from `softmax(x / temperature)`, with `top_k` and `top_p`. macrograd sorts each row to find what to keep. Here every id gets a 64-bit key, its score in the high half and the flipped id in the low half, so what's kept is always "every key >= t". The kernel finds `t` one bit at a time from the top, counting the keys (`top_k`) or adding up their probabilities (`top_p`) in each of 64 passes over the row. It's one launch with one block per row, and the probabilities are doubles, as in macrograd.

- 1020 picks from macrograd for the same scores and uniform numbers (50 cases: 5 temperatures, ties, `-0`, `-inf`, uniform numbers right on a border): all the same.
- 6144 picks at `V` from 1 to 50257 against a CPU version that sorts: all the same.
- 2^20 draws from one row: each id's count is within 0.9 standard deviations of its probability.
- All 23 deliberate bugs in the kernel fail the test.

One kind of case can differ from macrograd: when the kept probabilities add up to exactly `top_p`, rounding decides if one more id is kept. With ten tied scores and `top_p` 0.8, macrograd keeps nine, since eight times 0.1 adds up to 0.7999999999999999 there, and the kernel keeps eight. The fixture leaves that out.

| Rows | V | Plain | top_k 40 | top_p 0.9 | Both |
|---|---|---|---|---|---|
| 1 | 65 | 0.014 ms | 0.100 ms | 0.111 ms | 0.197 ms |
| 1 | 50257 | 0.27 ms | 2.1 ms | 4.4 ms | 5.9 ms |
| 64 | 50257 | 2.8 ms | 15.9 ms | 31.6 ms | 33.9 ms |

`./build/train_gpt --top-k 5` or `--top-p 0.9` writes with them. It uses `cpu_sample` from the same file: the scores of one row of 65 come back to the CPU anyway, and a launch would take longer than the draw. Without the options it writes the same 300 characters as before. With `--top-k 1` it gets stuck on "the the the".

### Char GPT: a CUDA graph for the step

With attention in one launch, a `train_gpt` step is about 80 GPU operations in under half a millisecond, so the CPU's few microseconds per launch start to matter. The trainer now records steps 2 to 1500 as a CUDA graph, as `mnist/train_mlp.cu` does. A graph replays the same arguments every time, so the step number lives on the GPU. A kernel copies that step's batch into fixed buffers, the AdamW update reads its constants from a table of all 1500 steps, and a one-thread kernel saves the loss and moves the step on. It builds with `--default-stream per-thread`.

`./build/train_gpt` trains twice, with plain launches and with the graph, and checks that all 1500 losses come out the same to the bit:

| | ms per step | Val loss at 1500 |
|---|---|---|
| plain launches | 0.433 | 2.109 |
| CUDA graph | 0.366 | 2.109 |

(plain launches took 0.383 to 0.433 ms in different runs; the graph took 0.366 both times.) The graph saves about 15%. Its losses weren't the same to the bit at first. The AdamW update in the graph runs in its own kernel, and the compiler fused a multiply and an add into one fma there but not in `optim.cu`'s kernel, the same thing that happened in the fused MNIST step. `adamw_one` in `optim.cu` now rounds each multiply and add on its own with the `_rn` intrinsics, and both kernels call it.

### Char GPT: where a step's time goes

`./build/train_gpt --breakdown` records a CUDA event at the start of each part of a step, with plain launches, and adds up the time to the next event over 200 steps (after 10 to warm up). Parts with the same name add up together, forward and backward:

| Part (forward and backward) | µs per step | Share |
|---|---|---|
| q, k, v linear | 119.6 | 23% |
| gate and up linear | 86.1 | 16% |
| attention | 53.6 | 10% |
| down linear and residual | 49.9 | 9% |
| head linear | 45.8 | 9% |
| out linear and residual | 45.4 | 9% |
| rms norm (3 of them) | 41.2 | 8% |
| embedding | 31.0 | 6% |
| heads apart and together, rope | 27.7 | 5% |
| cross entropy | 13.3 | 2% |
| swiglu gate | 7.4 | 1% |
| zero the gradients | 5.4 | 1% |
| adamw | 4.1 | 1% |
| sum | 530.5 | |

A step without the events took 491.9 µs in the same run (a second run: 472.7 summed, 443.8 without events). The five linear layers are 65% of the step. Each is a matmul of 128 rows by 32 to 96 columns, a few hundred thousand multiply-adds, which the GPU does in far less time than it takes to start a kernel. Each layer is one launch forward and four backward: `dx`, `dW` split along its 128 rows into 4 parts and the add of the parts, and the column sum for `db`. So the time goes on the number of launches, and the next step would be fewer of them: one linear layer for `q`, `k` and `v` together (a 32 x 96 weight) and one for gate and up, or `dW` and `db` from one kernel. The embedding's backward is the sorted one from `embedding.cu`, five launches for 128 ids, where the atomic one is one launch.

### Gradient clipping

`kernels/clip_grad_norm.cu` is macrograd's `clip_grad_norm`: all gradients as one vector, and if its length is over `max_norm`, every value is scaled by `max_norm / |g|`. It's three launches with no wait for the CPU, so it can go in a CUDA graph. First 224 blocks each add up the squares of a fixed stretch, then one block adds those in a fixed order and writes `|g|` and the scale, then every value is multiplied by the scale (with a scale of 1 the threads return without writing). The stretches and the order don't change, so neither does the answer. The squares are added in double, which leaves only the rounding of `|g|` and the scale to float.

- Against macrograd, clipped and not: within 8.0e-8.
- 8 sizes from 1 to 2^24 + 3, with values from 1e-12 to 3000, clipped and not, against the CPU in double: `|g|` and every value within 4.5e-8 of their size. The test holds them to 1.5e-7, which is what float rounding leaves. With nothing to clip, the values come back untouched to the bit.
- The same bits on every run.

On 2^24 values, clipping takes 0.629 ms (320 GB/s at 12 bytes a value: `g` read twice and written once), and finding that nothing needs clipping takes 0.243 ms (277 GB/s at 4 bytes).

All 9 deliberate bugs I put into copies of the file fail the test. One got through at first: adding the squares in float only moved `|g|` by about 1e-7, inside the first tolerance of 1e-6, so the tolerance is now the 1.5e-7 that rounding allows. The first timing was wrong too: after the first call the gradients were already short enough, so the timed calls didn't clip. Now each call halves the norm.

### Char GPT: macrograd's default model too

`./build/train_gpt --defaults` trains `train_gpt.py`'s default model instead of the LLaMA-style one: a learned position embedding added to the input, layer norm (`kernels/layer_norm.cu`), and a gelu MLP 4 times as wide as the model (`gelu` from `kernels/elementwise.cu`), 17,505 weights. The positions' backward adds each position's gradient over the batch in a fixed order. `tests/make_gpt_fixture.py --defaults` writes `tests/gpt_defaults_macrograd.txt` for `--check`:

- batches, starting weights (within 2.9e-15), lr schedule: the same as macrograd's.
- The first step's gradients, all 22 tensors: within 3.5e-5, and within 5e-8 for all but one. The odd one is the key bias. Its gradient is exactly 0 in this model: the same bias on every key moves a whole row of scores together, and softmax ignores that. macrograd gets 5e-19 of rounding and the GPU 3.5e-10, so the check compares gradients to at least 1e-5 of size. With rope each key is turned by its position, so in the LLaMA-style model the bias does get a gradient.
- The losses of the first 10 steps: within 1.0e-6.

The full run prints the same numbers as macrograd's, to the 3 decimals they print, at all 15 points:

| Step | Train loss | Val loss (16 batches) |
|---|---|---|
| 100 | 2.959 | 2.655 |
| 500 | 2.400 | 2.384 |
| 1000 | 2.249 | 2.234 |
| 1500 | 2.152 | 2.184 |

A step takes 0.392 ms with plain launches and 0.331 ms with the graph (the graph's 1500 losses match plain launches to the bit), against 521 ms in macrograd. All 7 deliberate bugs I put into the new parts fail the check: no positions, the positions' gradient from one example only, gelu's slope taken at its output, gamma used as beta, the MLP's residual gradient missing, rope applied anyway, and the wrong inner size in the MLP's second matmul.

### Char GPT: writing text

After training, `./build/train_gpt` writes 300 characters after `ROMEO:`, as `train_gpt.py` does, temperature 0.8. The model reads the last 16 characters (fewer at first) on the GPU. The window goes in the first row of a normal batch at positions 0 to L-1, and attention is causal, so whatever follows it in the row doesn't change the scores at its last position. The draw is macrograd's `sample`, done on the CPU in double: the 65 probabilities laid end to end and the one a uniform number lands in. The uniform numbers come from the program's copy of Python's `random`, carried on from where making the weights left it, which is where `train_gpt.py`'s draws come from too.

For both models the 300 characters are the same as the ones macrograd's run wrote, every one of them. The LLaMA-style model:

```text
ROMEO:
As hat ot so of han the
The in thing the cond no abe cake your en the faried wers with a ofess to him larrentives thour whonce
lones prind him
he stake ning wowhid,
Eret shour not mither man; bhuch of Heal! upect louth our it theeat's and with not liven to com ther
In welt ifd, prit woull the lord e
```

The GPU's weights are floats and macrograd's doubles, so after 1500 steps the probabilities differ a little, and a draw that lands right on a boundary between two characters could go the other way and change the rest of the text. In these 600 draws none did. Writing takes 39.0 ms (LLaMA-style) and 35.6 ms (defaults) for 300 characters, about 0.12 ms each, mostly waiting for each character's scores to come back to the CPU. macrograd's readme gives 0.9 s with its cache and 10.6 s without.

### Char GPT: more layers and a bigger model

`--layers n` stacks `n` blocks, and the sizes can be set when building, `-DGPT_T=64 -DGPT_D=128 -DGPT_H=8 -DGPT_B=32`. With more than one layer the blocks' weights are named `0.wq`, `1.wq` and so on, in the order macrograd makes them. `tests/make_gpt_fixture.py --layers 2` writes a fixture for 2 LLaMA-style blocks, and `./build/train_gpt --layers 2 --check` passes it: gradients within 1.7e-7 for all 36 tensors, the first 10 losses within 3.1e-7. The one-layer and default-model checks still pass, and all 3 deliberate bugs I put into the layer plumbing fail the 2-layer check (every block reading the embedding, every block's backward starting from the top, and only the last block's backward).

| Model | Weights | Val loss at 1500 | ms per step | Total |
|---|---|---|---|---|
| 1 layer, dim 32, T 16, batch 8 | 16,907 | 2.109 | 0.366 | 0.55 s |
| 2 layers, same sizes | 29,557 | 2.075 | 0.670 | 1.0 s |
| 4 layers, dim 128, 8 heads, T 64, batch 32 | 809,065 | 1.707 | 15.56 | 23 s |

(LLaMA-style, lr 0.01, 1500 steps, the 16 val batches each run draws for its own sizes.) The big model's loss isn't comparable with the others': it sees 4 times as many characters per window and 16 times as many per step. One training step of the same model in macrograd took 355.5 s on a laptop CPU, so its 1500 steps would take about 6 days. On the GPU it's 23 s, and the graph doesn't help there: 15.56 ms with plain launches, 15.57 with the graph, since each launch now has real work to do. Its text after `ROMEO:` is starting to look like the plays:

```text
ROMEO:
And better before the fears Buckinghamen to
have fill think this the quick and the hand,
That your not can slanding, but it not not.

Second Renale her, and shame to be so?

CORIOLANUS:
Though a from this suite beauted in him.
```

Writing it took 1.48 s for 300 characters, since each character runs a whole batch of 32 windows of 64 to use one.

### Char GPT: q, k and v in one launch

The breakdown showed the step's time going on launches of tiny linear layers. `q`, `k` and `v` read the same input, as do gate and up, so `kernels/linear.cu` now has `linear_forward_many` and `linear_backward_many` for several linears with one input. The matmul kernel takes a batch: block `z` works on matmul `z / splits`, part `z % splits` of `K`, and each matmul's A, B, C and bias are a fixed step from the one before. The model already lays its weights out that way: `wq bq wk bk wv bv` follow each other in the weight buffer, so the next layer's weight and bias are both `D * D + D` floats on, and the same holds in the gradients. The activations `q`, `k`, `v` (and the gate and up outputs) are now allocated next to each other. `dx` gets all three products: each goes to its own slice, then the kernel that adds split parts adds them into `dx` in order, as three launches adding into `dx` one after another would. `dW` and `db` are batched the same way.

Each matmul in a batch gets the tile size and `K` split it would get alone, so every value is computed exactly as before and only the launches change. `q`, `k`, `v` go from 15 launches to 6, and gate and up from 12 to 6.

- `./build/linear` runs 2 and 3 linears on 8 shapes with all three layouts (fixed, auto, split), with gaps between the layers, against the same linears one at a time. All outputs, the gaps and the floats past the end are the same to the bit.
- `./build/train_gpt --check` runs a second copy of the model with `--separate-linears` alongside: the gradients and losses of all 10 steps are the same to the bit, for the LLaMA-style, default and 2-layer models. The macrograd checks pass as before. The full runs print the same 15 lines, and the graph's losses match plain launches to the bit. Both models write the same 300 characters as before.

| Linears | One at a time, forward | Batched | One at a time, backward | Batched |
|---|---|---|---|---|
| q, k, v: 3 of 128 x 32 -> 32 | 0.0283 ms | 0.0095 | 0.0662 | 0.0207 |
| gate, up: 2 of 128 x 32 -> 85 | 0.0212 | 0.0107 | 0.0463 | 0.0235 |
| 3 of 2048 x 128 -> 128 | 0.1907 | 0.1357 | 0.3853 | 0.2954 |
| 2 of 2048 x 128 -> 341 | 0.2559 | 0.2259 | 0.7125 | 0.5553 |

| ms per training step | One at a time, graph | Batched, graph | One at a time, plain | Batched, plain |
|---|---|---|---|---|
| LLaMA-style | 0.392 | 0.298 | 0.410 | 0.314 to 0.354 |
| defaults | 0.356 | 0.294 | 0.372 | 0.307 |
| 4 layers, dim 128, T 64, batch 32 | 18.50 | 17.13 | 18.49 | 17.06 |

(two runs of each small model, the same within 0.005 ms except where a range is given; one run of the big one.) The LLaMA-style step is 24% faster and the default one 17%, with fewer layers batched. In `--breakdown`, `q, k, v linear` drops from 100.9 to 38.5 µs per step and `gate and up linear` from 72.3 to 39.6. The first `--breakdown` after the GPU has been idle comes out slow, 394 µs for a whole step against 308 once warm, so the numbers here are from runs after a training run. The big model gains 8%: its matmuls are big enough that the launches matter less.

18 of the 19 deliberate bugs I put into copies of `linear.cu` and `train_gpt.cu` fail the tests. In `linear.cu`: the step left off A, B, C, the bias, or `dy` in the column sums, the column sums done for the first layer only, the split count worked out without the batch, the parts added in the wrong order, what `C` held added twice, a sum written straight to `C`, and only the first output finished. In `train_gpt.cu`: two of the three layers forward or backward, the wrong weight step, the wrong step between gate's and up's outputs, all three backwards reading `dq`, gate and up giving nothing to `dx`, and `up` allocated apart from `gate`. The one that gets through sizes the split parts buffer for one matmul instead of the batch. The buffer only grows, and the test's earlier shapes had already made it big enough, so the writes past the size asked for landed in memory the buffer owned.

### Char GPT: writing with one sequence

Writing text used to put the window in the first row of a whole training batch and run all of it, to read one row of scores. `forward` now takes how many sequences to run, and writing runs one: the first `T` rows, with every kernel given that many rows, heads or values. Nothing in the forward pass mixes sequences, so the rows that run come out as they would in the batch. Training, the val loss, the check's steps and `--breakdown` still run all `B`. The step from the `q` output to `k` and `v` (and from gate to up) stays the gap between their buffers, `N * D`, however many rows run.

- `./build/train_gpt --check` now also runs each of the 8 sequences of the last check batch on its own and compares its scores with the same rows of the whole batch. For the LLaMA-style, default and 2-layer models, with `--naive-attention` and with `--separate-linears`, they are the same to the bit. The macrograd checks pass as before.
- Full runs print the same 15 lines as before and write the same 300 characters, for the LLaMA-style, default, 2-layer and big models.

| Writing 300 characters | Whole batch | One sequence |
|---|---|---|
| LLaMA-style | 30.0 ms | 27.6 to 27.7 ms |
| defaults | 29.6 to 29.9 | 27.1 to 27.3 |
| 2 layers | 51.9 to 52.2 | 47.2 |
| 4 layers, dim 128, T 64, batch 32 | 1600 | 247 |

(two runs of each small model and one of the big one, master against this branch.) The small models gain 8 to 10%: a batch of 8 windows of 16 is little work, and most of each character's 0.09 ms is launches and waiting for its scores to come back to the CPU. The big model writes 6.5 times faster, since each character now runs one window of 64 instead of 32.

All 9 deliberate bugs I put into copies of `train_gpt.cu` fail the check: the step between the `q`, `k`, `v` outputs or between gate's and up's taken from the rows that run, the heads merged for `seqs` rows instead of `seqs * T`, attention run for `seqs` heads instead of `seqs * H`, rope on one head's worth of rows, the swiglu gate over `D` columns instead of `F`, and the norm, the residual copy or the head linear done for `T` rows only. The first two are caught only by the new comparison: with the whole batch, the rows that run fill the buffers, so the two steps are the same.

### Char GPT: writing with cached keys and values

Writing with one sequence still ran a whole window of `T` rows for every character. For the rope models, macrograd's `generate` reads the prompt once, then runs only the newest character, with each block's keys and values kept from before and cut to the last `T - 1` positions. The LLaMA-style model here now does the same. Each block keeps every position's keys (after rope) and values. A new character goes through the model as one row at its own position, rope turns its query and key from a longer table, and `attend_cached`, one block per head, scores the query against the cached keys of the last `T` positions, its own included, in the same order of arithmetic as a row of `attention_small`. The default model has learned positions for 0 to 15 only, so it reads the window again for each character, as macrograd's does.

With one layer the cache gives the same scores as reading the window again, since with rope a score depends only on how far apart two positions are. With more layers it doesn't: a later layer's cached key for a character was made when that character's window reached further back. macrograd's `generate` says the same. So the 2-layer and big models now write different text, the text macrograd's `generate` would write for them.

- `tests/make_gpt_fixture.py` now also feeds macrograd's model, after the 10 check steps, the start of the val text the way `generate` reads it: a prompt of 7 characters, then one at a time. It saves the size and mix of the scores after each of the 40 steps; the window starts sliding after 9. `./build/train_gpt --check` feeds the same characters through its own writing path. The largest relative difference is 7.7e-7 for the LLaMA-style model, 2.0e-6 for the default one and 7.2e-7 for 2 layers, and the same with `--naive-attention` and `--separate-linears`. The other checks pass as before.
- Full runs print the same 15 lines as before. The LLaMA-style and default models write the same 300 characters as before, which are macrograd's. The 2-layer model's text stays the same for 16 characters and the big model's for 76, until a while after the window starts sliding (after 9 and 57), and then goes its own way.

| Writing 300 characters | Window | Cache |
|---|---|---|
| LLaMA-style | 28.7 ms | 22.0 ms |
| defaults (no cache) | 27.7 to 28.0 | 28.0 |
| 2 layers | 47.6 to 47.7 | 35.8 to 35.9 |
| 4 layers, dim 128, T 64, batch 32 | 250 | 84 |

(two runs of each small model and one of the big one, master against this branch.) The big model writes 3 times faster, 0.28 ms per character against 0.83. The small ones gain less: there a character's time is mostly launches and the wait for its scores, and a cached step has about as many launches as reading the window. The big model's text now:

```text
ROMEO:
And better before the fears Buckinghamen to
have fill think this the quick all the hame,
That your of that some them; the son?

KING EDWARD IV:
AgaL, when such will a gate thee,
Say unto there death, thou still be wonds!

ESCALUS:
Do what I knows the need here a very mease threoful at be any do a wo
```

All 11 deliberate bugs I put into copies of `train_gpt.cu` fail the check: the window one position narrower or wider, the key turned by its place in the window instead of its position, the query turned as if at position 0, the values cached from the keys, the prompt's last position left out of the cache, the query not seeing its own key, no `1 / sqrt(d)` scale, every position one too far along, the cached keys' rows a window apart instead of the cache's length, and the LLaMA-style model reading the window again. The last one passes the 1-layer check, where the two are the same computation, and fails the 2-layer one.

## References

- [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM), Simon Boehm
- [Optimizing Parallel Reduction in CUDA](https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf), NVIDIA
- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867), Milakov and Gimelshein
- [llm.c](https://github.com/karpathy/llm.c), GPT-2 training in plain C and CUDA
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
