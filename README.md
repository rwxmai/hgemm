# hgemm

does `cp.async` actually help if you [wait for it immediately](async_wait.cu)?

i kept the [WMMA loop](common.cuh) the same as the [baseline](baseline.cu). [double_buffer.cu](double_buffer.cu) starts copying the next tile while it multiplies the current one (48 KiB of shared memory per block instead of 24).

```sh
./bench.sh 4096
```

CUDA 12+, sm_80 or newer. square matrices only, n has to be a multiple of 128 (128 to 16384). FP16 in, FP32 out.

checks every element against cuBLAS and reports the median of 7 batches of 10 runs.
