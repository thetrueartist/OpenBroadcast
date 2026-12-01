// Source of selftest_sm86.cubin (written for this project; built with NVIDIA's public
// nvrtc and ptxas 12.6 for sm_86). amd_validation.py translates it before the GPU runs.
extern "C" __global__ void ka(const int *x, int *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (x[i] ^ 0x5a5a) * 3 + i;
}
extern "C" __global__ void kb(const int *x, int *y, int n) {
    extern __shared__ int s[];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    s[t] = x[i] >> 2;
    __syncthreads();
    y[i] = s[(t + 5) % blockDim.x] - s[t];
}
