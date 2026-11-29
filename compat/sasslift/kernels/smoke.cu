// Self-authored test kernel. Exercises integer address arithmetic, fp32 FFMA and a
// predicated branch -- the core of the Ampere subset.
extern "C" __global__ void smoke(const float *a, const float *b, float *out, int n, float k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = a[i] * k + b[i];
        out[i] = v;
    }
}
