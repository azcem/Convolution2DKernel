__global__ void convolution_2D_basic_kernel(float *N, float *F, float *P, int r, int height, int width) {
    int outCol = blockIdx.x * blockDim.x + threadIdx.x;
    int outRow = blockIdx.y * blockDim.y + threadIdx.y;
    if (outCol >= width || outRow >= height) {
        return;
    }
    float pValue = 0.0f;
    for (int fRow = 0; fRow < 2*r+1; ++fRow) {
        for (int fCol = 0; fCol < 2*r+1; ++fCol) {
            int inRow = outRow - r + fRow;
            int inCol = outCol - r + fCol;
            if (inRow >= 0 && inRow < height && inCol >= 0 && inCol < width) {
                pValue += F[fRow*(2*r+1) + fCol] * N[inRow*width + inCol];
            }
        }
    }
    P[outRow*width + outCol] = pValue;
}