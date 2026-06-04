#include "convolution_tiled_2D_const_mem_kernel.cu"
#include "convolution_2D_basic_kernel.cu"
#include "convolution_2D_const_mem_kernel.cu"
#include "convolution_cached_tiled_2D_const_mem_kernel.cu"
#include <stdio.h>

void generate_image(float *img, int height, int width) {
    srand(time(NULL));
    for (int i = 0 ; i < height; i++) {
        for (int j = 0; j < width; j++) {
            img[i*width + j] = rand() / 10000000.0;
        }
    }
}

bool areEqual(float a, float b) {
  float diff = fabsf(a - b);
  float tolerance = (1 / 100.0f) * fmax(fabsf(a), fabsf(b)) + 0.01;

  return diff <= tolerance;
}

bool compare_image(float *A, float *B, int height, int width) {
    for (int i = 0; i < height * width; i++) {
        if (!areEqual(A[i], B[i])) {
            printf("%f, %f\n\n", A[i], B[i]);
            return false;
        }
    }
    return true;
}


int main(int argc, char** argv) {
    int height = 16;
    int width = 16;
    if (argc > 1) {
        height = atoi(argv[1]);
        width = atoi(argv[2]);
    }

    //to load GPU results back to CPU
    float *img_basic = (float*)malloc(height*width*sizeof(float));
    float *img_const_mem = (float*)malloc(height*width*sizeof(float));
    float *img_tiled_mem = (float*)malloc(height*width*sizeof(float));
    float *img_cached_tiled = (float*)malloc(height*width*sizeof(float));

    //malloc CPU image and filter
    float *img = (float*)malloc(height*width*sizeof(float));
    int filter_dim = 2*FILTER_RADIUS+1;
    float *filter = (float*)malloc(filter_dim*filter_dim*sizeof(float));

    //generate image
    generate_image(img, height, width);

    //generate filter
    generate_image(filter, filter_dim, filter_dim);
    
    //load image to GPU mem
    float *img_d;
    cudaMalloc((void **)&img_d, height*width*sizeof(float));
    cudaMemcpy(img_d, img, height*width*sizeof(float), cudaMemcpyHostToDevice);

    //load filter to constant mem
    cudaMemcpyToSymbol(F_c, filter, filter_dim*filter_dim*sizeof(float));

    //load filter to GPU
    float *F_d;
    cudaMalloc((void**)&F_d, filter_dim*filter_dim*sizeof(float));
    cudaMemcpy(F_d, filter, filter_dim*filter_dim*sizeof(float), cudaMemcpyHostToDevice);

    //malloc output img on GPU
    float *P_d;
    cudaMalloc((void**)&P_d, height*width*sizeof(float));

    //call conv basic kernel
    dim3 bd(TILE_DIM, TILE_DIM);
    //grid dim will be ceil(n/tile_dim), ceil(n/tile_dim)
    dim3 gd((width + TILE_DIM - 1)/TILE_DIM, (height + TILE_DIM - 1)/TILE_DIM);
    convolution_2D_basic_kernel<<<gd, bd>>>(img_d, F_d, P_d, FILTER_RADIUS, height, width);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("CUDA Error @basic_kernel: %s\n", cudaGetErrorString(error));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(img_basic, P_d, height*width*sizeof(float), cudaMemcpyDeviceToHost);

    //call conv const mem kernel
    convolution_2D_const_mem_kernel<<<gd, bd>>>(img_d, P_d, FILTER_RADIUS, height, width);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("CUDA Error @const_mem_kernel %s\n", cudaGetErrorString(error));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(img_const_mem, P_d, height*width*sizeof(float), cudaMemcpyDeviceToHost);

    //call conv tiled mem kernel
    dim3 bd1(IN_TILE_DIM, IN_TILE_DIM);
    dim3 gd1((width + IN_TILE_DIM - 1)/IN_TILE_DIM, (height + IN_TILE_DIM - 1)/IN_TILE_DIM);
    convolution_tiled_2D_const_mem_kernel<<<gd1, bd1>>>(img_d, P_d, height, width);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("CUDA Error @tiled_kernel %s\n", cudaGetErrorString(error));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(img_tiled_mem, P_d, height*width*sizeof(float), cudaMemcpyDeviceToHost);

    //call conv cached tiled mem kernel
    convolution_cached_tiled_2D_const_mem_kernel<<<gd, bd>>>(img_d, P_d, height, width);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("CUDA Error @cached_tiled_kernel %s\n", cudaGetErrorString(error));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(img_cached_tiled, P_d, height*width*sizeof(float), cudaMemcpyDeviceToHost);

    //compare with result with basic
    if (!compare_image(img_basic, img_tiled_mem, height, width)) {
        printf("results mismatched from tiled_mem.\n");
    }
    if (!compare_image(img_basic, img_cached_tiled, height, width)) {
        printf("results mismatched from cached_tiled.\n");
    }
    if (!compare_image(img_basic, img_const_mem, height, width)) {
        printf("results mismatched from const_mem.\n");
    }

    //free CPU mem
    free(img);
    free(filter);
    free(img_basic);
    free(img_tiled_mem);
    free(img_cached_tiled);
    free(img_const_mem);
    //free GPU mem
    cudaFree(img_d);
    cudaFree(F_d);
    cudaFree(P_d);
}