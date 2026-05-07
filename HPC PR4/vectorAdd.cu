#include <iostream>
#include <cuda_runtime.h>
#include <chrono>

#define N 16  // Number of elements

// GPU kernel for element-wise addition
__global__ void vectorAdd(int *A, int *B, int *C, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

int main() {
    int h_A[N] = {383, 777, 793, 386, 649, 362, 690, 763, 540, 172, 211, 567, 782, 862, 67, 929};
    int h_B[N] = {886, 915, 335, 492, 421, 27, 59, 926, 426, 736, 368, 429, 530, 123, 135, 802};
    int h_C_cpu[N], h_C_gpu[N];

    // ----- CPU computation -----
    for (int i = 0; i < N; i++) {
        h_C_cpu[i] = h_A[i] + h_B[i];
    }

    // ----- GPU computation -----
    int *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, N * sizeof(int));
    cudaMalloc(&d_B, N * sizeof(int));
    cudaMalloc(&d_C, N * sizeof(int));

    cudaMemcpy(d_A, h_A, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, N * sizeof(int), cudaMemcpyHostToDevice);

    auto start = std::chrono::high_resolution_clock::now();

    vectorAdd<<<1, N>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    cudaMemcpy(h_C_gpu, d_C, N * sizeof(int), cudaMemcpyDeviceToHost);

    // ----- Compare results -----
    int error = 0;
    for (int i = 0; i < N; i++) {
        if (h_C_cpu[i] != h_C_gpu[i]) error++;
    }

    // ----- Print results -----
    std::cout << "Given array A is =>\n";
    for (int i = 0; i < N; i++) std::cout << h_A[i] << (i < N-1 ? ", " : "\n");

    std::cout << "\nGiven array B is =>\n";
    for (int i = 0; i < N; i++) std::cout << h_B[i] << (i < N-1 ? ", " : "\n");

    std::cout << "\nCPU sum is =>\n";
    for (int i = 0; i < N; i++) std::cout << h_C_cpu[i] << (i < N-1 ? ", " : "\n");

    std::cout << "\nGPU sum is =>\n";
    for (int i = 0; i < N; i++) std::cout << h_C_gpu[i] << (i < N-1 ? ", " : "\n");

    std::cout << "\nError : " << error << std::endl;
    std::cout << "Time Elapsed: " << elapsed.count() << std::endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}



