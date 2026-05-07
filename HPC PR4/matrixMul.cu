#include <iostream>
#include <cuda_runtime.h>
#include <chrono>

#define ROWS 10
#define COLS 10
#define SIZE (ROWS * COLS)

// GPU kernel for element-wise multiplication
__global__ void matrixMultiply(int *A, int *B, int *C, int rows, int cols) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < rows * cols) {
        C[i] = A[i] * B[i];
    }
}

int main() {
    int h_A[SIZE] = {
        3,7,3,6,9,2,0,3,0,2,
        1,7,2,2,7,9,2,9,3,1,
        9,1,4,8,5,3,1,6,2,6,
        5,4,6,6,3,4,2,4,4,3,
        7,6,8,3,4,2,6,9,6,4,
        5,4,7,7,7,2,1,6,5,4,
        0,1,7,1,9,7,7,6,6,9,
        8,2,3,0,8,0,6,8,6,1,
        9,4,1,3,4,4,7,3,7,9,
        2,7,5,4,8,9,5,8,3,8
    };

    int h_B[SIZE] = {
        6,5,5,2,1,7,9,6,6,6,
        8,9,0,3,5,2,8,7,6,2,
        3,9,7,4,0,6,0,3,0,1,
        5,7,5,9,7,5,5,7,4,0,
        8,8,4,1,9,0,8,2,6,9,
        0,8,1,2,2,6,0,1,9,9,
        9,7,1,5,7,6,3,5,3,4,
        1,9,9,8,5,9,3,5,1,5,
        8,8,0,0,4,4,6,1,5,6,
        1,8,7,1,5,7,3,8,1,9
    };

    int h_C_cpu[SIZE];
    int h_C_gpu[SIZE];

    // ----- CPU computation -----
    for (int i = 0; i < SIZE; i++) {
        h_C_cpu[i] = h_A[i] * h_B[i];
    }

    // ----- GPU computation -----
    int *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, SIZE * sizeof(int));
    cudaMalloc(&d_B, SIZE * sizeof(int));
    cudaMalloc(&d_C, SIZE * sizeof(int));

    cudaMemcpy(d_A, h_A, SIZE * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, SIZE * sizeof(int), cudaMemcpyHostToDevice);

    auto start = std::chrono::high_resolution_clock::now();

    matrixMultiply<<<1, SIZE>>>(d_A, d_B, d_C, ROWS, COLS);
    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    cudaMemcpy(h_C_gpu, d_C, SIZE * sizeof(int), cudaMemcpyDeviceToHost);

    // ----- Compare results -----
    int error = 0;
    for (int i = 0; i < SIZE; i++) {
        if (h_C_cpu[i] != h_C_gpu[i]) error++;
    }

    // ----- Print results -----
    std::cout << "Given matrix A is =>\n";
    for (int i = 0; i < SIZE; i++) {
        std::cout << h_A[i] << " ";
        if ((i+1) % COLS == 0) std::cout << "\n";
    }

    std::cout << "\nGiven matrix B is =>\n";
    for (int i = 0; i < SIZE; i++) {
        std::cout << h_B[i] << " ";
        if ((i+1) % COLS == 0) std::cout << "\n";
    }

    std::cout << "\nCPU product is =>\n";
    for (int i = 0; i < SIZE; i++) {
        std::cout << h_C_cpu[i] << " ";
        if ((i+1) % COLS == 0) std::cout << "\n";
    }

    std::cout << "\nGPU product is =>\n";
    for (int i = 0; i < SIZE; i++) {
        std::cout << h_C_gpu[i] << " ";
        if ((i+1) % COLS == 0) std::cout << "\n";
    }

    std::cout << "\nError : " << error << std::endl;
    std::cout << "Time Elapsed: " << elapsed.count() << std::endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
