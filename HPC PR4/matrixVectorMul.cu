#include <iostream>
#include <cuda_runtime.h>
#include <chrono>

#define ROWS 10
#define COLS 10

// GPU kernel for matrix-vector multiplication
__global__ void matVecMultiply(int *matrix, int *vector, int *result, int rows, int cols) {
    int row = threadIdx.x + blockIdx.x * blockDim.x;
    if (row < rows) {
        int sum = 0;
        for (int j = 0; j < cols; j++) {
            sum += matrix[row * cols + j] * vector[j];
        }
        result[row] = sum;
    }
}

int main() {
    int h_matrix[ROWS * COLS] = {
        3, 6, 7, 5, 3, 5, 6, 2, 9, 1,
        7, 0, 9, 3, 6, 0, 6, 2, 6, 1,
        7, 9, 2, 0, 2, 3, 7, 5, 9, 2,
        8, 9, 7, 3, 6, 1, 2, 9, 3, 1,
        4, 7, 8, 4, 5, 0, 3, 6, 1, 0,
        3, 2, 0, 6, 1, 5, 5, 4, 7, 6,
        6, 9, 3, 7, 4, 5, 2, 5, 4, 7,
        4, 3, 0, 7, 8, 6, 8, 8, 4, 3,
        4, 9, 2, 0, 6, 8, 9, 2, 6, 6,
        9, 5, 0, 4, 8, 7, 1, 7, 2, 7
    };

    int h_vector[COLS] = {2, 8, 2, 9, 6, 5, 4, 1, 4, 2};

    int h_result_cpu[ROWS];
    int h_result_gpu[ROWS];

    // ----- CPU computation -----
    for (int i = 0; i < ROWS; i++) {
        int sum = 0;
        for (int j = 0; j < COLS; j++) {
            sum += h_matrix[i * COLS + j] * h_vector[j];
        }
        h_result_cpu[i] = sum;
    }

    // ----- GPU computation -----
    int *d_matrix, *d_vector, *d_result;
    cudaMalloc(&d_matrix, ROWS * COLS * sizeof(int));
    cudaMalloc(&d_vector, COLS * sizeof(int));
    cudaMalloc(&d_result, ROWS * sizeof(int));

    cudaMemcpy(d_matrix, h_matrix, ROWS * COLS * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vector, h_vector, COLS * sizeof(int), cudaMemcpyHostToDevice);

    auto start = std::chrono::high_resolution_clock::now();

    matVecMultiply<<<1, ROWS>>>(d_matrix, d_vector, d_result, ROWS, COLS);
    cudaDeviceSynchronize();

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    cudaMemcpy(h_result_gpu, d_result, ROWS * sizeof(int), cudaMemcpyDeviceToHost);

    // ----- Compare results -----
    int error = 0;
    for (int i = 0; i < ROWS; i++) {
        if (h_result_cpu[i] != h_result_gpu[i]) error++;
    }

    // ----- Print results -----
    std::cout << "Given matrix is =>\n";
    for (int i = 0; i < ROWS * COLS; i++) {
        std::cout << h_matrix[i] << " ";
        if ((i + 1) % COLS == 0) std::cout << "\n";
    }

    std::cout << "\nGiven vector is =>\n";
    for (int i = 0; i < COLS; i++) std::cout << h_vector[i] << (i < COLS-1 ? ", " : "\n");

    std::cout << "\nCPU product is =>\n";
    for (int i = 0; i < ROWS; i++) std::cout << h_result_cpu[i] << (i < ROWS-1 ? ", " : "\n");

    std::cout << "\nGPU product is =>\n";
    for (int i = 0; i < ROWS; i++) std::cout << h_result_gpu[i] << (i < ROWS-1 ? ", " : "\n");

    std::cout << "\nError: " << error << std::endl;
    std::cout << "Time Elapsed: " << elapsed.count() << std::endl;

    cudaFree(d_matrix);
    cudaFree(d_vector);
    cudaFree(d_result);

    return 0;
}
