#include<cstdio>
#include<iostream>
#include<vector>
using std::cout;

__global__ void matvecmulKernel(float *output_matrix, const float *input_matrix, const float *input_vector, int M) {
    int row = blockIdx.x*blockDim.x + threadIdx.x;
    
    if (row < M) {
        float sum = 0.f;
        for (int i=0; i<M; i++) {
            sum += input_matrix[row*M + i] * input_vector[i];
        }
        output_matrix[row] = sum;
    }
}

int main() {
    int M = 512;

    size_t size_A = M * 1 * sizeof(float);
    size_t size_B = M * 1 * sizeof(float);
    size_t size_C = M * M * sizeof(float);

    // 1. Allocate and initialize Host memory
    std::vector<float> A_h(M * 1, 0.0f);
    std::vector<float> B_h(M * 1, 2.0f);
    std::vector<float> C_h(M * M, 1.0f);

    // 2. Allocate Device memory
    float *A_d, *B_d, *C_d;
    cudaMalloc((void **) &A_d, size_A);
    cudaMalloc((void **) &B_d, size_B);
    cudaMalloc((void **) &C_d, size_C);

    // 3. Copy inputs from Host to Device
    cudaMemcpy(C_d, C_h.data(), size_C, cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B_h.data(), size_B, cudaMemcpyHostToDevice);


    // 4. Launch kernel and check its result.
    const int threadsPerBlock = 256;
    int blocksPerGrid = (M + threadsPerBlock - 1)/threadsPerBlock;
    matvecmulKernel<<<blocksPerGrid, threadsPerBlock>>>(A_d, C_d, B_d, M);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA Launch Error: " << cudaGetErrorString(err) << "\n";
        return 1;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "CUDA Launch Error: " << cudaGetErrorString(err) << "\n";
        return 1;
    }

    // 5. Copy result back from Device to Host
    cudaMemcpy(A_h.data(), A_d, size_A, cudaMemcpyDeviceToHost);

    for (float value : A_h) {
        if (value != 2.0f * M) {
            std::cerr << "kernel produced an incorrect result\n";
            return 1;
        }
    }
    std::cout << "result verified\n";

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}
