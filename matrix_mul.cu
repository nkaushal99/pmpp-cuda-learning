#include<cstdio>
#include<iostream>
#include<vector>
using std::cout;

__global__ void matmulKernel(const float *A, const float *B, float *C, int M, int K, int N) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int totalElements = M*N;
    
    if (idx < totalElements) {
        int row = idx/N;
        int col = idx%N;

        float sum = 0.f;
        for (int i=0; i<K; i++) {
            sum += A[row*K + i] * B[i*N + col];
        }
        C[idx] = sum;
    }
}

void launchKernel(const float *A_d, const float *B_d, float *C_d, int M, int K, int N) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (M*N + threadsPerBlock - 1)/threadsPerBlock;

    matmulKernel <<< blocksPerGrid, threadsPerBlock >>> (A_d, B_d, C_d, M, K, N);
}

int main() {
    int M = 400, K = 300, N = 200;

    size_t size_A = M * K * sizeof(float);
    size_t size_B = K * N * sizeof(float);
    size_t size_C = M * N * sizeof(float);

    // 1. Allocate and initialize Host memory
    std::vector<float> A_h(M * K, 1.0f);
    std::vector<float> B_h(K * N, 2.0f);
    std::vector<float> C_h(M * N, 0.0f);
    
    // Initialize A (all 1s) and B (all 2s)
    for (int i = 0; i < M * K; ++i) A_h[i] = 1.0f;
    for (int i = 0; i < K * N; ++i) B_h[i] = 2.0f;

    // 2. Allocate Device memory
    float *A_d, *B_d, *C_d;
    cudaMalloc((void **) &A_d, size_A);
    cudaMalloc((void **) &B_d, size_B);
    cudaMalloc((void **) &C_d, size_C);

    // 3. Copy inputs from Host to Device
    cudaMemcpy(A_d, A_h.data(), size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B_h.data(), size_B, cudaMemcpyHostToDevice);


    // 4. Launch kernel
    launchKernel(A_d, B_d, C_d, M, K, N);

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
    cudaMemcpy(C_h.data(), C_d, size_C, cudaMemcpyDeviceToHost);

    // Print result C (each element should be 1*2 + 1*2 + 1*2 = 6.0)
    // printf("Result Matrix C (%dx%d):\n", M, N);
    // for (int r = 0; r < M; ++r) {
    //     for (int c = 0; c < N; ++c) {
    //         printf("%6.1f ", C_h[r * N + c]);
    //     }
    //     printf("\n");
    // }

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}