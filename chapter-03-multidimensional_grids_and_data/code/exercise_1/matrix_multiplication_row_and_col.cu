#include<cstdio>
#include<iostream>
#include<vector>
using std::cout;

__global__ void matmulRowKernel(const float *A, const float *B, float *C, int M, int K, int N) {
    int row = blockIdx.x*blockDim.x + threadIdx.x;
    
    if (row < M) {
        for (int col=0; col<N; col++) {
            float sum = 0.f;
            for (int i=0; i<K; i++) {
                sum += A[row*K + i] * B[i*N + col];
            }
            C[row*N + col] = sum;
        }
    }
}

__global__ void matmulColKernel(const float *A, const float *B, float *C, int M, int K, int N) {
    int col = blockIdx.x*blockDim.x + threadIdx.x;
    if (col < N) {
        for (int row=0; row<M; row++) {
            float sum = 0.f;
            for (int i=0; i<K; i++) {
                sum += A[row*K + i] * B[i*N + col];
            }
            C[row*N + col] = sum;
        }
    }
}

int main() {
    int M = 200, K = 300, N = 400;

    size_t size_A = M * K * sizeof(float);
    size_t size_B = K * N * sizeof(float);
    size_t size_C = M * N * sizeof(float);

    // 1. Allocate and initialize Host memory
    std::vector<float> A_h(M * K, 1.0f);
    std::vector<float> B_h(K * N, 2.0f);
    std::vector<float> C_h(M * N, 0.0f);

    // 2. Allocate Device memory
    float *A_d, *B_d, *C_d;
    cudaMalloc((void **) &A_d, size_A);
    cudaMalloc((void **) &B_d, size_B);
    cudaMalloc((void **) &C_d, size_C);

    // 3. Copy inputs from Host to Device
    cudaMemcpy(A_d, A_h.data(), size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B_h.data(), size_B, cudaMemcpyHostToDevice);


    // 4. Launch each kernel and check its result independently.
    const int threadsPerBlock = 256;
    for (int mode = 0; mode < 2; ++mode) {
    cudaMemset(C_d, 0, size_C);
    if (mode == 0) {
        int blocksPerGrid = (M + threadsPerBlock - 1)/threadsPerBlock;
        matmulRowKernel<<<blocksPerGrid, threadsPerBlock>>>(A_d, B_d, C_d, M, K, N);
    } else {
        int blocksPerGrid = (N + threadsPerBlock - 1)/threadsPerBlock;
        matmulColKernel<<<blocksPerGrid, threadsPerBlock>>>(A_d, B_d, C_d, M, K, N);
    }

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

    for (float value : C_h) {
        if (value != 2.0f * K) {
            std::cerr << (mode == 0 ? "Row" : "Column") << " kernel produced an incorrect result\n";
            return 1;
        }
    }
    std::cout << (mode == 0 ? "Row" : "Column") << " kernel: result verified\n";
    }

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}
