#include<cstdio>
#include<iostream>
using std::cout;

__global__ void helloFromGPU() {
    printf("Hello from %d, %d\n", blockIdx.x, threadIdx.x);
}

int main() {
    cout << "Hello from CPU\n";

    helloFromGPU <<< 1, 4 >>> ();

    // Check for kernel launch errors
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "CUDA Launch Error: " << cudaGetErrorString(err) << "\n";
        return 1;
    }

    // Check for execution/synchronization errors
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "CUDA Sync Error: " << cudaGetErrorString(err) << "\n";
        return 1;
    }
}