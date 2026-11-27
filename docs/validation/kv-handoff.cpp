// Warm, unloaded handoff of a contiguous synthetic FP32 prompt KV. No model runs.
#include "config.h"
#include <cuda_runtime.h>
#include <mpi.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

void check(cudaError_t error) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(error));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

unsigned char pattern(unsigned i, int receiver, int requests) {
    return static_cast<unsigned char>(31u*i + i/257u + receiver + 13*requests);
}

void measure(MPI_Comm pair, int rank, int receiver, int requests, bool direct,
             unsigned char* device, unsigned char* pinned, void* peer, cudaStream_t stream) {
    constexpr int per_token = 2 * mc26::NUM_LAYERS * mc26::NUM_KV_HEADS * mc26::HEAD_DIM * sizeof(float);
    const int bytes = requests * 19 * per_token;
    if (rank == 0) {
        for (int i = 0; i < bytes; ++i) pinned[i] = pattern(i, receiver, requests);
        check(cudaMemcpy(device, pinned, bytes, cudaMemcpyHostToDevice));
    } else {
        check(cudaMemset(device, 0, bytes));
        check(cudaDeviceSynchronize());
    }
    MPI_Barrier(pair);
    std::vector<double> times;
    for (int i = -5; i < 31; ++i) {
        if (rank == 0) {
            const auto start = MPI_Wtime();
            if (direct) {
                check(cudaMemcpyAsync(peer, device, bytes, cudaMemcpyDeviceToDevice, stream));
                check(cudaStreamSynchronize(stream));
                MPI_Send(nullptr, 0, MPI_BYTE, 1, 1, pair);
            } else {
                check(cudaMemcpyAsync(pinned, device, bytes, cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                MPI_Send(pinned, bytes, MPI_BYTE, 1, 1, pair);
            }
            MPI_Recv(nullptr, 0, MPI_BYTE, 1, 2, pair, MPI_STATUS_IGNORE);
            if (i >= 0) times.push_back(1000 * (MPI_Wtime() - start));
        } else {
            if (direct) {
                MPI_Recv(nullptr, 0, MPI_BYTE, 0, 1, pair, MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(pinned, bytes, MPI_BYTE, 0, 1, pair, MPI_STATUS_IGNORE);
                check(cudaMemcpyAsync(device, pinned, bytes, cudaMemcpyHostToDevice, stream));
                check(cudaStreamSynchronize(stream));
            }
            MPI_Send(nullptr, 0, MPI_BYTE, 0, 2, pair);
        }
    }
    if (rank != 0) {
        check(cudaMemcpy(pinned, device, bytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i < bytes; ++i)
            if (pinned[i] != pattern(i, receiver, requests)) MPI_Abort(pair, 2);
    }
    MPI_Barrier(pair);
    if (rank == 0) {
        std::sort(times.begin(), times.end());
        std::printf("%d\t%s\t%d\t%d\t%.6f\t%.6f\n", receiver, direct ? "cuda-ipc" : "host-mpi",
                    requests, bytes, times[15], times[27]);
        std::fflush(stdout);
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size, devices;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    check(cudaGetDeviceCount(&devices));
    if (size != 8 || devices != 4) MPI_Abort(MPI_COMM_WORLD, 3);
    check(cudaSetDevice(rank % 4));  // Launched with --map-by ppr:4:node.
    constexpr int max_bytes = 16 * 19 * 2 * mc26::NUM_LAYERS * mc26::NUM_KV_HEADS * mc26::HEAD_DIM * sizeof(float);
    for (int receiver : {1, 2, 4}) {
        MPI_Comm pair;
        MPI_Comm_split(MPI_COMM_WORLD, rank == 0 || rank == receiver ? 0 : MPI_UNDEFINED, rank, &pair);
        if (pair == MPI_COMM_NULL) continue;
        char name[MPI_MAX_PROCESSOR_NAME]{}, hosts[2][MPI_MAX_PROCESSOR_NAME]{};
        int name_len;
        MPI_Get_processor_name(name, &name_len);
        MPI_Allgather(name, sizeof(name), MPI_CHAR, hosts, sizeof(name), MPI_CHAR, pair);
        if ((std::strcmp(hosts[0], hosts[1]) == 0) != (receiver < 4)) MPI_Abort(pair, 4);
        if (rank == 0) std::fprintf(stderr, "route %s/GPU0 -> %s/GPU%d\n", hosts[0], hosts[1], receiver%4);
        unsigned char *device, *pinned;
        cudaStream_t stream;
        check(cudaMalloc(&device, max_bytes));
        check(cudaMallocHost(&pinned, max_bytes));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        void* peer = nullptr;
        int direct = 0;
        if (receiver < 4) {
            if (rank == 0) check(cudaDeviceCanAccessPeer(&direct, 0, receiver));
            MPI_Bcast(&direct, 1, MPI_INT, 0, pair);
            if (direct) {
                cudaIpcMemHandle_t handle;
                if (rank == receiver) check(cudaIpcGetMemHandle(&handle, device));
                MPI_Bcast(&handle, sizeof(handle), MPI_BYTE, 1, pair);
                if (rank == 0) check(cudaIpcOpenMemHandle(&peer, handle, cudaIpcMemLazyEnablePeerAccess));
            }
            if (rank == 0) std::fprintf(stderr,"peer_access 0->%d = %d\n",receiver,direct);
        }
        for (int requests : {1,16}) {
            measure(pair, rank, receiver, requests, false, device, pinned, peer, stream);
            if (direct) measure(pair, rank, receiver, requests, true, device, pinned, peer, stream);
        }
        if (peer) check(cudaIpcCloseMemHandle(peer));
        MPI_Barrier(pair);
        check(cudaStreamDestroy(stream));
        check(cudaFreeHost(pinned));
        check(cudaFree(device));
        MPI_Comm_free(&pair);
    }
    MPI_Finalize();
}
