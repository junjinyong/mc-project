// The diagnostic model copy runs every full and partial batch on the remote rank.
#include "model.cu"
#include <cstdio>
#include <fstream>

namespace {
using Tokens = std::vector<int>;
struct Result {
    Tensor logits;
    Tokens generated;
};
std::vector<Result> results;
std::size_t cursor = 0;
constexpr std::size_t requests = 19;
}

std::size_t online_pending_requests() {
    return requests - cursor;
}

std::size_t online_dequeue_requests(std::vector<Tokens>& inputs, std::vector<std::size_t>& ids,
                                    std::vector<int>& priorities, std::size_t limit) {
    const auto take = std::min(requests - cursor, limit);
    for (std::size_t count = 0; count < take; ++count) {
        ids.push_back(cursor);
        priorities.push_back(1);
        inputs.push_back({31, 17, 200 + static_cast<int>(cursor++)});
    }
    return take;
}

void online_submit_output(const std::vector<std::size_t>& ids, Tensor&& logits, std::vector<Tokens>&& tokens) {
    auto& result = results.at(ids.at(0));
    if (!result.generated.empty()) MPI_Abort(MPI_COMM_WORLD, 4);
    result = {std::move(logits), std::move(tokens.at(0))};
}

int fixture_sample(int sampled, int marker, std::size_t step) {
    // Leave slot zero running while later slots finish on both sides of the midpoint.
    static constexpr std::size_t lengths[] = {8, 1, 3, 4, 5, 2, 7};
    return step + 1 == lengths[(marker - 200) % 7] ? mc26::EOS_TOKEN_ID :
           sampled == mc26::EOS_TOKEN_ID ? 1 : sampled;
}

int main(int argc, char** argv) {
    int support = 0, rank = 0, size = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &support);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc != 2 || size != 2 || support < MPI_THREAD_MULTIPLE) MPI_Abort(MPI_COMM_WORLD, 2);
    setenv("MC_BATCH_SIZE", "4", 1);
    setenv("MC_PREFILL_BATCH", "4", 1);
    setenv("MC_PREFIX_CACHE", "fifo", 1);
    PhiTinyMoEModel model("/mc/project-data/model.bin");
    std::ofstream out;
    if (!rank) {
        out.open(argv[1], std::ios::binary);
        if (!out) MPI_Abort(MPI_COMM_WORLD, 3);
    }
    for (std::size_t steps : {8u, 3u, 2u}) {
        cursor = 0;
        results.clear();
        results.resize(requests);
        MPI_Barrier(MPI_COMM_WORLD);
        model.generate_decode(steps);
        MPI_Barrier(MPI_COMM_WORLD);
        if (rank) continue;
        std::size_t elements = 0;
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& result = results[i];
            static constexpr std::size_t expected[] = {8, 1, 3, 4, 5, 2, 7};
            if (result.generated.size() != std::min(expected[i % 7], steps) ||
                result.logits.shape() != std::vector<std::size_t>{1, steps, mc26::VOCAB_SIZE})
                MPI_Abort(MPI_COMM_WORLD, 5);
            const auto n = result.generated.size();
            out.write(reinterpret_cast<const char*>(&n), sizeof(n));
            out.write(reinterpret_cast<const char*>(result.generated.data()), n * sizeof(int));
            out.write(reinterpret_cast<const char*>(result.logits.data()), result.logits.size()*sizeof(float));
            elements += result.logits.size();
        }
        if (!out) MPI_Abort(MPI_COMM_WORLD, 6);
        std::printf("steps %zu remote requests %zu FP32 entries %zu\n", steps, results.size(), elements);
    }
    MPI_Finalize();
}
