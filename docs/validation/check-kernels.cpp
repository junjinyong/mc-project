#include "layer.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

static Tensor input(std::vector<std::size_t> shape, unsigned seed) {
    Tensor t(std::move(shape));
    std::mt19937 gen(seed);
    for (std::size_t i = 0; i < t.size(); ++i)
        t[i] = static_cast<float>(int(gen() % 2001) - 1000) / 997.0f;
    return t;
}

class Comparison {
public:
    Comparison(bool record, const std::string& path) : record_(record),
        file_(path, std::ios::binary | (record ? std::ios::out | std::ios::trunc : std::ios::in)) {
        if (!file_) throw std::runtime_error("cannot open " + path);
    }

    void check(const Tensor& value) {
        ++cases_;
        for (std::size_t i = 0; i < value.size(); ++i) {
            const float actual = value[i];
            if (!std::isfinite(actual)) throw std::runtime_error("nonfinite result");
            if (record_) {
                file_.write(reinterpret_cast<const char*>(&actual), sizeof(actual));
            } else {
                float expected;
                if (!file_.read(reinterpret_cast<char*>(&expected), sizeof(expected)))
                    throw std::runtime_error("truncated reference");
                const double diff = std::abs(double(actual) - expected);
                max_error_ = std::max(max_error_, diff);
                if (diff > 2e-5 + 2e-5 * std::abs(expected)) {
                    std::fprintf(stderr, "case %zu element %zu: expected %.9g actual %.9g\n",
                                 cases_, i, expected, actual);
                    throw std::runtime_error("CPU/GPU mismatch");
                }
            }
            ++values_;
        }
    }

    void finish(const std::string& op) {
        if (!file_ || (!record_ && file_.peek() != std::char_traits<char>::eof()))
            throw std::runtime_error("reference file size mismatch");
        std::printf("%s %s: cases=%zu elements=%zu max_abs=%.9g\n",
                    record_ ? "CPU" : "PASS", op.c_str(), cases_, values_, max_error_);
    }
private:
    bool record_;
    std::fstream file_;
    std::size_t cases_ = 0, values_ = 0;
    double max_error_ = 0.0;
};

static void run(const std::string& op, Comparison& verify) {
    if (op == "matmul") {
        const std::array<std::size_t, 3> shapes[] = {
            {0,7,9}, {4,0,7}, {2,3,0}, {1,1,1}, {15,17,31}, {16,16,16}, {17,31,33},
            {1,16,4096}, {3,448,4096}, {4,4096,448}, {2,512,4096}, {1,32064,4096},
            {1,33,31}, {1,448,4096}, {1,4096,448}, {1,512,4096}, {1,3,0}
        };
        for (auto [m,n,k] : shapes) {
            auto a = input({m,k}, 11), b = input({n,k}, 42);
            Tensor c({m,n});
            c.fill(-17.0f);
            tensor_ops::matmul_transposed(a,b,c);
            verify.check(c);
        }
        auto aliased = input({7,7}, 13), weight = input({7,7}, 21);
        tensor_ops::matmul_transposed(aliased,weight,aliased);
        verify.check(aliased);
        return;
    }
    if (op == "add" || op == "bias" || op == "mul" || op == "silu" || op == "norm") {
        for (std::size_t h : {1, 7, 255, 256, 257, 4096}) {
            auto a = input({3,h}, 11), b = input({3,h}, 42);
            auto bias = input({h}, 23), weight = input({h}, 19);
            Tensor y(a.shape());
            if (op == "add") {
                tensor_ops::add_inplace(a,b);
                verify.check(a);
                tensor_ops::add_inplace(a,a);
                verify.check(a);
            } else if (op == "bias") {
                tensor_ops::add_bias_inplace(a,bias);
                verify.check(a);
            } else if (op == "mul") {
                tensor_ops::mul(a,b,y);
                verify.check(y);
                tensor_ops::mul(a,b,a);
                verify.check(a);
            } else if (op == "silu") {
                a[0] = -100.0f;
                tensor_ops::silu(a,a);
                verify.check(a);
            } else {
                tensor_ops::layer_norm(a,weight,bias,1e-5f,y);
                verify.check(y);
                a.fill(0.375f);
                tensor_ops::layer_norm(a,weight,bias,1e-5f,a);
                verify.check(a);
            }
        }
        return;
    }
    if (op == "rope") {
        for (std::size_t dim : {1, 7, 32, 128}) {
            for (std::size_t len : {1, 17, 67}) {
                auto q = input({len,16*dim}, 17), k = input({len,4*dim}, 23);
                tensor_ops::apply_rope(q,k,len,16,4,dim,10000.0f);
                verify.check(q);
                verify.check(k);
            }
        }
        return;
    }
    if (op == "linear" || op == "mlp" || op == "attention" || op == "moe" || op == "decoder") {
        const ModelLoader loader("/mc/project-data/model.bin");
        const std::vector<std::size_t> lengths = op == "mlp" ?
            std::vector<std::size_t>{1, 2, 3, 4, 5, 17} : std::vector<std::size_t>{1, 5, 17};
        for (std::size_t s : lengths) {
            Tensor x = input({s,mc26::HIDDEN_SIZE}, 37), y;
            if (op == "linear")
                Linear(loader, "model.layers.0.self_attn.q_proj.weight",
                       "model.layers.0.self_attn.q_proj.bias").forward(x,y);
            else if (op == "mlp")
                PhiMLP(loader, "model.layers.0.block_sparse_moe.experts.0").forward(x,y);
            else if (op == "attention") PhiAttention(loader,0).forward(x,y);
            else if (op == "moe") PhiMoE(loader,0).forward(x,y);
            else PhiDecoderLayer(loader,0).forward(x,y);
            verify.check(y);
        }
        return;
    }
    if (op == "packed_decoder") {
        const ModelLoader loader("/mc/project-data/model.bin");
        const PhiDecoderLayer layer(loader, 0);
        constexpr auto h = mc26::HIDDEN_SIZE;
        const std::array<Tensor, 3> sequence{input({4,h}, 37), input({5,h}, 89), input({3,h}, 53)};
        const std::vector<std::vector<int>> order{{0,1,2}, {0,1,2}, {2,0}};
        const std::array<std::size_t,3> prompt{2,4,1};
        std::array<std::size_t,3> position{};
#ifdef GPU_CHECK
        std::array<KVCache,3> caches{KVCache(4), KVCache(5), KVCache(3)};
#else
        std::array<Tensor,3> full;
        for (std::size_t r = 0; r < full.size(); ++r) layer.forward(sequence[r], full[r]);
#endif
        for (std::size_t step = 0; step < order.size(); ++step) {
            std::size_t rows = 0;
            for (int r : order[step]) rows += step ? 1 : prompt[r];
            Tensor packed({rows,h});
            std::size_t dest = 0;
#ifdef GPU_CHECK
            std::vector<AttentionSpan> spans;
#endif
            for (int r : order[step]) {
                const auto count = step ? 1 : prompt[r];
#ifdef GPU_CHECK
                const auto& source = sequence[r];
                spans.push_back({count, &caches[r]});
#else
                const auto& source = full[r];
#endif
                std::copy_n(source.data() + position[r]*h, count*h, packed.data() + dest*h);
                position[r] += count;
                dest += count;
            }
#ifdef GPU_CHECK
            Tensor output;
            layer.forward(packed, output, spans);
            verify.check(output);
#else
            verify.check(packed);
#endif
        }
        return;
    }
    if (op == "cached_decoder") {
        const ModelLoader loader("/mc/project-data/model.bin");
        const PhiDecoderLayer layer(loader, 0);
        for (unsigned seed : {37, 89}) {
            constexpr std::size_t rows = 8, h = mc26::HIDDEN_SIZE;
            const Tensor x = input({rows,h}, seed);
            Tensor y({rows,h});
#ifdef GPU_CHECK
            KVCache cache(rows);
            std::size_t offset = 0;
            for (std::size_t n : {5,1,1,1}) {
                Tensor chunk({n,h}), result;
                std::copy_n(x.data() + offset*h, n*h, chunk.data());
                layer.forward(chunk, result, &cache);
                std::copy_n(result.data(), result.size(), y.data() + offset*h);
                offset += n;
            }
#else
            layer.forward(x,y);
#endif
            verify.check(y);
        }
        return;
    }
    if (op == "window" || op == "cached_window") {
        constexpr auto s = mc26::SLIDING_WINDOW + 2, dim = mc26::HEAD_DIM;
        constexpr auto qh = mc26::NUM_ATTENTION_HEADS, kh = mc26::NUM_KV_HEADS;
        Tensor y({s,qh*dim});
#ifdef GPU_CHECK
        Tensor q(y.shape()), k({s,kh*dim}), v(k.shape());
        for (std::size_t h = 0; h < kh; ++h)
            for (std::size_t d = 0; d < dim; ++d) {
                v.at(0,h*dim+d) = float(128+h*dim+d);
                v.at(s-1,h*dim+d) = float(32+h);
            }
        if (op == "window") {
            layer_ops::attention_context(q,k,v,y);
        } else {
            KVCache cache(s);
            for (std::size_t n : {s-3, std::size_t{1}, std::size_t{1}, std::size_t{1}}) {
                const auto pos = cache.size();
                Tensor query({n,qh*dim}), key({n,kh*dim}), value(key.shape()), result(query.shape());
                std::copy_n(v.data() + pos*kh*dim, value.size(), value.data());
                cache.attend(query,key,value,result);
                std::copy_n(result.data(), result.size(), y.data() + pos*qh*dim);
            }
        }
#else
        // Zero queries yield uniform weights over the legal window.
        for (std::size_t i = 0; i < s; ++i)
            for (std::size_t h = 0; h < qh; ++h)
                for (std::size_t d = 0; d < dim; ++d) {
                    const auto kv = h / (qh/kh);
                    const float marker = i < mc26::SLIDING_WINDOW ? float(128+kv*dim+d)
                                         : i == s-1 ? float(32+kv) : 0.0f;
                    y.at(i,h*dim+d) = marker / float(std::min(i+1, mc26::SLIDING_WINDOW));
                }
#endif
        verify.check(y);
        return;
    }
    if (op == "route") {
        // Rows cover ties, quantization around the cutoff, chained near-ties and negative scores.
        const float patterns[][4] = {{0,0,0,0},{0,.01951f,.02049f,.02051f},
            {0,.015f,.030f,.045f},{-.06f,-.039f,-.018f,-.08f},{1,1,2,2}};
        Tensor scores({259,mc26::NUM_EXPERTS});
        scores.fill(-3);
        for (std::size_t r=0; r<scores.size(0); ++r)
            for (int e=0; e<4; ++e) scores.at(r,e) = patterns[r%5][e];
        Tensor ids({scores.size(0),2});
#ifdef GPU_CHECK
        const auto actual = layer_ops::route_experts(scores);
        for (std::size_t i=0; i<actual.size(); ++i) ids[i]=static_cast<float>(actual[i]);
#else
        const ModelLoader loader("/mc/project-data/model.bin");
        const PhiMoE reference(loader,0);
        for (std::size_t r=0; r<scores.size(0); ++r) {
            Tensor row({mc26::NUM_EXPERTS});
            std::copy_n(scores.data()+r*mc26::NUM_EXPERTS, row.size(), row.data());
            std::vector<std::pair<int,float>> routes;
            reference.route(row, routes);
            for (std::size_t j=0; j<routes.size(); ++j) ids.at(r,j)=float(routes[j].first);
        }
#endif
        verify.check(ids);
        return;
    }
    if (op == "gather" || op == "combine") {
        for (std::size_t width : {1, 17, 4096}) {
            const auto table = input({7,width}, 23);
            const std::vector<std::size_t> ids{6,3,2,3,0,5};
            Tensor y({op == "gather" ? ids.size() : ids.size()/2,width});
#ifdef GPU_CHECK
            y = op == "gather" ? tensor_ops::gather_rows(table,ids) : layer_ops::combine_experts(table,ids);
#else
            for (std::size_t r=0; r<y.size(0); ++r)
                for (std::size_t d=0; d<width; ++d)
                    y.at(r,d) = op == "gather" ? table.at(ids[r],d) :
                        0.5f*table.at(ids[2*r],d) + 0.5f*table.at(ids[2*r+1],d);
#endif
            verify.check(y);
        }
        return;
    }
    if (op == "argmax") {
        for (std::size_t n : {1, 7, 256, 257, 32064}) {
            Tensor logits = input({1,n}, 13);
            logits[n/3] = logits[n-1] = 12.0f;
            Tensor id({1});
#ifdef GPU_CHECK
            id[0] = static_cast<float>(tensor_ops::argmax(logits));
#else
            id[0] = static_cast<float>(n/3);
#endif
            verify.check(id);
        }
        return;
    }
    throw std::runtime_error("unknown operation: " + op);
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const std::string mode = argv[1];
    if (mode != "record" && mode != "compare" && mode != "compare-cpu") return 2;
    try {
        const bool record = mode == "record";
        if (mode == "compare") {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1)
                throw std::runtime_error("GPU required");
        }
        if (mode == "compare-cpu") {
            int count = 0;
            if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0)
                throw std::runtime_error("hide GPUs for the CPU fallback check");
        }
        const std::string op = argv[2];
        Comparison verify(record, "obj/validation/" + op + ".bin");
        run(op, verify);
        verify.finish(mode == "compare-cpu" ? op + " (CPU fallback)" : op);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
