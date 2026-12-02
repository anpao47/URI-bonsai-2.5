#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct OpResult {
    int64_t M, N, K;
    float max_abs_err;
    float rel_l2_err;
    double cosine;
    float max_repeat_diff;
    bool pass;
};

static std::vector<float> run_mm_backend(
        ggml_backend_t backend,
        ggml_type type_a,
        const void * a_data, size_t a_bytes,
        const float * b_data,
        int64_t M, int64_t N, int64_t K,
        int n_reps,
        double * out_med_ms,
        float * out_max_rep_diff) {
    struct ggml_init_params ip = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, type_a, K, M);
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    struct ggml_tensor * c = ggml_mul_mat(ctx, a, b);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(a, a_data, 0, a_bytes);
    ggml_backend_tensor_set(b, b_data, 0, (size_t)K * (size_t)N * sizeof(float));

    struct ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    struct ggml_context * gctx = ggml_init(gp);
    struct ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, c);

    // Warmup
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    std::vector<float> ref_out((size_t)M * (size_t)N);
    std::vector<float> cur_out((size_t)M * (size_t)N);
    std::vector<double> times_ms;
    float max_rep_diff = 0.0f;

    for (int r = 0; r < n_reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        auto t1 = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        ggml_backend_tensor_get(c, (r == 0 ? ref_out.data() : cur_out.data()), 0, ref_out.size() * sizeof(float));
        if (r > 0) {
            for (size_t i = 0; i < ref_out.size(); ++i) {
                float d = std::fabs(ref_out[i] - cur_out[i]);
                if (d > max_rep_diff) max_rep_diff = d;
            }
        }
    }
    std::sort(times_ms.begin(), times_ms.end());
    if (out_med_ms) *out_med_ms = times_ms[times_ms.size() / 2];
    if (out_max_rep_diff) *out_max_rep_diff = max_rep_diff;

    ggml_backend_buffer_free(buf);
    ggml_free(gctx);
    ggml_free(ctx);
    return ref_out;
}

static OpResult audit_shape(ggml_backend_t vk, ggml_backend_t cpu, int64_t M, int64_t N, int64_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> a_f32((size_t)M * (size_t)K);
    for (auto & v : a_f32) v = dist(rng);
    size_t a_bytes = ggml_row_size(GGML_TYPE_PTQ1_0, K) * (size_t)M;
    std::vector<uint8_t> a_q(a_bytes);
    ggml_quantize_chunk(GGML_TYPE_PTQ1_0, a_f32.data(), a_q.data(), 0, M, K, nullptr);

    std::vector<float> b_f32((size_t)N * (size_t)K);
    for (auto & v : b_f32) v = dist(rng);

    double ms_cpu = 0, ms_vk = 0;
    float rep_cpu = 0, rep_vk = 0;
    auto out_cpu = run_mm_backend(cpu, GGML_TYPE_PTQ1_0, a_q.data(), a_bytes, b_f32.data(), M, N, K, 1, &ms_cpu, &rep_cpu);
    auto out_vk  = run_mm_backend(vk,  GGML_TYPE_PTQ1_0, a_q.data(), a_bytes, b_f32.data(), M, N, K, 5, &ms_vk,  &rep_vk);

    double dot = 0, n1 = 0, n2 = 0, err2 = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < out_cpu.size(); ++i) {
        double x = out_cpu[i], y = out_vk[i];
        if (!std::isfinite(y)) { max_abs = INFINITY; break; }
        double d = std::fabs(x - y);
        if (d > max_abs) max_abs = (float)d;
        err2 += d * d;
        dot += x * y;
        n1 += x * x;
        n2 += y * y;
    }
    double rel_l2 = (n1 > 0) ? std::sqrt(err2 / n1) : 0.0;
    double cos_sim = (n1 > 0 && n2 > 0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 1.0;
    // PTQ1_0 x Q8_1 has ~0.006-0.012 quantization noise vs F32 activations, while coopmat F16 has ~0.002
    bool ok = std::isfinite(max_abs) && (rep_vk == 0.0f) && (cos_sim > 0.9990) && (rel_l2 < 0.03);
    return { M, N, K, max_abs, (float)rel_l2, cos_sim, rep_vk, ok };
}

static void bench_hardware_ceilings(ggml_backend_t vk) {
    printf("\n=== PHASE N1: HARDWARE-MEASURED CEILINGS (STOCK CLOCKS) ===\n");
    // 1. Device-to-Device memory bandwidth (256 MiB tensor copy -> 512 MiB R+W)
    {
        const int64_t n_elems = 64LL * 1024 * 1024; // 256 MiB F32
        struct ggml_init_params ip = { ggml_tensor_overhead() * 16 + 4096, nullptr, true };
        struct ggml_context * ctx = ggml_init(ip);
        struct ggml_tensor * src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elems);
        struct ggml_tensor * dst = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elems);
        struct ggml_tensor * op  = ggml_cpy(ctx, src, dst);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, vk);
        struct ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        struct ggml_context * gctx = ggml_init(gp);
        struct ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, op);
        for (int i = 0; i < 5; ++i) { ggml_backend_graph_compute(vk, gf); ggml_backend_synchronize(vk); }
        std::vector<double> ts;
        for (int i = 0; i < 30; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(vk, gf);
            ggml_backend_synchronize(vk);
            auto t1 = std::chrono::steady_clock::now();
            ts.push_back(std::chrono::duration<double>(t1 - t0).count());
        }
        std::sort(ts.begin(), ts.end());
        double med_s = ts[ts.size() / 2];
        double bytes_rw = 2.0 * (double)n_elems * sizeof(float);
        printf("  D2D Copy 256 MiB (512 MiB R+W): med=%.3f ms -> %.2f GB/s\n", med_s * 1e3, (bytes_rw / med_s) / 1e9);
        ggml_backend_buffer_free(buf);
        ggml_free(gctx);
        ggml_free(ctx);
    }

    // 2. FP16 GEMM Peak TFLOPS (4096^3 and 8192^3)
    for (int64_t S : {4096LL, 8192LL}) {
        std::vector<ggml_fp16_t> a((size_t)S * (size_t)S, ggml_fp32_to_fp16(0.01f));
        std::vector<float> b((size_t)S * (size_t)S, 0.01f);
        double ms = 0;
        float rd = 0;
        run_mm_backend(vk, GGML_TYPE_F16, a.data(), a.size() * sizeof(ggml_fp16_t), b.data(), S, S, S, 10, &ms, &rd);
        double tflops = (2.0 * (double)S * (double)S * (double)S) / (ms * 1e-3) / 1e12;
        printf("  FP16 GEMM %lld^3: med=%.2f ms -> %.2f TFLOPS\n", (long long)S, ms, tflops);
    }

    // 3. Isolated PTQ1_0 FFN (M=17408, K=5120) across N=1..8 and LM-head across M=16384..248320
    printf("\n=== PHASE N2/N3: ISOLATED PTQ1_0 MICROBENCHMARKS ===\n");
    {
        int64_t M = 17408, K = 5120;
        size_t a_bytes = ggml_row_size(GGML_TYPE_PTQ1_0, K) * (size_t)M;
        std::vector<uint8_t> a_q(a_bytes, 0x25);
        for (int64_t N : {1, 2, 3, 4, 5, 6, 7, 8, 16, 32}) {
            std::vector<float> b((size_t)N * (size_t)K, 0.05f);
            double ms = 0; float rd = 0;
            run_mm_backend(vk, GGML_TYPE_PTQ1_0, a_q.data(), a_bytes, b.data(), M, N, K, 20, &ms, &rd);
            printf("  FFN  PTQ1_0 [M=%6lld, K=%4lld, N=%2lld]: med=%6.3f ms | eff_BW=%6.1f GB/s | ms/tok=%5.3f\n",
                   (long long)M, (long long)K, (long long)N, ms, (a_bytes / (ms * 1e-3)) / 1e9, ms / N);
        }
    }
    {
        int64_t K = 5120;
        for (int64_t M : {16384, 32768, 65536, 131072, 248320}) {
            size_t a_bytes = ggml_row_size(GGML_TYPE_PTQ1_0, K) * (size_t)M;
            std::vector<uint8_t> a_q(a_bytes, 0x25);
            for (int64_t N : {1, 3, 4, 5}) {
                if (M != 248320 && N != 1) continue;
                std::vector<float> b((size_t)N * (size_t)K, 0.05f);
                double ms = 0; float rd = 0;
                run_mm_backend(vk, GGML_TYPE_PTQ1_0, a_q.data(), a_bytes, b.data(), M, N, K, 20, &ms, &rd);
                printf("  LMHD PTQ1_0 [M=%6lld, K=%4lld, N=%2lld]: med=%6.3f ms | bytes=%6.2f MiB | eff_BW=%6.1f GB/s\n",
                       (long long)M, (long long)K, (long long)N, ms, a_bytes / 1048576.0, (a_bytes / (ms * 1e-3)) / 1e9);
            }
        }
    }
}

int main(int argc, char ** argv) {
    bool run_ceilings = (argc > 1 && std::string(argv[1]) == "--all");
    ggml_backend_t vk = ggml_backend_vk_init(0);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 8);
    if (!vk) { fprintf(stderr, "Failed to init Vulkan backend\n"); return 2; }

    printf("=== PHASE N0: RANDOMIZED OP-LEVEL PTQ1_0 AUDIT (VULKAN vs CPU REF) ===\n");
    std::vector<std::pair<int64_t, int64_t>> mk_shapes = {
        {5120, 5120}, {6144, 5120}, {10240, 5120}, {12288, 5120},
        {17408, 5120}, {5120, 17408}, {248320, 5120},
        // Non-aligned / partial-tile M shapes!
        {48, 1024}, {100, 1024}, {130, 5120}, {1025, 5120}, {32000, 5120}
    };
    std::vector<int64_t> ns_full = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18, 24, 31, 32, 33, 48, 63, 64, 65, 127, 128, 129, 256};
    std::vector<int64_t> ns_fast = {1, 3, 4, 5, 8, 16, 17, 24, 32, 33, 64, 128};

    int n_pass = 0, n_fail = 0;
    uint32_t seed = 1337;
    for (auto [M, K] : mk_shapes) {
        const auto & ns = (M == 5120 && K == 5120) ? ns_full : (M == 248320 ? std::vector<int64_t>{1, 4, 5, 17, 32} : ns_fast);
        for (int64_t N : ns) {
            auto r = audit_shape(vk, cpu, M, N, K, seed++);
            if (r.pass) {
                n_pass++;
            } else {
                n_fail++;
            }
            if (!r.pass || (M == 5120 && K == 5120) || M == 248320 || M < 200 || M == 1025 || M == 32000) {
                printf("  [%s] M=%6lld N=%3lld K=%5lld | max_err=%.5f rel_l2=%.5f cos=%.6f | 5x_rep_diff=%.6f\n",
                       r.pass ? "PASS" : "FAIL", (long long)M, (long long)N, (long long)K,
                       r.max_abs_err, r.rel_l2_err, r.cosine, r.max_repeat_diff);
                fflush(stdout);
            }
        }
    }
    printf("SUMMARY: %d/%d PASSED (%d FAILED)\n", n_pass, n_pass + n_fail, n_fail);
    if (run_ceilings) {
        bench_hardware_ceilings(vk);
    }
    ggml_backend_free(vk);
    ggml_backend_free(cpu);
    return n_fail == 0 ? 0 : 1;
}
