// M4.1 hc_cpu tests: hand-computed golden values on tiny shapes
// (n_embd=2/hc=2/low_rank=1 and n_embd=5/hc=3/low_rank=2) plus a
// straightforward double-precision reference transcription of the
// documented build_hc_mix / build_hc_combine math for random inputs.
#include "runtime/hc_cpu.hpp"
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include <iostream>
#include "test_common.hpp"

using namespace neuralix::runtime;

namespace {

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// Independent double-precision reference of hc_mix (transcribed from the
// hc_cpu.hpp contract, straight loops, no shared code with the kernel).
// fused=true:  w_di [hc_dim][low_rank+hc], inject output produced.
// fused=false: w_di is plain w_down [hc_dim][low_rank], no inject output.
void ref_hc_mix(const std::vector<float>& res, const std::vector<float>& w_norm,
                const std::vector<float>& w_di, const std::vector<float>& w_up,
                std::vector<double>& mixed, std::vector<double>& inject,
                int n_tokens, const HCParams& p, bool fused) {
    const size_t D = (size_t)p.n_embd, HD = p.hc_dim(), LR = (size_t)p.low_rank;
    const size_t OUT = fused ? LR + (size_t)p.hc : LR;
    mixed.assign((size_t)n_tokens * D, 0.0);
    inject.assign(fused ? (size_t)n_tokens * p.hc : 0, 0.0);
    for (int t = 0; t < n_tokens; ++t) {
        // grouped rms norm per stream (eps applied as in kernel: sqrt(mean+eps))
        std::vector<double> xn(HD);
        for (int s = 0; s < p.hc; ++s) {
            const float* src = res.data() + ((size_t)t * p.hc + s) * D;
            double ss = 0.0;
            for (size_t d = 0; d < D; ++d) ss += (double)src[d] * src[d];
            const double inv = 1.0 / std::sqrt(ss / (double)D + (double)p.rms_eps);
            for (size_t d = 0; d < D; ++d) {
                xn[(size_t)s * D + d] = src[d] * inv * w_norm[(size_t)s * D + d];
            }
        }
        // lo_inject = (w_di^T xn)/hc ; w_di row-major [hc_dim][OUT]
        std::vector<double> lo_inj(OUT);
        for (size_t o = 0; o < OUT; ++o) {
            double acc = 0.0;
            for (size_t j = 0; j < HD; ++j) acc += xn[j] * (double)w_di[j * OUT + o];
            lo_inj[o] = acc / (double)p.hc;
        }
        if (fused) {
            for (int s = 0; s < p.hc; ++s)
                inject[(size_t)t * p.hc + s] = lo_inj[LR + (size_t)s];
        }
        // silu on low-rank
        for (size_t r = 0; r < LR; ++r) lo_inj[r] *= sig(lo_inj[r]);
        // gate = w_up^T lo ; w_up row-major [LR][HD]
        std::vector<double> gate(HD, 0.0);
        for (size_t j = 0; j < HD; ++j) {
            double acc = 0.0;
            for (size_t r = 0; r < LR; ++r) acc += lo_inj[r] * (double)w_up[r * HD + j];
            gate[j] = acc;
        }
        // mixed = mean_s (xn_s * sigmoid(gate_s))
        for (size_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int s = 0; s < p.hc; ++s) {
                acc += xn[(size_t)s * D + d] * sig(gate[(size_t)s * D + d]);
            }
            mixed[(size_t)t * D + d] = acc / (double)p.hc;
        }
    }
}

std::vector<float> rand_weights(size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

} // namespace

void test_hc_init_and_mean() {
    std::cout << "Test: hc_init / hc_stream_mean... ";
    HCParams p;
    p.n_embd = 3; p.hc = 4; p.low_rank = 2;

    const std::vector<float> emb = {1, 2, 3,  4, 5, 6};   // T=2
    std::vector<float> res(2 * 4 * 3);
    hc_init(emb.data(), res.data(), 2, p);
    for (int t = 0; t < 2; ++t)
        for (int s = 0; s < 4; ++s)
            for (int d = 0; d < 3; ++d)
                CHECK(res[((size_t)t * 4 + s) * 3 + d] == emb[(size_t)t * 3 + d]);

    // modify one stream, check the mean
    res[(size_t)1 * 4 * 3 + 0] += 4.0f;    // token 1, stream 0, dim 0
    std::vector<float> out(2 * 3, -1.0f);
    hc_stream_mean(res.data(), out.data(), 2, p);
    CHECK(out[0] == 1.0f && out[1] == 2.0f && out[2] == 3.0f);
    // token 1: stream0 dim0 = 8, others 4,5,6 -> mean = (8+4+4+4)/4 = 5
    CHECK(out[3] == 5.0f && out[4] == 5.0f && out[5] == 6.0f);
    std::cout << "PASSED\n";
}

void test_grouped_rms_norm() {
    std::cout << "Test: hc_grouped_rms_norm hand-computed... ";
    HCParams p;
    p.n_embd = 2; p.hc = 2; p.low_rank = 1; p.rms_eps = 0.0f;

    // stream0 = [3,4] -> rms = sqrt(25/2) = 3.5355..., gamma [1,1]
    // stream1 = [1,-1] -> rms = 1
    const std::vector<float> x = {3, 4, 1, -1};
    const std::vector<float> gamma = {1, 2, 1, 1};   // stream0: [1,2], stream1: [1,1]
    std::vector<float> out(4, 0.0f);
    hc_grouped_rms_norm(x.data(), gamma.data(), 0.0f, out.data(), 1, p);

    const double r0 = std::sqrt(12.5);
    CHECK(std::abs(out[0] - 3.0 / r0) < 1e-5);
    CHECK(std::abs(out[1] - 4.0 * 2.0 / r0) < 1e-5);
    CHECK(std::abs(out[2] - 1.0) < 1e-5);
    CHECK(std::abs(out[3] - (-1.0)) < 1e-5);
    std::cout << "PASSED\n";
}

void test_hc_mix_hand_computed() {
    std::cout << "Test: hc_mix hand-computed golden (n_embd=2 hc=2 lr=1)... ";
    // Tiny exactly-hand-computable case:
    //   emb [3,4] -> res = [3,4,3,4] (two identical streams), eps=0
    //   gamma = 1  -> xn = [3,4]/sqrt(12.5) per stream
    //   w_di [4][3]: col0 = [1,0,0,1], cols1,2 = 0
    //     lo_inj[0] = (xn0[0] + xn1[1])/hc = 3.5/(2*sqrt(12.5)); inject = [0,0]
    //   w_up [1][4] = [1,1,1,1] -> gate[j] = silu(lo_inj[0]) for all j
    //   mixed[d] = xn[d] * sigmoid(silu(lo))   (identical streams -> mean == stream)
    HCParams p;
    p.n_embd = 2; p.hc = 2; p.low_rank = 1; p.rms_eps = 0.0f;

    const std::vector<float> emb = {3, 4};
    std::vector<float> res(4);
    hc_init(emb.data(), res.data(), 1, p);

    const std::vector<float> w_norm(4, 1.0f);
    // w_di row-major [hc_dim=4][OUT=3]; col0 = [1,0,0,1] over j (rows of the
    // hc_dim axis), cols 1,2 zero -> flat index of (j,o) is j*3+o:
    //   (0,0)=idx0, (3,0)=idx9 set; everything else 0
    const std::vector<float> w_di = {1, 0, 0,  0, 0, 0,  0, 0, 0,  1, 0, 0};
    const std::vector<float> w_up(4, 1.0f);                                   // [1][4]

    const size_t HD = 4, OUT = 3;
    std::vector<float> mixed(2, -1.0f), inject(2, -1.0f);
    std::vector<float> scratch(HD + OUT + HD, 0.0f);

    CHECK(hc_mix(res.data(), w_norm.data(), w_di.data(), w_up.data(),
                 mixed.data(), inject.data(), 1, p, scratch.data()));

    const double r = std::sqrt(12.5);
    // lo_inj[0] = (xn0[0]*1 + xn1[1]*1)/hc = (3/r + 4/r)/2 = 3.5/r
    const double lo = 3.5 / r;
    const double sil = lo / (1.0 + std::exp(-lo));      // silu(lo) = gate value
    const double g = 1.0 / (1.0 + std::exp(-sil));      // sigmoid(gate)

    CHECK(std::abs(mixed[0] - (3.0 / r) * g) < 1e-5);
    CHECK(std::abs(mixed[1] - (4.0 / r) * g) < 1e-5);
    CHECK(inject[0] == 0.0f && inject[1] == 0.0f);   // zero inject cols

    // hc_combine with zero inject: w = 2*sigmoid(0) = 1 exactly -> plain add
    const std::vector<float> bo = {10, 20};
    hc_combine(res.data(), bo.data(), inject.data(), 1, p);
    CHECK(res[0] == 13.0f && res[1] == 24.0f);
    CHECK(res[2] == 13.0f && res[3] == 24.0f);
    std::cout << "PASSED\n";
}

void test_hc_combine_weights() {
    std::cout << "Test: hc_combine 2*sigmoid weights... ";
    HCParams p;
    p.n_embd = 2; p.hc = 2; p.low_rank = 1;

    std::vector<float> res = {1, 1, 2, 2};          // streams [1,1], [2,2]
    const std::vector<float> bo = {10, 20};
    const std::vector<float> inj = {0.0f, 1.0f};    // w = [1, 2*sigmoid(1)]
    hc_combine(res.data(), bo.data(), inj.data(), 1, p);

    const double w1 = 2.0 * sig(1.0);
    CHECK(std::abs(res[0] - (1.0 + 10.0)) < 1e-5);
    CHECK(std::abs(res[1] - (1.0 + 20.0)) < 1e-5);
    CHECK(std::abs(res[2] - (2.0 + 10.0 * w1)) < 1e-5);
    CHECK(std::abs(res[3] - (2.0 + 20.0 * w1)) < 1e-5);
    std::cout << "PASSED\n";
}

void test_hc_mix_vs_reference() {
    std::cout << "Test: hc_mix vs double reference (random, fused + final)... ";
    // Random tiny shapes: catch stride/layout bugs hand-computation misses.
    const int shapes[][3] = { {5, 3, 2}, {2, 2, 1}, {4, 1, 3}, {6, 2, 0} };
    for (const auto& sh : shapes) {
        HCParams p;
        p.n_embd = sh[0]; p.hc = sh[1]; p.low_rank = sh[2]; p.rms_eps = 1e-6f;
        const int T = 3;
        const size_t D = (size_t)p.n_embd, HD = p.hc_dim();
        const size_t OUTf = (size_t)p.low_rank + (size_t)p.hc;

        std::vector<float> res = rand_weights((size_t)T * p.hc * D, 1000u + sh[0] * 31 + sh[1] * 7 + sh[2]);
        std::vector<float> w_norm = rand_weights(HD, 2000u + sh[0], 0.2f);
        for (auto& g : w_norm) g += 1.0f;    // converter folds gamma to (1+w)
        std::vector<float> w_up = rand_weights((size_t)p.low_rank * HD, 3000u + sh[1]);
        // low_rank=0 -> w_up is empty; the kernel null-checks pointers, so
        // hand it a valid (never-read: the r < LR loop body doesn't run) dummy
        std::vector<float> w_up_dummy(1, 0.0f);
        const float* w_up_p = w_up.empty() ? w_up_dummy.data() : w_up.data();

        // ---- fused path ----
        std::vector<float> w_di = rand_weights(HD * OUTf, 4000u + sh[2]);
        std::vector<float> mixed((size_t)T * D), inject((size_t)T * p.hc);
        std::vector<float> scratch(HD + OUTf + HD, 0.0f);
        CHECK(hc_mix(res.data(), w_norm.data(), w_di.data(), w_up_p,
                     mixed.data(), inject.data(), T, p, scratch.data()));

        std::vector<double> rmix, rinj;
        ref_hc_mix(res, w_norm, w_di, w_up, rmix, rinj, T, p, /*fused=*/true);
        for (size_t i = 0; i < rmix.size(); ++i)
            CHECK(std::abs(mixed[i] - rmix[i]) < 1e-4);
        for (size_t i = 0; i < rinj.size(); ++i)
            CHECK(std::abs(inject[i] - rinj[i]) < 1e-4);

        // ---- final-mixer path (no inject) ----
        const size_t OUTn = (size_t)p.low_rank;
        std::vector<float> w_dn = rand_weights(HD * OUTn, 5000u + sh[0]);
        std::vector<float> w_dn_dummy(1, 0.0f);   // low_rank=0 -> never read
        const float* w_dn_p = w_dn.empty() ? w_dn_dummy.data() : w_dn.data();
        std::vector<float> mixed2((size_t)T * D, -1.0f);
        CHECK(hc_mix_final(res.data(), w_norm.data(), w_dn_p, w_up_p,
                           mixed2.data(), T, p, scratch.data()));
        std::vector<double> rmix2, rinj2;
        ref_hc_mix(res, w_norm, w_dn, w_up, rmix2, rinj2, T, p, /*fused=*/false);
        CHECK(rinj2.empty());
        for (size_t i = 0; i < rmix2.size(); ++i)
            CHECK(std::abs(mixed2[i] - rmix2[i]) < 1e-4);

        // ---- null-pointer contract ----
        CHECK(!hc_mix(nullptr, w_norm.data(), w_di.data(), w_up_p,
                      mixed.data(), inject.data(), T, p, scratch.data()));
        CHECK(!hc_mix(res.data(), w_norm.data(), w_di.data(), w_up.data(),
                      mixed.data(), nullptr, T, p, scratch.data()));  // fused needs inject

        // ---- determinism: identical inputs -> bit-identical outputs ----
        std::vector<float> mixed3((size_t)T * D), inject3((size_t)T * p.hc);
        std::vector<float> scratch2(HD + OUTf + HD, 0.0f);
        CHECK(hc_mix(res.data(), w_norm.data(), w_di.data(), w_up_p,
                     mixed3.data(), inject3.data(), T, p, scratch2.data()));
        CHECK(std::memcmp(mixed.data(), mixed3.data(), mixed.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(inject.data(), inject3.data(), inject.size() * sizeof(float)) == 0);
    }
    std::cout << "PASSED\n";
}

int main() {
    std::cout << "\n=== Hyper-Connection Unit Tests (M4.1) ===\n\n";
    try {
        test_hc_init_and_mean();
        test_grouped_rms_norm();
        test_hc_mix_hand_computed();
        test_hc_combine_weights();
        test_hc_mix_vs_reference();
        std::cout << "\n=== All tests PASSED ===\n\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\nTest FAILED: " << e.what() << "\n\n";
        return 1;
    }
}