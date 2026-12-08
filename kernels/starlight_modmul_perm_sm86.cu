// starlight_modmul_perm_sm86.cu — Zero-Spill Controlled |1>|x> -> |1>|(a*x) mod N> Oracle (sm_86, 0/0 Spills!)
// Mode 1 (<=28-29q): 1-pass coalesced gather via half-space scratch (0 complex muls, 0 IDIV/UDIV).
// Mode 2 (30q 16 GiB): 2-pass Frobenius involution swap tau_a o tau_1 (0.00 GiB scratch VRAM, 0 races, 0 IDIV/UDIV!).
// Audited by Cobalt (Wave 26): pure integer intrinsics (__umul64hi, __clz, __clzll, __ffs), 0 LDL/STL, 0 STACK, 0 DIV/REM.
#include <stdint.h>

struct cpx128 { double re, im; };

// Exact 32-bit x 32-bit -> mod N (< 2^30) via 64-bit reciprocal mu = (1ULL << 61) / N (0 UDIV/IDIV!)
__device__ __forceinline__ uint32_t barrett_mul_mod_u32(uint32_t a, uint32_t b, uint32_t N, uint64_t mu61) {
    const uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    const uint64_t q    = __umul64hi(prod << 3, mu61);
    uint64_t rem        = prod - q * static_cast<uint64_t>(N);
    if (rem >= N) rem -= N;
    if (rem >= N) rem -= N;
    return static_cast<uint32_t>(rem);
}

// Division-free exact quotient `num / den` via bit-by-bit shift-subtract (0 UDIV!)
__device__ __forceinline__ uint32_t div_exact_shift_u32(uint32_t num, uint32_t den) {
    uint32_t q = 0u, r = num;
    int sh = __clz(den) - __clz(num | 1u);
    if (sh < 0) sh = 0;
    for (int k = sh; k >= 0; --k) {
        const uint32_t d_sh = den << k;
        if (r >= d_sh) { r -= d_sh; q |= (1u << k); }
    }
    return q;
}

// Division-free binary Stein GCD (0 UDIV!)
__device__ __forceinline__ uint32_t stein_gcd_u32(uint32_t u, uint32_t v) {
    if (u == 0u) return v;
    if (v == 0u) return u;
    const int sh = __ffs(static_cast<int>(u | v)) - 1;
    u >>= (__ffs(static_cast<int>(u)) - 1);
    do {
        v >>= (__ffs(static_cast<int>(v)) - 1);
        if (u > v) { uint32_t t = u; u = v; v = t; }
        v -= u;
    } while (v != 0u);
    return u << sh;
}

// Division-free extended GCD returning `u^{-1} mod m` for coprime `1 <= a < m` (odd & even m, 0 IDIV/UDIV!)
__device__ __forceinline__ uint32_t modinv_binary_u32(uint32_t a, uint32_t m) {
    if (m <= 1u) return 0u;
    int64_t u = static_cast<int64_t>(a), v = static_cast<int64_t>(m);
    int64_t x1 = 1, x2 = 0;
    while (v != 0) {
        int64_t q = 0;
        int sh = __clzll(static_cast<unsigned long long>(v)) - __clzll(static_cast<unsigned long long>(u));
        for (int k = (sh > 0 ? sh : 0); k >= 0; --k) {
            const int64_t vs = v << k;
            if (u >= vs) { u -= vs; q |= (1ll << k); }
        }
        const int64_t tu = v;  v  = u;  u  = tu;
        const int64_t tx = x2; x2 = x1 - q * x2; x1 = tx;
    }
    if (x1 < 0) x1 += static_cast<int64_t>(m);
    return static_cast<uint32_t>(x1);
}

// Map (ctrl_bit = 1, work_x in 0..2^{n_qubits-1}-1) -> full n_qubits computational basis index!
__device__ __forceinline__ uint64_t insert_ctrl1_bit(uint64_t work_x, int ctrl_bit) {
    const uint64_t lo_mask = (ctrl_bit == 0) ? 0ull : ((1ull << ctrl_bit) - 1ull);
    const uint64_t lo      = work_x & lo_mask;
    const uint64_t hi      = (work_x & ~lo_mask) << 1;
    return hi | (1ull << ctrl_bit) | lo;
}

// =============================================================================
// MODE 1 (1-Pass Fast Coalesced Gather for <= 28-29 Qubits):
// Pass 1A gathers `scratch[dst_x] = state[idx_ctrl1((a_inv * dst_x) % N)]`; Pass 1B copies back.
// =============================================================================
extern "C" __global__ void __launch_bounds__(256, 4)
starlight_modmul_gather_sm86_kernel(
    const cpx128* __restrict__ state_in,
    cpx128*       __restrict__ scratch_out,
    uint32_t N, uint32_t a_inv, uint64_t mu61, int32_t ctrl_bit
) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t dst_x = blockIdx.x * blockDim.x + threadIdx.x; dst_x < N; dst_x += stride) {
        const uint32_t src_x = barrett_mul_mod_u32(a_inv, dst_x, N, mu61);
        scratch_out[dst_x]   = state_in[insert_ctrl1_bit(src_x, ctrl_bit)];
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
starlight_modmul_scatter_commit_sm86_kernel(
    const cpx128* __restrict__ scratch_in,
    cpx128*       __restrict__ state_out,
    uint32_t N, int32_t ctrl_bit
) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t dst_x = blockIdx.x * blockDim.x + threadIdx.x; dst_x < N; dst_x += stride) {
        state_out[insert_ctrl1_bit(dst_x, ctrl_bit)] = scratch_in[dst_x];
    }
}

// =============================================================================
// MODE 2 (30-Qubit 16.00 GiB ZERO-SCRATCH In-Place Frobenius Two-Involution Swap!):
// Launch Pass 1 with `c_mult = 1`, then Pass 2 with `c_mult = a % N` => exact `|1>|x> -> |1>|(a*x)%N>`!
// =============================================================================
extern "C" __global__ void __launch_bounds__(256, 4)
starlight_modmul_involution_inplace_sm86_kernel(
    cpx128* __restrict__ state,
    uint32_t N, uint32_t c_mult, int32_t ctrl_bit
) {
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t x = blockIdx.x * blockDim.x + threadIdx.x; x < N; x += stride) {
        if (x == 0u) continue;
        const uint32_t d = stein_gcd_u32(x, N);
        const uint32_t M = (d == 1u) ? N : div_exact_shift_u32(N, d);
        if (M <= 1u) continue;
        const uint32_t u     = (d == 1u) ? x : div_exact_shift_u32(x, d);
        const uint32_t u_inv = modinv_binary_u32(u, M);
        uint64_t prod = static_cast<uint64_t>(c_mult) * static_cast<uint64_t>(u_inv);
        const uint64_t m64 = static_cast<uint64_t>(M);
        if (prod >= m64) {
            int sh = __clzll(m64) - __clzll(prod);
            for (int k = (sh > 0 ? sh : 0); k >= 0; --k) {
                const uint64_t ms = m64 << k;
                if (prod >= ms) prod -= ms;
            }
        }
        const uint32_t y = d * static_cast<uint32_t>(prod);
        if (x < y) {
            const uint64_t i0 = insert_ctrl1_bit(x, ctrl_bit);
            const uint64_t i1 = insert_ctrl1_bit(y, ctrl_bit);
            const cpx128 tmp  = state[i0];
            state[i0] = state[i1];
            state[i1] = tmp;
        }
    }
}
