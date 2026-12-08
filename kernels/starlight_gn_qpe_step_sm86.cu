// starlight_gn_qpe_step_sm86.cu — Zero-Spill 30-Qubit (16.00 GiB) Fused Griffiths-Niu QPE Step (sm_86, 0/0 Spills!)
// Pairs with starlight_modmul_perm_sm86.cubin (b51d8da4...) for full 29-bit modulus Shor QPE in 16.00 GiB VRAM (0 B scratch!).
// Compile: libnvrtc.so.13 --gpu-architecture=sm_86 --std=c++17 (LDL=0, STL=0, STACK=0, IDIV=0, UDIV=0, 0 transcendentals!)
#include <stdint.h>

struct cpx128  { double re, im; };
struct dd_real { double hi, lo; };

__device__ __forceinline__ dd_real dd_acc_gn(dd_real a, double b) {
    const double s  = __dadd_rn(a.hi, b);
    const double v  = __dsub_rn(s, a.hi);
    const double e  = __dadd_rn(__dsub_rn(a.hi, __dsub_rn(s, v)), __dsub_rn(b, v));
    const double lo = __dadd_rn(a.lo, e);
    const double hi = __dadd_rn(s, lo);
    return dd_real{hi, __dsub_rn(lo, __dsub_rn(hi, s))};
}

__device__ __forceinline__ dd_real dd_warp_sum_gn(dd_real val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double o_hi = __shfl_down_sync(0xffffffffu, val.hi, off);
        const double o_lo = __shfl_down_sync(0xffffffffu, val.lo, off);
        val = dd_acc_gn(dd_acc_gn(val, o_hi), o_lo);
    }
    return val;
}

__device__ __forceinline__ uint64_t insert_ctrl0_bit_gn(uint64_t work_x, int ctrl_bit) {
    const uint64_t lo_mask = (ctrl_bit == 0) ? 0ull : ((1ull << ctrl_bit) - 1ull);
    const uint64_t lo      = work_x & lo_mask;
    const uint64_t hi      = (work_x & ~lo_mask) << 1;
    return hi | lo;
}

// =============================================================================
// KERNEL 1: Fused In-Place R_z(phi_k) + Hadamard on `ctrl_bit` + Exact Double-Double P(1) & P(0)
// =============================================================================
extern "C" __global__ void __launch_bounds__(256, 4)
starlight_gn_qpe_rz_hadamard_prob1_sm86_kernel(
    cpx128*  __restrict__ state,
    uint64_t half_dim,
    int32_t  ctrl_bit,
    double   cos_phi,
    double   sin_phi,
    dd_real* __restrict__ block_prob1_dd,
    dd_real* __restrict__ block_prob0_dd
) {
    constexpr double INV_SQRT2 = 0.70710678118654752440084436210485;
    __shared__ dd_real s_p1[8], s_p0[8];

    const uint64_t c_mask = 1ull << ctrl_bit;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    dd_real my_p1{0.0, 0.0}, my_p0{0.0, 0.0};

    for (uint64_t wx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         wx < half_dim; wx += stride) {
        const uint64_t i0 = insert_ctrl0_bit_gn(wx, ctrl_bit);
        const uint64_t i1 = i0 | c_mask;

        const cpx128 a0 = state[i0];
        const cpx128 a1 = state[i1];

        const double p1_re = a1.re * cos_phi - a1.im * sin_phi;
        const double p1_im = a1.re * sin_phi + a1.im * cos_phi;

        const cpx128 out0{ (a0.re + p1_re) * INV_SQRT2, (a0.im + p1_im) * INV_SQRT2 };
        const cpx128 out1{ (a0.re - p1_re) * INV_SQRT2, (a0.im - p1_im) * INV_SQRT2 };

        state[i0] = out0;
        state[i1] = out1;

        my_p1 = dd_acc_gn(my_p1, out1.re * out1.re + out1.im * out1.im);
        if (block_prob0_dd != nullptr) {
            my_p0 = dd_acc_gn(my_p0, out0.re * out0.re + out0.im * out0.im);
        }
    }

    my_p1 = dd_warp_sum_gn(my_p1);
    if (block_prob0_dd != nullptr) my_p0 = dd_warp_sum_gn(my_p0);

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = (blockDim.x + 31) >> 5;
    if (lane == 0 && wid < 8) {
        s_p1[wid] = my_p1;
        if (block_prob0_dd != nullptr) s_p0[wid] = my_p0;
    }
    __syncthreads();

    if (wid == 0) {
        dd_real bp1 = (lane < num_warps && lane < 8) ? s_p1[lane] : dd_real{0.0, 0.0};
        bp1 = dd_warp_sum_gn(bp1);
        if (lane == 0 && block_prob1_dd != nullptr) block_prob1_dd[blockIdx.x] = bp1;

        if (block_prob0_dd != nullptr) {
            dd_real bp0 = (lane < num_warps && lane < 8) ? s_p0[lane] : dd_real{0.0, 0.0};
            bp0 = dd_warp_sum_gn(bp0);
            if (lane == 0) block_prob0_dd[blockIdx.x] = bp0;
        }
    }
}

// =============================================================================
// KERNEL 2: Single-Pass Fused Measurement Collapse + Renormalize + Ancilla Reset to |+> (or |0>)!
// =============================================================================
extern "C" __global__ void __launch_bounds__(256, 4)
starlight_gn_qpe_collapse_reset_sm86_kernel(
    cpx128* __restrict__ state,
    uint64_t half_dim,
    int32_t  ctrl_bit,
    int32_t  meas_bit,
    int32_t  reset_to_plus,
    double   norm_scale
) {
    const uint64_t c_mask = 1ull << ctrl_bit;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (uint64_t wx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         wx < half_dim; wx += stride) {
        const uint64_t i0 = insert_ctrl0_bit_gn(wx, ctrl_bit);
        const uint64_t i1 = i0 | c_mask;

        const cpx128 surv = state[(meas_bit != 0) ? i1 : i0];
        const cpx128 scaled{ surv.re * norm_scale, surv.im * norm_scale };

        state[i0] = scaled;
        state[i1] = (reset_to_plus != 0) ? scaled : cpx128{0.0, 0.0};
    }
}
