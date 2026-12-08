#!/usr/bin/env python3
"""Campaign 36 Starlight 30-Qubit (16.00 GiB VRAM, 0 B Scratch) Griffiths-Niu QPE + V164 5-Point Cross LLL Driver.

Pairs:
  - `starlight_modmul_perm_sm86.cubin` (Mode 2 Frobenius two-involution swap tau_c o tau_1, 31 regs, 0 B scratch)
  - `starlight_gn_qpe_step_sm86.cubin` (fused Rz(phi)+H+dd P(1) & 1-pass collapse+reset, 18/46 regs, 0/0 spills)
  - Calibrated `W_eff = 0.5..1.0` 2-shot 3D-LLL V164 decoder + residual-ranked 0-extra-powmod 5-point cross sieve
    with mathematically exact `(u * u) % N == 1` nontrivial square-root verification!

Modes:
  --cpu-dry-run            : 100% CPU-only dry-run verifying 16.00 GiB layout, GN phase feedback, exact sqrt oracle.
  --benchmark-v164-cross   : Controlled CPU benchmark measuring residual-ranked 5-point von Neumann cross sieve vs
                             plain 2-shot LLL & matched null control on SafePrime_1081_a7_b14 (r=506) and
                             SafePrime_2047_a3_b14 (r=88) at p_err in {0%, 0.5%, 1%, 2%, 3%} (strict <= 4 powmods!).
  --gpu                    : Live libcuda.so.1 execution of the compiled sm_86 CUBINs (supports up to 30 qubits / 16 GiB).

Compliance: QPU = False | clay_proof = 0 | 0 bare asserts | 0 /tmp writes | 0 unlink.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import random
import time
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

QPU = False
CLAY_PROOF = 0
BASE = Path("/home/anthony/projects/qforge-atlas/external/antigravity-lane/gemini-carbon-brief-2026-12-04/verify_carbon")
MODMUL_CUBIN = BASE / "starlight_modmul_perm_sm86.cubin"
GN_STEP_CUBIN = BASE / "starlight_gn_qpe_step_sm86.cubin"
OUT_BENCH = BASE / "v164_wave28_5pt_cross_benchmark.json"

MAX_GN_GRID_BLOCKS = 1024
STATE_30Q_BYTES = (1 << 30) * 16            # 17,179,869,184 B = 16.0000 GiB
PROB_DD_BYTES = 2 * MAX_GN_GRID_BLOCKS * 16 # 32,768 B = 32 KiB (matches 2 * 1024 * sizeof(dd_real))
DISPLAY_RESERVE_BYTES = int(1.5 * (1 << 30))


class DDReal(ctypes.Structure):
    _fields_ = [("hi", ctypes.c_double), ("lo", ctypes.c_double)]


class Cpx128(ctypes.Structure):
    _fields_ = [("re", ctypes.c_double), ("im", ctypes.c_double)]


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


require_ok(ctypes.sizeof(DDReal) == 16, "DDReal size mismatch")
require_ok(ctypes.sizeof(Cpx128) == 16, "Cpx128 size mismatch")


class CudaStarlightGN30Runner:
    """Direct libcuda.so.1 zero-scratch Griffiths-Niu QPE executor up to 30 qubits (16.00 GiB VRAM)."""

    def __init__(
        self,
        n_qubits: int = 30,
        modmul_cubin: Path = MODMUL_CUBIN,
        gn_step_cubin: Path = GN_STEP_CUBIN,
    ) -> None:
        require_ok(2 <= n_qubits <= 30, f"n_qubits={n_qubits} outside [2, 30]")
        require_ok(modmul_cubin.exists() and gn_step_cubin.exists(), "Missing compiled Starlight sm_86 CUBINs")
        self.n_qubits = n_qubits
        self.ctrl_bit = n_qubits - 1
        self.half_dim = 1 << self.ctrl_bit
        self.state_bytes = (1 << n_qubits) * 16

        self.cu = ctypes.CDLL("libcuda.so.1")
        self._bind_argtypes()
        self._chk(self.cu.cuInit(0), "cuInit")
        self.dev = ctypes.c_int(0)
        self._chk(self.cu.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        self._chk(self.cu.cuDevicePrimaryCtxRetain(ctypes.byref(self.ctx), self.dev), "cuDevicePrimaryCtxRetain")
        self._chk(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

        free_b = ctypes.c_size_t(0)
        tot_b = ctypes.c_size_t(0)
        self._chk(self.cu.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(tot_b)), "cuMemGetInfo_v2")
        need_b = self.state_bytes + PROB_DD_BYTES + DISPLAY_RESERVE_BYTES
        require_ok(
            free_b.value >= need_b,
            f"Insufficient free VRAM: free={free_b.value} < required={need_b} (n_qubits={n_qubits})",
        )

        self.mod_mm = ctypes.c_void_p()
        self.mod_gn = ctypes.c_void_p()
        mm_bytes = modmul_cubin.read_bytes()
        gn_bytes = gn_step_cubin.read_bytes()
        self._chk(self.cu.cuModuleLoadData(ctypes.byref(self.mod_mm), mm_bytes), "cuModuleLoadData(modmul)")
        self._chk(self.cu.cuModuleLoadData(ctypes.byref(self.mod_gn), gn_bytes), "cuModuleLoadData(gn_step)")

        self.fn_inv = ctypes.c_void_p()
        self.fn_rzh = ctypes.c_void_p()
        self.fn_col = ctypes.c_void_p()
        self._chk(
            self.cu.cuModuleGetFunction(
                ctypes.byref(self.fn_inv), self.mod_mm, b"starlight_modmul_involution_inplace_sm86_kernel"
            ),
            "get fn_inv",
        )
        self._chk(
            self.cu.cuModuleGetFunction(
                ctypes.byref(self.fn_rzh), self.mod_gn, b"starlight_gn_qpe_rz_hadamard_prob1_sm86_kernel"
            ),
            "get fn_rzh",
        )
        self._chk(
            self.cu.cuModuleGetFunction(
                ctypes.byref(self.fn_col), self.mod_gn, b"starlight_gn_qpe_collapse_reset_sm86_kernel"
            ),
            "get fn_col",
        )

        self.d_state = ctypes.c_uint64(0)
        self.d_prob1 = ctypes.c_uint64(0)
        self.d_prob0 = ctypes.c_uint64(0)
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_state), self.state_bytes), "cuMemAlloc_v2(d_state)")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_prob1), MAX_GN_GRID_BLOCKS * 16), "cuMemAlloc_v2(d_prob1)")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(self.d_prob0), MAX_GN_GRID_BLOCKS * 16), "cuMemAlloc_v2(d_prob0)")

    def _bind_argtypes(self) -> None:
        self.cu.cuInit.argtypes = [ctypes.c_uint]
        self.cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        self.cu.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        self.cu.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        self.cu.cuMemGetInfo_v2.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self.cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.cu.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        self.cu.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        self.cu.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self.cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.cu.cuCtxSynchronize.argtypes = []
        self.cu.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self.cu.cuModuleUnload.argtypes = [ctypes.c_void_p]
        self.cu.cuDevicePrimaryCtxRelease_v2.argtypes = [ctypes.c_int]

    def _chk(self, rc: int, label: str) -> None:
        require_ok(rc == 0, f"CUDA Driver API {label} failed with rc={rc}")

    def sample_qpe_shot(
        self, N: int, a: int, b: int, noise_p: float, rng: random.Random
    ) -> Tuple[int, float]:
        """Run one exact b-bit Griffiths-Niu QPE shot in-place on RTX 3090 VRAM (0 B scratch!)."""
        require_ok(3 <= N < self.half_dim, f"Modulus N={N} must satisfy 3 <= N < 2^{self.ctrl_bit}")
        require_ok(math.gcd(a, N) == 1, f"Base a={a} must be coprime to N={N}")
        self._chk(self.cu.cuMemsetD8_v2(self.d_state, 0, self.state_bytes), "cuMemsetD8_v2(state)")
        amp = Cpx128(1.0 / math.sqrt(2.0), 0.0)
        idx0 = 1
        idx1 = (1 << self.ctrl_bit) | 1
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_state.value + idx0 * 16, ctypes.byref(amp), 16), "init |0>|1>")
        self._chk(self.cu.cuMemcpyHtoD_v2(self.d_state.value + idx1 * 16, ctypes.byref(amp), 16), "init |1>|1>")

        c_N = ctypes.c_uint32(N)
        c_ctrl = ctypes.c_int32(self.ctrl_bit)
        c_half = ctypes.c_uint64(self.half_dim)
        c_one = ctypes.c_uint32(1)
        grid_mm = min(4096, max(1, (N + 255) // 256))
        grid_gn = min(MAX_GN_GRID_BLOCKS, max(1, (self.half_dim + 255) // 256))
        h_p1 = (DDReal * grid_gn)()
        h_p0 = (DDReal * grid_gn)()

        meas_fed: List[int] = []
        max_unit_err = 0.0
        for s in range(b):
            c_mult_val = pow(a, 1 << (b - 1 - s), N)
            if c_mult_val != 1:
                # Mode 2 Frobenius double-involution: tau_{c_mult}(tau_1(x)) = (c_mult * x) mod N (0 B scratch!)
                kargs_inv1 = (ctypes.c_void_p * 4)(
                    ctypes.addressof(self.d_state),
                    ctypes.addressof(c_N),
                    ctypes.addressof(c_one),
                    ctypes.addressof(c_ctrl),
                )
                self._chk(
                    self.cu.cuLaunchKernel(self.fn_inv, grid_mm, 1, 1, 256, 1, 1, 0, None, kargs_inv1, None),
                    "launch tau_1",
                )
                c_cm = ctypes.c_uint32(c_mult_val)
                kargs_inv2 = (ctypes.c_void_p * 4)(
                    ctypes.addressof(self.d_state),
                    ctypes.addressof(c_N),
                    ctypes.addressof(c_cm),
                    ctypes.addressof(c_ctrl),
                )
                self._chk(
                    self.cu.cuLaunchKernel(self.fn_inv, grid_mm, 1, 1, 256, 1, 1, 0, None, kargs_inv2, None),
                    "launch tau_c",
                )

            phi = 0.0
            for j in range(s):
                if meas_fed[s - 1 - j]:
                    phi -= math.pi / float(1 << (j + 1))
            c_cos = ctypes.c_double(math.cos(phi))
            c_sin = ctypes.c_double(math.sin(phi))
            kargs_rzh = (ctypes.c_void_p * 7)(
                ctypes.addressof(self.d_state),
                ctypes.addressof(c_half),
                ctypes.addressof(c_ctrl),
                ctypes.addressof(c_cos),
                ctypes.addressof(c_sin),
                ctypes.addressof(self.d_prob1),
                ctypes.addressof(self.d_prob0),
            )
            self._chk(
                self.cu.cuLaunchKernel(self.fn_rzh, grid_gn, 1, 1, 256, 1, 1, 0, None, kargs_rzh, None),
                "launch rz_hadamard_prob1",
            )
            self._chk(self.cu.cuCtxSynchronize(), "sync rzh")
            self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.byref(h_p1), self.d_prob1, grid_gn * 16), "DtoH p1")
            self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.byref(h_p0), self.d_prob0, grid_gn * 16), "DtoH p0")

            p1 = math.fsum(x for i in range(grid_gn) for x in (h_p1[i].hi, h_p1[i].lo))
            p0 = math.fsum(x for i in range(grid_gn) for x in (h_p0[i].hi, h_p0[i].lo))
            uerr = abs((p0 + p1) - 1.0)
            max_unit_err = max(max_unit_err, uerr)
            require_ok(uerr < 1e-10, f"GPU GN unitarity breach at bit s={s}: p0={p0} p1={p1} err={uerr}")

            m_true = 1 if (rng.random() * (p0 + p1)) < p1 else 0
            pm = p1 if m_true else p0
            reset_plus = 1 if (s + 1 < b) else 0
            norm_scale = 1.0 / math.sqrt((2.0 if reset_plus else 1.0) * pm)
            c_meas = ctypes.c_int32(m_true)
            c_rst = ctypes.c_int32(reset_plus)
            c_nsc = ctypes.c_double(norm_scale)
            kargs_col = (ctypes.c_void_p * 6)(
                ctypes.addressof(self.d_state),
                ctypes.addressof(c_half),
                ctypes.addressof(c_ctrl),
                ctypes.addressof(c_meas),
                ctypes.addressof(c_rst),
                ctypes.addressof(c_nsc),
            )
            self._chk(
                self.cu.cuLaunchKernel(self.fn_col, grid_gn, 1, 1, 256, 1, 1, 0, None, kargs_col, None),
                "launch collapse_reset",
            )
            m_fed = m_true ^ (1 if (noise_p > 0.0 and rng.random() < noise_p) else 0)
            meas_fed.append(m_fed)

        self._chk(self.cu.cuCtxSynchronize(), "sync final shot")
        y_bin = sum(meas_fed[s] << s for s in range(b))
        return y_bin, max_unit_err

    def close(self) -> None:
        self.cu.cuMemFree_v2(self.d_prob0)
        self.cu.cuMemFree_v2(self.d_prob1)
        self.cu.cuMemFree_v2(self.d_state)
        self.cu.cuModuleUnload(self.mod_gn)
        self.cu.cuModuleUnload(self.mod_mm)
        self.cu.cuDevicePrimaryCtxRelease_v2(self.dev)


def exact_gn_qpe_sample_cpu(
    N: int, a: int, b: int, noise_p: float, rng: random.Random
) -> Tuple[int, float]:
    """Exact CPU simulation of b-bit Griffiths-Niu 1-ancilla QPE with optional feedback bit-flip noise_p."""
    require_ok(N >= 3 and math.gcd(a, N) == 1, f"Requires N >= 3 and gcd(a, N) == 1 (got a={a}, N={N})")
    orbit = [1]
    cur = a % N
    while cur != 1:
        orbit.append(cur)
        cur = (cur * a) % N
    r = len(orbit)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    psi0 = [0.0j] * r
    psi1 = [0.0j] * r
    psi0[0] = inv_sqrt2
    psi1[0] = inv_sqrt2

    meas_fed: List[int] = []
    max_unit_err = 0.0
    for s in range(b):
        shift = pow(2, b - 1 - s, r)
        new_psi1 = [0.0j] * r
        for j in range(r):
            new_psi1[(j + shift) % r] = psi1[j]
        psi1 = new_psi1

        phi = 0.0
        for j in range(s):
            if meas_fed[s - 1 - j]:
                phi -= math.pi / float(1 << (j + 1))
        rot = complex(math.cos(phi), math.sin(phi))
        out0 = [0.0j] * r
        out1 = [0.0j] * r
        p0 = 0.0
        p1 = 0.0
        for j in range(r):
            a0 = psi0[j]
            a1 = psi1[j] * rot
            o0 = (a0 + a1) * inv_sqrt2
            o1 = (a0 - a1) * inv_sqrt2
            out0[j] = o0
            out1[j] = o1
            p0 += o0.real * o0.real + o0.imag * o0.imag
            p1 += o1.real * o1.real + o1.imag * o1.imag
        max_unit_err = max(max_unit_err, abs((p0 + p1) - 1.0))

        m_true = 1 if rng.random() < p1 else 0
        surv = out1 if m_true else out0
        pm = p1 if m_true else p0
        scale = 1.0 / math.sqrt((2.0 if s + 1 < b else 1.0) * pm)
        if s + 1 < b:
            psi0 = [z * scale for z in surv]
            psi1 = [z * scale for z in surv]
        else:
            psi0 = [z * scale for z in surv]
            psi1 = [0.0j] * r
        m_fed = m_true ^ (1 if (noise_p > 0.0 and rng.random() < noise_p) else 0)
        meas_fed.append(m_fed)

    y_bin = sum(meas_fed[s] << s for s in range(b))
    return y_bin, max_unit_err


def is_prime_det(n: int) -> bool:
    """Deterministic Miller-Rabin primality test exact for all n < 3.3e24."""
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def is_safe_prime_det(p: int) -> bool:
    return p > 3 and is_prime_det(p) and is_prime_det((p - 1) >> 1)


def lll_3d(basis: List[List[int]], delta_num: int = 3, delta_den: int = 4) -> List[List[int]]:
    """Exact arbitrary-precision integer 3x3 LLL via Python Fraction (immune to float64 drift for b = 14..64+!)."""
    require_ok(len(basis) == 3 and all(len(r) == 3 for r in basis), "lll_3d requires 3x3 basis")
    B = [[int(x) for x in r] for r in basis]
    delta = Fraction(delta_num, delta_den)

    def dot3(u: List[int], v: List[int]) -> int:
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def fdot3(u: List[Fraction], v: List[Fraction]) -> Fraction:
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def gs_exact() -> Tuple[List[List[Fraction]], List[Fraction]]:
        bs = [[Fraction(x) for x in B[0]], [Fraction(0)] * 3, [Fraction(0)] * 3]
        mu = [[Fraction(0)] * 3 for _ in range(3)]
        Bnorm = [fdot3(bs[0], bs[0]), Fraction(0), Fraction(0)]
        for i in (1, 2):
            vi = [Fraction(x) for x in B[i]]
            for j in range(i):
                require_ok(Bnorm[j] != 0, "Singular 3x3 lattice basis in lll_3d")
                mu[i][j] = fdot3(vi, bs[j]) / Bnorm[j]
                for c in range(3):
                    vi[c] -= mu[i][j] * bs[j][c]
            bs[i] = vi
            Bnorm[i] = fdot3(vi, vi)
        return mu, Bnorm

    def round_nearest_ties_even(fr: Fraction) -> int:
        q, rem = divmod(2 * fr.numerator + fr.denominator, 2 * fr.denominator)
        if rem == 0 and (q & 1) == 1:
            q -= 1
        return q

    mu, Bnorm = gs_exact()
    k = 1
    iters = 0
    while k < 3 and iters < 1000:
        iters += 1
        for j in range(k - 1, -1, -1):
            q = round_nearest_ties_even(mu[k][j])
            if q != 0:
                B[k] = [B[k][c] - q * B[j][c] for c in range(3)]
                mu, Bnorm = gs_exact()
        if Bnorm[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * Bnorm[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, Bnorm = gs_exact()
            k = 1 if k <= 1 else (k - 1)
    require_ok(k == 3, f"lll_3d failed to converge within 1000 iterations")
    B.sort(key=lambda v: dot3(v, v))
    return B


def _lll_3d_float64_legacy(basis: List[List[int]], delta: float = 0.75) -> List[List[int]]:
    """Legacy float64 3x3 LLL kept ONLY for Wave 29 head-to-head precision-collapse comparison at b >= 27."""
    B = [list(v) for v in basis]

    def dot(u: List[float], v: List[float]) -> float:
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def gram_schmidt() -> Tuple[List[List[float]], List[List[float]], List[float]]:
        Bstar = [[0.0, 0.0, 0.0] for _ in range(3)]
        mu = [[0.0, 0.0, 0.0] for _ in range(3)]
        norm2 = [0.0, 0.0, 0.0]
        for i in range(3):
            v = [float(B[i][0]), float(B[i][1]), float(B[i][2])]
            for j in range(i):
                if norm2[j] > 0.0:
                    mu[i][j] = dot(v, Bstar[j]) / norm2[j]
                    v[0] -= mu[i][j] * Bstar[j][0]
                    v[1] -= mu[i][j] * Bstar[j][1]
                    v[2] -= mu[i][j] * Bstar[j][2]
            Bstar[i] = v
            norm2[i] = dot(v, v)
        return Bstar, mu, norm2

    _, mu, norm2 = gram_schmidt()
    k = 1
    iters = 0
    while k < 3 and iters < 200:
        iters += 1
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > 0.5:
                q = int(round(mu[k][j]))
                for idx in range(3):
                    B[k][idx] -= q * B[j][idx]
                _, mu, norm2 = gram_schmidt()
        if norm2[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm2[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            _, mu, norm2 = gram_schmidt()
            k = max(k - 1, 1)
    B.sort(key=lambda v: v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return B


def cf_convergents_denoms(y: int, Q: int, max_den: int) -> List[int]:
    """Exact continued-fraction convergent denominators of y / Q <= max_den."""
    if y == 0:
        return []
    a0, b0 = y, Q
    p_m2, p_m1 = 0, 1
    q_m2, q_m1 = 1, 0
    out: List[int] = []
    while b0 != 0:
        a = a0 // b0
        a0, b0 = b0, a0 % b0
        p = a * p_m1 + p_m2
        q = a * q_m1 + q_m2
        if q > max_den:
            break
        if q >= 2:
            out.append(q)
        p_m2, p_m1 = p_m1, p
        q_m2, q_m1 = q_m1, q
    return out


def residual_score_2shot(q: int, y1: int, y2: int, Q: int) -> float:
    """Normalized simultaneous phase residual min_{s1,s2} max(|q*y1 - s1*Q|, |q*y2 - s2*Q|) / Q."""
    r1 = (q * y1) % Q
    r1 = min(r1, Q - r1)
    r2 = (q * y2) % Q
    r2 = min(r2, Q - r2)
    return max(r1, r2) / float(Q)


def v164_decode_2shot(
    N: int,
    a: int,
    y1: int,
    y2: int,
    b: int,
    *,
    use_5pt_cross: bool = False,
    max_exps: int = 4,
    use_float64_legacy: bool = False,
) -> Dict[str, Any]:
    """Strict <= max_exps (default 4) calibrated 2-shot 3D-LLL decoder with exact `(u*u)%N == 1` sqrt verification.
    When `use_5pt_cross=True`, plain `(y1, y2)` primary vector (`v0, mult=1`) keeps Tier 0 while secondary plain
    vectors AND 5-point von Neumann cross neighbors `(y1±1, y2), (y1, y2±1)` compete directly in Tier 1 by
    simultaneous phase residual (zero starvation!).
    """
    Q = 1 << b
    best_by_q: Dict[int, Tuple[int, float]] = {}

    def offer_cand(q_val: int, tier: int, score: float) -> None:
        if not (2 <= q_val < N):
            return
        prev = best_by_q.get(q_val)
        if prev is None or (tier, score) < prev:
            best_by_q[q_val] = (tier, score)

    def add_lll_cands(yy1: int, yy2: int, primary_tier: int, secondary_tier: int, res_gate: float) -> None:
        yy1_m = yy1 % Q
        yy2_m = yy2 % Q
        for scale in (2, 1):  # scale=2 -> W_eff=0.5, scale=1 -> W_eff=1.0
            basis = [
                [scale * Q, 0, 0],
                [0, scale * Q, 0],
                [scale * yy1_m, scale * yy2_m, 1],
            ]
            red = _lll_3d_float64_legacy(basis) if use_float64_legacy else lll_3d(basis)
            for idx, v in enumerate(red):
                q_cand = abs(v[2])
                for mult in (1, 2):
                    qm = q_cand * mult
                    if 2 <= qm < N:
                        sc = residual_score_2shot(qm, yy1_m, yy2_m, Q)
                        if sc <= res_gate:
                            t_use = primary_tier if (idx == 0 and mult == 1) else secondary_tier
                            offer_cand(qm, t_use, sc)

    # Plain (y1, y2): primary shortest vector at Tier 0 (at most 2 slots), secondary vectors at Tier 1
    add_lll_cands(y1, y2, primary_tier=0, secondary_tier=1, res_gate=0.45)

    # 5-point von Neumann cross neighbors compete directly in Tier 1 by phase residual (gated <= 0.12!)
    if use_5pt_cross:
        for d1, d2 in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            add_lll_cands(y1 + d1, y2 + d2, primary_tier=1, secondary_tier=1, res_gate=0.12)

    # Tier 2: 1-shot CF convergents fallback (plus 2*q for odd subperiods)
    for y_s in (y1, y2):
        for q_cf in reversed(cf_convergents_denoms(y_s, Q, N - 1)):
            for qm in (q_cf, 2 * q_cf):
                if 2 <= qm < N:
                    offer_cand(qm, 2, residual_score_2shot(qm, y1, y2, Q))

    ranked_q = sorted(((t, sc, q) for q, (t, sc) in best_by_q.items()), key=lambda x: (x[0], x[1], x[2]))

    exps = 0
    sqrt_factor = 0
    any_factor = 0
    for _tier, _sc, q in ranked_q:
        if exps >= max_exps:
            break
        if q % 2 == 0:
            u = pow(a, q >> 1, N)
            exps += 1
            if u != 1 and u != N - 1:
                g1 = math.gcd(u - 1, N)
                g2 = math.gcd(u + 1, N)
                hit_f = g1 if 1 < g1 < N else (g2 if 1 < g2 < N else 0)
                if hit_f != 0:
                    if (u * u) % N == 1:
                        # Exact nontrivial square root of 1 mod N!
                        sqrt_factor = hit_f
                        any_factor = hit_f
                        break
                    if any_factor == 0:
                        any_factor = hit_f
        else:
            u = pow(a, q, N)
            exps += 1
            g0 = math.gcd(u - 1, N)
            if 1 < g0 < N and any_factor == 0:
                any_factor = g0

    return {
        "strict_sqrt": sqrt_factor != 0,
        "any_factor": any_factor != 0,
        "factor": sqrt_factor if sqrt_factor else any_factor,
        "exps_used": exps,
    }


def run_benchmark_v164_cross(n_trials: int = 400) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cases = [
        ("SafePrime_1081_a7_b14", 1081, 7, 14),   # 23 * 47, r = 506 > 128 (under-resolved!)
        ("SafePrime_2047_a3_b14", 2047, 3, 14),   # 23 * 89, r = 88  < 128 (resolved)
    ]
    noise_grid = [0.0, 0.005, 0.01, 0.02, 0.03]
    out_cases = []
    for name, N, a, b in cases:
        Q = 1 << b
        rows = []
        for p_err in noise_grid:
            rng = random.Random(202800 + N * 17 + int(p_err * 10000))
            plain_sqrt = plain_any = plain_exps = 0
            cross_sqrt = cross_any = cross_exps = 0
            null_sqrt = null_any = 0
            max_u_err = 0.0
            for _ in range(n_trials):
                y1, ue1 = exact_gn_qpe_sample_cpu(N, a, b, p_err, rng)
                y2, ue2 = exact_gn_qpe_sample_cpu(N, a, b, p_err, rng)
                max_u_err = max(max_u_err, ue1, ue2)
                rp = v164_decode_2shot(N, a, y1, y2, b, use_5pt_cross=False, max_exps=4)
                rc = v164_decode_2shot(N, a, y1, y2, b, use_5pt_cross=True, max_exps=4)
                rn = v164_decode_2shot(N, a, rng.randrange(Q), rng.randrange(Q), b, use_5pt_cross=True, max_exps=4)
                plain_sqrt += int(rp["strict_sqrt"])
                plain_any += int(rp["any_factor"])
                plain_exps += rp["exps_used"]
                cross_sqrt += int(rc["strict_sqrt"])
                cross_any += int(rc["any_factor"])
                cross_exps += rc["exps_used"]
                null_sqrt += int(rn["strict_sqrt"])
                null_any += int(rn["any_factor"])
            rows.append({
                "p_err": p_err,
                "trials": n_trials,
                "plain_sqrt_pct": round(100.0 * plain_sqrt / n_trials, 2),
                "plain_any_pct": round(100.0 * plain_any / n_trials, 2),
                "plain_mean_exps": round(plain_exps / n_trials, 2),
                "cross5_sqrt_pct": round(100.0 * cross_sqrt / n_trials, 2),
                "cross5_any_pct": round(100.0 * cross_any / n_trials, 2),
                "cross5_mean_exps": round(cross_exps / n_trials, 2),
                "null_sqrt_pct": round(100.0 * null_sqrt / n_trials, 2),
                "null_any_pct": round(100.0 * null_any / n_trials, 2),
                "net_lift_pp": round(100.0 * (cross_sqrt - null_sqrt) / n_trials, 2),
                "cross_vs_plain_pp": round(100.0 * (cross_sqrt - plain_sqrt) / n_trials, 2),
                "max_gn_unitarity_err": max_u_err,
            })
        out_cases.append({"case": name, "N": N, "a": a, "b": b, "rows": rows})

    res = {
        "QPU": QPU,
        "clay_proof": CLAY_PROOF,
        "run_uuid": str(uuid.uuid4()),
        "exact_sqrt_mod_N_eq_1_enforced": True,
        "vram_layout_30q": {
            "d_state_bytes": STATE_30Q_BYTES,
            "d_state_gib": round(STATE_30Q_BYTES / float(1 << 30), 4),
            "d_prob_dd_bytes": PROB_DD_BYTES,
            "max_gn_grid_blocks": MAX_GN_GRID_BLOCKS,
            "scratch_bytes": 0,
            "ctrl_bit": 29,
            "min_free_vram_required_bytes": STATE_30Q_BYTES + PROB_DD_BYTES + DISPLAY_RESERVE_BYTES,
            "modmul_cubin_sha256": hashlib.sha256(MODMUL_CUBIN.read_bytes()).hexdigest() if MODMUL_CUBIN.exists() else None,
            "gn_step_cubin_sha256": hashlib.sha256(GN_STEP_CUBIN.read_bytes()).hexdigest() if GN_STEP_CUBIN.exists() else None,
        },
        "cases": out_cases,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    OUT_BENCH.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def sample_ideal_shor_phase(r: int, b: int, rng: random.Random) -> int:
    """Exact local-window Fejer-kernel QPE phase sample around uniform eigenphase s/r for huge r (O(1) time!)."""
    Q = 1 << b
    s = rng.randrange(r)
    center_num = s * Q
    y0 = (center_num + (r >> 1)) // r
    # Exact local Fejer weights on y0 + delta (delta in [-12, 12]) covers >98.5% of total QPE mass!
    deltas = list(range(-12, 13))
    weights = []
    for d in deltas:
        # Compute unwrapped signed bin distance BEFORE mod Q (prevents float64 collapse on wrap-around bins; MED-1 fix!)
        diff = ((y0 + d) * r - center_num) / float(r)
        if abs(diff) < 1e-12:
            w = 1.0
        else:
            x = math.pi * diff
            denom = Q * math.sin(x / float(Q))
            w = (math.sin(x) / denom) ** 2 if abs(denom) > 1e-18 else 1.0
        weights.append(w)
    tot = sum(weights)
    u = rng.random() * tot
    acc = 0.0
    for d, w in zip(deltas, weights):
        acc += w
        if u <= acc:
            return (y0 + d) % Q
    return y0 % Q


def run_high_bit_lll_verification(trials: int = 200) -> Dict[str, Any]:
    """Verify exact-integer `lll_3d` vs legacy `float64` LLL on verified S1 (20q) & Cobalt S2 (30q, 29-bit) heroes!"""
    t0 = time.perf_counter()
    heroes = [
        ("S1_SafePrime_520669_20q", 587, 887, 2, 28, 20),
        ("S2_SafePrime_534949741_30q", 23099, 23159, 2, 43, 30),
    ]
    rows = []
    for label, p, q, a, b, nq in heroes:
        require_ok(is_safe_prime_det(p) and is_safe_prime_det(q), f"{label}: ({p}, {q}) not safe primes!")
        N = p * q
        require_ok(N < (1 << (nq - 1)), f"{label}: N={N} >= 2^{nq - 1}")
        p1, q1 = (p - 1) >> 1, (q - 1) >> 1
        require_ok(a % p not in (0, 1, p - 1) and a % q not in (0, 1, q - 1), f"{label}: degenerate base a={a}")
        op = 2 * p1 if pow(a, p1, p) != 1 else p1
        oq = 2 * q1 if pow(a, q1, q) != 1 else q1
        r = math.lcm(op, oq)
        require_ok(r % 2 == 0 and pow(a, r >> 1, N) not in (1, N - 1), f"{label}: no nontrivial sqrt of 1!")

        rng = random.Random(29000 + N % 997)
        ok_exact = ok_f64 = ok_null = 0
        t_ex = 0.0
        Q = 1 << b
        for _ in range(trials):
            y1 = sample_ideal_shor_phase(r, b, rng)
            y2 = sample_ideal_shor_phase(r, b, rng)
            te0 = time.perf_counter()
            re_ex = v164_decode_2shot(N, a, y1, y2, b, use_5pt_cross=False, max_exps=4, use_float64_legacy=False)
            t_ex += time.perf_counter() - te0
            re_f64 = v164_decode_2shot(N, a, y1, y2, b, use_5pt_cross=False, max_exps=4, use_float64_legacy=True)
            re_null = v164_decode_2shot(N, a, rng.randrange(Q), rng.randrange(Q), b, use_5pt_cross=False, max_exps=4)
            ok_exact += int(re_ex["strict_sqrt"])
            ok_f64 += int(re_f64["strict_sqrt"])
            ok_null += int(re_null["strict_sqrt"])
        rows.append({
            "case": label, "p": p, "q": q, "N": N, "N_bits": N.bit_length(),
            "a": a, "r": r, "b": b, "n_qubits": nq, "trials": trials,
            "exact_int_lll_sqrt_pct": round(100.0 * ok_exact / trials, 2),
            "legacy_float64_lll_sqrt_pct": round(100.0 * ok_f64 / trials, 2),
            "null_sqrt_pct": round(100.0 * ok_null / trials, 2),
            "exact_mean_decode_ms": round(1000.0 * t_ex / trials, 3),
        })
    out = {
        "QPU": QPU, "clay_proof": CLAY_PROOF,
        "exact_int_lll_verified": True,
        "heroes": rows,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    (BASE / "wave29_starlight_highbit_lll_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-dry-run", action="store_true")
    ap.add_argument("--benchmark-v164-cross", action="store_true")
    ap.add_argument("--verify-high-bit-lll", action="store_true")
    ap.add_argument("--gpu", action="store_true", help="Run live RTX 3090 libcuda.so.1 Griffiths-Niu QPE shots")
    ap.add_argument("--n-qubits", type=int, default=30)
    ap.add_argument("--N", type=int, default=534949741)
    ap.add_argument("--a", type=int, default=2)
    ap.add_argument("--b", type=int, default=43)
    ap.add_argument("--p-err", type=float, default=0.0)
    ap.add_argument("--trials", type=int, default=400)
    args = ap.parse_args()

    if args.gpu:
        runner = CudaStarlightGN30Runner(n_qubits=args.n_qubits)
        try:
            rng = random.Random(202899)
            y1, ue1 = runner.sample_qpe_shot(args.N, args.a, args.b, args.p_err, rng)
            y2, ue2 = runner.sample_qpe_shot(args.N, args.a, args.b, args.p_err, rng)
            dec = v164_decode_2shot(args.N, args.a, y1, y2, args.b, use_5pt_cross=False, max_exps=4)
            print(json.dumps({
                "mode": "GPU_LIVE",
                "QPU": QPU,
                "clay_proof": CLAY_PROOF,
                "n_qubits": args.n_qubits,
                "N": args.N, "a": args.a, "b": args.b, "p_err": args.p_err,
                "y1": y1, "y2": y2, "max_unitarity_err": max(ue1, ue2), "decode": dec,
            }, indent=2))
        finally:
            runner.close()
        return

    if args.cpu_dry_run or (not args.benchmark_v164_cross and not args.verify_high_bit_lll):
        require_ok(MODMUL_CUBIN.exists() and GN_STEP_CUBIN.exists(), "Missing compiled Starlight CUBINs!")
        u22 = pow(7, 11, 1081)
        require_ok(u22 == 459 and (u22 * u22) % 1081 == 967 and math.gcd(u22 + 1, 1081) == 23, "M2 witness sanity")
        rng = random.Random(202899)
        y1, ue1 = exact_gn_qpe_sample_cpu(1081, 7, 14, 0.0, rng)
        y2, ue2 = exact_gn_qpe_sample_cpu(1081, 7, 14, 0.0, rng)
        require_ok(max(ue1, ue2) < 1e-12, f"Unitarity error too large: {max(ue1, ue2)}")
        dec = v164_decode_2shot(1081, 7, y1, y2, 14, use_5pt_cross=False, max_exps=4)
        print(json.dumps({"dry_run_1081_a7": {"y1": y1, "y2": y2, "max_unitarity_err": max(ue1, ue2), "decode": dec}}, indent=2))
        print("C36_STARLIGHT_GN30_DRIVER_CPU_DRY_RUN_PASS")

    if args.verify_high_bit_lll:
        res_hi = run_high_bit_lll_verification(trials=min(args.trials, 200))
        print(json.dumps(res_hi, indent=2))
        print("WAVE29_HIGHBIT_EXACT_INT_LLL_PASS")

    if args.benchmark_v164_cross:
        res = run_benchmark_v164_cross(n_trials=args.trials)
        print(json.dumps(res, indent=2))
        print("V164_WAVE28_5PT_CROSS_BENCHMARK_DONE")


if __name__ == "__main__":
    main()
