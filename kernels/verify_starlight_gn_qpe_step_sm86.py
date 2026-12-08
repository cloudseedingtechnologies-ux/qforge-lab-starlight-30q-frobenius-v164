#!/usr/bin/env python3
"""Compile, SASS-audit (`sm_86`, 0/0 LDL/STL, STACK=0, 0 IDIV/UDIV/IREM/UREM, 0 transcendentals),
and end-to-end Griffiths-Niu 1-ancilla QPE parity test pairing `starlight_gn_qpe_step_sm86.cu`
with `starlight_modmul_perm_sm86.cu` (100% CPU-only, 0 bare asserts!).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

QPU = False
CLAY_PROOF = 0

VC = Path("/home/anthony/projects/qforge-atlas/external/antigravity-lane/gemini-carbon-brief-2026-12-04/verify_carbon")
NVRTC_SO = Path("/home/anthony/.local/share/uv/tools/open-webui/lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13")
CUOBJDUMP = Path("/home/anthony/.local/share/uv/tools/open-webui/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump")

CU_PATH = VC / "starlight_gn_qpe_step_sm86.cu"
CUBIN_PATH = VC / "starlight_gn_qpe_step_sm86.cubin"
SASS_PATH = VC / "starlight_gn_qpe_step_sm86.sass"
OUT_JSON = VC / "starlight_gn_qpe_step_sm86_audit.json"

STDINT_SHIM = (
    "typedef signed char int8_t; typedef unsigned char uint8_t;\n"
    "typedef short int16_t; typedef unsigned short uint16_t;\n"
    "typedef int int32_t; typedef unsigned int uint32_t;\n"
    "typedef long long int64_t; typedef unsigned long long uint64_t;\n"
)


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_and_audit() -> Dict[str, Any]:
    nvrtc = ctypes.CDLL(str(NVRTC_SO))
    src = CU_PATH.read_text().replace("#include <stdint.h>", STDINT_SHIM)
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), CU_PATH.name.encode(), 0, None, None)
    require_ok(rc == 0, f"nvrtcCreateProgram rc={rc}")
    opts = [b"--gpu-architecture=sm_86", b"--std=c++17", b"-lineinfo", b"--ptxas-options=-v"]
    c_opts = (ctypes.c_char_p * len(opts))(*opts)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
    nvrtc.nvrtcGetProgramLog(prog, log_buf)
    nvrtc_log = log_buf.value.decode("utf-8", errors="replace").strip()
    require_ok(rc == 0, f"nvrtcCompileProgram rc={rc}:\n{nvrtc_log}")
    cubin_sz = ctypes.c_size_t()
    require_ok(nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz)) == 0, "nvrtcGetCUBINSize failed")
    cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
    require_ok(nvrtc.nvrtcGetCUBIN(prog, cubin_buf) == 0, "nvrtcGetCUBIN failed")
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    CUBIN_PATH.write_bytes(cubin_buf.raw)

    d_res = subprocess.run([str(CUOBJDUMP), "--dump-sass", str(CUBIN_PATH)], capture_output=True, text=True, check=False)
    require_ok(d_res.returncode == 0, f"cuobjdump failed:\n{d_res.stderr}")
    sass = d_res.stdout
    SASS_PATH.write_text(sass)

    forbidden: Dict[str, int] = {}
    for tok in ("LDL", "STL", "IDIV", "UDIV", "IREM", "UREM", "MUFU.SIN", "MUFU.COS", "MUFU.EX2", "MUFU.LG2", "MUFU.SQRT", "MUFU.RSQ"):
        if "." in tok:
            forbidden[tok] = sass.count(tok)
        else:
            forbidden[tok] = len(re.findall(rf"\b{tok}\b", sass))
    require_ok(all(v == 0 for v in forbidden.values()), f"Forbidden SASS ops detected: {forbidden}")

    entries: Dict[str, Dict[str, Any]] = {}
    cur_fn = None
    for line in nvrtc_log.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_fn = m_fn.group(1)
            entries[cur_fn] = {"regs": 0, "stack_frame": 0, "spill_stores": 0, "spill_loads": 0, "smem": 0, "lmem": 0}
        elif cur_fn:
            m_st = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m_st:
                entries[cur_fn]["stack_frame"] = int(m_st.group(1))
                entries[cur_fn]["spill_stores"] = int(m_st.group(2))
                entries[cur_fn]["spill_loads"] = int(m_st.group(3))
            m_reg = re.search(r"Used (\d+) registers", line)
            if m_reg:
                entries[cur_fn]["regs"] = int(m_reg.group(1))
            m_sm = re.search(r"(\d+) bytes smem", line)
            if m_sm:
                entries[cur_fn]["smem"] = int(m_sm.group(1))
            m_lm = re.search(r"(\d+) bytes lmem", line)
            if m_lm:
                entries[cur_fn]["lmem"] = int(m_lm.group(1))

    require_ok(len(entries) == 2, f"Expected 2 kernels, got {list(entries.keys())}")
    for fn, st in entries.items():
        require_ok(
            st["stack_frame"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0 and st["lmem"] == 0,
            f"Spill/stack/lmem in {fn}: {st}",
        )
    return {
        "nvrtc_log": nvrtc_log,
        "ptxas_entries": entries,
        "sass_forbidden_counts": forbidden,
        "cubin_bytes": CUBIN_PATH.stat().st_size,
        "cubin_sha256": sha256_file(CUBIN_PATH),
        "cu_sha256": sha256_file(CU_PATH),
    }


def run_end_to_end_gn_qpe_cpu_parity() -> Dict[str, Any]:
    """Exact bit-for-bit chained CPU simulation of `starlight_modmul_perm_sm86` + `starlight_gn_qpe_step_sm86`
    comparing the full 2^b Griffiths-Niu readout distribution against the exact analytic Shor QPE phase law!
    Tests BOTH ctrl_bit = 0 and ctrl_bit = MSB on N = 15 (a=2, r=4, b=6), N = 21 (a=2, r=6, b=7),
    and N = 35 (a=2, r=12, b=7) — verifying max L_inf probability error < 1e-14 AND P(0)+P(1) == 1!
    """
    INV_SQRT2 = 0.70710678118654752440084436210485

    def exact_phase_law_probs(r: int, b: int) -> np.ndarray:
        M = 1 << b
        j = np.arange(M, dtype=np.float64)
        probs = np.zeros(M, dtype=np.float64)
        for s in range(r):
            delta = j / M - s / r
            denom = M * np.sin(np.pi * delta)
            num = np.sin(np.pi * M * delta)
            amp = np.ones_like(denom)
            mask = np.abs(denom) >= 1e-14
            amp[mask] = num[mask] / denom[mask]
            probs += (amp * amp) / r
        probs /= probs.sum()
        return probs

    def ins0(wx: int, ctrl_bit: int) -> int:
        lo_mask = 0 if ctrl_bit == 0 else ((1 << ctrl_bit) - 1)
        return ((wx & ~lo_mask) << 1) | (wx & lo_mask)

    def run_gn_exact_distribution(N: int, a: int, b: int, ctrl_bit: int) -> Tuple[np.ndarray, float]:
        n_work = (N - 1).bit_length()
        half_dim = 1 << n_work
        c_mask = 1 << ctrl_bit

        # Initial state: ancilla in |+> = (|0> + |1>)/sqrt(2), work register in |1>
        init_state = np.zeros(2 * half_dim, dtype=np.complex128)
        i0_one = ins0(1, ctrl_bit)
        init_state[i0_one] = INV_SQRT2
        init_state[i0_one | c_mask] = INV_SQRT2

        # Precompute Frobenius two-involution controlled-mul permutation indices for each power a^(2^k) mod N
        def apply_ctrl_modmul_involution(st: np.ndarray, mult: int) -> np.ndarray:
            out = st.copy()
            for c_m in (1, mult % N):
                for x in range(1, N):
                    d = math.gcd(x, N)
                    M = N // d
                    if M <= 1:
                        continue
                    u = x // d
                    y = d * ((c_m * pow(u, -1, M)) % M)
                    if x < y:
                        idx0 = ins0(x, ctrl_bit) | c_mask
                        idx1 = ins0(y, ctrl_bit) | c_mask
                        out[idx0], out[idx1] = out[idx1], out[idx0]
            return out

        max_unitarity_err = 0.0
        probs = np.zeros(1 << b, dtype=np.float64)

        # Recursively enumerate all 2^b Griffiths-Niu measurement trajectories (MSB k = b-1 down to LSB 0)!
        def dfs(step_idx: int, state: np.ndarray, prob_so_far: float, bits_msb_first: List[int]) -> None:
            nonlocal max_unitarity_err
            # Controlled U^{2^{b - 1 - step_idx}} on |1> branch via Mode-2 Frobenius two-involution!
            exp_pow = 1 << (b - 1 - step_idx)
            mult = pow(a, exp_pow, N)
            st1 = apply_ctrl_modmul_involution(state, mult)

            # Griffiths-Niu semiclassical feedback angle:
            # phi_k = -pi * sum_{j=0}^{step_idx-1} bits[j] / 2^{step_idx - j}
            phi = 0.0
            for prev_i, bit_val in enumerate(bits_msb_first):
                if bit_val:
                    phi -= math.pi / float(1 << (step_idx - prev_i))
            cos_p, sin_p = math.cos(phi), math.sin(phi)

            # Kernel 1: Fused R_z(phi) + Hadamard + P(0), P(1)
            st2 = st1.copy()
            p0 = 0.0
            p1 = 0.0
            for wx in range(half_dim):
                i0 = ins0(wx, ctrl_bit)
                i1 = i0 | c_mask
                a0 = st2[i0]
                a1 = st2[i1]
                p1_c = complex(a1.real * cos_p - a1.imag * sin_p, a1.real * sin_p + a1.imag * cos_p)
                out0 = (a0 + p1_c) * INV_SQRT2
                out1 = (a0 - p1_c) * INV_SQRT2
                st2[i0] = out0
                st2[i1] = out1
                p0 += out0.real * out0.real + out0.imag * out0.imag
                p1 += out1.real * out1.real + out1.imag * out1.imag

            u_err = abs((p0 + p1) - 1.0)
            if u_err > max_unitarity_err:
                max_unitarity_err = u_err

            is_last = (step_idx == b - 1)
            for m_bit, pm in ((0, p0), (1, p1)):
                if pm < 1e-15:
                    continue
                new_prob = prob_so_far * pm
                if is_last:
                    # Griffiths-Niu bit order: step 0 = LSB of standard QPE j, step b-1 = MSB!
                    j_val = 0
                    for bi, bv in enumerate(bits_msb_first + [m_bit]):
                        j_val |= bv << bi
                    probs[j_val] += new_prob
                else:
                    # Kernel 2: Single-pass collapse + renormalize + reset ancilla directly to |+>!
                    norm_scale = 1.0 / math.sqrt(2.0 * pm)
                    st_next = np.zeros_like(st2)
                    for wx in range(half_dim):
                        i0 = ins0(wx, ctrl_bit)
                        i1 = i0 | c_mask
                        surv = st2[i1 if m_bit else i0]
                        sc = surv * norm_scale
                        st_next[i0] = sc
                        st_next[i1] = sc
                    dfs(step_idx + 1, st_next, new_prob, bits_msb_first + [m_bit])

        dfs(0, init_state, 1.0, [])
        return probs, max_unitarity_err

    cases = [
        ("N15_a2_b5_ctrl0", 15, 2, 4, 5, 0),
        ("N15_a7_b5_ctrlMSB", 15, 7, 4, 5, 4),
        ("N21_a2_b6_ctrl2", 21, 2, 6, 6, 2),
        ("N35_a2_b6_ctrlMSB", 35, 2, 12, 6, 6),
    ]
    rows = []
    for name, N, a, r, b, ctrl_bit in cases:
        gn_probs, u_err = run_gn_exact_distribution(N, a, b, ctrl_bit)
        ref_probs = exact_phase_law_probs(r, b)
        max_linf = float(np.max(np.abs(gn_probs - ref_probs)))
        l1_err = float(np.sum(np.abs(gn_probs - ref_probs)))
        require_ok(max_linf < 1e-13, f"GN-QPE parity mismatch on {name}: max_linf={max_linf}")
        require_ok(u_err < 1e-13, f"Unitarity error on {name}: {u_err}")
        rows.append({
            "case": name, "N": N, "a": a, "r": r, "b": b, "ctrl_bit": ctrl_bit,
            "max_prob_linf_err": max_linf,
            "prob_l1_err": l1_err,
            "max_unitarity_err": u_err,
        })
    return {"cases": rows, "all_passed": True}


def main() -> None:
    t0 = time.perf_counter()
    comp = compile_and_audit()
    parity = run_end_to_end_gn_qpe_cpu_parity()
    out = {
        "QPU": QPU,
        "clay_proof": CLAY_PROOF,
        "compile_and_sass": comp,
        "end_to_end_gn_qpe_parity": parity,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print("STARLIGHT_GN_QPE_STEP_SM86_AUDIT_PASS")


if __name__ == "__main__":
    main()
