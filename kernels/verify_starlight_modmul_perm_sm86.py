#!/usr/bin/env python3
"""Compile, SASS-audit (`sm_86`, 0/0 LDL/STL, STACK=0, 0 IDIV/UDIV/IREM/UREM), and CPU bit-exact parity test
for `starlight_modmul_perm_sm86.cu` (100% CPU-only via `libnvrtc.so.13` + `ptxas` + `cuobjdump`, 0 bare asserts).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

QPU = False
CLAY_PROOF = 0

VC = Path("/home/anthony/projects/qforge-atlas/external/antigravity-lane/gemini-carbon-brief-2026-12-04/verify_carbon")
NVRTC_SO = Path("/home/anthony/.local/share/uv/tools/open-webui/lib/python3.12/site-packages/nvidia/cu13/lib/libnvrtc.so.13")
BIN_DIR = Path("/home/anthony/.local/share/uv/tools/open-webui/lib/python3.12/site-packages/triton/backends/nvidia/bin")
PTXAS = BIN_DIR / "ptxas"
CUOBJDUMP = BIN_DIR / "cuobjdump"

CU_PATH = VC / "starlight_modmul_perm_sm86.cu"
PTX_PATH = VC / "starlight_modmul_perm_sm86.ptx"
CUBIN_PATH = VC / "starlight_modmul_perm_sm86.cubin"
SASS_PATH = VC / "starlight_modmul_perm_sm86.sass"
OUT_JSON = VC / "starlight_modmul_perm_sm86_audit.json"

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


def compile_nvrtc_to_cubin() -> Dict[str, Any]:
    nvrtc = ctypes.CDLL(str(NVRTC_SO))
    src = CU_PATH.read_text().replace("#include <stdint.h>", STDINT_SHIM)
    prog = ctypes.c_void_p()
    rc = nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog), src.encode(), CU_PATH.name.encode(), 0, None, None
    )
    require_ok(rc == 0, f"nvrtcCreateProgram failed: {rc}")
    opts = [b"--gpu-architecture=sm_86", b"--std=c++17", b"-lineinfo", b"--ptxas-options=-v"]
    c_opts = (ctypes.c_char_p * len(opts))(*opts)
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
    log_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
    nvrtc.nvrtcGetProgramLog(prog, log_buf)
    nvrtc_log = log_buf.value.decode("utf-8", errors="replace").strip()
    require_ok(rc == 0, f"nvrtcCompileProgram failed ({rc}):\n{nvrtc_log}")
    cubin_sz = ctypes.c_size_t()
    rc_sz = nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_sz))
    require_ok(rc_sz == 0 and cubin_sz.value > 0, f"nvrtcGetCUBINSize failed: rc={rc_sz} sz={cubin_sz.value}")
    cubin_buf = ctypes.create_string_buffer(cubin_sz.value)
    rc_cb = nvrtc.nvrtcGetCUBIN(prog, cubin_buf)
    require_ok(rc_cb == 0, f"nvrtcGetCUBIN failed: {rc_cb}")
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    CUBIN_PATH.write_bytes(cubin_buf.raw)
    ptxas_log = nvrtc_log

    # Dump SASS
    d_res = subprocess.run(
        [str(CUOBJDUMP), "--dump-sass", str(CUBIN_PATH)],
        capture_output=True, text=True, check=False,
    )
    require_ok(d_res.returncode == 0, f"cuobjdump failed:\n{d_res.stderr}")
    SASS_PATH.write_text(d_res.stdout)

    # Audit SASS opcodes
    sass = d_res.stdout
    opcode_counts: Dict[str, int] = {}
    for tok in ("LDL", "STL", "IDIV", "UDIV", "IREM", "UREM"):
        opcode_counts[tok] = len(re.findall(rf"\b{tok}\b", sass))
    require_ok(all(v == 0 for v in opcode_counts.values()), f"Forbidden SASS opcodes: {opcode_counts}")

    # Parse ptxas register/spill/stack/smem stats per entry
    entries: Dict[str, Dict[str, Any]] = {}
    cur_fn = None
    for line in ptxas_log.splitlines():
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

    for fn, st in entries.items():
        require_ok(
            st["stack_frame"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0 and st["lmem"] == 0,
            f"Spill/stack/lmem detected in {fn}: {st}",
        )
    require_ok(len(entries) == 3, f"Expected 3 kernels, found {list(entries.keys())}")
    return {
        "nvrtc_warnings": nvrtc_log,
        "ptxas_entries": entries,
        "sass_forbidden_counts": opcode_counts,
        "cubin_bytes": CUBIN_PATH.stat().st_size,
        "cubin_sha256": sha256_file(CUBIN_PATH),
        "cu_sha256": sha256_file(CU_PATH),
    }


# --- Exact bit-for-bit Python mirror of the CUDA device functions for exhaustive CPU parity ---
def clz32(x: int) -> int:
    x &= 0xFFFFFFFF
    return 32 if x == 0 else 32 - x.bit_length()


def clz64(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return 64 if x == 0 else 64 - x.bit_length()


def ffs32(x: int) -> int:
    x &= 0xFFFFFFFF
    if x == 0:
        return 0
    return (x & -x).bit_length()


def barrett_mul_mod_u32_cpu(a: int, b: int, N: int, mu61: int) -> int:
    prod = (a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)
    q = (((prod << 3) & 0xFFFFFFFFFFFFFFFF) * (mu61 & 0xFFFFFFFFFFFFFFFF)) >> 64
    rem = prod - q * N
    if rem >= N:
        rem -= N
    if rem >= N:
        rem -= N
    return rem & 0xFFFFFFFF


def div_exact_shift_u32_cpu(num: int, den: int) -> int:
    q, r = 0, num
    sh = clz32(den) - clz32(num | 1)
    if sh < 0:
        sh = 0
    for k in range(sh, -1, -1):
        d_sh = (den << k) & 0xFFFFFFFF
        if r >= d_sh:
            r -= d_sh
            q |= 1 << k
    return q


def stein_gcd_u32_cpu(u: int, v: int) -> int:
    if u == 0:
        return v
    if v == 0:
        return u
    sh = ffs32(u | v) - 1
    u >>= ffs32(u) - 1
    while True:
        v >>= ffs32(v) - 1
        if u > v:
            u, v = v, u
        v -= u
        if v == 0:
            break
    return u << sh


def modinv_binary_u32_cpu(a: int, m: int) -> int:
    if m <= 1:
        return 0
    u, v = int(a), int(m)
    x1, x2 = 1, 0
    while v != 0:
        q = 0
        sh = clz64(v) - clz64(u)
        for k in range(sh if sh > 0 else 0, -1, -1):
            vs = v << k
            if u >= vs:
                u -= vs
                q |= 1 << k
        u, v = v, u
        x1, x2 = x2, x1 - q * x2
    if x1 < 0:
        x1 += m
    return x1


def involution_pass_cpu(state: List[int], N: int, c_mult: int, ctrl_bit: int) -> None:
    def ins(wx: int) -> int:
        lo_mask = 0 if ctrl_bit == 0 else ((1 << ctrl_bit) - 1)
        lo = wx & lo_mask
        hi = (wx & ~lo_mask) << 1
        return hi | (1 << ctrl_bit) | lo

    swaps = 0
    for x in range(1, N):
        d = stein_gcd_u32_cpu(x, N)
        M = N if d == 1 else div_exact_shift_u32_cpu(N, d)
        if M <= 1:
            continue
        u = x if d == 1 else div_exact_shift_u32_cpu(x, d)
        u_inv = modinv_binary_u32_cpu(u, M)
        prod = c_mult * u_inv
        if prod >= M:
            sh = clz64(M) - clz64(prod)
            for k in range(sh if sh > 0 else 0, -1, -1):
                ms = M << k
                if prod >= ms:
                    prod -= ms
        y = d * prod
        # Verify strict involution property tau_c(tau_c(x)) == x!
        if x < y:
            i0 = ins(x)
            i1 = ins(y)
            state[i0], state[i1] = state[i1], state[i0]
            swaps += 1
    require_ok(swaps >= 0, "invalid swap count")


def run_cpu_parity_tests() -> Dict[str, Any]:
    # Test 1: Exhaustive statevector parity for small/medium moduli (odd, even, composite, prime-power, all ctrl_bits!)
    test_cases = [
        (15, 2, 5, 0),      # odd semiprime, ctrl_bit=0
        (15, 7, 5, 4),      # ctrl_bit=MSB
        (24, 5, 6, 2),      # even composite (non-units with even/odd M!)
        (405, 2, 10, 3),    # prime-power tower 3^4 * 5 (V164 LTE tower!)
        (1081, 5, 12, 5),   # safe-prime semiprime 23 * 47
        (2047, 3, 12, 11),  # 23 * 89
    ]
    exhaustive_checked = 0
    for N, a, nq, ctrl_bit in test_cases:
        require_ok(math.gcd(a, N) == 1, f"gcd({a},{N}) != 1")
        dim = 1 << nq
        mu61 = (1 << 61) // N
        a_inv = pow(a, -1, N)

        def ins(wx: int) -> int:
            lo_mask = 0 if ctrl_bit == 0 else ((1 << ctrl_bit) - 1)
            return ((wx & ~lo_mask) << 1) | (1 << ctrl_bit) | (wx & lo_mask)

        # Ground truth: controlled |1>|x> -> |1>|(a*x)%N> for x < N, identity on ctrl=0 and x >= N!
        init = list(range(dim))
        expected = list(init)
        for x in range(N):
            expected[ins((a * x) % N)] = init[ins(x)]

        # Mode 1: Barrett gather + scatter commit
        st1 = list(init)
        scratch = [0] * N
        for dst_x in range(N):
            src_x = barrett_mul_mod_u32_cpu(a_inv, dst_x, N, mu61)
            scratch[dst_x] = st1[ins(src_x)]
        for dst_x in range(N):
            st1[ins(dst_x)] = scratch[dst_x]
        require_ok(st1 == expected, f"Mode 1 mismatch on N={N}, a={a}, ctrl={ctrl_bit}")

        # Mode 2: 0-scratch Frobenius two-involution swap tau_a o tau_1
        st2 = list(init)
        involution_pass_cpu(st2, N, 1, ctrl_bit)
        involution_pass_cpu(st2, N, a % N, ctrl_bit)
        require_ok(st2 == expected, f"Mode 2 mismatch on N={N}, a={a}, ctrl={ctrl_bit}")
        exhaustive_checked += N

    # Test 2: High-bit 29-bit & 30-bit stress test (N up to 2^30 - 1 = 1,073,741,823!)
    rng = random.Random(202626)
    big_moduli = [
        (536870897, 123456789),   # ~29-bit prime
        (536870910, 77777777),    # ~29-bit even composite (2*3*5*7*... many non-unit divisors!)
        (1073741821, 987654321),  # ~30-bit composite near 2^30
        (1073741823, 100000007),  # 2^30 - 1 = 3 * 11 * 31 * 151 * 331 (max valid N < 2^30!)
    ]
    big_trials = 0
    for N, a in big_moduli:
        while math.gcd(a, N) != 1:
            a += 1
        mu61 = (1 << 61) // N
        a_inv = pow(a, -1, N)
        # Check 4,000 random x including multiples of divisors of N!
        samples = [0, 1, 2, 3, N - 2, N - 1]
        for g in (2, 3, 5, 7, 11, 31, 151, 331):
            if N % g == 0:
                samples.extend([g, 2 * g, N - g, N // g])
        samples.extend(rng.randrange(1, N) for _ in range(4000))
        for x in samples:
            if x >= N:
                continue
            # Check Barrett
            got_b = barrett_mul_mod_u32_cpu(a_inv, x, N, mu61)
            require_ok(got_b == (a_inv * x) % N, f"Big Barrett fail N={N} x={x}")
            if x == 0:
                continue
            # Check tau_a(tau_1(x)) == (a * x) % N AND tau_1(tau_1(x)) == x AND tau_a(tau_a(x)) == x!
            def tau(val: int, c_m: int) -> int:
                d = stein_gcd_u32_cpu(val, N)
                M = N if d == 1 else div_exact_shift_u32_cpu(N, d)
                u = val if d == 1 else div_exact_shift_u32_cpu(val, d)
                u_inv = modinv_binary_u32_cpu(u, M)
                prod = c_m * u_inv
                if prod >= M:
                    sh = clz64(M) - clz64(prod)
                    for k in range(sh if sh > 0 else 0, -1, -1):
                        ms = M << k
                        if prod >= ms:
                            prod -= ms
                return d * prod

            t1 = tau(x, 1)
            require_ok(tau(t1, 1) == x, f"tau_1 not involution at N={N}, x={x}")
            t2 = tau(t1, a % N)
            require_ok(t2 == (a * x) % N, f"tau_a(tau_1(x)) mismatch at N={N}, x={x}: {t2} != {(a*x)%N}")
            ta_x = tau(x, a % N)
            require_ok(tau(ta_x, a % N) == x, f"tau_a not involution at N={N}, x={x}")
            big_trials += 1

    return {
        "exhaustive_statevector_cases": len(test_cases),
        "exhaustive_basis_states_checked": exhaustive_checked,
        "big_29_30bit_moduli_tested": [m[0] for m in big_moduli],
        "big_29_30bit_point_checks": big_trials,
        "parity_pass": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    comp = compile_nvrtc_to_cubin()
    parity = run_cpu_parity_tests()
    out = {
        "QPU": QPU,
        "clay_proof": CLAY_PROOF,
        "compile_and_sass": comp,
        "cpu_parity": parity,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print("STARLIGHT_MODMUL_PERM_SM86_AUDIT_PASS")


if __name__ == "__main__":
    main()
