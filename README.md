# qforge-lab-starlight-30q-frobenius-v164

Classical statevector simulation (`<= 30` qubits) + V164 2-shot exact-integer 3×3 LLL post-processing research.

## Guardrails
- `QPU = false` | `clay_proof = 0`
- **No cryptanalysis / RSA / AES compromise claims.** Factoring `534,949,741 = 23099×23159` is a toy-size demonstration.
- No quantum-supremacy claims
- Aliases: `node-a` / `node-b` / `qforge-lab`

## Kernels (SASS-audited + CPU-verified PRE-SILICON)
`kernels/` — zero-scratch Frobenius double-involution modmul (`REG=31`) and GN-QPE step (`REG=18/46`); `STACK=0`, `0 LDL/STL/IDIV/UDIV`. Formally supported by Lean #35/#36 in `lean/`.

## Post-processing
`driver/c36_starlight_gn30_v164_driver.py` — exact-integer `lll_3d` and V164 2-shot decoder.
Replay (E-cores): 20-bit `587×887` → `91.0%` exact sqrt vs `0.0%` null; 29-bit safe-prime product → `83.5%` vs `0.0%` null.
Quantum-credit guard: success uses `sample_ideal_shor_phase` (simulated measurement samples); null uses uniform random phases (`randrange(Q)`), not classical search.
