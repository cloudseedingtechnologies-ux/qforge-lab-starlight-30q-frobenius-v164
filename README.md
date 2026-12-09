# qforge-lab-starlight-30q-frobenius-v164

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Classical statevector simulation (at most 30 qubits) of a Frobenius double-involution Griffiths–Niu QPE step, plus an exact-integer 3×3 LLL “V164” two-shot post-processor. The point of the package is to measure how much order-finding success comes from simulated measurement samples versus classical search alone — on toy moduli only.

Classical simulation only; no quantum hardware used.

## Key results

| Item | Value | Framing | Source |
|---|---|---|---|
| 20-qubit safe-prime product `N=587×887=520669` | exact-int LLL sqrt **91.0%** vs null **0.0%** (200 trials) | finite classical post-processing | `benchmarks/wave29_starlight_highbit_lll_audit.json` |
| 30-qubit safe-prime product `N=23099×23159=534949741` | exact-int LLL sqrt **83.5%** vs null **0.0%** (200 trials) | finite classical post-processing; toy-size only | same |
| Modmul involution kernel | `REG=31`, `STACK=0` | SASS-audited pre-silicon | `kernels/starlight_modmul_perm_sm86.cubin` |
| GN-QPE step kernel | `REG=18/46`, `STACK=0` | SASS-audited pre-silicon | `kernels/starlight_gn_qpe_step_sm86.cubin` |

Null baseline uses uniform random phases (`randrange(Q)`), not classical structure search. Success uses `sample_ideal_shor_phase` (ideal simulated measurement outcomes).

### Honesty note: larger runs and the bound comparison (added 2026-12-09)

The 91.0% / 83.5% rows above are the **first 200 draws** of the original audit. Seeded replays with more trials give lower, tighter numbers:

| Case | Register `b` | Trials | Success | Wilson 95% CI |
|---|---|---|---|---|
| 20-qubit `N=520669` (V164 sampler) | 28 | 2000 | 85.20% | [83.58, 86.69] |
| 30-qubit `N=534949741` (V164 sampler) | 43 | 2000 | 84.95% | [83.32, 86.45] |
| 20-qubit, exact Fejér sampler (V165) | 28 | 2000 | 82.55% | [80.82, 84.15] |
| 30-qubit, exact Fejér sampler (V165) | 43 | 2000 | 82.20% | [80.46, 83.81] |

- The V164 sampler renormalizes a ±12-bin window around each peak, which drops the tail mass (about 0.9% per shot) and in these runs lifts success by about 2.7 points. V165 samples the exact Fejér distribution (±256 bins, the remaining tail counted as a failure).
- Against the analytic success bounds for two-shot order recovery (Magdon-Ismail & Dong, [arXiv:2506.20527](https://arxiv.org/abs/2506.20527)) the V164 decoder sits about 13 points below the ~98% bound (M = 12–13) at this register length. The measured rate behaves like a post-processor that tolerates only 1–2 bins of phase error, which at this short register is not enough slack; the bound is not exceeded anywhere.
- Follow-up: [qforge-lab-starlight-v165-long-register](https://github.com/cloudseedingtechnologies-ux/qforge-lab-starlight-v165-long-register) lengthens the register. It reaches about 99% at `b ≈ 1.8·bitlen(r)` and 100% at `b ≥ 2·bitlen(r)+1` (2000 seeded trials per case, uniform nulls 0/2000).

## How to verify

```bash
python3 driver/c36_starlight_gn30_v164_driver.py --cpu-dry-run
python3 driver/c36_starlight_gn30_v164_driver.py --verify-high-bit-lll
python3 kernels/verify_starlight_modmul_perm_sm86.py
python3 kernels/verify_starlight_gn_qpe_step_sm86.py
```

Optional SASS check (needs `cuobjdump`):

```bash
cuobjdump --dump-resource-usage kernels/starlight_modmul_perm_sm86.cubin
cuobjdump --dump-resource-usage kernels/starlight_gn_qpe_step_sm86.cubin
```

## Layout

- `kernels/` — CUDA sources, cubins, and CPU verifiers
- `driver/` — V164 LLL / GN driver
- `lean/` — Lean #35/#36 supporting involution / division-free refinement
- `benchmarks/` — sealed JSON receipts
- `receipts/` — local replay logs

## Scope and limits

- No RSA/AES cryptanalysis claims. `534,949,741` is a toy modulus.
- Kernels are labeled SASS-audited + CPU-verified **pre-silicon** unless a live-silicon receipt is present (none in this repo).
- Results are finite classical experiments, not asymptotic algorithm claims.

## Related repos

Other public `qforge-lab-*` packages in this org:

- [qforge-lab-ai22-lean-affine-fonollosa](https://github.com/cloudseedingtechnologies-ux/qforge-lab-ai22-lean-affine-fonollosa) — Lean formalizations of an affine short discrete-log collision lemma and a Fonollosa upper-bound statement
- [qforge-lab-bb-circuits](https://github.com/cloudseedingtechnologies-ux/qforge-lab-bb-circuits) — Circuit-level checks for bivariate-bicycle qLDPC codes (schedules, Stim, DRAT)
- [qforge-lab-bb-codes](https://github.com/cloudseedingtechnologies-ux/qforge-lab-bb-codes) — Independent distance lower/upper checks for BB-144 and BB-192
- [qforge-lab-bb-w7-asymmetric-c34prep](https://github.com/cloudseedingtechnologies-ux/qforge-lab-bb-w7-asymmetric-c34prep) — Asymmetric weight-7 bivariate-bicycle constructions and prep artifacts
- [qforge-lab-bh4-catalog](https://github.com/cloudseedingtechnologies-ux/qforge-lab-bh4-catalog) — Catalog of BH4-related finite constructions and checkers
- [qforge-lab-c36-z127-exact-d16-and-peel-gate](https://github.com/cloudseedingtechnologies-ux/qforge-lab-c36-z127-exact-d16-and-peel-gate) — CPU-verified EXACT d ≥ 16 for two [[1778,56,≤64]] Z127 2BGA codes, plus a pre-silicon sm_86 peel-kernel gate
- [qforge-lab-carbon-lean-c34prep](https://github.com/cloudseedingtechnologies-ux/qforge-lab-carbon-lean-c34prep) — Carbon/Cobalt Lean 4.36 dual-kernel proof suite (#1–#50)
- [qforge-lab-fonollosa-n10-641-755](https://github.com/cloudseedingtechnologies-ux/qforge-lab-fonollosa-n10-641-755) — Fonollosa N_min(10) band receipts for moduli 641–755
- [qforge-lab-fonollosa-n10-closure-1016](https://github.com/cloudseedingtechnologies-ux/qforge-lab-fonollosa-n10-closure-1016) — Conditional exact settlement N_min(10)=1016 with 569–1015 chain
- [qforge-lab-fonollosa-n11-analytic-1028](https://github.com/cloudseedingtechnologies-ux/qforge-lab-fonollosa-n11-analytic-1028) — Lean N_min(11) ≥ 1028 analytic kill and mod-8 cap c_8 ≤ 4
- [qforge-lab-fonollosa-n11-analytic-1038-lean50](https://github.com/cloudseedingtechnologies-ux/qforge-lab-fonollosa-n11-analytic-1038-lean50) — Lean proofs #44–#50: machine-checked N_min(11) ≥ 1038 (50/50 dual-kernel vault)
- [qforge-lab-j1j2-singlet-triplet-crossing-brackets](https://github.com/cloudseedingtechnologies-ux/qforge-lab-j1j2-singlet-triplet-crossing-brackets) — Certified singlet-triplet crossing brackets for the J1-J2 Heisenberg ring, N = 16–34
- [qforge-lab-lean-fonollosa-bb](https://github.com/cloudseedingtechnologies-ux/qforge-lab-lean-fonollosa-bb) — Lean + ledger tooling around Fonollosa / BB finite results
- [qforge-lab-lean-qpe](https://github.com/cloudseedingtechnologies-ux/qforge-lab-lean-qpe) — Lean formalizations of QPE coset law and Shor end-to-end lemmas
- [qforge-lab-nonabelian-2bga-w8-sl2f8-z127](https://github.com/cloudseedingtechnologies-ux/qforge-lab-nonabelian-2bga-w8-sl2f8-z127) — Non-abelian 2BGA / SL(2,F8) distance frontier (exact and upper bounds)
- [qforge-lab-nonabelian-frobenius-bb-w7](https://github.com/cloudseedingtechnologies-ux/qforge-lab-nonabelian-frobenius-bb-w7) — Non-abelian Frobenius BB codes with exact zero-DRAT distances
- [qforge-lab-shor-credit-study](https://github.com/cloudseedingtechnologies-ux/qforge-lab-shor-credit-study) — Finite classical Shor post-processing credit study with null baselines
- [qforge-lab-starlight-lightning](https://github.com/cloudseedingtechnologies-ux/qforge-lab-starlight-lightning) — Starlight/Lightning quantum-language and simulation stack artifacts
- [qforge-lab-starlight-v165-long-register](https://github.com/cloudseedingtechnologies-ux/qforge-lab-starlight-v165-long-register) — V164 two-shot decoder with a longer phase register (2000 seeded trials, bound comparison)
- [qforge-lab-symons192-exact-d16-closure](https://github.com/cloudseedingtechnologies-ux/qforge-lab-symons192-exact-d16-closure) — EXACT distance d=16 closure for Symons-192 [[192,20]]
- [qforge-lab-symons192-w15-cover-c33](https://github.com/cloudseedingtechnologies-ux/qforge-lab-symons192-w15-cover-c33) — DRAT-certified d≥15 cover ledger for Symons-192 (pre-exact-d16)
- [qforge-lab-zerospill-sm86-gpu-engines](https://github.com/cloudseedingtechnologies-ux/qforge-lab-zerospill-sm86-gpu-engines) — Zero-spill sm_86 GPU engines: live Fonollosa beachhead + pre-silicon stacks

## License

MIT — see [`LICENSE`](LICENSE).
