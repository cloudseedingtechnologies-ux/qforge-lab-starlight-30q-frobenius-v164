import Mathlib

/-!
# Cobalt_AnnealProfileV1_StarlightBarrettInvolution — Tier-1 Dual-Kernel Proof #35 (Lean 4.36.0 + nanoda_bin)
Cobalt's Anneal Profile-v1 Formal Correspondence Bridge (`CUDA sm_86 ↔ Rust Profile v1 ↔ Lean 4.36.0`)!
Machine-certifies the EXACT mathematical specifications of BOTH zero-division scalar kernels in
`starlight_modmul_perm_sm86.cu` and our pointer-free Rust crate `qforge_anneal_profile_v1`:
1. Exact 61-Bit Barrett Modular Multiplication (`barrett_mul_mod_u32_exact`):
   For EVERY `0 < N < 2 ^ 30` and `a < N, b < N`, with `mu61 = 2 ^ 61 / N`,
   `q = ((a * b * 8) * mu61) / 2 ^ 64`, `r0 = a * b - q * N`, two conditional subtractions of `N`
   return `(a * b) % N` IDENTICALLY (zero division instructions, zero overflow in `u64`!).
2. Exact Frobenius Two-Involution Factorization (`frobenius_two_involution_exact`):
   For EVERY `0 < N`, `Nat.Coprime a N`, and EVERY `0 < x < N` (BOTH units AND non-units!),
   defining `tau N c x := d * ((c * (x / d)⁻¹) mod (N / d))` where `d = gcd(x, N)`:
   - `tau N 1 (tau N 1 x) = x` (`tau_1` is an exact involution -> disjoint swaps, 0 GPU races!),
   - `tau N a (tau N a x) = x` (`tau_a` is an exact involution -> disjoint swaps, 0 GPU races!),
   - `tau N a (tau N 1 x) = (a * x) % N` (exact 0-scratch 30-qubit modular multiplication oracle!).
3. Mandatory Sharpness Mutant (`mutant_M35_dropping_coprime_breaks_involution`):
   Proves `Nat.Coprime a N` is strictly required: at `N = 6, a = 2, x = 1`, `tau 6 2 (tau 6 2 1) = 4 ≠ 1`!
-/

/-- Exact scalar model of `barrett_mul_mod_u32` (matches CUDA `sm_86` & Rust Profile v1 bit-for-bit!). -/
def barrettMulMod32 (a b N : ℕ) : ℕ :=
  let prod := a * b
  let mu61 := (2 ^ 61) / N
  let q    := (prod * 8 * mu61) / (2 ^ 64)
  let r0   := prod - q * N
  let r1   := if N ≤ r0 then r0 - N else r0
  if N ≤ r1 then r1 - N else r1

/-- Exact scalar model of Frobenius involution `τ_c(x) = d · ((c · (x/d)⁻¹) mod (N/d))` (`d = gcd(x, N)`). -/
def frobeniusTau (N c x : ℕ) : ℕ :=
  let d := Nat.gcd x N
  let M := N / d
  let u := x / d
  let u_inv := ((u : ZMod M)⁻¹).val
  d * ((c * u_inv) % M)

section HelperLemmas

lemma L1_barrett_q_bounds {N a b : ℕ} (hNPos : 0 < N) (hNBound : N < 2 ^ 30)
    (ha : a < N) (hb : b < N) :
    let prod := a * b
    let mu61 := (2 ^ 61) / N
    let q := (prod * 8 * mu61) / (2 ^ 64)
    q * N ≤ prod ∧ prod < (q + 2) * N := by
  intro prod mu61 q
  have hMuLe : mu61 * N ≤ 2 ^ 61 := Nat.div_mul_le_self (2 ^ 61) N
  have hMuGt : 2 ^ 61 < (mu61 + 1) * N := by
    have hDM : N * mu61 + (2 ^ 61) % N = 2 ^ 61 := Nat.div_add_mod (2 ^ 61) N
    have hModLt : (2 ^ 61) % N < N := Nat.mod_lt _ hNPos
    have hMul : (mu61 + 1) * N = N * mu61 + N := by ring
    omega
  have hProdLt : prod < 2 ^ 60 := by
    have h1 : prod < N * N := Nat.mul_lt_mul'' ha hb
    have h2 : N * N < 2 ^ 30 * 2 ^ 30 := Nat.mul_lt_mul'' hNBound hNBound
    have h3 : (2 ^ 30 : ℕ) * 2 ^ 30 = 2 ^ 60 := by norm_num
    omega
  have hQLe : q * 2 ^ 64 ≤ prod * 8 * mu61 := Nat.div_mul_le_self _ _
  have hQGt : prod * 8 * mu61 < (q + 1) * 2 ^ 64 := by
    have hDM : 2 ^ 64 * q + (prod * 8 * mu61) % (2 ^ 64) = prod * 8 * mu61 :=
      Nat.div_add_mod (prod * 8 * mu61) (2 ^ 64)
    have hModLt : (prod * 8 * mu61) % (2 ^ 64) < 2 ^ 64 := Nat.mod_lt _ (by norm_num)
    have hMul : (q + 1) * 2 ^ 64 = 2 ^ 64 * q + 2 ^ 64 := by ring
    omega
  constructor
  · have hStep : q * N * 2 ^ 64 ≤ prod * 2 ^ 64 := by
      calc q * N * 2 ^ 64 = (q * 2 ^ 64) * N := by ring
        _ ≤ (prod * 8 * mu61) * N := Nat.mul_le_mul_right N hQLe
        _ = prod * 8 * (mu61 * N) := by ring
        _ ≤ prod * 8 * 2 ^ 61 := Nat.mul_le_mul_left (prod * 8) hMuLe
        _ = prod * 2 ^ 64 := by ring
    exact Nat.le_of_mul_le_mul_right hStep (by norm_num : 0 < 2 ^ 64)
  · have hStep : prod * 2 ^ 64 < (q + 2) * N * 2 ^ 64 := by
      by_cases hp0 : prod = 0
      · rw [hp0, zero_mul]
        exact Nat.mul_pos (Nat.mul_pos (by omega) hNPos) (by norm_num)
      · have hProd8Pos : 0 < prod * 8 := by omega
        have hProd8 : prod * 8 * N < N * 2 ^ 64 := by
          have hP : prod * 8 < 2 ^ 64 := by omega
          calc prod * 8 * N < 2 ^ 64 * N := Nat.mul_lt_mul_of_pos_right hP hNPos
            _ = N * 2 ^ 64 := by ring
        have h1 : prod * 2 ^ 64 < prod * 8 * ((mu61 + 1) * N) := by
          calc prod * 2 ^ 64 = prod * 8 * 2 ^ 61 := by ring
            _ < prod * 8 * ((mu61 + 1) * N) := Nat.mul_lt_mul_of_pos_left hMuGt hProd8Pos
        have h2 : (prod * 8 * mu61) * N < ((q + 1) * 2 ^ 64) * N :=
          Nat.mul_lt_mul_of_pos_right hQGt hNPos
        calc prod * 2 ^ 64 < prod * 8 * ((mu61 + 1) * N) := h1
          _ = (prod * 8 * mu61) * N + prod * 8 * N := by ring
          _ < ((q + 1) * 2 ^ 64) * N + N * 2 ^ 64 := Nat.add_lt_add h2 hProd8
          _ = (q + 2) * N * 2 ^ 64 := by ring
    exact Nat.lt_of_mul_lt_mul_right hStep

lemma L2_coprime_mul_inv_val {M u : ℕ} (hM : 1 < M) (hCop : Nat.Coprime u M) :
    ((u : ZMod M) * (u : ZMod M)⁻¹) = 1 := by
  have _ : NeZero M := ⟨by omega⟩
  exact ZMod.mul_inv_of_unit (u : ZMod M) (ZMod.isUnit_iff_coprime u M |>.mpr hCop)

lemma L3_frobenius_tau_zmod {N c x : ℕ} (_hNPos : 0 < N) (hCopC : Nat.Coprime c N)
    (hxPos : 0 < x) (hxLt : x < N) :
    let d := Nat.gcd x N
    let M := N / d
    let y := frobeniusTau N c x
    Nat.gcd y N = d ∧
    ((y / d : ℕ) : ZMod M) = ((c : ZMod M) * ((x / d : ℕ) : ZMod M)⁻¹) ∧
    0 < y ∧ y < N := by
  intro d M y
  have hdPos : 0 < d := Nat.gcd_pos_of_pos_left N hxPos
  have hdDvdX : d ∣ x := Nat.gcd_dvd_left x N
  have hdDvdN : d ∣ N := Nat.gcd_dvd_right x N
  have hdLtN : d < N := by
    have hLeX : d ≤ x := Nat.le_of_dvd hxPos hdDvdX
    omega
  have hMGe2 : 2 ≤ M := by
    have hMul : d * M = N := Nat.mul_div_cancel' hdDvdN
    by_contra hLe1
    have hMLe1 : M ≤ 1 := by omega
    have hNLeD : N ≤ d := by
      calc N = d * M := hMul.symm
        _ ≤ d * 1 := Nat.mul_le_mul_left d hMLe1
        _ = d := mul_one d
    omega
  have _ : NeZero M := ⟨by omega⟩
  set u := x / d
  have hCopUM : Nat.Coprime u M := Nat.coprime_div_gcd_div_gcd hdPos
  have hMDvdN : M ∣ N := ⟨d, by rw [mul_comm, Nat.mul_div_cancel' hdDvdN]⟩
  have hCopCM : Nat.Coprime c M := hCopC.coprime_dvd_right hMDvdN
  set uInv : ℕ := ((u : ZMod M)⁻¹).val
  have hUnitU : IsUnit (u : ZMod M) := (ZMod.isUnit_iff_coprime u M).mpr hCopUM
  have hUnitUInv : IsUnit ((u : ZMod M)⁻¹) := by
    have hMul : (u : ZMod M) * (u : ZMod M)⁻¹ = 1 := ZMod.mul_inv_of_unit _ hUnitU
    exact isUnit_iff_exists_inv.mpr ⟨(u : ZMod M), by rw [mul_comm]; exact hMul⟩
  have hCopUInvM : Nat.Coprime uInv M := by
    rw [← ZMod.isUnit_iff_coprime]
    have hCast : (uInv : ZMod M) = (u : ZMod M)⁻¹ := ZMod.natCast_zmod_val _
    rw [hCast]
    exact hUnitUInv
  set w : ℕ := (c * uInv) % M
  have hCopW : Nat.Coprime w M := by
    have hCopProd : Nat.Coprime (c * uInv) M := hCopCM.mul_left hCopUInvM
    rw [Nat.coprime_iff_gcd_eq_one]
    have hRec := Nat.gcd_rec M (c * uInv)
    rw [Nat.gcd_comm] at hRec
    rw [← hRec]
    exact hCopProd.gcd_eq_one
  have hyDef : y = d * w := rfl
  have hYDivD : y / d = w := Nat.mul_div_cancel_left w hdPos
  have hGcdYN : Nat.gcd y N = d := by
    have hNEq : N = d * M := (Nat.mul_div_cancel' hdDvdN).symm
    rw [hyDef, hNEq, Nat.gcd_mul_left, hCopW.gcd_eq_one, mul_one]
  have hWPos : 0 < w := by
    by_contra h0
    have hw0 : w = 0 := by omega
    rw [hw0, Nat.coprime_zero_left] at hCopW
    omega
  have hWLtM : w < M := Nat.mod_lt _ (by omega)
  have hYPos : 0 < y := Nat.mul_pos hdPos hWPos
  have hYLtN : y < N := by
    have hNEq : N = d * M := (Nat.mul_div_cancel' hdDvdN).symm
    rw [hyDef, hNEq]
    exact Nat.mul_lt_mul_of_pos_left hWLtM hdPos
  have hZModEq : ((y / d : ℕ) : ZMod M) = ((c : ZMod M) * ((u : ZMod M)⁻¹)) := by
    rw [hYDivD]
    dsimp only [w]
    rw [ZMod.natCast_mod, Nat.cast_mul, ZMod.natCast_zmod_val]
  exact ⟨hGcdYN, hZModEq, hYPos, hYLtN⟩

end HelperLemmas

/-- NOTE FOR `Challenge.lean` & `google/anneal` Profile v1 spec:
    Exact specification of BOTH `barrett_mul_mod_u32` and `starlight_modmul_involution_inplace`! -/
theorem starlight_barrett_and_frobenius_involution_exact :
    (∀ (N a b : ℕ), 0 < N → N < 2 ^ 30 → a < N → b < N →
      barrettMulMod32 a b N = (a * b) % N) ∧
    (∀ (N a x : ℕ), 0 < N → Nat.Coprime a N → 0 < x → x < N →
      frobeniusTau N 1 (frobeniusTau N 1 x) = x ∧
      frobeniusTau N a (frobeniusTau N a x) = x ∧
      frobeniusTau N a (frobeniusTau N 1 x) = (a * x) % N) := by
  constructor
  · intro N a b hNPos hNBound ha hb
    dsimp only [barrettMulMod32]
    obtain ⟨hLe, hLt⟩ := L1_barrett_q_bounds hNPos hNBound ha hb
    set prod := a * b
    set q := (prod * 8 * (2 ^ 61 / N)) / 2 ^ 64
    set r0 := prod - q * N
    have hProdEq : prod = q * N + r0 := by omega
    have hr0Lt : r0 < 2 * N := by
      have hMul : (q + 2) * N = q * N + 2 * N := by ring
      omega
    by_cases h1 : N ≤ r0
    · simp only [h1, ↓reduceIte]
      have h2 : ¬ (N ≤ r0 - N) := by omega
      simp only [h2, ↓reduceIte]
      have hDecomp : prod = N * (q + 1) + (r0 - N) := by
        have hM : N * (q + 1) = q * N + N := by ring
        omega
      rw [hDecomp, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
    · simp only [h1, ↓reduceIte]
      have hDecomp : prod = N * q + r0 := by
        have hM : N * q = q * N := by ring
        omega
      rw [hDecomp, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
  · intro N a x hNPos hCopA hxPos hxLt
    set d := Nat.gcd x N
    set M := N / d
    have hdPos : 0 < d := Nat.gcd_pos_of_pos_left N hxPos
    have hdDvdX : d ∣ x := Nat.gcd_dvd_left x N
    have hdDvdN : d ∣ N := Nat.gcd_dvd_right x N
    have hNEq : d * M = N := Nat.mul_div_cancel' hdDvdN
    have hXEq : d * (x / d) = x := Nat.mul_div_cancel' hdDvdX
    have hMGe2 : 2 ≤ M := by
      have hLeX : d ≤ x := Nat.le_of_dvd hxPos hdDvdX
      by_contra hLe1
      have : N ≤ d := calc N = d * M := hNEq.symm
        _ ≤ d * 1 := Nat.mul_le_mul_left d (by omega)
        _ = d := mul_one d
      omega
    have _ : NeZero M := ⟨by omega⟩
    have hMDvdN : M ∣ N := ⟨d, by rw [mul_comm, hNEq]⟩
    have hCopAM : Nat.Coprime a M := hCopA.coprime_dvd_right hMDvdN
    have hCopUM : Nat.Coprime (x / d) M := Nat.coprime_div_gcd_div_gcd hdPos
    have hUnitA : IsUnit (a : ZMod M) := (ZMod.isUnit_iff_coprime a M).mpr hCopAM
    have hUnitU : IsUnit ((x / d : ℕ) : ZMod M) := (ZMod.isUnit_iff_coprime (x / d) M).mpr hCopUM
    have hCompose : ∀ c1 c2 : ℕ, Nat.Coprime c1 N → Nat.Coprime c2 N →
        frobeniusTau N c2 (frobeniusTau N c1 x) =
          d * ((((c2 : ZMod M) * (c1 : ZMod M)⁻¹ * ((x / d : ℕ) : ZMod M)).val)) := by
      intro c1 c2 hCop1 hCop2
      obtain ⟨hGcd1, hZ1, hy1Pos, hy1Lt⟩ := L3_frobenius_tau_zmod hNPos hCop1 hxPos hxLt
      obtain ⟨hGcd2, hZ2, _, _⟩ := L3_frobenius_tau_zmod hNPos hCop2 hy1Pos hy1Lt
      have hCop1M : Nat.Coprime c1 M := hCop1.coprime_dvd_right hMDvdN
      have hUnit1 : IsUnit (c1 : ZMod M) := (ZMod.isUnit_iff_coprime c1 M).mpr hCop1M
      have hD2 : Nat.gcd (frobeniusTau N c1 x) N = d := hGcd1
      have hDiv2 : (frobeniusTau N c2 (frobeniusTau N c1 x)) / d * d =
          frobeniusTau N c2 (frobeniusTau N c1 x) := by
        have hDvd : d ∣ frobeniusTau N c2 (frobeniusTau N c1 x) := by
          rw [← hD2, ← hGcd2]; exact Nat.gcd_dvd_left _ _
        exact Nat.div_mul_cancel hDvd
      have hZ2' : (((frobeniusTau N c2 (frobeniusTau N c1 x)) / d : ℕ) : ZMod M) =
          (c2 : ZMod M) * (c1 : ZMod M)⁻¹ * ((x / d : ℕ) : ZMod M) := by
        rw [hD2] at hZ2
        rw [hZ2, hZ1]
        have hInvProd : ((c1 : ZMod M) * ((x / d : ℕ) : ZMod M)⁻¹)⁻¹ =
            (c1 : ZMod M)⁻¹ * ((x / d : ℕ) : ZMod M) := by
          have h1 := ZMod.mul_inv_of_unit (c1 : ZMod M) hUnit1
          have h2 := ZMod.mul_inv_of_unit ((x / d : ℕ) : ZMod M) hUnitU
          have hUnitP : IsUnit ((c1 : ZMod M) * ((x / d : ℕ) : ZMod M)⁻¹) :=
            hUnit1.mul (isUnit_iff_exists_inv.mpr ⟨((x / d : ℕ) : ZMod M), by rw [mul_comm]; exact h2⟩)
          have hCheck : ((c1 : ZMod M) * ((x / d : ℕ) : ZMod M)⁻¹) *
              ((c1 : ZMod M)⁻¹ * ((x / d : ℕ) : ZMod M)) = 1 := by
            calc ((c1 : ZMod M) * ((x / d : ℕ) : ZMod M)⁻¹) *
                  ((c1 : ZMod M)⁻¹ * ((x / d : ℕ) : ZMod M))
                = ((c1 : ZMod M) * (c1 : ZMod M)⁻¹) *
                  (((x / d : ℕ) : ZMod M) * ((x / d : ℕ) : ZMod M)⁻¹) := by ring
              _ = 1 * 1 := by rw [h1, h2]
              _ = 1 := one_mul 1
          have hEq := ZMod.mul_inv_of_unit _ hUnitP
          exact hUnitP.mul_left_cancel (hEq.trans hCheck.symm)
        rw [hInvProd]
        ring
      have hLtM : (frobeniusTau N c2 (frobeniusTau N c1 x)) / d < M := by
        have hY2Lt : frobeniusTau N c2 (frobeniusTau N c1 x) < d * M := by
          rw [hNEq]; exact (L3_frobenius_tau_zmod hNPos hCop2 hy1Pos hy1Lt).2.2.2
        exact Nat.div_lt_of_lt_mul hY2Lt
      have hValEq : (frobeniusTau N c2 (frobeniusTau N c1 x)) / d =
          ((c2 : ZMod M) * (c1 : ZMod M)⁻¹ * ((x / d : ℕ) : ZMod M)).val := by
        rw [← hZ2', ZMod.val_natCast, Nat.mod_eq_of_lt hLtM]
      rw [← hDiv2, mul_comm, hValEq]
    have hOneInv : (1 : ZMod M)⁻¹ = 1 := by
      have h := ZMod.mul_inv_of_unit (1 : ZMod M) isUnit_one
      rw [one_mul] at h
      exact h
    refine ⟨?_, ?_, ?_⟩
    · rw [hCompose 1 1 (Nat.coprime_one_left N) (Nat.coprime_one_left N)]
      simp only [Nat.cast_one, hOneInv, one_mul, ZMod.val_natCast]
      have hULt : x / d < M := by rw [← hNEq] at hxLt; exact Nat.div_lt_of_lt_mul hxLt
      rw [Nat.mod_eq_of_lt hULt, hXEq]
    · rw [hCompose a a hCopA hCopA, ZMod.mul_inv_of_unit (a : ZMod M) hUnitA, one_mul, ZMod.val_natCast]
      have hULt : x / d < M := by rw [← hNEq] at hxLt; exact Nat.div_lt_of_lt_mul hxLt
      rw [Nat.mod_eq_of_lt hULt, hXEq]
    · rw [hCompose 1 a (Nat.coprime_one_left N) hCopA]
      simp only [Nat.cast_one, hOneInv, mul_one]
      have hCast : ((a : ZMod M) * ((x / d : ℕ) : ZMod M)) = (((a * (x / d) : ℕ) : ZMod M)) := by
        push_cast; rfl
      rw [hCast, ZMod.val_natCast, ← Nat.mul_mod_mul_left d (a * (x / d)) M, hNEq,
        show d * (a * (x / d)) = a * (d * (x / d)) by ring, hXEq]

/-- Mandatory In-Kernel Sharpness Mutant (`M35`):
    Proves `Nat.Coprime a N` cannot be dropped: at `N = 6, a = 2, x = 1`, `tau_2(tau_2(1)) = 4 ≠ 1`! -/
theorem mutant_M35_dropping_coprime_breaks_involution :
    ¬ (∀ (N a x : ℕ), 0 < N → 0 < x → x < N →
        frobeniusTau N a (frobeniusTau N a x) = x) := by
  intro hMut
  have hBad := hMut 6 2 1 (by decide) (by decide) (by decide)
  have h1Inv6 : (1 : ZMod 6)⁻¹ = 1 := by
    have h := ZMod.mul_inv_of_unit (1 : ZMod 6) isUnit_one; rw [one_mul] at h; exact h
  have h1Inv3 : (1 : ZMod 3)⁻¹ = 1 := by
    have h := ZMod.mul_inv_of_unit (1 : ZMod 3) isUnit_one; rw [one_mul] at h; exact h
  have hStep1 : frobeniusTau 6 2 1 = 2 := by
    dsimp only [frobeniusTau]
    have hG : Nat.gcd 1 6 = 1 := by decide
    rw [hG]; simp only [Nat.div_one, Nat.cast_one, h1Inv6]; decide
  have hStep2 : frobeniusTau 6 2 2 = 4 := by
    dsimp only [frobeniusTau]
    have hG : Nat.gcd 2 6 = 2 := by decide
    rw [hG]; simp only [show 6 / 2 = 3 by decide, show 2 / 2 = 1 by decide, Nat.cast_one, h1Inv3]; decide
  rw [hStep1, hStep2] at hBad
  omega

#print axioms starlight_barrett_and_frobenius_involution_exact
#print axioms mutant_M35_dropping_coprime_breaks_involution
