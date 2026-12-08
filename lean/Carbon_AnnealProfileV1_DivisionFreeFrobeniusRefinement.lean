import Mathlib

/-!
# Carbon_AnnealProfileV1_DivisionFreeFrobeniusRefinement — Tier-1 Proof #36 (Lean 4.36.0 + nanoda)
Closes 100% of the `google/anneal` Profile-v1 <-> `starlight_modmul_perm_sm86.cu` division-free
refinement chain across ALL THREE bit-loop primitives (`0` hardware `UDIV`/`IDIV` instructions!):
1. Shift-Subtract Exact Quotient & Remainder (`shiftSubDivRem` = `(num / den, num % den)` for all
   `0 < den` and `num < den * 2 ^ (sh + 1)`; `sh = 29` covers all `u32 < 2 ^ 30`).
2. Division-Free Binary Stein GCD (`steinGcdExec u v = Nat.gcd u v` for all `u v : ℕ`).
3. Division-Free Shift-Subtract Modular Inverse (`modinvShiftExec a m`: using `shiftSubDivRem _ _ 29`
   at every Euclidean step, `(a * modinvShiftExec a m) % m = 1` and `modinvShiftExec a m < m`
   for all `1 < m < 2 ^ 30`, `a < 2 ^ 30` with `Nat.Coprime a m`, covering BOTH odd & even `m`!).
4. Mandatory Non-Vacuity Mutant (`mutant_M36_insufficient_shift_budget_fails`, `0` axioms!).
-/

/-- Executable descending shift-subtract division loop (`k` steps from `sh` down to `0`). -/
def shiftSubLoop (den : ℕ) : ℕ → ℕ → ℕ → ℕ × ℕ
  | 0, q, r =>
    if den ≤ r then (q + 1, r - den) else (q, r)
  | k + 1, q, r =>
    let d_sh := den * 2 ^ (k + 1)
    if d_sh ≤ r then
      shiftSubLoop den k (q + 2 ^ (k + 1)) (r - d_sh)
    else
      shiftSubLoop den k q r

/-- Top-level shift-subtract `(quotient, remainder)` matching `div_exact_shift_u32`. -/
def shiftSubDivRem (num den sh : ℕ) : ℕ × ℕ :=
  shiftSubLoop den sh 0 num

/-- Bounded 2-adic valuation stripper: returns `(2^s, odd_part)` with `2^s * odd_part = x`. -/
def stripTwos : ℕ → ℕ → ℕ × ℕ
  | 0, x => (1, x)
  | fuel + 1, x =>
    if x ≠ 0 ∧ x % 2 = 0 then
      let p := stripTwos fuel (x / 2)
      (2 * p.1, p.2)
    else
      (1, x)

/-- Division-free binary Stein inner loop on odd `u` and positive `v`. -/
def steinOddLoop : ℕ → ℕ → ℕ → ℕ
  | 0, u, _ => u
  | fuel + 1, u, v =>
    if v = 0 then u
    else
      let v_odd := (stripTwos v v).2
      if u ≤ v_odd then
        steinOddLoop fuel u (v_odd - u)
      else
        steinOddLoop fuel v_odd (u - v_odd)

/-- Complete division-free binary Stein GCD matching `stein_gcd_u32`. -/
def steinGcdExec (u v : ℕ) : ℕ :=
  if u = 0 then v
  else if v = 0 then u
  else
    let su := stripTwos u u
    let sv := stripTwos v v
    min su.1 sv.1 * steinOddLoop (u + v + 2) su.2 sv.2

/-- Division-free shift-subtract Extended Euclidean loop matching `modinv_binary_u32` (`sh = 29`). -/
def extEuclidShiftLoop : ℕ → ℕ → ℕ → ℤ → ℤ → ℕ × ℤ
  | 0, u, _, x1, _ => (u, x1)
  | fuel + 1, u, v, x1, x2 =>
    if v = 0 then (u, x1)
    else
      let qr := shiftSubDivRem u v 29
      extEuclidShiftLoop fuel v qr.2 x2 (x1 - (qr.1 : ℤ) * x2)

/-- Complete division-free modular inverse on `u32 < 2 ^ 30` matching `modinv_binary_u32`. -/
def modinvShiftExec (a m : ℕ) : ℕ :=
  if m ≤ 1 then 0
  else
    let x1 := (extEuclidShiftLoop (m + 1) a m 1 0).2
    Int.toNat (x1 % (m : ℤ))

section HelperLemmas

lemma L1_shiftSubLoop_invariant (den : ℕ) (hDen : 0 < den) :
    ∀ (k q r : ℕ), r < den * 2 ^ (k + 1) →
      let res := shiftSubLoop den k q r
      den * res.1 + res.2 = den * q + r ∧ res.2 < den
  | 0, q, r, hr => by
    dsimp only [shiftSubLoop]
    split_ifs with hGe
    · refine ⟨?_, by omega⟩
      dsimp only
      rw [Nat.mul_add, mul_one]; omega
    · exact ⟨rfl, by omega⟩
  | k + 1, q, r, hr => by
    dsimp only [shiftSubLoop]
    have hTwoPow : den * 2 ^ (k + 1 + 1) = den * 2 ^ (k + 1) + den * 2 ^ (k + 1) := by
      rw [pow_succ]; ring
    split_ifs with hGe
    · obtain ⟨hEq, hLt⟩ := L1_shiftSubLoop_invariant den hDen k (q + 2 ^ (k + 1))
        (r - den * 2 ^ (k + 1)) (by omega)
      refine ⟨?_, hLt⟩
      rw [hEq, Nat.mul_add]; omega
    · exact L1_shiftSubLoop_invariant den hDen k q r (by omega)

lemma L2_div_mod_unique {num den q r : ℕ} (hEq : den * q + r = num) (hLt : r < den) :
    q = num / den ∧ r = num % den := by
  have hDenPos : 0 < den := by omega
  have hMod : num % den = r := by
    rw [← hEq, Nat.mul_add_mod, Nat.mod_eq_of_lt hLt]
  have hDivMod := Nat.div_add_mod num den
  rw [hMod] at hDivMod
  exact ⟨Nat.mul_left_cancel hDenPos (by omega), hMod.symm⟩

lemma L2_shiftSubDivRem_29 {num den : ℕ} (hDen : 0 < den) (hLt30 : num < 2 ^ 30) :
    shiftSubDivRem num den 29 = (num / den, num % den) := by
  unfold shiftSubDivRem
  have hBound : num < den * 2 ^ (29 + 1) := by
    calc num < 2 ^ 30 := hLt30
      _ = 1 * 2 ^ (29 + 1) := by norm_num
      _ ≤ den * 2 ^ (29 + 1) := Nat.mul_le_mul_right _ hDen
  obtain ⟨hEq, hLt⟩ := L1_shiftSubLoop_invariant den hDen 29 0 num hBound
  simp only [mul_zero, zero_add] at hEq
  obtain ⟨hQ, hR⟩ := L2_div_mod_unique hEq hLt
  exact Prod.ext hQ hR

lemma L3_stripTwos_spec :
    ∀ (fuel x : ℕ), x ≤ fuel →
      (∃ s : ℕ, (stripTwos fuel x).1 = 2 ^ s) ∧
      (stripTwos fuel x).1 * (stripTwos fuel x).2 = x ∧
      (x ≠ 0 → (stripTwos fuel x).2 % 2 = 1 ∧ 0 < (stripTwos fuel x).2)
  | 0, x, hx => by
    have hx0 : x = 0 := by omega
    subst hx0
    exact ⟨⟨0, rfl⟩, by simp [stripTwos], fun h => False.elim (h rfl)⟩
  | fuel + 1, x, hx => by
    dsimp only [stripTwos]
    split_ifs with hCond
    · obtain ⟨⟨s, hs⟩, hProd, hOdd⟩ := L3_stripTwos_spec fuel (x / 2) (by omega)
      refine ⟨⟨s + 1, by dsimp only; rw [hs, pow_succ']⟩, ?_, fun _ => hOdd (by omega)⟩
      dsimp only
      have hTwo : 2 * (x / 2) = x := Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hCond.2)
      calc (2 * (stripTwos fuel (x / 2)).1) * (stripTwos fuel (x / 2)).2
          = 2 * ((stripTwos fuel (x / 2)).1 * (stripTwos fuel (x / 2)).2) := by ring
        _ = 2 * (x / 2) := by rw [hProd]
        _ = x := hTwo
    · refine ⟨⟨0, rfl⟩, by simp, fun hxNe0 => ?_⟩
      have hNotEven : x % 2 ≠ 0 := fun hE => hCond ⟨hxNe0, hE⟩
      exact ⟨by omega, by omega⟩

lemma L4_gcd_strip_twos_right {u s w : ℕ} (huOdd : u % 2 = 1) :
    Nat.gcd u (2 ^ s * w) = Nat.gcd u w := by
  have hCopPow : Nat.Coprime u (2 ^ s) :=
    (Nat.coprime_two_right.mpr (Nat.odd_iff.mpr huOdd)).pow_right s
  exact hCopPow.symm.gcd_mul_left_cancel_right w

lemma L5_steinOddLoop_eq_gcd :
    ∀ (fuel u v : ℕ), u % 2 = 1 → u + v ≤ fuel →
      steinOddLoop fuel u v = Nat.gcd u v
  | 0, _u, _v, _huOdd, hLe => by omega
  | fuel + 1, u, v, huOdd, hLe => by
    dsimp only [steinOddLoop]
    split_ifs with hv0 hCmp
    · subst hv0; exact (Nat.gcd_zero_right u).symm
    · obtain ⟨⟨s, hs⟩, hProd, hOddFn⟩ := L3_stripTwos_spec v v le_rfl
      obtain ⟨_hvOdd, _hvOddPos⟩ := hOddFn hv0
      set v_odd : ℕ := (stripTwos v v).2
      have hvEq : v = 2 ^ s * v_odd := by rw [← hProd, hs]
      have hvOddLe : v_odd ≤ v := by
        have hPowPos : 1 ≤ 2 ^ s := Nat.pos_of_ne_zero (pow_ne_zero s (by decide))
        nlinarith
      have hGcdStrip : Nat.gcd u v = Nat.gcd u v_odd := by
        rw [hvEq]; exact L4_gcd_strip_twos_right huOdd
      rw [L5_steinOddLoop_eq_gcd fuel u (v_odd - u) huOdd (by omega), hGcdStrip]
      conv_rhs => rw [show v_odd = (v_odd - u) + u by omega, Nat.gcd_add_self_right]
    · obtain ⟨⟨s, hs⟩, hProd, hOddFn⟩ := L3_stripTwos_spec v v le_rfl
      obtain ⟨hvOdd, _hvOddPos⟩ := hOddFn hv0
      set v_odd : ℕ := (stripTwos v v).2
      have hvEq : v = 2 ^ s * v_odd := by rw [← hProd, hs]
      have hvOddLe : v_odd ≤ v := by
        have hPowPos : 1 ≤ 2 ^ s := Nat.pos_of_ne_zero (pow_ne_zero s (by decide))
        nlinarith
      have hGcdStrip : Nat.gcd u v = Nat.gcd u v_odd := by
        rw [hvEq]; exact L4_gcd_strip_twos_right huOdd
      rw [L5_steinOddLoop_eq_gcd fuel v_odd (u - v_odd) hvOdd (by omega), hGcdStrip, Nat.gcd_comm]
      conv_rhs => rw [show u = (u - v_odd) + v_odd by omega, Nat.gcd_add_self_left]

/-- L6: Bézout + GCD preservation invariant of `extEuclidShiftLoop` on `u, v < 2 ^ 30`. -/
lemma L6_extEuclidShiftLoop_spec (a m : ℕ) :
    ∀ (fuel u v : ℕ) (x1 x2 : ℤ),
      v < fuel → u < 2 ^ 30 → v < 2 ^ 30 →
      (u : ℤ) % (m : ℤ) = (x1 * (a : ℤ)) % (m : ℤ) →
      (v : ℤ) % (m : ℤ) = (x2 * (a : ℤ)) % (m : ℤ) →
      let res := extEuclidShiftLoop fuel u v x1 x2
      res.1 = Nat.gcd u v ∧ (res.1 : ℤ) % (m : ℤ) = (res.2 * (a : ℤ)) % (m : ℤ)
  | 0, _u, _v, _x1, _x2, hvFuel, _, _, _, _ => by omega
  | fuel + 1, u, v, x1, x2, hvFuel, hu30, hv30, hInv1, hInv2 => by
    dsimp only [extEuclidShiftLoop]
    split_ifs with hv0
    · subst hv0
      exact ⟨(Nat.gcd_zero_right u).symm, hInv1⟩
    · have hvPos : 0 < v := Nat.pos_of_ne_zero hv0
      have hQR := L2_shiftSubDivRem_29 hvPos hu30
      rw [hQR]
      dsimp only
      have hrLtV : u % v < v := Nat.mod_lt u hvPos
      have hrLtFuel : u % v < fuel := by omega
      have hrLt30 : u % v < 2 ^ 30 := by omega
      have hDivModZ : ((u % v : ℕ) : ℤ) = (u : ℤ) - ((u / v : ℕ) : ℤ) * (v : ℤ) := by
        have hDM := (Nat.div_add_mod u v).symm
        have hZ : (u : ℤ) = (v : ℤ) * ((u / v : ℕ) : ℤ) + ((u % v : ℕ) : ℤ) := by
          exact_mod_cast hDM
        linarith
      have hInvNext : (((u % v : ℕ) : ℤ)) % (m : ℤ) =
          ((x1 - ((u / v : ℕ) : ℤ) * x2) * (a : ℤ)) % (m : ℤ) := by
        have hMulMod : (((u / v : ℕ) : ℤ) * (v : ℤ)) % (m : ℤ) =
            (((u / v : ℕ) : ℤ) * (x2 * (a : ℤ))) % (m : ℤ) := by
          rw [Int.mul_emod, hInv2, ← Int.mul_emod]
        rw [hDivModZ, sub_mul, mul_assoc, Int.sub_emod, hInv1, hMulMod, ← Int.sub_emod]
      obtain ⟨hGcd, hCong⟩ := L6_extEuclidShiftLoop_spec a m fuel v (u % v) x2
        (x1 - ((u / v : ℕ) : ℤ) * x2) hrLtFuel hv30 hrLt30 hInv2 hInvNext
      refine ⟨?_, hCong⟩
      rw [hGcd, Nat.gcd_comm, ← Nat.gcd_rec, Nat.gcd_comm]

end HelperLemmas

/-- NOTE FOR `Challenge.lean`: Copy the 7 `def`s above and this exact theorem signature! -/
theorem anneal_profile_v1_division_free_full_refinement :
    (∀ (num den sh : ℕ), 0 < den → num < den * 2 ^ (sh + 1) →
      shiftSubDivRem num den sh = (num / den, num % den)) ∧
    (∀ (num den : ℕ), 0 < den → num < 2 ^ 30 →
      shiftSubDivRem num den 29 = (num / den, num % den)) ∧
    (∀ u v : ℕ, steinGcdExec u v = Nat.gcd u v) ∧
    (∀ (a m : ℕ), 1 < m → a < 2 ^ 30 → m < 2 ^ 30 → Nat.Coprime a m →
      modinvShiftExec a m < m ∧ (a * modinvShiftExec a m) % m = 1) := by
  have hDivGen : ∀ (num den sh : ℕ), 0 < den → num < den * 2 ^ (sh + 1) →
      shiftSubDivRem num den sh = (num / den, num % den) := by
    intro num den sh hDen hBound
    unfold shiftSubDivRem
    obtain ⟨hEq, hLt⟩ := L1_shiftSubLoop_invariant den hDen sh 0 num hBound
    simp only [mul_zero, zero_add] at hEq
    obtain ⟨hQ, hR⟩ := L2_div_mod_unique hEq hLt
    exact Prod.ext hQ hR
  refine ⟨hDivGen, fun _ _ hD hL => L2_shiftSubDivRem_29 hD hL, ?_, ?_⟩
  · intro u v
    unfold steinGcdExec
    split_ifs with hu0 hv0
    · subst hu0; simp
    · subst hv0; simp
    · dsimp only
      obtain ⟨⟨su_e, hsu_pow⟩, hsu_prod, hsu_oddFn⟩ := L3_stripTwos_spec u u le_rfl
      obtain ⟨⟨sv_e, hsv_pow⟩, hsv_prod, hsv_oddFn⟩ := L3_stripTwos_spec v v le_rfl
      obtain ⟨huOdd, _⟩ := hsu_oddFn hu0
      obtain ⟨hvOdd, _⟩ := hsv_oddFn hv0
      set u_odd := (stripTwos u u).2
      set v_odd := (stripTwos v v).2
      have huLe : u_odd ≤ u := by
        have h1 : 1 ≤ (stripTwos u u).1 := by
          rw [hsu_pow]; exact Nat.pos_of_ne_zero (pow_ne_zero _ (by decide))
        nlinarith
      have hvLe : v_odd ≤ v := by
        have h1 : 1 ≤ (stripTwos v v).1 := by
          rw [hsv_pow]; exact Nat.pos_of_ne_zero (pow_ne_zero _ (by decide))
        nlinarith
      rw [L5_steinOddLoop_eq_gcd (u + v + 2) u_odd v_odd huOdd (by omega), hsu_pow, hsv_pow]
      have huEq : u = 2 ^ su_e * u_odd := by rw [← hsu_prod, hsu_pow]
      have hvEq : v = 2 ^ sv_e * v_odd := by rw [← hsv_prod, hsv_pow]
      by_cases hMin : su_e ≤ sv_e
      · have hPowLe : 2 ^ su_e ≤ 2 ^ sv_e := Nat.pow_le_pow_right (by decide) hMin
        rw [min_eq_left hPowLe, huEq, hvEq,
          show 2 ^ sv_e * v_odd = 2 ^ su_e * (2 ^ (sv_e - su_e) * v_odd) by
            rw [← mul_assoc, ← pow_add, show su_e + (sv_e - su_e) = sv_e by omega],
          Nat.gcd_mul_left, L4_gcd_strip_twos_right huOdd]
      · have hPowLe : 2 ^ sv_e ≤ 2 ^ su_e := Nat.pow_le_pow_right (by decide) (by omega)
        rw [min_eq_right hPowLe, huEq, hvEq,
          show 2 ^ su_e * u_odd = 2 ^ sv_e * (2 ^ (su_e - sv_e) * u_odd) by
            rw [← mul_assoc, ← pow_add, show sv_e + (su_e - sv_e) = su_e by omega],
          Nat.gcd_mul_left]
        congr 1
        rw [Nat.gcd_comm u_odd v_odd, Nat.gcd_comm (2 ^ (su_e - sv_e) * u_odd) v_odd]
        exact (L4_gcd_strip_twos_right hvOdd).symm
  · intro a m hm1 ha30 hm30 hCop
    unfold modinvShiftExec
    split_ifs with hLe
    · omega
    · dsimp only
      obtain ⟨hGcd, hCong⟩ := L6_extEuclidShiftLoop_spec a m (m + 1) a m 1 0
        (by omega) ha30 hm30 (by simp) (by simp)
      set x1 : ℤ := (extEuclidShiftLoop (m + 1) a m 1 0).2
      rw [hCop.gcd_eq_one] at hGcd
      rw [hGcd] at hCong
      have hmZPos : (0 : ℤ) < (m : ℤ) := by omega
      have hRemNonneg : 0 ≤ x1 % (m : ℤ) := Int.emod_nonneg x1 (by omega)
      have hRemLt : x1 % (m : ℤ) < (m : ℤ) := Int.emod_lt_of_pos x1 hmZPos
      set invN : ℕ := Int.toNat (x1 % (m : ℤ))
      have hInvZ : (invN : ℤ) = x1 % (m : ℤ) := Int.toNat_of_nonneg hRemNonneg
      have hLtM : invN < m := by
        have hZ : (invN : ℤ) < (m : ℤ) := by rw [hInvZ]; exact hRemLt
        exact_mod_cast hZ
      refine ⟨hLtM, ?_⟩
      have hCong1 : (1 : ℤ) % (m : ℤ) = (x1 * (a : ℤ)) % (m : ℤ) := by
        simpa using hCong
      have hProdModZ : (((a * invN : ℕ) : ℤ)) % (m : ℤ) = (1 : ℤ) % (m : ℤ) := by
        push_cast
        rw [hInvZ, mul_comm, Int.mul_emod, Int.emod_emod, ← Int.mul_emod, ← hCong1]
      have hNatModZ : ((((a * invN) % m : ℕ) : ℤ)) = ((1 % m : ℕ) : ℤ) := by
        simpa [Int.natCast_emod] using hProdModZ
      have h1Mod : 1 % m = 1 := Nat.mod_eq_of_lt hm1
      have hEqNat : (a * invN) % m = 1 % m := by exact_mod_cast hNatModZ
      rw [hEqNat, h1Mod]

/-- Mandatory In-Kernel Sharpness Mutant (`M36`):
    Dropping strict `num < den * 2 ^ (sh + 1)` FAILS at `num = 4, den = 1, sh = 1`! -/
theorem mutant_M36_insufficient_shift_budget_fails :
    ¬ (∀ (num den sh : ℕ), 0 < den → num ≤ den * 2 ^ (sh + 1) →
        shiftSubDivRem num den sh = (num / den, num % den)) := by
  intro hMut
  have hBad := hMut 4 1 1 (by decide) (by decide)
  revert hBad
  decide

#print axioms anneal_profile_v1_division_free_full_refinement
#print axioms mutant_M36_insufficient_shift_budget_fails
