-- Retrieval sorts the case bank by score (any order = a permutation) and keeps the first K.
-- Claim: while the bank holds ≤ K cases, the retrieved set is the whole bank, whatever the scores.
-- So the Q-network cannot change what the planner sees until the bank has more than K cases.
theorem retrieval_ignores_scores {α} {bank sorted : List α} {k : Nat}
    (hperm : sorted.Perm bank) (hsmall : bank.length ≤ k) :
    (sorted.take k).Perm bank := by
  rw [List.take_of_length_le (hperm.length_eq ▸ hsmall)]
  exact hperm

-- The PDF test (same question twice, empty bank, notebook K = 2): bank size at run 2 is 1.
example : (1 : Nat) ≤ 2 := by decide

-- ── GRPO (Experiments 3 and 7) ──────────────────────────────────────────────
-- GRPO advantage, scaled by the group size G so it stays an integer:
--   A_i = G·r_i − Σ r   (= G·(r_i − mean r), same sign and same zeros as r_i − mean r)
def adv (rs : List Int) : List Int := rs.map (fun r => rs.length * r - rs.sum)

theorem sum_map_affine (c d : Int) : ∀ rs : List Int,
    (rs.map (fun r => c * r - d)).sum = c * rs.sum - rs.length * d
  | [] => by simp
  | r :: tl => by
    simp only [List.map_cons, List.sum_cons, List.length_cons, sum_map_affine c d tl]
    rw [Int.mul_add, Int.natCast_add, Int.add_mul]
    have h1 : ((1 : Nat) : Int) * d = d := by simp
    omega

-- 1. Advantages always sum to zero: the update only moves probability between samples.
theorem adv_sum_zero (rs : List Int) : (adv rs).sum = 0 := by
  unfold adv
  rw [sum_map_affine]
  rw [Int.mul_comm]
  omega

-- 2. If all G rewards are equal, every advantage is 0.
theorem sum_replicate' (n : Nat) (r0 : Int) : (List.replicate n r0).sum = n * r0 := by
  induction n with
  | zero => simp
  | succ k ih => rw [List.replicate_succ, List.sum_cons, ih, Int.natCast_succ, Int.add_mul, Int.one_mul]; omega

theorem adv_equal_rewards (n : Nat) (r0 : Int) :
    ∀ a ∈ adv (List.replicate n r0), a = 0 := by
  intro a ha
  simp only [adv, List.mem_map, List.length_replicate, sum_replicate'] at ha
  obtain ⟨r, hr, rfl⟩ := ha
  rw [List.eq_of_mem_replicate hr]
  omega

-- 3. ... so the policy gradient Σ A_i · g_i is 0 whatever the per-sample gradients g_i are.
theorem zero_update (advs gs : List Int) (h : ∀ a ∈ advs, a = 0) :
    (List.zipWith (· * ·) advs gs).sum = 0 := by
  induction advs generalizing gs with
  | nil => simp
  | cons a tl ih =>
    cases gs with
    | nil => simp
    | cons g gt =>
      simp only [List.zipWith_cons_cons, List.sum_cons]
      rw [h a (by simp), Int.zero_mul, Int.zero_add]
      exact ih gt (fun x hx => h x (by simp [hx]))

-- 4. "No cases": the model never samples a right answer, so every group is all zeros
--    and no GRPO step can ever change the weights.
theorem no_right_sample_no_learning (G : Nat) (gs : List Int) :
    (List.zipWith (· * ·) (adv (List.replicate G 0)) gs).sum = 0 :=
  zero_update _ gs (adv_equal_rewards G 0)

-- Preliminary training run, a step with 2 of 8 samples right: right ones get +6, wrong ones −2 (scaled by G = 8).
example : adv [1, 1, 0, 0, 0, 0, 0, 0] = [6, 6, -2, -2, -2, -2, -2, -2] := by decide
-- Its last steps, 8 of 8 right: nothing to contrast, no update.
example : adv [1, 1, 1, 1, 1, 1, 1, 1] = [0, 0, 0, 0, 0, 0, 0, 0] := by decide
