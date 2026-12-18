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
