/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import FloatLib.Numerics.Reduction.Tree
public import Mathlib.Data.List.Nodup
public import Mathlib.Data.Option.Basic
public import Mathlib.Order.Prod.Lex.Basic
public import Mathlib.Order.Fin.Basic
public import TorchLean.Tensor.List
public import TorchLean.Tensor.Reduce.Schedule

/-!
# Reduction orders

A `ReduceOrder` is finite data that gives, for every count `n` of reduced entries, a FloatLib
`ReductionTree` over `Option (Fin n)` (`ReduceOrder.tree`): the leaf `none` is the start value of
the reduction and the leaf `some i` is entry `i`. `ReduceOrder.fold` evaluates that tree with a
step function, and `ReduceOrder.pick` keeps one of two indices, the step of a running selection.
The ordered operations take an order as their last argument, the left fold by default:
`Tensor.reduce`, `sum`, `dot`, `mean`, `contract`, `matmul`, `matmulCommonBatch`, `batchMatmul`,
`poolSum`, `pool`, `cumsum`, `cumprod`, `cummax`, `cummin`, `Einops.Lowering.einsum` and
`Attention.scaledMatmul`. `TorchLean/Tensor/Reduce/Order.lean` states what holds of them in every
order.

The orders, each with its tree over the start value `s` and three or four entries `x₀, x₁, …`
(`∘` the step):

- `leftFold`, the chain from the start value through the entries in index order, is the default
  of every ordered operation, which computes it by its own loop: `((s ∘ x₀) ∘ x₁) ∘ x₂`.
  `fold_leftFold` reads its fold as that loop.
- `pairwise` halves the leaves recursively: `(s ∘ x₀) ∘ (x₁ ∘ x₂)`. Its depth is at most
  `⌈log₂ (n + 1)⌉` (`depth_pairwise_le`), where `leftFold` has depth `n`.
- `blocked w` is the addition order of FloatLib's `BlockedDot.kernelEntry` with a start value:
  the start value, then one partial per block of `w` entries, left to right; at `w = 2`,
  `(s ∘ (x₀ ∘ x₁)) ∘ (x₂ ∘ x₃)`. A block chains its own entries from its first one, where the
  kernel chains fused multiply-adds from zero, and without a start value the kernel chains the
  block partials from the first one, with no start leaf; `FusedDot.kernelTree` is the kernel's
  tree in both cases (`FusedDot.eval_kernelTree`). It is `split w leftFold leftFold`
  (`tree_blocked`).
- `ofTree t` is a given tree over `Option ℕ`, such as `.node (.node (.leaf (some 1)) (.leaf none))
  (.leaf (some 0))` for `(x₁ ∘ s) ∘ x₀`. Over `n` entries its leaves `some i` with `n ≤ i` are
  dropped (`prune`); a tree left with no leaf is the start value alone. A tree whose leaves below
  `n` do not name each entry once is no schedule of `n` entries, and over them it is the start
  value combined with the left fold. So every order reads each entry once
  (`filterMap_leaves_tree_perm`), and the start value may occur more than once, as at the padding
  lanes of the deterministic CUDA sum (`LibTorch.sumOrder`). Every order is, at each count, the
  `ofTree` of its own tree there (`tree_ofTree`), as the order of a fold with its start value. As
  the inner order of `split` or `stride`, whose blocks and lanes have no start value, the two can
  differ: the start leaf is pruned from the given tree, which can regroup the entries.
- `split w inner outer` cuts the entries into blocks of `w` consecutive ones, combines each block
  by `inner` over its own entries without a start value (`schedule`), and the block results by
  `outer` from the start value. A block at `pairwise` is the balanced tree over the block's
  entries, not the pairwise tree of the start value and the entries with the start leaf removed:
  `split 2 pairwise leftFold` over four entries is
  `(s ∘ (x₀ ∘ x₁)) ∘ (x₂ ∘ x₃)`, and a loop over tiles that sums each tile in registers is
  `split tile leftFold leftFold`.
- `stride l inner outer` gives lane `j` the entries `j, j + l, j + 2 l, …`, combines each lane by
  `inner` over its own entries, and the lane results by `outer` from the start value:
  `stride 2 leftFold leftFold` over four entries is `(s ∘ (x₀ ∘ x₂)) ∘ (x₁ ∘ x₃)`, the order of a
  vectorized loop with `l` accumulators.
- `halving` lists the start value and the entries as positions `0, 1, …`, combines position `i`
  with position `i + h`, `h` the largest power of two below their count, then the `h` results by
  the same rule: `(s ∘ x₁) ∘ (x₀ ∘ x₂)` over three entries. It is the order of a loop over `h`
  threads that halves the active threads at each step.
- `reverse order` reads the entries of `order` from the last: `reverse leftFold` is
  `((s ∘ x₂) ∘ x₁) ∘ x₀`, a loop with a negative increment.

Width and lane count `0` mean `1`, so that every order has a tree at every count.

An order `Covers` `n` entries when its tree over them has the start value and each entry as leaves,
once each, in any order. Coverage is decidable; `leftFold`, `pairwise`, `blocked w` and `halving`
cover every count, a given tree covers `n` entries exactly when its leaves below `n` do
(`covers_ofTree_iff`), `split` and `stride` cover exactly when their outer order covers the count
of blocks or lanes (`covers_split_iff`, `covers_stride_iff`), whatever the inner order is, and an
order that covers `k` entries covers every smaller count (`Covers.mono`). The test `isCover` is
`true` at every composition of the built-in orders without building a tree, so `rfl` proves it at
every count and width; at a given tree it decides coverage (`isCover_iff`). The depth of every
order is at most `depthBound`, a closed form computed from the order alone (`depth_tree_le`).
Under an associative and commutative step an order gives the left fold at every count it covers
(`fold_eq_leftFold`). `pick` is commutative (`pick_comm`), and associative when its test compares
the images of the entries in a linear order (`pick_assoc`); over indices in increasing order its
left fold is the loop that moves to the next index when the test holds (`fold_leftFold_pick`).

Compiled code evaluates `fold` through `foldImpl`, which follows the same recursion over the order
and builds no tree, except at `ofTree t`: there it prunes the given tree to the count, checks its
leaves by sorting them (`isPermRange`) and evaluates it. Where `ofTree t` is the inner order of
`split` or `stride`, each fold prunes and checks it once per length of the blocks or lanes, not
once per block or lane (`plan`). `fold_eq_foldImpl` makes `foldImpl` the implementation of `fold`.
`tree`, `schedule` and `isCover` check a given tree by sorting in compiled code as well
(`tree_eq_treeFast`, `schedule_eq_scheduleFast`, `isCover_eq_isCoverFast`), and the depth of an
order's tree and the count of its start leaves are folds (`depth_tree_eq_fold`,
`count_none_tree_eq_fold`), which compiled code computes by `foldImpl`, building no tree but the
pruned given trees of `ofTree` orders and their schedules.

A reduction without a start value, such as a maximum, folds `Option.merge step` from `none` over
`some` of its entries: the start leaf contributes nothing, so each entry is read once and the first
is not combined with itself. Over a positive count, the left fold of that is `some` of the loop
from entry `0` through the others (`fold_leftFold_merge`).

## Verifying a kernel

Write the loop of the kernel as an order, check it against the kernel's tree, and every theorem
about ordered operations applies to it. A kernel that sums up to 4096 entries with 32 threads,
each thread a strided loop, then a halving step across the results of the threads that hold an
entry, `min 32 m` of them over `m` entries, and adds their sum to the start value, is
`split 4096 (stride 32 leftFold halving) leftFold`: the block of `split` has no start value, so the
halving runs over the thread results alone. A kernel whose threads with no entry add a zero to the
halving runs another tree, whose sum can differ in the sign of a zero. With
`TorchLean.Tensor.Tactic.ReduceOrder` imported,
`#reduce_order (split 4096 (stride 32 leftFold halving) leftFold) 4096` prints its tree when small,
its depth, whether it covers, and the factor `(1 + u)^d - 1` of the error bound at the common
binary formats, and the tactic `reduce_order` proves its coverage and depth bound.

## References

- N. J. Higham, The accuracy of floating point summation, SIAM J. Sci. Comput. 14 (1993),
  doi:10.1137/0914050: the error of a sum is bounded by the depth of its tree.
- P. Blanchard, N. J. Higham, T. Mary, A class of fast and accurate summation algorithms,
  SIAM J. Sci. Comput. 42 (2020), doi:10.1137/19M1257780: blocked summation.
-/

@[expose] public section

open FloatLib.Numerics (ReductionTree)
open TorchLean.ReductionSchedule (blockCount blockLength block laneCount laneLength lane
  lt_blockCount_iff)

namespace TorchLean.Tensor

-- A reduction tree hashes by its shape and leaves, so that an order holding one does.
deriving instance Hashable for ReductionTree

/-- The order of a reduction: finite data that gives, for each count of entries, the tree that
combines them (`ReduceOrder.tree`). -/
inductive ReduceOrder where
  /-- The chain from the start value through the entries in index order. -/
  | leftFold
  /-- The balanced tree over the start value and the entries. -/
  | pairwise
  /-- The start value, then a chain over the blocks of `width` entries, each block the chain of
  its entries. -/
  | blocked (width : Nat)
  /-- A given tree: the start value at the leaf `none`, entry `i` at the leaf `some i`. -/
  | ofTree (tree : ReductionTree (Option Nat))
  /-- Blocks of `width` consecutive entries, each block combined by `inner` over its own entries
  without a start value, then the block results by `outer` from the start value. A width `0` is
  the width `1`. -/
  | split (width : Nat) (inner outer : ReduceOrder)
  /-- Lanes of strided entries, lane `j` the entries `j, j + lanes, j + 2 * lanes, …`, each lane
  combined by `inner` over its own entries without a start value, then the lane results by `outer`
  from the start value. A lane count `0` is the lane count `1`. -/
  | stride (lanes : Nat) (inner outer : ReduceOrder)
  /-- The start value and the entries as positions `0, 1, …`, position `i` combined with position
  `i + h` for `h` the largest power of two below their count, then the `h` results by the same
  rule. -/
  | halving
  /-- The entries of `order` from the last: where `order` reads entry `i` of `n`, this order reads
  entry `n - 1 - i`. -/
  | reverse (order : ReduceOrder)
  deriving DecidableEq, Hashable, Repr, Inhabited


namespace ReduceOrder

/-! ## Trees -/

/-- The balanced tree over `g lo, …, g (lo + len)`: for `len > 0`, the first `(len + 1) / 2`
leaves on the left, the others on the right. It is `ReductionSchedule.bisect lo len` relabelled by
`g`. -/
def span {γ : Type*} (g : Nat → γ) : Nat → Nat → ReductionTree γ
  | lo, 0 => .leaf (g lo)
  | lo, len + 1 => .node (span g lo (len / 2)) (span g (lo + len / 2 + 1) (len - len / 2))
termination_by _ len => len

private theorem span_eq_map_bisect {γ : Type*} (g : Nat → γ) :
    ∀ lo len, span g lo len = (ReductionSchedule.bisect lo len).map g
  | lo, 0 => by rw [span, ReductionSchedule.bisect]; rfl
  | lo, len + 1 => by
    rw [span, ReductionSchedule.bisect, span_eq_map_bisect g lo (len / 2),
      span_eq_map_bisect g (lo + len / 2 + 1) (len - len / 2)]
    rfl
termination_by _ len => len
decreasing_by all_goals omega

theorem leaves_span {γ : Type*} (g : Nat → γ) :
    ∀ lo len, (span g lo len).leaves = (List.range' lo (len + 1)).map g := fun lo len => by
  rw [span_eq_map_bisect, ReductionTree.leaves_map, ReductionSchedule.leaves_bisect]

/-- A balanced tree over at most `2 ^ k` leaves has depth at most `k`. -/
theorem depth_span_le {γ : Type*} (g : Nat → γ) :
    ∀ lo len k, len + 1 ≤ 2 ^ k → (span g lo len).depth ≤ k := fun lo len k h => by
  rw [span_eq_map_bisect, ReductionTree.depth_map]
  exact ReductionSchedule.depth_bisect_le lo len k h

/-- `acc` followed, left to right, by one node per block of `w` leaves of the list, each block
the chain of its own leaves. -/
def blocks {γ : Type*} (w : Nat) (acc : ReductionTree γ) : List γ → ReductionTree γ
  | [] => acc
  | x :: xs => blocks w (.node acc (.leftChain x (xs.take (w - 1)))) (xs.drop (w - 1))
termination_by l => l.length
decreasing_by simp only [List.length_drop, List.length_cons]; omega

theorem leaves_blocks {γ : Type*} (w : Nat) :
    ∀ (acc : ReductionTree γ) (l : List γ), (blocks w acc l).leaves = acc.leaves ++ l
  | acc, [] => by simp [blocks]
  | acc, x :: xs => by
    rw [blocks, leaves_blocks, ReductionTree.leaves, ReductionTree.leaves_leftChain,
      List.append_assoc, List.cons_append, List.take_append_drop]
termination_by _ l => l.length
decreasing_by simp only [List.length_drop, List.length_cons]; omega

/-- The tree with each leaf `x` replaced by the leaf `y` where `keep x = some y` and dropped where
it is `none`: a node left with one child is that child, a tree left with no leaf is `none`. -/
def prune {γ δ : Type*} (keep : γ → Option δ) : ReductionTree γ → Option (ReductionTree δ)
  | .leaf x => (keep x).map .leaf
  | .node a b =>
    match prune keep a, prune keep b with
    | some a, some b => some (.node a b)
    | a, none => a
    | none, b => b

/-- The leaves of a pruned tree are the kept leaves, in order. -/
theorem leaves_prune {γ δ : Type*} (keep : γ → Option δ) (t : ReductionTree γ) :
    ((prune keep t).map ReductionTree.leaves).getD [] = t.leaves.filterMap keep := by
  induction t with
  | leaf x => cases h : keep x <;> simp [prune, ReductionTree.leaves, h]
  | node a b ha hb =>
    simp only [prune, ReductionTree.leaves, List.filterMap_append, ← ha, ← hb]
    generalize prune keep a = pa
    generalize prune keep b = pb
    cases pa <;> cases pb <;> simp [ReductionTree.leaves]

/-- Pruning that keeps every leaf relabels them. -/
theorem prune_of_isSome {γ δ : Type*} {keep : γ → Option δ} (d : δ) {t : ReductionTree γ}
    (h : ∀ x ∈ t.leaves, (keep x).isSome) :
    prune keep t = some (t.map fun x => (keep x).getD d) := by
  induction t with
  | leaf x =>
    obtain ⟨y, hy⟩ := Option.isSome_iff_exists.1 (h x (by simp [ReductionTree.leaves]))
    simp [prune, ReductionTree.map, hy]
  | node a b ha hb =>
    simp only [ReductionTree.leaves, List.mem_append] at h
    simp [prune, ReductionTree.map, ha fun x hx => h x (.inl hx), hb fun x hx => h x (.inr hx)]

/-- Whether a list of natural numbers is a permutation of `0, …, m - 1`, by sorting it: compiled
code checks the leaves of a given tree with it (`tree_eq_treeFast`), where the decision of
`List.Perm` looks for each entry of one list in the other. -/
def isPermRange (l : List Nat) (m : Nat) : Bool :=
  l.mergeSort == List.range m

theorem isPermRange_iff {l : List Nat} {m : Nat} :
    isPermRange l m = true ↔ l.Perm (List.range m) := by
  rw [isPermRange, beq_iff_eq]
  refine ⟨fun h => h ▸ (List.mergeSort_perm l _).symm, fun h => ?_⟩
  refine List.Perm.eq_of_pairwise (le := fun a b : Nat => decide (a ≤ b) = true)
    (fun a b _ _ hab hba => Nat.le_antisymm (of_decide_eq_true hab) (of_decide_eq_true hba))
    (List.pairwise_mergeSort (fun a b c hab hbc => ?_) (fun a b => ?_) l)
    (List.pairwise_lt_range.imp fun hab => decide_eq_true (Nat.le_of_lt hab))
    ((List.mergeSort_perm l _).trans h)
  · exact decide_eq_true (Nat.le_trans (of_decide_eq_true hab) (of_decide_eq_true hbc))
  · simp only [Bool.or_eq_true, decide_eq_true_eq]
    omega

theorem isPermRange_map_val_iff {n : Nat} {l : List (Fin n)} :
    isPermRange (l.map Fin.val) n = true ↔ l.Perm (List.finRange n) := by
  rw [isPermRange_iff, ← List.map_coe_finRange_eq_range, List.map_perm_map_iff Fin.val_injective]

/-- The leaf of `n` entries that a leaf of a given tree names: the start value, or entry `i` when
`i < n`. -/
def entry (n : Nat) : Option Nat → Option (Option (Fin n))
  | none => some none
  | some i => if h : i < n then some (some ⟨i, h⟩) else none

/-- Entry `i` of `n` entries where `i < n`, and no entry from `n` on. -/
def position (n i : Nat) : Option (Fin n) :=
  if h : i < n then some ⟨i, h⟩ else none

theorem position_of_lt {n i : Nat} (h : i < n) : position n i = some ⟨i, h⟩ := by
  simp [position, h]

theorem map_position_range (n : Nat) :
    (List.range n).map (position n) = (List.finRange n).map some := by
  rw [← List.map_coe_finRange_eq_range, List.map_map]
  exact List.map_congr_left fun i _ => position_of_lt i.isLt

theorem filterMap_position_range (n : Nat) :
    (List.range n).filterMap (position n) = List.finRange n := by
  rw [← List.map_coe_finRange_eq_range, List.filterMap_map]
  exact (List.filterMap_congr fun i _ => position_of_lt i.isLt).trans List.filterMap_some

/-- The leaf of `n` entries at position `j` of a tree over the start value and the entries: the
start value at `0`, entry `j` at `j + 1`. -/
def leafAt (n : Nat) : Nat → Option (Fin n)
  | 0 => none
  | j + 1 => position n j

/-- The tree that the leaf `x` of a tree over `c` blocks or lanes stands for: the start value at
`none`, and at `some k` the tree `g k` over the positions of `n` entries. -/
def part {c : Nat} (n : Nat) (g : Nat → ReductionTree Nat) :
    Option (Fin c) → ReductionTree (Option (Fin n))
  | none => .leaf none
  | some k => (g k.val).map (position n)

/-- A tree over the start value and `c` blocks or lanes, with the leaf `some k` replaced by the
tree `g k` over the positions of `n` entries. -/
def substitute {c : Nat} (n : Nat) (t : ReductionTree (Option (Fin c)))
    (g : Nat → ReductionTree Nat) : ReductionTree (Option (Fin n)) :=
  ReductionTree.bind t (part n g)

/-- The order over `m` entries without a start value, a tree over the positions `0, …, m - 1`:
the tree of each block of `split` and each lane of `stride`. It is the chain at `leftFold`, the
balanced tree over the entries at `pairwise`, the chain of block chains at `blocked w`, at
`ofTree t` the given tree's leaves `some i` with `i < m` when they name each position once (and
the chain otherwise), and at the other forms the same rule over the entries alone. -/
def schedule : ReduceOrder → ReductionSchedule
  | leftFold => ReductionSchedule.chain
  | pairwise => ReductionSchedule.pairwise
  | blocked w => ReductionSchedule.split w ReductionSchedule.chain ReductionSchedule.chain
  | ofTree t => fun m =>
    let given :=
      (prune (fun x : Option Nat => x.bind fun i => if i < m then some i else none) t).getD
        (.leaf 0)
    if given.leaves.Perm (List.range m) then given else ReductionSchedule.chain m
  | split w inner outer => ReductionSchedule.split w inner.schedule outer.schedule
  | stride l inner outer => ReductionSchedule.stride l inner.schedule outer.schedule
  | halving => ReductionSchedule.halving
  | reverse order => ReductionSchedule.reverse order.schedule

/-- Every order without a start value reads each of a positive count of positions once. -/
theorem covers_schedule : ∀ order : ReduceOrder, order.schedule.Covers
  | leftFold => ReductionSchedule.covers_chain
  | pairwise => ReductionSchedule.covers_pairwise
  | blocked w => fun m hm => ReductionSchedule.covers_split ReductionSchedule.covers_chain
      (ReductionSchedule.covers_chain _ (lt_blockCount_iff.2 (by simpa using hm)))
  | ofTree t => fun m hm => by
    dsimp only [schedule, ReductionSchedule.CoversAt]
    split_ifs with h
    · exact h
    · exact ReductionSchedule.covers_chain m hm
  | split w inner outer => fun m hm => ReductionSchedule.covers_split (covers_schedule inner)
      (covers_schedule outer _ (lt_blockCount_iff.2 (by simpa using hm)))
  | stride l inner outer => fun m hm => ReductionSchedule.covers_stride (covers_schedule inner)
      (covers_schedule outer _ (by simp only [laneCount]; omega))
  | halving => ReductionSchedule.covers_halving
  | reverse order => fun m hm => ReductionSchedule.covers_reverse (covers_schedule order m hm)

/-- `schedule` with the leaves of a given tree checked by sorting them (`isPermRange`), which
compiled code runs (`schedule_eq_scheduleFast`). -/
def scheduleFast : ReduceOrder → ReductionSchedule
  | leftFold => ReductionSchedule.chain
  | pairwise => ReductionSchedule.pairwise
  | blocked w => ReductionSchedule.split w ReductionSchedule.chain ReductionSchedule.chain
  | ofTree t => fun m =>
    let given :=
      (prune (fun x : Option Nat => x.bind fun i => if i < m then some i else none) t).getD
        (.leaf 0)
    if isPermRange given.leaves m then given else ReductionSchedule.chain m
  | split w inner outer => ReductionSchedule.split w inner.scheduleFast outer.scheduleFast
  | stride l inner outer => ReductionSchedule.stride l inner.scheduleFast outer.scheduleFast
  | halving => ReductionSchedule.halving
  | reverse order => ReductionSchedule.reverse order.scheduleFast

@[csimp] theorem schedule_eq_scheduleFast : @schedule = @scheduleFast := by
  funext order
  induction order with
  | leftFold => rfl
  | pairwise => rfl
  | blocked w => rfl
  | ofTree t =>
    funext m
    exact if_congr isPermRange_iff.symm rfl rfl
  | split w inner outer hi ho => rw [schedule, scheduleFast, hi, ho]
  | stride l inner outer hi ho => rw [schedule, scheduleFast, hi, ho]
  | halving => rfl
  | reverse order h => rw [schedule, scheduleFast, h]

/-- The tree of the order over `n` entries. A given tree is kept when its leaves below `n` name
each entry once; otherwise it is the start value combined with the left fold, so that every order
reads each entry once (`filterMap_leaves_tree_perm`). -/
def tree : ReduceOrder → (n : Nat) → ReductionTree (Option (Fin n))
  | leftFold, n => .leftChain none ((List.finRange n).map some)
  | pairwise, n =>
    span (fun | 0 => none | j + 1 => if h : j < n then some ⟨j, h⟩ else none) 0 n
  | blocked w, n => blocks w (.leaf none) ((List.finRange n).map some)
  | ofTree t, n =>
    let given := (prune (entry n) t).getD (.leaf none)
    if (given.leaves.filterMap id).Perm (List.finRange n) then given
    else .node (.leaf none) (.leftChain none ((List.finRange n).map some))
  | split w inner outer, n =>
    substitute n (outer.tree (blockCount w n)) (block w inner.schedule n)
  | stride l inner outer, n =>
    substitute n (outer.tree (laneCount l n)) (lane l inner.schedule n)
  | halving, n => (ReductionSchedule.halving (n + 1)).map (leafAt n)
  | reverse order, n => (order.tree n).map (Option.map Fin.rev)

theorem tree_split (w : Nat) (inner outer : ReduceOrder) (n : Nat) :
    (split w inner outer).tree n =
      substitute n (outer.tree (blockCount w n)) (block w inner.schedule n) := rfl

theorem tree_stride (l : Nat) (inner outer : ReduceOrder) (n : Nat) :
    (stride l inner outer).tree n =
      substitute n (outer.tree (laneCount l n)) (lane l inner.schedule n) := rfl

theorem tree_halving (n : Nat) :
    halving.tree n = (ReductionSchedule.halving (n + 1)).map (leafAt n) := rfl

theorem tree_reverse (order : ReduceOrder) (n : Nat) :
    (reverse order).tree n = (order.tree n).map (Option.map Fin.rev) := rfl

private theorem tree_ofTree_of_perm {t : ReductionTree (Option Nat)} {n : Nat}
    (h : (((prune (entry n) t).getD (.leaf none)).leaves.filterMap id).Perm (List.finRange n)) :
    (ofTree t).tree n = (prune (entry n) t).getD (.leaf none) := by
  simp only [tree]
  exact ite_eq_left_iff.2 fun hn => absurd h hn

private theorem tree_ofTree_of_not_perm {t : ReductionTree (Option Nat)} {n : Nat}
    (h : ¬(((prune (entry n) t).getD (.leaf none)).leaves.filterMap id).Perm (List.finRange n)) :
    (ofTree t).tree n = .node (.leaf none) (.leftChain none ((List.finRange n).map some)) := by
  simp only [tree]
  exact ite_eq_right_iff.2 fun hp => absurd hp h

/-- `tree` with the leaves of a given tree checked by sorting them (`isPermRange`), which compiled
code runs (`tree_eq_treeFast`). -/
def treeFast : ReduceOrder → (n : Nat) → ReductionTree (Option (Fin n))
  | leftFold, n => .leftChain none ((List.finRange n).map some)
  | pairwise, n =>
    span (fun | 0 => none | j + 1 => if h : j < n then some ⟨j, h⟩ else none) 0 n
  | blocked w, n => blocks w (.leaf none) ((List.finRange n).map some)
  | ofTree t, n =>
    let given := (prune (entry n) t).getD (.leaf none)
    if isPermRange ((given.leaves.filterMap id).map Fin.val) n then given
    else .node (.leaf none) (.leftChain none ((List.finRange n).map some))
  | split w inner outer, n =>
    substitute n (outer.treeFast (blockCount w n)) (block w inner.schedule n)
  | stride l inner outer, n =>
    substitute n (outer.treeFast (laneCount l n)) (lane l inner.schedule n)
  | halving, n => (ReductionSchedule.halving (n + 1)).map (leafAt n)
  | reverse order, n => (order.treeFast n).map (Option.map Fin.rev)

@[csimp] theorem tree_eq_treeFast : @tree = @treeFast := by
  funext order n
  induction order generalizing n with
  | leftFold => rfl
  | pairwise => rfl
  | blocked w => rfl
  | ofTree t => exact if_congr isPermRange_map_val_iff.symm rfl rfl
  | split w inner outer _ ho => rw [tree_split, treeFast, ho]
  | stride l inner outer _ ho => rw [tree_stride, treeFast, ho]
  | halving => rfl
  | reverse order h => rw [tree_reverse, treeFast, h]

/-- A given tree whose leaves name each entry below `n` once is, over `n` entries, that tree
without its leaves from `n` on. -/
theorem tree_ofTree_of_count {t : ReductionTree (Option Nat)} {n : Nat}
    (h : ∀ i < n, t.leaves.count (some i) = 1) :
    (ofTree t).tree n = (prune (entry n) t).getD (.leaf none) := by
  have hcount : ∀ (l : List (Option Nat)) (a : Fin n),
      ((l.filterMap (entry n)).filterMap id).count a = l.count (some a.val) := by
    intro l a
    induction l with
    | nil => rfl
    | cons x l ih =>
      rcases x with _ | i
      · simpa [entry] using ih
      · by_cases hi : i < n
        · have he : entry n (some i) = some (some ⟨i, hi⟩) := by simp [entry, hi]
          rw [List.filterMap_cons_some he,
            List.filterMap_cons_some (rfl : id (some (⟨i, hi⟩ : Fin n)) = _), List.count_cons, ih,
            List.count_cons]
          simp [Fin.ext_iff]
        · have he : entry n (some i) = none := by simp [entry, hi]
          have hne : i ≠ a.val := fun he => hi (he ▸ a.isLt)
          rw [List.filterMap_cons_none he, ih, List.count_cons]
          simp [hne]
  refine tree_ofTree_of_perm (List.perm_iff_count.2 fun a => ?_)
  have hl := leaves_prune (entry n) t
  rw [List.count_eq_one_of_mem (List.nodup_finRange n) (List.mem_finRange a)]
  cases hp : prune (entry n) t with
  | none =>
    simp only [hp, Option.map_none, Option.getD_none] at hl
    have := hcount t.leaves a
    rw [← hl, h a.val a.isLt] at this
    exact absurd this (by simp)
  | some u =>
    simp only [hp, Option.map_some, Option.getD_some] at hl ⊢
    rw [hl, hcount, h a.val a.isLt]

/-- The pairwise tree over `n` entries has depth at most `⌈log₂ (n + 1)⌉`. -/
theorem depth_pairwise_le (n : Nat) : (pairwise.tree n).depth ≤ Nat.clog 2 (n + 1) :=
  depth_span_le _ 0 n _ (Nat.le_pow_clog Nat.one_lt_two _)

/-- The tree over `n` entries evaluated with `step`, reading `start` at `none` and `value i` at
`some i`. -/
def fold {β : Type*} (order : ReduceOrder) (n : Nat) (step : β → β → β) (start : β)
    (value : Fin n → β) : β :=
  (order.tree n).eval step (·.elim start value)

/-- The left fold steps from the start value through the entries in index order. -/
theorem fold_leftFold {β : Type*} (n : Nat) (step : β → β → β) (start : β) (value : Fin n → β) :
    leftFold.fold n step start value =
      (List.finRange n).foldl (fun acc i => step acc (value i)) start := by
  simp [fold, tree, ReductionTree.eval_leftChain, List.foldl_map]

/-- The depth of the order's tree is its fold with the step `max a b + 1` from `0` at every leaf,
which compiled code computes by `foldImpl` (`fold_eq_foldImpl`), building no tree but those of
`ofTree` orders. -/
theorem depth_tree_eq_fold (order : ReduceOrder) (n : Nat) :
    (order.tree n).depth = order.fold n (fun a b => max a b + 1) 0 fun _ => 0 := by
  have h : ∀ t : ReductionTree (Option (Fin n)),
      t.depth = t.eval (fun a b => max a b + 1) (·.elim 0 fun _ => 0) := by
    intro t
    induction t with
    | leaf x => cases x <;> rfl
    | node a b ha hb => rw [ReductionTree.depth, ReductionTree.eval, ha, hb]
  exact h _

/-- The count of start leaves of the order's tree is its fold with the step `+` from `1` at the
start value and `0` at the entries. -/
theorem count_none_tree_eq_fold (order : ReduceOrder) (n : Nat) :
    (order.tree n).leaves.count none = order.fold n (· + ·) 1 fun _ => 0 := by
  rw [fold, ReductionTree.eval_add_eq_sum]
  induction (order.tree n).leaves with
  | nil => rfl
  | cons x l ih => cases x <;> simp [ih, Nat.add_comm]

/-- Without a start value, the left fold of `Option.merge step` over `some` of `n > 0` entries is
`some` of the loop from entry `0` through the others in index order. -/
theorem fold_leftFold_merge {β : Type*} {n : Nat} (hn : 0 < n) (step : β → β → β)
    (value : Fin n → β) :
    leftFold.fold n (Option.merge step) none (fun i => some (value i)) =
      some ((List.finRange (n - 1)).foldl
        (fun acc (i : Fin (n - 1)) => step acc (value ⟨i + 1, Nat.add_lt_of_lt_sub i.2⟩))
        (value ⟨0, hn⟩)) := by
  rw [fold_leftFold, TorchLean.List.foldl_finRange_of_pos hn]
  exact List.foldl_hom some fun _ _ => rfl

/-! ## Coverage -/

/-- The tree over `n` entries has the start value and each entry as leaves, once each. -/
def Covers (order : ReduceOrder) (n : Nat) : Prop :=
  (order.tree n).leaves.Perm (none :: (List.finRange n).map some)

instance (order : ReduceOrder) (n : Nat) : Decidable (order.Covers n) :=
  inferInstanceAs (Decidable (List.Perm _ _))

private theorem nodup_leaves (n : Nat) : (none :: (List.finRange n).map some).Nodup :=
  List.nodup_cons.2 ⟨by simp, (List.nodup_finRange n).map (Option.some_injective _)⟩

/-- Leaves are the start value and each of `n` entries once exactly when they repeat none and have
every one. -/
private theorem perm_iff_nodup {n : Nat} {l : List (Option (Fin n))} :
    l.Perm (none :: (List.finRange n).map some) ↔ l.Nodup ∧ ∀ x, x ∈ l := by
  have hmem : ∀ x : Option (Fin n), x ∈ none :: (List.finRange n).map some := by
    rintro (_ | i) <;> simp
  refine ⟨fun h => ⟨h.nodup_iff.2 (nodup_leaves n), fun x => h.mem_iff.2 (hmem x)⟩,
    fun ⟨hn, hm⟩ => ?_⟩
  exact (List.perm_ext_iff_of_nodup hn (nodup_leaves n)).2 fun x => iff_of_true (hm x) (hmem x)

/-- An order covers `n` entries exactly when its tree over them repeats no leaf and has every
leaf. -/
theorem covers_iff {order : ReduceOrder} {n : Nat} :
    order.Covers n ↔ (order.tree n).leaves.Nodup ∧ ∀ x, x ∈ (order.tree n).leaves :=
  perm_iff_nodup

theorem covers_leftFold (n : Nat) : leftFold.Covers n := by
  simp [Covers, tree, ReductionTree.leaves_leftChain]

theorem covers_pairwise (n : Nat) : pairwise.Covers n := by
  unfold Covers
  refine List.Perm.of_eq (List.ext_getElem (by simp [tree, leaves_span]) fun i h₁ h₂ => ?_)
  simp only [tree, leaves_span, List.getElem_map, List.getElem_range']
  cases i with
  | zero => simp
  | succ i =>
    have hi : i < n := by simp at h₂; omega
    simp [hi]

theorem covers_blocked (w n : Nat) : (blocked w).Covers n := by
  simp [Covers, tree, leaves_blocks, ReductionTree.leaves]

theorem covers_halving (n : Nat) : halving.Covers n := by
  have h : (ReductionSchedule.halving (n + 1)).leaves.Perm (List.range (n + 1)) :=
    ReductionSchedule.covers_halving (n + 1) (Nat.succ_pos n)
  have e : (List.range (n + 1)).map (leafAt n) = none :: (List.finRange n).map some := by
    rw [List.range_succ_eq_map, List.map_cons, List.map_map, ← map_position_range]
    rfl
  rw [Covers, tree_halving, ReductionTree.leaves_map, ← e]
  exact h.map _

private theorem filterMap_flatMap_part {c n : Nat} (g : Nat → ReductionTree Nat) :
    ∀ l : List (Option (Fin c)), (l.flatMap fun x => (part n g x).leaves).filterMap id =
      (l.filterMap id).flatMap fun k => (g k.val).leaves.filterMap (position n)
  | [] => rfl
  | none :: l => by
    rw [List.flatMap_cons, List.filterMap_append, filterMap_flatMap_part g l,
      List.filterMap_cons_none (rfl : id (none : Option (Fin c)) = none)]
    rfl
  | some k :: l => by
    rw [List.flatMap_cons, List.filterMap_append, filterMap_flatMap_part g l,
      List.filterMap_cons_some (rfl : id (some k) = some k), List.flatMap_cons]
    simp only [part, ReductionTree.leaves_map, List.filterMap_map]
    rfl

private theorem count_none_flatMap_part {c n : Nat} {g : Nat → ReductionTree Nat}
    (hlt : ∀ (k : Fin c) (x : Nat), x ∈ (g k.val).leaves → x < n) :
    ∀ l : List (Option (Fin c)),
      (l.flatMap fun x => (part n g x).leaves).count none = l.count none
  | [] => rfl
  | x :: l => by
    rw [List.flatMap_cons, List.count_append, count_none_flatMap_part hlt l, List.count_cons]
    rcases x with _ | k
    · simp [part, ReductionTree.leaves, Nat.add_comm]
    · have h0 : (part n g (some k)).leaves.count none = 0 := by
        rw [List.count_eq_zero]
        simp only [part, ReductionTree.leaves_map, List.mem_map, not_exists, not_and]
        intro x hx hpos
        rw [position_of_lt (hlt k x hx)] at hpos
        simp at hpos
      simp [h0]

private theorem lt_of_mem_flatMap_range {c n : Nat} {g : Nat → ReductionTree Nat}
    (h : ((List.range c).flatMap fun k => (g k).leaves).Perm (List.range n)) (k : Fin c)
    (x : Nat) (hx : x ∈ (g k.val).leaves) : x < n :=
  List.mem_range.1 (h.subset (List.mem_flatMap.2 ⟨k.val, List.mem_range.2 k.isLt, hx⟩))

/-- A tree over the start value and `c` blocks or lanes that reads each block once, with blocks
that read the positions below `n` once between them, reads each of `n` entries once. -/
theorem substitute_filterMap_perm {c n : Nat} {t : ReductionTree (Option (Fin c))}
    {g : Nat → ReductionTree Nat} (ht : (t.leaves.filterMap id).Perm (List.finRange c))
    (hg : ((List.range c).flatMap fun k => (g k).leaves).Perm (List.range n)) :
    ((substitute n t g).leaves.filterMap id).Perm (List.finRange n) := by
  rw [substitute, ReductionTree.leaves_bind, filterMap_flatMap_part]
  refine (ht.flatMap_right _).trans ?_
  have e : ((List.finRange c).flatMap fun k => (g k.val).leaves.filterMap (position n)) =
      ((List.range c).flatMap fun k => (g k).leaves).filterMap (position n) := by
    rw [List.filterMap_flatMap, ← List.map_coe_finRange_eq_range, List.flatMap_map]
  rw [e, ← filterMap_position_range n]
  exact hg.filterMap _

private theorem perm_blocks (w : Nat) (inner : ReduceOrder) (n : Nat) :
    ((List.range (blockCount w n)).flatMap fun k => (block w inner.schedule n k).leaves).Perm
      (List.range n) :=
  ReductionSchedule.perm_range_blocks (covers_schedule inner) (List.Perm.refl _)

private theorem perm_lanes (l : Nat) (inner : ReduceOrder) (n : Nat) :
    ((List.range (laneCount l n)).flatMap fun j => (lane l inner.schedule n j).leaves).Perm
      (List.range n) :=
  ReductionSchedule.perm_range_lanes (covers_schedule inner) (List.Perm.refl _)

private theorem filterMap_of_covers {order : ReduceOrder} {n : Nat} (h : order.Covers n) :
    ((order.tree n).leaves.filterMap id).Perm (List.finRange n) := by
  simpa [List.filterMap_map, Function.comp_def] using h.filterMap id

/-- Every order reads each of `n` entries once: the entries among the leaves of its tree are a
permutation of them. -/
theorem filterMap_leaves_tree_perm (order : ReduceOrder) (n : Nat) :
    ((order.tree n).leaves.filterMap id).Perm (List.finRange n) := by
  induction order generalizing n with
  | leftFold => exact filterMap_of_covers (covers_leftFold n)
  | pairwise => exact filterMap_of_covers (covers_pairwise n)
  | blocked w => exact filterMap_of_covers (covers_blocked w n)
  | ofTree t =>
    by_cases h :
        (((prune (entry n) t).getD (.leaf none)).leaves.filterMap id).Perm (List.finRange n)
    · rwa [tree_ofTree_of_perm h]
    · rw [tree_ofTree_of_not_perm h]
      simp [ReductionTree.leaves, ReductionTree.leaves_leftChain, List.filterMap_map]
  | split w inner outer _ iho => exact substitute_filterMap_perm (iho _) (perm_blocks w inner n)
  | stride l inner outer _ iho => exact substitute_filterMap_perm (iho _) (perm_lanes l inner n)
  | halving => exact filterMap_of_covers (covers_halving n)
  | reverse order ih =>
    have e : ((order.tree n).leaves.map (Option.map Fin.rev)).filterMap id =
        ((order.tree n).leaves.filterMap id).map Fin.rev := by
      rw [List.filterMap_map, List.map_filterMap]
      rfl
    rw [tree_reverse, ReductionTree.leaves_map, e]
    exact ((ih n).map Fin.rev).trans
      ((List.Perm.of_eq List.finRange_reverse.symm).trans (List.reverse_perm _))

/-- A given tree covers `n` entries exactly when its leaves below `n` are the start value and each
entry once. -/
theorem covers_ofTree_iff {t : ReductionTree (Option Nat)} {n : Nat} :
    (ofTree t).Covers n ↔
      ((prune (entry n) t).getD (.leaf none)).leaves.Perm (none :: (List.finRange n).map some) := by
  by_cases h : (((prune (entry n) t).getD (.leaf none)).leaves.filterMap id).Perm (List.finRange n)
  · rw [Covers, tree_ofTree_of_perm h]
  · refine iff_of_false (fun hp => ?_) fun hp => h ?_
    · rw [Covers, tree_ofTree_of_not_perm h] at hp
      have hn := hp.nodup_iff.2 (nodup_leaves n)
      simp [ReductionTree.leaves, ReductionTree.leaves_leftChain] at hn
    · simpa [List.filterMap_map, Function.comp_def] using hp.filterMap id

/-- At each count an order is the given tree of its own tree there. -/
theorem tree_ofTree (order : ReduceOrder) (n : Nat) :
    (ofTree ((order.tree n).map (Option.map Fin.val))).tree n = order.tree n := by
  have key : ∀ t : ReductionTree (Option (Fin n)),
      prune (entry n) (t.map (Option.map Fin.val)) = some t := by
    intro t
    induction t with
    | leaf x => cases x <;> simp [ReductionTree.map, prune, entry]
    | node a b ha hb => simp [ReductionTree.map, prune, ha, hb]
  have h := tree_ofTree_of_perm (t := (order.tree n).map (Option.map Fin.val)) (n := n)
  simp only [key, Option.getD_some] at h
  exact h (filterMap_leaves_tree_perm order n)

/-- A list of optional entries is its `none`s followed by its entries. -/
private theorem perm_replicate_none {n : Nat} : ∀ l : List (Option (Fin n)),
    l.Perm (List.replicate (l.count none) none ++ (l.filterMap id).map some)
  | [] => List.Perm.refl _
  | none :: l => by
    rw [List.count_cons_self, List.replicate_succ,
      List.filterMap_cons_none (rfl : id (none : Option (Fin n)) = none), List.cons_append]
    exact (perm_replicate_none l).cons none
  | some a :: l => by
    have hc : (some a :: l).count none = l.count none := by simp
    rw [hc, List.filterMap_cons_some (rfl : id (some a) = some a), List.map_cons]
    exact ((perm_replicate_none l).cons (some a)).trans List.perm_middle.symm

/-- An order covers `n` entries exactly when its tree over them has the start value once: it reads
each entry once at every count (`filterMap_leaves_tree_perm`). -/
theorem covers_iff_count_none {order : ReduceOrder} {n : Nat} :
    order.Covers n ↔ (order.tree n).leaves.count none = 1 := by
  constructor
  · intro h
    rw [h.count_eq none, List.count_cons_self, List.count_eq_zero.2 (by simp)]
  · intro h
    refine (perm_replicate_none _).trans ?_
    rw [h, List.replicate_one, List.singleton_append]
    exact ((filterMap_leaves_tree_perm order n).map some).cons none

/-- The tree of an order over `n` entries has one node less than its start leaves and the `n`
entries, each of which it has once (`filterMap_leaves_tree_perm`). -/
theorem nodeCount_tree_add_one (order : ReduceOrder) (n : Nat) :
    (order.tree n).nodeCount + 1 = (order.tree n).leaves.count none + n := by
  rw [← ReductionTree.length_leaves, (perm_replicate_none _).length_eq, List.length_append,
    List.length_replicate, List.length_map, (filterMap_leaves_tree_perm order n).length_eq,
    List.length_finRange]

/-- The tree of an order that covers `n` entries has `n` nodes. -/
theorem nodeCount_tree_of_covers {order : ReduceOrder} {n : Nat} (h : order.Covers n) :
    (order.tree n).nodeCount = n := by
  have := nodeCount_tree_add_one order n
  rw [covers_iff_count_none.1 h] at this
  omega

/-- Blocks cover `n` entries exactly when the outer order covers the count of blocks, whatever the
inner order is. -/
theorem covers_split_iff {w : Nat} {inner outer : ReduceOrder} {n : Nat} :
    (split w inner outer).Covers n ↔ outer.Covers (blockCount w n) := by
  rw [covers_iff_count_none, covers_iff_count_none, tree_split, substitute,
    ReductionTree.leaves_bind,
    count_none_flatMap_part (lt_of_mem_flatMap_range (perm_blocks w inner n))]

/-- Lanes cover `n` entries exactly when the outer order covers the count of lanes, whatever the
inner order is. -/
theorem covers_stride_iff {l : Nat} {inner outer : ReduceOrder} {n : Nat} :
    (stride l inner outer).Covers n ↔ outer.Covers (laneCount l n) := by
  rw [covers_iff_count_none, covers_iff_count_none, tree_stride, substitute,
    ReductionTree.leaves_bind,
    count_none_flatMap_part (lt_of_mem_flatMap_range (perm_lanes l inner n))]

private theorem count_none_map {a b : Nat} (f : Fin a → Fin b) : ∀ l : List (Option (Fin a)),
    (l.map (Option.map f)).count none = l.count none
  | [] => rfl
  | x :: l => by
    rcases x with _ | a <;> simp [count_none_map f l]

theorem covers_reverse_iff {order : ReduceOrder} {n : Nat} :
    (reverse order).Covers n ↔ order.Covers n := by
  rw [covers_iff_count_none, covers_iff_count_none, tree_reverse, ReductionTree.leaves_map,
    count_none_map]

private theorem covers_ofTree_mono {t : ReductionTree (Option Nat)} {k m : Nat}
    (h : (ofTree t).Covers k) (hm : m ≤ k) : (ofTree t).Covers m := by
  -- The leaves kept over `m` entries are those kept over `k`, less the entries from `m` on.
  have hkm : t.leaves.filterMap (entry m) =
      (t.leaves.filterMap (entry k)).filterMap (entry m ∘ Option.map Fin.val) := by
    rw [List.filterMap_filterMap]
    refine List.filterMap_congr fun x _ => ?_
    rcases x with _ | i
    · rfl
    · by_cases hik : i < k
      · simp [entry, hik]
      · simp [entry, hik, show ¬i < m by omega]
  have leaves_given : ∀ n, ((prune (entry n) t).getD (.leaf none)).leaves =
      if t.leaves.filterMap (entry n) = [] then [none] else t.leaves.filterMap (entry n) := by
    intro n
    have h := leaves_prune (entry n) t
    cases hp : prune (entry n) t with
    | none => simp_all [ReductionTree.leaves]
    | some u =>
      simp only [hp, Option.map_some, Option.getD_some] at h ⊢
      rw [← h, ite_eq_right fun hu => by simpa [hu] using u.length_leaves]
  rw [covers_ofTree_iff, perm_iff_nodup, leaves_given] at h ⊢
  by_cases hk : t.leaves.filterMap (entry k) = []
  · rw [ite_eq_left hk] at h
    rw [hkm, hk, List.filterMap_nil, ite_eq_left rfl]
    refine ⟨List.nodup_singleton _, fun x => ?_⟩
    rcases x with _ | i
    · exact List.mem_singleton_self _
    · simpa using h.2 (some (Fin.castLE hm i))
  · rw [ite_eq_right hk] at h
    have hnone : none ∈ t.leaves.filterMap (entry m) := by
      rw [hkm, List.mem_filterMap]
      exact ⟨none, h.2 none, rfl⟩
    rw [ite_eq_right (List.ne_nil_of_mem hnone), hkm]
    refine ⟨h.1.filterMap fun a a' b ha ha' => ?_, fun x => ?_⟩
    · rcases a with _ | a <;> rcases a' with _ | a' <;> rcases b with _ | b <;>
        simp only [Function.comp_apply, Option.map_none, Option.map_some, entry,
          Option.mem_def, Option.some.injEq, reduceCtorEq] at ha ha' <;>
        (try split at ha) <;> (try split at ha') <;> simp_all [Fin.ext_iff]
    · rw [List.mem_filterMap]
      rcases x with _ | i
      · exact ⟨none, h.2 none, rfl⟩
      · exact ⟨some (Fin.castLE hm i), h.2 _, by simp [entry, i.isLt]⟩

private theorem covers_mono : ∀ (order : ReduceOrder) (k m : Nat), order.Covers k → m ≤ k →
    order.Covers m
  | leftFold, _, m, _, _ => covers_leftFold m
  | pairwise, _, m, _, _ => covers_pairwise m
  | blocked w, _, m, _, _ => covers_blocked w m
  | ofTree _, _, _, h, hm => covers_ofTree_mono h hm
  | split w _ outer, _, _, h, hm =>
    covers_split_iff.2 (covers_mono outer _ _ (covers_split_iff.1 h)
      (by unfold blockCount; exact Nat.div_le_div_right (by omega)))
  | stride l _ outer, _, _, h, hm =>
    covers_stride_iff.2 (covers_mono outer _ _ (covers_stride_iff.1 h)
      (by unfold laneCount; omega))
  | halving, _, m, _, _ => covers_halving m
  | reverse order, _, _, h, hm =>
    covers_reverse_iff.2 (covers_mono order _ _ (covers_reverse_iff.1 h) hm)

/-- An order that covers `k` entries covers every smaller count. -/
theorem Covers.mono {order : ReduceOrder} {k m : Nat} (h : order.Covers k) (hm : m ≤ k) :
    order.Covers m :=
  covers_mono order k m h hm

/-- A test of coverage: `true` at every composition of the built-in orders without their trees,
read through the outer orders of `split` and `stride` at the count of blocks or lanes, and the
decision of `Covers` at a given tree. -/
def isCover : ReduceOrder → Nat → Bool
  | ofTree t, n => decide ((ofTree t).Covers n)
  | split w _ outer, n => outer.isCover (blockCount w n)
  | stride l _ outer, n => outer.isCover (laneCount l n)
  | reverse order, n => order.isCover n
  | _, _ => true

@[simp] theorem isCover_leftFold (n : Nat) : leftFold.isCover n = true := rfl

@[simp] theorem isCover_pairwise (n : Nat) : pairwise.isCover n = true := rfl

@[simp] theorem isCover_blocked (w n : Nat) : (blocked w).isCover n = true := rfl

@[simp] theorem isCover_halving (n : Nat) : halving.isCover n = true := rfl

@[simp] theorem isCover_split (w : Nat) (inner outer : ReduceOrder) (n : Nat) :
    (split w inner outer).isCover n = outer.isCover (blockCount w n) := rfl

@[simp] theorem isCover_stride (l : Nat) (inner outer : ReduceOrder) (n : Nat) :
    (stride l inner outer).isCover n = outer.isCover (laneCount l n) := rfl

@[simp] theorem isCover_reverse (order : ReduceOrder) (n : Nat) :
    order.reverse.isCover n = order.isCover n := rfl

private theorem isCover_iff_aux : ∀ (order : ReduceOrder) (n : Nat),
    order.isCover n = true ↔ order.Covers n
  | leftFold, n => iff_of_true rfl (covers_leftFold n)
  | pairwise, n => iff_of_true rfl (covers_pairwise n)
  | blocked w, n => iff_of_true rfl (covers_blocked w n)
  | ofTree _, _ => decide_eq_true_iff
  | split w _ outer, n => (isCover_iff_aux outer (blockCount w n)).trans covers_split_iff.symm
  | stride l _ outer, n => (isCover_iff_aux outer (laneCount l n)).trans covers_stride_iff.symm
  | halving, n => iff_of_true rfl (covers_halving n)
  | reverse order, n => (isCover_iff_aux order n).trans covers_reverse_iff.symm

theorem isCover_iff {order : ReduceOrder} {n : Nat} : order.isCover n = true ↔ order.Covers n :=
  isCover_iff_aux order n

theorem covers_of_isCover {order : ReduceOrder} {n : Nat} (h : order.isCover n = true) :
    order.Covers n :=
  isCover_iff.1 h

/-- `isCover` with the start leaves of a given tree counted, which compiled code runs
(`isCover_eq_isCoverFast`): an order covers its entries exactly when its tree has the start value
once (`covers_iff_count_none`). -/
def isCoverFast : ReduceOrder → Nat → Bool
  | ofTree t, n => ((ofTree t).tree n).leaves.count none == 1
  | split w _ outer, n => outer.isCoverFast (blockCount w n)
  | stride l _ outer, n => outer.isCoverFast (laneCount l n)
  | reverse order, n => order.isCoverFast n
  | _, _ => true

@[csimp] theorem isCover_eq_isCoverFast : @isCover = @isCoverFast := by
  funext order n
  induction order generalizing n with
  | ofTree t =>
    exact Bool.eq_iff_iff.2
      (decide_eq_true_iff.trans (covers_iff_count_none.trans beq_iff_eq.symm))
  | split w _ outer _ ho => exact ho _
  | stride l _ outer _ ho => exact ho _
  | reverse order h => exact h n
  | _ => rfl

/-- Every order folds, at each count, as the given tree of its own tree there. -/
theorem fold_ofTree_tree {β : Type*} (order : ReduceOrder) (n : Nat) (step : β → β → β)
    (start : β) (value : Fin n → β) :
    (ofTree ((order.tree n).map (Option.map Fin.val))).fold n step start value =
      order.fold n step start value := by
  unfold fold
  rw [tree_ofTree]

theorem covers_ofTree_tree {order : ReduceOrder} {n : Nat} :
    (ofTree ((order.tree n).map (Option.map Fin.val))).Covers n ↔ order.Covers n := by
  unfold Covers
  rw [tree_ofTree]

theorem isCover_ofTree_tree (order : ReduceOrder) (n : Nat) :
    (ofTree ((order.tree n).map (Option.map Fin.val))).isCover n = order.isCover n :=
  Bool.eq_iff_iff.2 (isCover_iff.trans (covers_ofTree_tree.trans isCover_iff.symm))

/-! ## Blocks of the left fold -/

private theorem foldl_node_map {γ δ : Type*} (f : γ → δ) :
    ∀ (l : List γ) (t : ReductionTree γ),
      (l.foldl (fun t x => .node t (.leaf x)) t).map f =
        (l.map f).foldl (fun t x => .node t (.leaf x)) (t.map f)
  | [], _ => rfl
  | x :: l, t => by
    rw [List.foldl_cons, foldl_node_map f l, List.map_cons, List.foldl_cons]
    rfl

theorem map_leftChain {γ δ : Type*} (f : γ → δ) (a : γ) (l : List γ) :
    (ReductionTree.leftChain a l).map f = .leftChain (f a) (l.map f) :=
  foldl_node_map f l (.leaf a)

private theorem bind_foldl_node {γ δ : Type*} (g : γ → ReductionTree δ) :
    ∀ (l : List γ) (t : ReductionTree γ),
      ReductionTree.bind (l.foldl (fun t x => .node t (.leaf x)) t) g =
        l.foldl (fun acc x => .node acc (g x)) (ReductionTree.bind t g)
  | [], _ => rfl
  | x :: l, t => by
    rw [List.foldl_cons, bind_foldl_node g l, List.foldl_cons]
    rfl

theorem bind_leftChain {γ δ : Type*} (a : γ) (l : List γ) (g : γ → ReductionTree δ) :
    ReductionTree.bind (.leftChain a l) g = l.foldl (fun acc x => .node acc (g x)) (g a) :=
  bind_foldl_node g l (.leaf a)

private theorem take_range' : ∀ (k s n : Nat), (List.range' s n).take k = List.range' s (min k n)
  | 0, _, _ => by simp
  | _ + 1, _, 0 => by simp
  | k + 1, s, n + 1 => by
    rw [List.range'_succ, List.take_succ_cons, take_range' k (s + 1) n,
      show min (k + 1) (n + 1) = min k n + 1 by omega, List.range'_succ]

/-- `blocks` over the positions from block `k` on: one node per block, each the chain of its
positions. -/
private theorem blocks_range' {γ : Type*} (w n : Nat) (P : Nat → γ) :
    ∀ (d k : Nat) (acc : ReductionTree γ), blockCount w n - k = d →
      blocks w acc ((List.range' (k * max w 1) (n - k * max w 1)).map P) =
        (List.range' k d).foldl (fun acc j => .node acc (.leftChain (P (j * max w 1))
          ((List.range' (j * max w 1 + 1) (blockLength w n j - 1)).map P))) acc
  | 0, k, acc, hd => by
    have h1 : ¬k * max w 1 < n := fun h => by
      have := lt_blockCount_iff.2 h
      omega
    rw [show n - k * max w 1 = 0 by omega, List.range'_zero, List.map_nil, blocks,
      List.range'_zero, List.foldl_nil]
  | d + 1, k, acc, hd => by
    have hk : k * max w 1 < n := lt_blockCount_iff.1 (by omega)
    obtain ⟨len, hlen⟩ : ∃ len, n - k * max w 1 = len + 1 := ⟨n - k * max w 1 - 1, by omega⟩
    rw [hlen, List.range'_succ, List.map_cons, blocks, List.range'_succ, List.foldl_cons,
      ← blocks_range' w n P d (k + 1) _ (by omega)]
    congr 1
    · rw [← List.map_take, take_range']
      congr 4
      unfold blockLength
      omega
    · rw [← List.map_drop, List.drop_range', Nat.add_mul, Nat.one_mul]
      congr 2
      · omega
      · omega

/-- The blocked order is blocks of its width, each the left fold of its entries, then the left
fold of the blocks. -/
theorem tree_blocked (w n : Nat) : (blocked w).tree n = (split w leftFold leftFold).tree n := by
  have hb := blocks_range' w n (position n) (blockCount w n) 0 (.leaf none) (Nat.sub_zero _)
  rw [Nat.zero_mul, Nat.sub_zero, ← List.range_eq_range', map_position_range] at hb
  show blocks w (.leaf none) ((List.finRange n).map some) =
    substitute n (.leftChain none ((List.finRange (blockCount w n)).map some))
      (block w ReductionSchedule.chain n)
  rw [hb, substitute, bind_leftChain, List.foldl_map, ← List.range_eq_range',
    ← List.map_coe_finRange_eq_range, List.foldl_map]
  congr 1
  funext acc k
  congr 1
  rw [part, block, ReductionSchedule.chain, map_leftChain, map_leftChain, List.map_map,
    ← List.map_map, List.map_add_range']
  simp only [Nat.add_zero]

/-! ## Depth -/

private theorem depth_prune_le {γ δ : Type*} (keep : γ → Option δ) :
    ∀ (t : ReductionTree γ) (u : ReductionTree δ), prune keep t = some u → u.depth ≤ t.depth
  | .leaf x, u, h => by
    cases hx : keep x <;> simp [prune, hx] at h
    subst h
    exact le_refl _
  | .node a b, u, h => by
    have hda := depth_prune_le keep a
    have hdb := depth_prune_le keep b
    rw [ReductionTree.depth]
    simp only [prune] at h
    cases ha : prune keep a <;> cases hb : prune keep b <;> rw [ha, hb] at h <;>
      simp only [Option.some.injEq, reduceCtorEq] at h <;> subst h
    · have := hdb _ hb
      omega
    · have := hda _ ha
      omega
    · have := hda _ ha
      have := hdb _ hb
      rw [ReductionTree.depth]
      omega

/-- A tree over the start value and blocks or lanes, each of depth at most `d`, reaches at most
`d` beyond its own depth. -/
theorem depth_substitute_le {c n : Nat} (t : ReductionTree (Option (Fin c)))
    (g : Nat → ReductionTree Nat) {d : Nat} (hg : ∀ k < c, (g k).depth ≤ d) :
    (substitute n t g).depth ≤ t.depth + d :=
  ReductionTree.depth_bind_le _ _ fun x _ => by
    rcases x with _ | k
    · exact Nat.zero_le _
    · rw [part, ReductionTree.depth_map]
      exact hg k k.isLt

/-- A bound on the depth of the order without a start value over at most `c` entries
(`depth_schedule_le`), computed from the order alone. -/
def scheduleDepth : ReduceOrder → Nat → Nat
  | leftFold, c => c - 1
  | pairwise, c => Nat.clog 2 c
  | blocked w, c => (blockCount w c - 1) + (max w 1 - 1)
  | ofTree t, c => max t.depth (c - 1)
  | split w inner outer, c => outer.scheduleDepth (blockCount w c) + inner.scheduleDepth (max w 1)
  | stride l inner outer, c =>
    outer.scheduleDepth (laneCount l c) + inner.scheduleDepth ((c + max l 1 - 1) / max l 1)
  | halving, c => Nat.clog 2 c
  | reverse order, c => order.scheduleDepth c

private theorem blockCount_mono (w : Nat) {m c : Nat} (h : m ≤ c) :
    blockCount w m ≤ blockCount w c := by
  unfold blockCount
  exact Nat.div_le_div_right (by omega)

theorem depth_schedule_le : ∀ (order : ReduceOrder) {m c : Nat}, m ≤ c →
    (order.schedule m).depth ≤ order.scheduleDepth c
  | leftFold, m, c, h => by
    rw [schedule, ReductionSchedule.depth_chain, scheduleDepth]
    omega
  | pairwise, m, c, h =>
    (ReductionSchedule.depth_pairwise_le m).trans (Nat.clog_mono_right 2 h)
  | blocked w, m, c, h => by
    refine (ReductionSchedule.depth_split_le w _ _ m (d := max w 1 - 1) fun c' hc' => ?_).trans ?_
    · rw [ReductionSchedule.depth_chain]
      exact Nat.sub_le_sub_right hc' 1
    · rw [ReductionSchedule.depth_chain, scheduleDepth]
      have := blockCount_mono w h
      omega
  | ofTree t, m, c, h => by
    dsimp only [schedule, scheduleDepth]
    split_ifs
    · cases hp : prune (fun x : Option Nat => x.bind fun i => if i < m then some i else none) t with
      | none => exact Nat.zero_le _
      | some u => exact (depth_prune_le _ t u hp).trans (le_max_left _ _)
    · rw [ReductionSchedule.depth_chain]
      omega
  | split w inner outer, m, c, h =>
    (ReductionSchedule.depth_split_le w _ _ m fun _ hc' => depth_schedule_le inner hc').trans
      (Nat.add_le_add_right (depth_schedule_le outer (blockCount_mono w h)) _)
  | stride l inner outer, m, c, h =>
    (ReductionSchedule.depth_stride_le l _ _ m fun _ hc' =>
      depth_schedule_le inner (hc'.trans (Nat.div_le_div_right (by omega)))).trans
      (Nat.add_le_add_right (depth_schedule_le outer (by unfold laneCount; omega)) _)
  | halving, m, c, h =>
    (ReductionSchedule.depth_halving_le m).trans (Nat.clog_mono_right 2 h)
  | reverse order, m, c, h => by
    rw [schedule, ReductionSchedule.depth_reverse]
    exact depth_schedule_le order h

/-- A bound on the depth of the order's tree over `n` entries (`depth_tree_le`), computed from the
order alone: `n` at `leftFold`, `⌈log₂ (n + 1)⌉` at `pairwise` and `halving`, the count of blocks
plus the width less one at `blocked`, the depth of the tree at `ofTree`, and at `split` and `stride`
the bound of the outer order at the count of blocks or lanes plus `scheduleDepth` of the inner order
at the width or the lane length. -/
def depthBound : ReduceOrder → Nat → Nat
  | leftFold, n => n
  | pairwise, n => Nat.clog 2 (n + 1)
  | blocked w, n => blockCount w n + (max w 1 - 1)
  | ofTree t, n => ((ofTree t).tree n).depth
  | split w inner outer, n => outer.depthBound (blockCount w n) + inner.scheduleDepth (max w 1)
  | stride l inner outer, n =>
    outer.depthBound (laneCount l n) + inner.scheduleDepth ((n + max l 1 - 1) / max l 1)
  | halving, n => Nat.clog 2 (n + 1)
  | reverse order, n => order.depthBound n

private theorem depth_tree_split_le (w : Nat) (inner outer : ReduceOrder) (n : Nat) :
    ((split w inner outer).tree n).depth ≤
      (outer.tree (blockCount w n)).depth + inner.scheduleDepth (max w 1) :=
  depth_substitute_le _ _ fun _ _ => by
    rw [block, ReductionTree.depth_map]
    exact depth_schedule_le inner (min_le_left _ _)

theorem depth_tree_le : ∀ (order : ReduceOrder) (n : Nat), (order.tree n).depth ≤ order.depthBound n
  | leftFold, n => by simp [tree, depthBound, ReductionTree.depth_leftChain]
  | pairwise, n => depth_pairwise_le n
  | blocked w, n => by
    rw [tree_blocked]
    refine (depth_tree_split_le w leftFold leftFold n).trans (le_of_eq ?_)
    simp [tree, depthBound, scheduleDepth, ReductionTree.depth_leftChain]
  | ofTree _, _ => le_refl _
  | split w inner outer, n =>
    (depth_tree_split_le w inner outer n).trans
      (Nat.add_le_add_right (depth_tree_le outer _) _)
  | stride l inner outer, n =>
    (depth_substitute_le _ _ fun _ _ => by
      rw [lane, ReductionTree.depth_map]
      exact depth_schedule_le inner (Nat.div_le_div_right (by omega))).trans
      (Nat.add_le_add_right (depth_tree_le outer _) _)
  | halving, n => by
    rw [tree_halving, ReductionTree.depth_map]
    exact ReductionSchedule.depth_halving_le (n + 1)
  | reverse order, n => by
    rw [tree_reverse, ReductionTree.depth_map]
    exact depth_tree_le order n

/-! ## Evaluation without a tree -/

/-- The evaluation of `order.schedule m` by the order's own recursion (`scheduleEval_eq`). It
builds no tree, except at `ofTree t`, which evaluates its given tree pruned to the count. -/
def scheduleEval {β : Type*} : ReduceOrder → Nat → (β → β → β) → (Nat → β) → β
  | leftFold, m, combine, value => ReductionSchedule.chainLoop combine value (value 0) 1 (m - 1)
  | pairwise, m, combine, value => ReductionSchedule.bisectEval combine value 0 (m - 1)
  | blocked w, m, combine, value =>
    let blockValue := fun k => ReductionSchedule.chainLoop combine
      (fun j => value (k * max w 1 + j)) (value (k * max w 1 + 0)) 1 (blockLength w m k - 1)
    ReductionSchedule.chainLoop combine blockValue (blockValue 0) 1 (blockCount w m - 1)
  | ofTree t, m, combine, value => ((ofTree t).schedule m).eval combine value
  | split w inner outer, m, combine, value =>
    outer.scheduleEval (blockCount w m) combine fun k =>
      inner.scheduleEval (blockLength w m k) combine fun j => value (k * max w 1 + j)
  | stride l inner outer, m, combine, value =>
    outer.scheduleEval (laneCount l m) combine fun j =>
      inner.scheduleEval (laneLength l m j) combine fun i => value (j + max l 1 * i)
  | halving, m, combine, value => ReductionSchedule.halvingEval combine value m
  | reverse order, m, combine, value => order.scheduleEval m combine fun i => value (m - 1 - i)

theorem scheduleEval_eq {β : Type*} : ∀ (order : ReduceOrder) (m : Nat) (combine : β → β → β)
    (value : Nat → β), order.scheduleEval m combine value = (order.schedule m).eval combine value
  | leftFold, m, combine, value => (ReductionSchedule.eval_chain m combine value).symm
  | pairwise, m, combine, value => (ReductionSchedule.eval_bisect combine value 0 (m - 1)).symm
  | blocked w, m, combine, value => by
    simp only [scheduleEval, schedule, ReductionSchedule.eval_split, ReductionSchedule.eval_chain]
  | ofTree _, _, _, _ => rfl
  | split w inner outer, m, combine, value => by
    simp only [scheduleEval, schedule, ReductionSchedule.eval_split, scheduleEval_eq inner,
      scheduleEval_eq outer]
  | stride l inner outer, m, combine, value => by
    simp only [scheduleEval, schedule, ReductionSchedule.eval_stride, scheduleEval_eq inner,
      scheduleEval_eq outer]
  | halving, m, combine, value => (ReductionSchedule.eval_halving combine m value).symm
  | reverse order, m, combine, value => by
    simp only [scheduleEval, schedule, ReductionSchedule.reverse, ReductionTree.eval_map,
      scheduleEval_eq order]
    rfl

/-- An order with the schedules of its given trees prepared at the counts where they are read:
`plan` makes it once per fold and `Plan.eval` evaluates it as `scheduleEval` (`eval_plan`), so
compiled code prunes and checks a given tree once per length of the blocks or lanes, not once per
block or lane. -/
inductive Plan where
  /-- An order with no given tree, evaluated by `scheduleEval`. -/
  | order (order : ReduceOrder)
  /-- A given tree with its schedules at the planned counts; another count is scheduled where it
  is read. -/
  | ofTree (tree : ReductionTree (Option Nat)) (schedules : List (Nat × ReductionTree Nat))
  /-- The plans of the blocks and of the block results of `split width`. -/
  | split (width : Nat) (inner outer : Plan)
  /-- The plans of the lanes and of the lane results of `stride lanes`. -/
  | stride (lanes : Nat) (inner outer : Plan)
  /-- The plan of an order read from the last entry. -/
  | reverse (plan : Plan)

/-- The evaluation of a plan over `m` positions, by the recursion of `scheduleEval`. -/
def Plan.eval {β : Type*} : Plan → Nat → (β → β → β) → (Nat → β) → β
  | .order o, m, combine, value => o.scheduleEval m combine value
  | .ofTree t schedules, m, combine, value =>
    match schedules.lookup m with
    | some s => s.eval combine value
    | none => (ReduceOrder.ofTree t).scheduleEval m combine value
  | .split w inner outer, m, combine, value =>
    outer.eval (blockCount w m) combine fun k =>
      inner.eval (blockLength w m k) combine fun j => value (k * max w 1 + j)
  | .stride l inner outer, m, combine, value =>
    outer.eval (laneCount l m) combine fun j =>
      inner.eval (laneLength l m j) combine fun i => value (j + max l 1 * i)
  | .reverse plan, m, combine, value => plan.eval m combine fun i => value (m - 1 - i)

/-- The plan of an order to be read at the counts `counts`: at `ofTree t` its schedule at each of
them, at `split` and `stride` the plan of the inner order at the lengths of the first and the last
block or lane of each count, the only lengths there, each length once, and of the outer order at
their counts. No planned length exceeds its count, whatever the width or the lane count. -/
def plan : ReduceOrder → List Nat → Plan
  | ofTree t, counts => .ofTree t (counts.eraseDups.map fun m => (m, (ofTree t).schedule m))
  | split w inner outer, counts =>
    .split w (inner.plan (counts.flatMap fun m =>
        [blockLength w m 0, blockLength w m (blockCount w m - 1)]).eraseDups)
      (outer.plan (counts.map (blockCount w)))
  | stride l inner outer, counts =>
    .stride l (inner.plan (counts.flatMap fun m =>
        [laneLength l m 0, laneLength l m (laneCount l m - 1)]).eraseDups)
      (outer.plan (counts.map (laneCount l)))
  | reverse order, counts => .reverse (order.plan counts)
  | leftFold, _ => .order leftFold
  | pairwise, _ => .order pairwise
  | blocked w, _ => .order (blocked w)
  | halving, _ => .order halving

private theorem eval_plan.eq_of_lookup_map_pair {α : Type*} {f : Nat → α} {m : Nat} {s : α} :
    ∀ {l : List Nat}, (l.map fun k => (k, f k)).lookup m = some s → s = f m
  | [], h => nomatch h
  | k :: l, h => by
    simp only [List.map_cons, List.lookup] at h
    split at h
    · next hk =>
      rw [beq_iff_eq] at hk
      subst hk
      exact (Option.some.inj h).symm
    · exact eval_plan.eq_of_lookup_map_pair h

/-- A plan evaluates as its order at every count, planned or not. -/
theorem eval_plan {β : Type*} : ∀ (order : ReduceOrder) (counts : List Nat) (m : Nat)
    (combine : β → β → β) (value : Nat → β),
    (order.plan counts).eval m combine value = order.scheduleEval m combine value
  | leftFold, _, _, _, _ => rfl
  | pairwise, _, _, _, _ => rfl
  | blocked _, _, _, _, _ => rfl
  | halving, _, _, _, _ => rfl
  | ofTree t, counts, m, combine, value => by
    simp only [plan, Plan.eval]
    split
    · next s h =>
      rw [eval_plan.eq_of_lookup_map_pair h]
      rfl
    · rfl
  | split w inner outer, counts, m, combine, value => by
    simp only [plan, Plan.eval, scheduleEval, eval_plan inner, eval_plan outer]
  | stride l inner outer, counts, m, combine, value => by
    simp only [plan, Plan.eval, scheduleEval, eval_plan inner, eval_plan outer]
  | reverse order, counts, m, combine, value => by
    simp only [plan, Plan.eval, scheduleEval, eval_plan order]

/-- Blocks fold by evaluating each block by the inner order without a start value, then folding
the block results by the outer order from the start value. -/
theorem fold_split {β : Type*} (w : Nat) (inner outer : ReduceOrder) (n : Nat)
    (step : β → β → β) (start : β) (value : Fin n → β) :
    (split w inner outer).fold n step start value =
      outer.fold (blockCount w n) step start fun k =>
        (inner.schedule (blockLength w n k)).eval step fun j =>
          (position n (k.val * max w 1 + j)).elim start value := by
  unfold fold
  rw [tree_split, substitute, ReductionTree.eval_bind]
  congr 1
  funext x
  rcases x with _ | k
  · rfl
  · simp only [part, block, ReductionTree.eval_map]
    rfl

/-- Lanes fold by evaluating each lane by the inner order without a start value, then folding
the lane results by the outer order from the start value. -/
theorem fold_stride {β : Type*} (l : Nat) (inner outer : ReduceOrder) (n : Nat)
    (step : β → β → β) (start : β) (value : Fin n → β) :
    (stride l inner outer).fold n step start value =
      outer.fold (laneCount l n) step start fun j =>
        (inner.schedule (laneLength l n j)).eval step fun i =>
          (position n (j.val + max l 1 * i)).elim start value := by
  unfold fold
  rw [tree_stride, substitute, ReductionTree.eval_bind]
  congr 1
  funext x
  rcases x with _ | k
  · rfl
  · simp only [part, lane, ReductionTree.eval_map]
    rfl

theorem fold_reverse {β : Type*} (order : ReduceOrder) (n : Nat) (step : β → β → β) (start : β)
    (value : Fin n → β) :
    (reverse order).fold n step start value = order.fold n step start fun i => value i.rev := by
  unfold fold
  rw [tree_reverse, ReductionTree.eval_map]
  congr 1
  funext x
  rcases x with _ | i <;> rfl

/-- The fold of an order by its own recursion: loops at `leftFold` and the blocks of `blocked`,
the recursions of `bisect` and `halving` at `pairwise` and `halving`, and at `split`, `stride` and
`reverse` the outer order over the inner results, the inner order planned once at the lengths
of the first and the last block or lane (`plan`). It builds no tree, except at `ofTree t`, which
evaluates its given tree pruned to the count when it covers the entries, checked by sorting
(`isPermRange`), and runs the left fold after the start value otherwise; as the inner order of
`split` or `stride` it builds its schedule at each planned length. The `blocked w` arm is
the `split w leftFold leftFold` arm with the left-fold loops written out, since a structural
recursion on `blocked w` cannot call itself at `split w leftFold leftFold`. Compiled code runs it
for `fold` (`fold_eq_foldImpl`). -/
def foldImpl {β : Type*} : ReduceOrder → (n : Nat) → (β → β → β) → β → (Fin n → β) → β
  | leftFold, n, step, start, value => Fin.foldl n (fun acc i => step acc (value i)) start
  | pairwise, n, step, start, value =>
    ReductionSchedule.bisectEval step (fun j => (leafAt n j).elim start value) 0 n
  | blocked w, n, step, start, value =>
    Fin.foldl (blockCount w n) (fun acc k => step acc
      (leftFold.scheduleEval (blockLength w n k) step fun j =>
        (position n (k.val * max w 1 + j)).elim start value)) start
  | ofTree t, n, step, start, value =>
    let given := (prune (entry n) t).getD (.leaf none)
    if isPermRange ((given.leaves.filterMap id).map Fin.val) n then
      given.eval step (·.elim start value)
    else step start (Fin.foldl n (fun acc i => step acc (value i)) start)
  | split w inner outer, n, step, start, value =>
    let blocks := inner.plan [blockLength w n 0, blockLength w n (blockCount w n - 1)]
    outer.foldImpl (blockCount w n) step start fun k =>
      blocks.eval (blockLength w n k) step fun j =>
        (position n (k.val * max w 1 + j)).elim start value
  | stride l inner outer, n, step, start, value =>
    let lanes := inner.plan [laneLength l n 0, laneLength l n (laneCount l n - 1)]
    outer.foldImpl (laneCount l n) step start fun j =>
      lanes.eval (laneLength l n j) step fun i =>
        (position n (j.val + max l 1 * i)).elim start value
  | halving, n, step, start, value =>
    ReductionSchedule.halvingEval step (fun j => (leafAt n j).elim start value) (n + 1)
  | reverse order, n, step, start, value => order.foldImpl n step start fun i => value i.rev

theorem foldImpl_eq {β : Type*} : ∀ (order : ReduceOrder) (n : Nat) (step : β → β → β)
    (start : β) (value : Fin n → β),
    order.foldImpl n step start value = order.fold n step start value
  | leftFold, n, step, start, value => by
    rw [foldImpl, fold_leftFold, Fin.foldl_eq_finRange_foldl]
  | pairwise, n, step, start, value => by
    rw [foldImpl, fold, tree, span_eq_map_bisect, ReductionTree.eval_map,
      ReductionSchedule.eval_bisect]
    congr 1
  | blocked w, n, step, start, value => by
    have h : (blocked w).fold n step start value =
        (split w leftFold leftFold).fold n step start value := by
      unfold fold
      rw [tree_blocked]
    rw [h, fold_split, fold_leftFold, foldImpl, Fin.foldl_eq_finRange_foldl]
    simp only [scheduleEval_eq]
  | ofTree t, n, step, start, value => by
    rw [foldImpl]
    split_ifs with h
    · rw [fold, tree_ofTree_of_perm (isPermRange_map_val_iff.1 h)]
    · rw [fold, tree_ofTree_of_not_perm (mt isPermRange_map_val_iff.2 h)]
      simp [ReductionTree.eval, ReductionTree.eval_leftChain, List.foldl_map,
        Fin.foldl_eq_finRange_foldl]
  | split w inner outer, n, step, start, value => by
    rw [foldImpl]
    rw [foldImpl_eq outer, fold_split]
    simp only [eval_plan, scheduleEval_eq]
  | stride l inner outer, n, step, start, value => by
    rw [foldImpl]
    rw [foldImpl_eq outer, fold_stride]
    simp only [eval_plan, scheduleEval_eq]
  | halving, n, step, start, value => by
    rw [foldImpl, fold, tree_halving, ReductionTree.eval_map, ReductionSchedule.eval_halving]
    rfl
  | reverse order, n, step, start, value => by
    rw [foldImpl, foldImpl_eq order, fold_reverse]

@[csimp] theorem fold_eq_foldImpl : @fold = @foldImpl := by
  funext β order n step start value
  exact (foldImpl_eq order n step start value).symm

/-- Trees whose leaves are permutations of each other evaluate alike under an associative and
commutative step. -/
theorem eval_eq_of_perm {γ β : Type*} {a b : ReductionTree γ} (h : a.leaves.Perm b.leaves)
    {step : β → β → β} (hassoc : ∀ x y z, step (step x y) z = step x (step y z))
    (hcomm : ∀ x y, step x y = step y x) (value : γ → β) :
    a.eval step value = b.eval step value := by
  have : Std.Associative step := ⟨hassoc⟩
  have : Std.Commutative step := ⟨hcomm⟩
  have key : ∀ (t : ReductionTree γ) (init : Option β),
      (t.leaves.map (some ∘ value)).foldl (Option.merge step) init =
        Option.merge step init (some (t.eval step value)) := by
    intro t
    induction t with
    | leaf x => intro init; rfl
    | node l r hl hr =>
      intro init
      simp only [ReductionTree.leaves, ReductionTree.eval, List.map_append, List.foldl_append,
        hl, hr]
      rw [Std.Associative.assoc (op := Option.merge step), Option.merge_some_some]
  have hswap : ∀ x y z : Option β, Option.merge step (Option.merge step z x) y =
      Option.merge step (Option.merge step z y) x := by
    intro x y z
    rw [Std.Associative.assoc (op := Option.merge step),
      Std.Commutative.comm (op := Option.merge step) x y,
      ← Std.Associative.assoc (op := Option.merge step)]
  have hfold := (h.map (some ∘ value)).foldl_eq' (fun x _ y _ z => hswap x y z) none
  rw [key, key] at hfold
  simpa using hfold

/-- Under an associative and commutative step an order gives the left fold at every count it
covers. -/
theorem fold_eq_leftFold {β : Type*} {order : ReduceOrder} {n : Nat} (hcov : order.Covers n)
    {step : β → β → β} (hassoc : ∀ x y z, step (step x y) z = step x (step y z))
    (hcomm : ∀ x y, step x y = step y x) (start : β) (value : Fin n → β) :
    order.fold n step start value = leftFold.fold n step start value :=
  eval_eq_of_perm (List.Perm.trans hcov (List.Perm.symm (covers_leftFold n))) hassoc hcomm _

/-! ## Selections -/

/-- Of two indices, the later one when `move` holds of the entries at the earlier one and the later
one, and the earlier one otherwise. -/
def pick {β : Type*} {n : Nat} (move : β → β → Bool) (value : Fin n → β) (a b : Fin n) : Fin n :=
  if a ≤ b then (if move (value a) (value b) then b else a)
  else if move (value b) (value a) then a else b

theorem pick_comm {β : Type*} {n : Nat} (move : β → β → Bool) (value : Fin n → β) (a b : Fin n) :
    pick move value a b = pick move value b a := by
  unfold pick
  rcases lt_trichotomy a b with h | rfl | h
  · simp [h.le, not_le.2 h]
  · rfl
  · simp [h.le, not_le.2 h]

/-- When `move` compares the images of the entries under a map into a linear order, `pick` keeps
the index with the larger image, the later one at a tie, and is associative. -/
theorem pick_assoc {β γ : Type*} [LinearOrder γ] {n : Nat} {move : β → β → Bool} (f : β → γ)
    (hmove : ∀ p q, move p q = decide (f p ≤ f q)) (value : Fin n → β) (a b c : Fin n) :
    pick move value (pick move value a b) c = pick move value a (pick move value b c) := by
  let key : Fin n → γ ×ₗ Fin n := fun i => toLex (f (value i), i)
  have hpick : ∀ a b, pick move value a b = if key a ≤ key b then b else a := by
    intro a b
    simp only [pick, hmove, decide_eq_true_eq, key, Prod.Lex.toLex_le_toLex]
    by_cases hab : a ≤ b
    · simp only [hab, ite_true, and_true, ← le_iff_lt_or_eq]
    · simp only [hab, ite_false, and_false, or_false, ← not_le, ite_not]
  have hkey : ∀ a b, key (pick move value a b) = max (key a) (key b) := fun a b => by
    rw [hpick, max_def]
    exact apply_ite key _ _ _
  have hinj : ∀ a b, key a = key b → a = b := fun a b h => (Prod.ext_iff.1 (toLex.injective h)).2
  exact hinj _ _ (by simp only [hkey, max_assoc])

/-- Over indices in increasing order, from a start at or below each, the fold of `pick` moves to
the next index exactly when `move` holds of the entries at the current one and the next. -/
theorem foldl_pick {β : Type*} {n : Nat} (move : β → β → Bool) (value : Fin n → β) :
    ∀ (l : List (Fin n)) (start : Fin n), l.Pairwise (· ≤ ·) → (∀ j ∈ l, start ≤ j) →
      l.foldl (pick move value) start =
        l.foldl (fun best j => if move (value best) (value j) then j else best) start
  | [], _, _, _ => rfl
  | j :: l, start, hl, hstart => by
    have hj : pick move value start j = if move (value start) (value j) then j else start :=
      ite_eq_left (hstart j List.mem_cons_self)
    rw [List.foldl_cons, List.foldl_cons, hj]
    refine foldl_pick move value l _ (List.pairwise_cons.1 hl).2 fun k hk => ?_
    split
    · exact (List.pairwise_cons.1 hl).1 k hk
    · exact hstart k (List.mem_cons_of_mem _ hk)

/-- The left fold of `pick` over the first `m` indices from index `0` is the fold that moves to
the next index when `move` holds. -/
theorem fold_leftFold_pick {β : Type*} {m n : Nat} (move : β → β → Bool) (value : Fin n → β)
    (h : m ≤ n) (hn : 0 < n) :
    leftFold.fold m (pick move value) ⟨0, hn⟩ (Fin.castLE h) =
      ((List.finRange m).map (Fin.castLE h)).foldl
        (fun best j => if move (value best) (value j) then j else best) ⟨0, hn⟩ := by
  rw [fold_leftFold, ← foldl_pick move value _ _
    ((List.pairwise_lt_finRange m).map _ fun a b hab => Nat.le_of_lt hab)
    (fun j _ => Nat.zero_le j.val), List.foldl_map]

end ReduceOrder

end TorchLean.Tensor
