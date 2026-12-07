/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Models.MLP.Sequential
public import TorchLean.Tensor.Context.Rational

/-!
# Closed MLP Model Facts

Facts about the library's two-layer chain `MLP.sequential` at ReLU, the tutorial's model, whose
pure meaning `MLP.forwardState_sequential` gives at every activation kind. `initState_mlp` names
its initial parameters, and `vjpOp_backward` proves that the input gradient `vjpOp` composes from
the operator specifications is the chain rule `W1ᵀ (ReLU'(z₁) ⊙ W2ᵀ g)`.
-/

@[expose] public section

namespace TorchLeanExamples.DeepDives.Sequential.MLP
open TorchLean
open TorchLean.MLP
open TorchLean.nn

/-- The initial parameters of `MLP.sequential` at ReLU are the two linear layers' initial states,
weight seeds 0 and 1, in parameter order. -/
theorem initState_mlp (inDim hidDim outDim : Nat) :
    nn.Sequential.initState (MLP.sequential inDim hidDim outDim) =
      Pack.append (ss₁ := [[hidDim, inDim], [hidDim]])
        (ss₂ := [[outDim, hidDim], [outDim]])
        (Layer.linear inDim hidDim (weightSeed := 0)).initState
        (Layer.linear hidDim outDim (weightSeed := 1)).initState := rfl

/-- At every scalar, the backward pass that `vjpOp` composes from the operator VJPs is the chain
rule: `g` goes back through the second layer's weight, is masked by the ReLU derivative at the
pre-activation `z₁ = W1 x + b1`, and goes back through the first layer's weight. -/
theorem vjpOp_backward {α : Type} [Storage α] [Context α] {inDim hidDim outDim : Nat}
    (l1 : Linear α inDim hidDim) (l2 : Linear α hidDim outDim)
    (x : Tensor α [inDim]) (g : Tensor α [outDim]) :
    (vjpOp l1 l2).backward x g =
      Linear.backwardInput l1.weight
        (Tensor.map Activation.reluDeriv (Linear.forward l1 x) *
          Linear.backwardInput l2.weight g) := by
  rfl

end TorchLeanExamples.DeepDives.Sequential.MLP
