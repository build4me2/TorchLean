# `TorchLean/NN`

The NN layer holds what we use to build and train models: the `nn` layers, `Trainer`, `Data`,
`optim` and `autograd`, the tape and runtime that run a model on the CPU or GPU, and the graph IR
with its PyTorch and JAX import. Next to the code sit the specifications of the models, the
dynamics and the RL environments, and the theorems about them. It builds on the
[tensor layer](../Tensor/README.md) and the [CUDA layer](../CUDA/README.md).

## An example

A small network learns XOR, then predicts one point and saves its parameters:

```lean
import TorchLean.NN.Data.Dataset
import TorchLean.NN.Trainer.Constructor
import TorchLean.NN.Trainer.Train
open TorchLean

def model :=
  nn.Sequential![
    nn.linear 2 16,
    nn.op .relu,
    nn.linear 16 1
  ]

def inputs : Tensor Float [4, 2] := [[0, 0], [0, 1], [1, 0], [1, 1]]
def targets : Tensor Float [4, 1] := [[0], [1], [1], [0]]

def trainer :=
  Trainer.create model
    { objective := .mse
      optimizer := optim.adam { lr := 0.03 }
      seed := 2026 }

def main : IO Unit := do
  let trained ← trainer.train (Data.fromTensors inputs targets)
    { steps := 200, samplesPerStep := 4, logEvery := 50 }
  trained.printSummary
  let prediction ← trained.predict ([0.25, 0.75] : Tensor Float [2])
  IO.println (reprStr prediction)
  trained.save "model.state"
```

## Building and using it

`scripts/lake.sh build TorchLean.NN` builds the layer. There is no import for the whole layer: a
file imports the modules it uses, as the example does.

The directories are topical, and a runtime module, its specification and its theorems sit side by
side. These have their own README:

- [`Models/`](Models/README.md): model specifications and architecture constructors, with their
  theorems.
- [`Data/`](Data/README.md): `Data.Dataset`, its constructors and file sources.
- [`Autograd/`](Autograd/README.md): the `autograd` transforms and their proofs.
- [`Optimizer/`](Optimizer/README.md): the `optim` updates and the proofs about them.
- [`Kernel/`](Kernel/README.md): custom scalar calculations on the entries of a tensor, run on the
  CPU or GPU.
- [`IR/`](IR/README.md): the graph IR, its import, evaluation and lowering.
- [`PyTorch/`](PyTorch/README.md): moving weights and graphs between PyTorch and Lean.
- [`Tactic/`](Tactic/README.md): the `autograd`, `op_deriv` and `converges` tactics.
- [`Widget/`](Widget/README.md): infoview panels.

## Documentation

The guide covers this layer in [The TorchLean API][api], [Data and Loaders][data],
[The Canonical Graph IR][ir], [Autograd Proofs][proofs] and [Reinforcement Learning][rl].
[`docs/TRUST_BOUNDARIES.md`](../../docs/TRUST_BOUNDARIES.md) says which results are proved and
which rest on a native runtime.

[api]: https://lean-dojo.github.io/TorchLean/blueprint/Building-Models/The-TorchLean-API/
[data]: https://lean-dojo.github.io/TorchLean/blueprint/Building-Models/From-Files-To-Typed-Minibatches/
[ir]: https://lean-dojo.github.io/TorchLean/blueprint/Semantics-and-Graphs/The-Canonical-Graph-IR/
[proofs]: https://lean-dojo.github.io/TorchLean/blueprint/Verification-and-Certificates/Autograd-Proofs/
[rl]: https://lean-dojo.github.io/TorchLean/blueprint/Examples-and-Applications/Reinforcement-Learning/
