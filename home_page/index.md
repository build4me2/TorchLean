---
# layout: home
description: "Tensor computation, floating-point verification, and machine learning in Lean 4."
---

<section class="home-intro">
  <div class="home-intro-copy">
    <p>
      TorchLean brings tensor computation, machine learning, and formal verification together in
      Lean 4. The cool part is that Lean is both a functional programming language and a theorem
      prover, so you can write computations, build and train models, and prove mathematical
      properties in the same language. You can start with tensors and linear algebra, use the
      library for general numerical programming, or work directly with the specifications and proofs.
    </p>
  </div>

  <figure class="home-overview">
    <video
      src="{{ '/assets/media/figures/torchlean-overview.mp4' | relative_url }}"
      poster="{{ '/assets/media/figures/torchlean-overview.jpg' | relative_url }}"
      aria-label="Features of TorchLean: a model in Lean, a shape error caught before the model runs, its training speed next to PyTorch and JAX, the GPUs it runs on, the shared IR and StableHLO import, floating-point bounds, your own operators, and the theorems behind them."
      controls muted playsinline preload="metadata"></video>
    <figcaption>Figure 1. Features of TorchLean.</figcaption>
  </figure>

</section>

<section class="home-highlights" markdown="1">

A few highlights we're excited about:

- **Tensors that carry their shapes.** Lean checks that the dimensions fit when you compose tensor operations. You can use the [array and linear algebra library]({{ '/blueprint/Building-Models/Tensors-That-Remember-Their-Shapes/' | relative_url }}) on its own, without building a neural network.
- **Build and train models in Lean.** Start with [regression or other classical models]({{ '/blueprint/Building-Models/The-TorchLean-API/#TorchLean--Building-Models--TorchLean-API--Classical-Models' | relative_url }}), train a [transformer or generative model]({{ '/blueprint/Examples-and-Applications/Modern-Models/' | relative_url }}), or develop a [reinforcement learning agent]({{ '/blueprint/Examples-and-Applications/Reinforcement-Learning/' | relative_url }}). TorchLean owns automatic differentiation and optimizers, with CPU execution and a GPU backend built on LibTorch's tensor operations. The GPU backend runs on NVIDIA GPUs and, with a ROCm build of torch, on AMD GPUs, with ATen for the model operators and TorchLean's own generated kernels compiled by NVRTC or hipRTC. We test it with five CUDA toolkits from 12.6 to 13.5 on an A100, and we ran its GPU checks on an AMD Instinct MI355X. The [installation guide]({{ '/installation/' | relative_url }}) has both builds.
- **A shared graph for computation and proofs.** A typed computation graph records the operations
  in a model and the shapes of their inputs and outputs. Lowering records them as operators of one
  table, the same table the autograd tape records, with one rule for each operator's value and
  gradient. We use the graph to describe the calculation, execute it, and state mathematical
  properties about it. The
  [formalization map]({{ '/blueprint/Formalization-Map/' | relative_url }}) connects the
  definitions to their proofs. Computations from Python come into the same graph. Add
  `@torchlean.compile` to a PyTorch module or a PyTorch or JAX function, and Lean checks the graph
  it captures. A program can also come in as StableHLO, as text or bytecode, which JAX, TensorFlow
  and PyTorch (through torch_xla) all write. An operation we can't map is refused by name rather
  than dropped. Try
  [checking a captured computation]({{ '/examples/verify/' | relative_url }}) or
  [importing StableHLO]({{ '/examples/jaxpr/#from-stablehlo' | relative_url }}).
- **Floating-point behavior is part of the mathematics.** Through [FloatLib](https://lean-dojo.github.io/FloatLib/), TorchLean supports configurable binary formats, executable arithmetic, and proofs about rounding and numerical error. The [floating-point guide]({{ '/blueprint/Floating-Point-and-Native-Boundaries/Floating-Point-Semantics/' | relative_url }}) explains the arithmetic models and how they relate to native execution. For a function you write once over any scalar, `roundoff` proves its error bound in every IEEE format at once, and `#roundoff_check` puts that bound next to the actual error at inputs you choose ([roundoff on your own function](https://github.com/lean-dojo/TorchLean/blob/main/TorchLean/Verify/RuntimeApprox/README.md#using-roundoff-on-your-own-function)).
- **Choose how a sum adds.** Floating-point addition isn't associative, so the order of a sum changes its bits. Every ordered operation takes a reduction order: a left fold, a pairwise tree, blocks, lanes, or any composition of them. Each one comes with its coverage and depth proved, so the ordered-sum error bound applies to it, and `#reduce_order` prints the tree, the depth and the error factor in four formats. For a concrete order, the `reduce_order` tactic proves that it covers the entries and bounds its depth. The [reduction-order example]({{ '/examples/numerical-runtime/#choosing-a-reduction-order' | relative_url }}) shows what changes in binary32.
- **Which order does the GPU use?** cuBLAS doesn't say, but we can find out from its outputs. `TorchLean.Reveal` recovers the tree a native sum adds along, with a proof that it returns the right tree for anything that really adds along one. At 1,024 terms a binary32 matrix entry on an A100 is a tree of depth 36, and at half precision its results fit a step that adds eight products to the running sum at once, which no binary tree describes. [Which order does a native sum use?]({{ '/examples/numerical-runtime/#which-order-does-a-native-sum-use' | relative_url }}) runs it.
- **Ask questions about a whole range of inputs.** For a classifier, we can establish conditions under which its prediction stays the same throughout an input region. The [verification tools]({{ '/blueprint/Verification-and-Certificates/Neural-Network-Verification/' | relative_url }}) include interval bounds and certificate checking, with Lean proofs for the mathematical guarantees.
- **Write your own tensor calculations.** Apply an ordinary Lean function with `f.run input`, choose CPU or GPU at the call site, or add `grad := true` to record supported operations on the existing autograd tape. The [custom computations example]({{ '/examples/custom-computations/' | relative_url }}) covers parameters, recursive updates and configured binary precision, including binary128 values and gradients on GPU. If TorchLean doesn't have the operator you want, `custom_op` declares it from its formula on one scalar. From that one declaration we get a layer and its gradient on the tape (for a formula of one or two arguments that the tape can record), a GPU kernel with a proof that it computes the formula (when the formula sticks to arithmetic, `fma`, comparisons and `if`) and, with one more import, its roundoff bound in every IEEE format. Without a kernel the layer still runs on the GPU through the tape, as `softsign.layer` does for softsign, whose `abs` has none. [Define your own operator]({{ '/examples/custom-computations/#define-your-own-operator' | relative_url }}) walks through it.
- **Gradients with proofs.** Over the reals, the stored gradients of the built-in operators are proved to be the adjoints of their Fréchet derivatives at the points their hypotheses name (all but a gradient that is a chosen rule, like the straight-through estimator), and the `op_deriv` tactic proves the same of a backward pass you write. The [autograd proofs chapter]({{ '/blueprint/Verification-and-Certificates/Autograd-Proofs/' | relative_url }}) shows both.
- **Recursion over trees on the GPU.** Derive `Sig.Inductive` for an inductive type, and `Fold.of` turns a structurally recursive function over it into a fold that runs level by level on the GPU, with a proof that the fold computes the function. The [custom computations example]({{ '/examples/custom-computations/' | relative_url }}) folds a tree.

The [guide]({{ '/blueprint/' | relative_url }}) walks through the library step by step. If you'd rather start by running something, try the [examples]({{ '/examples/' | relative_url }}).

</section>
