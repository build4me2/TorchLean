---
title: Tools
---

# Tools

TorchLean ships a profiler for its own programs, and TorchLean Verified Examples, a collection of
longer experiments and proofs built on TorchLean, is developed alongside it.

<div class="tool-directory">
  <article class="tool-card">
    <p class="tool-kind">Profiling</p>
    <h2>TorchLean profiler</h2>
    <p>
      <code>TorchLean.Profiler</code> records every training step, phase, operator and backward
      node of a run as a span, keyed by the operator and the shapes of its ports, on the CPU and on
      CUDA. On a CUDA session the spans also carry device time from timed events on torch's
      stream, the counts of native work and allocator deltas, and each operator span carries its
      static cost in FLOPs and bytes. A capture is written as a trace that Perfetto opens and as a
      JSON summary, and <code>torchlean profile compare</code> flags the rows of a candidate summary
      whose increase over a baseline exceeds both an absolute and a relative limit.
    </p>
    <p>
      The durations are measurements; the way the profiler aggregates them is proved. Spans nest,
      self times add up to the recorded time, rows conserve every additive column, shares sum to
      exactly 100%, and a schedule saves exactly the steps it names. Any example runs under it with
      <code>scripts/lake.sh exe torchlean --profile=DIR &lt;example&gt;</code>. Kernels inside one
      ATen call and hardware counters still need Nsight Systems or Nsight Compute.
    </p>
    <nav class="tool-links" aria-label="TorchLean profiler links">
      <a href="{{ '/blueprint/GPU-Execution-and-Kernel-Generation/Profiling-TorchLean-Programs/' | relative_url }}">Guide</a>
      <a href="https://github.com/lean-dojo/TorchLean/tree/main/TorchLean/NN/Profiler">Source</a>
    </nav>
  </article>

  <article class="tool-card">
    <p class="tool-kind">Experiments and proofs</p>
    <h2>TorchLean Verified Examples</h2>
    <p>
      Each article takes one question, most of them from machine learning, and works through it
      with TorchLean code, experiments and Lean proofs: why the same prompt can give a different
      answer when the batch changes, how to check a small transformer's exported checkpoint in
      Lean, and what it takes to train a GPT-2-style model from Lean.
    </p>
    <p>
      Two of the articles follow technical reports, Kimi K3 and NVIDIA's Nemotron 3 Ultra. They
      write the models' mathematical definitions with TorchLean tensors and prove properties of
      those definitions; the K3 article sets the report's equations and the Lean code side by
      side.
    </p>
    <nav class="tool-links" aria-label="TorchLean Verified Examples links">
      <a href="https://robertboy18.github.io/TorchLean-Verified-Examples/">
        Articles and experiments
      </a>
      <a href="https://github.com/Robertboy18/TorchLean-Verified-Examples">
        Source repository
      </a>
    </nav>
  </article>
</div>
