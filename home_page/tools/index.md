---
title: Tools
---

# Tools

Two projects are developed alongside TorchLean: LeanProfiler, a runtime profiler for compiled Lean
programs, and TorchLean Verified Examples, a collection of longer experiments and proofs built on
TorchLean.

<div class="tool-directory">
  <article class="tool-card">
    <p class="tool-kind">Profiling</p>
    <h2>LeanProfiler</h2>
    <p>
      LeanProfiler records named <code>IO</code> actions in a compiled Lean program. A program
      wraps the phases it wants to measure, such as loading data, a forward pass or a training
      step, in spans, and each capture records their timing, nesting, threads, metadata and Lean
      heartbeats. The trace opens in Perfetto. The JSON summary groups repeated spans with call
      counts, inclusive and self time and percentiles. <code>leanprofiler compare</code> reads a
      baseline and a candidate summary and flags the spans whose time rose by more than both
      an absolute and a relative tolerance.
    </p>
    <p>
      The core package has no external dependencies and works with any compiled Lean program. A
      separate TorchLean integration profiles TorchLean commands and an MLP training workload. On
      an NVIDIA GPU it synchronizes the selected device before closing a span, so the measured
      time includes queueing, device execution and synchronization. Timings of individual kernels
      need a device profiler.
    </p>
    <nav class="tool-links" aria-label="LeanProfiler links">
      <a href="https://github.com/lean-dojo/LeanProfiler">Repository</a>
      <a href="https://github.com/lean-dojo/LeanProfiler#getting-started">Getting started</a>
      <a href="https://lean-dojo.github.io/LeanProfiler/">Guide</a>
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
