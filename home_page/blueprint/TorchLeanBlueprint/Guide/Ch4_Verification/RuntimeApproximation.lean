import VersoManual
import TorchLean.Tensor.Einops.Elab.Einsum
import TorchLean.Tensor.Einops.Elab.Pack
import TorchLean.Tensor.Einops.Elab.Transform
import TorchLean.Tensor.Tactic.Einops.Report
import TorchLean.Tensor.Literal
import TorchLean.Tensor.Reduce.Fold
import TorchLean.Verify.RuntimeApprox
import TorchLean.Verify.RuntimeApprox.Tolerance
import TorchLean.Verify.NumericalCertificate
import TorchLean.Verify.RuntimeApprox.NF.Attention
import TorchLean.Verify.RuntimeApprox.NF.Convolution
import TorchLean.Verify.RuntimeApprox.NF.EndToEnd
import TorchLean.Verify.RuntimeApprox.NF.Normalization
import TorchLean.Verify.RuntimeApprox.NF.Optimizers
import TorchLean.Verify.RuntimeApprox.NF.Elementwise.SafeDivSigmoid
import TorchLean.Verify.RuntimeApprox.NF.ReductionOps
import TorchLean.Verify.RuntimeApprox.NF.Softmax
import TorchLean.Verify.RuntimeApprox.OptimizerContract
import TorchLeanBlueprint.Bib
import TorchLeanBlueprint.Roles

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

-- The TorchLean declarations quoted in this chapter live under the `TorchLean` namespace, with
-- the rounded-real operator lemmas in `TorchLean.NF`. Verso keeps displayed code narrow enough to
-- read beside the prose, so the namespaces are opened here to let each `#check` fit on one
-- line. The scalar namespaces identify the imported FloatLib theory.
open TorchLean ApproxTol Tensor
open ApproxTensor
open NF
open NF.AdamW NF.MomentumSGD NF.SGD
open NumericalCertificate NumericalCertificate.ErrorTrace TensorErrorLe
open FloatLib.Numerics
open FloatLib.Floats.Formats.Flocq

-- A few of the signatures below print wider than this file's 100-column limit, so their
-- `leanOutput` blocks ask for `whitespace := lax` and are wrapped in the source. The rendered page
-- still shows each message exactly as Lean printed it.
open Lean.Elab.Tactic.GuardMsgs.WhitespaceMode (lax)

open FloatLib.Floats (ExecFloat)
open FloatLib.Floats.Formats.BinaryInterchange (Model FloatFormat)

/-! Guide page: bounds between the ideal and the rounded output of a graph. -/

#doc (Manual) "Runtime Approximation" =>
%%%
tag := "runtime-approximation"
%%%

A graph has an ideal output `y_spec` and a rounded output `y_run`. Comparing them first requires an
interpretation of the rounded scalar as a specification value with `toSpec`; an approximation
statement then bounds the difference by a budget `ε`:

$$`\operatorname{toSpec}(y_{\mathrm{run}})\approx_\varepsilon y_{\mathrm{spec}}`

For tensors of the same shape, a single budget can bound every coordinate. Writing this with the
maximum norm gives

$$`\left\|\operatorname{toSpec}(Y_{\mathrm{run}})-Y_{\mathrm{spec}}\right\|_\infty
\le \varepsilon.`

# Real And Floating-Point Semantics

A real-valued proof doesn't account for the arithmetic that evaluates its formulas. Rounding,
cancellation, overflow, reduction order, fused kernels, and domain guards can affect an execution,
and {Informal.citet goldberg1991}[] explains these effects in floating-point arithmetic. Take a
softmax implementation: it combines max-subtraction, exponent approximations, a finite sum, and
division, so its error depends on how those operations are carried out and how their errors
interact.

To transfer a real-arithmetic guarantee to execution, we need to:

1. prove the claim over the reals or over the spec
2. prove an approximation relation between runtime tensors and spec tensors
3. inflate margins, enclosures, or certificates by the approximation budget
4. leave native hardware assumptions explicit when they are outside Lean.

These steps match standard numerical analysis practice, and Higham's *Accuracy and Stability of
Numerical Algorithms* (https://epubs.siam.org/doi/book/10.1137/1.9780898718027) gives the classical
background. They also match the caution neural network verification needs, where a tiny rounding
gap can matter if the verified margin is tiny.

You have to follow two sources of discrepancy through this process. A stored weight may already
differ from the intended real weight before evaluation starts, and even when every input agrees
exactly, arithmetic can introduce error of its own at each node. A useful local theorem accepts the
first kind of error as an input and adds the second kind to its conclusion. That's why a graph
bound needs both initial approximation evidence and rules for the operations: proving that the
initial tensors are close would leave the rounding inside the graph unaccounted for.

# The Core Relation: Spec Tensors And Tolerances

Three files define the small vocabulary: {srcDir "TorchLean/Verify/RuntimeApprox"}[runtime
approximation core], {src "TorchLean/Verify/RuntimeApprox.lean"}[spec
approximation], and {src "TorchLean/Verify/RuntimeApprox/Tolerance.lean"}[tolerances].

We define the basic tensor relation in the spec approximation layer. Given a conversion
`toSpec : α → ℝ`, a runtime tensor approximates a spec tensor when every component is close after
conversion to `ℝ`. In that layer, the key names are:

- `Tensor.map toSpec`: pointwise conversion from runtime tensor values to spec scalars.
- `Tensor.maxAbs`: the max-abs tensor norm, used for error statements.
- `ApproxTensor`: the runtime tensor, read through `toSpec`, is within a real error budget of the
  spec tensor under a norm, `Tensor.maxAbs` unless another is given.

In the tolerance API, `ApproxTol` has absolute, relative, and slack components. `bound` evaluates a
tolerance to a real budget at two values, so a tolerance claim is an `ApproxScalar` or
`ApproxTensor` claim at that budget, and `ApproxTol.absOnly` and `ApproxTol.bound_mono` let later
proofs move between simple absolute error statements and more scale aware claims.

For a single scalar, the scale-aware shape is:

$$`|r-s|
\le
\varepsilon_{\mathrm{slack}}\bigl(\varepsilon_{\mathrm{abs}}
+\varepsilon_{\mathrm{rel}}\max(|r|,|s|)\bigr).`

The choice is practical. An absolute tolerance of `1e-6` may be meaningful near zero and irrelevant
near `1e9`, while a relative tolerance captures "small compared with the scale of the value."
TorchLean uses both styles, but it makes the choice visible instead of burying it in test
thresholds.

Since `bound` is a real function, we can compute the difference between the two readings.
Read `1e-6` as an absolute budget and it stays `1e-6` no matter how large the values are:

```lean
-- An absolute tolerance is independent of the operands’
-- magnitude.
example :
    bound (ApproxTol.ofReal 1e-6 0 1) 1e9 1e9
      = 1e-6 := by
  norm_num [bound, ApproxTol.ofReal,
    Real.toNNReal]
```

Read the same `1e-6` as a relative budget at the same scale and it's a thousand:

```lean
-- A relative tolerance scales with the values being
-- compared.
example :
    bound (ApproxTol.ofReal 0 1e-6 1) 1e9 1e9
      = 1e3 := by
  norm_num [bound, ApproxTol.ofReal,
    Real.toNNReal]
```

Near a zero reference value, a purely relative comparison needs particular care. With zero absolute
tolerance and slack one, comparing a nonzero value to zero would require its magnitude to be at
most `rel` times that same magnitude, which can't hold for a relative tolerance below one. Room for
small discrepancies near zero comes from the absolute component, while the relative component
scales the allowance for large values. Those are different jobs, so an application should choose
them from the claim it needs and not treat the two fields as interchangeable.

## Tensor Approximation Contracts

The relation defines what it means for two tensors to be close. A theorem using that relation can
quantify over a whole family of inputs, or it can concern just one pair of tensors. The two
signatures below expose the scalar interpretation and the proposition to be proved:

```lean (name := coreVocab)
-- The scalar interpretation is an argument of the
-- proposition asserting approximation.
#check @ApproxTensor
```
```leanOutput coreVocab (whitespace := lax)
@ApproxTensor : {α : Type} → [inst : Storage α] → {s : Shape} → (α → ℝ) → Tensor ℝ s → Tensor α s →
  ℝ → optParam (Tensor ℝ s → ℝ) maxAbs → Prop
```

`Tensor.map toSpec` applies the supplied function `α → ℝ` coordinatewise, which defines an
interpretation of the tensor. It doesn't itself prove that a runtime operation agrees with a
specification operation: those operation-level facts are the hypotheses that later graph theorems
compose.

The shape of `ApproxTensor` is the contract: a scalar interpretation `toSpec`, a spec tensor, a
runtime tensor, a real budget, a norm that defaults to `Tensor.maxAbs`, and a `Prop`. Nothing about
hardware appears in it. That's why the interpretation has to be named.

A tolerance determines a real-valued budget:

```lean (name := coreBound)
-- The budget is a real-valued expression, not evidence that
-- a comparison passes.
#check @bound
```

```leanOutput coreBound
bound : ApproxTol → ℝ → ℝ → ℝ
```

At the budget `bound tol ‖spec‖∞ ‖runtime‖∞`, the proposition bounds the L∞ distance by it, and
every coordinate shares that allowance: the relative component uses the whole tensor's maximum
norm, not each entry's magnitude as an elementwise tolerance comparison would. That makes the
trusted boundary easy to locate. If `toSpec` interprets an executable rounded-real model, the
theorem is about that rounded-real model, and if the actual deployment path is CUDA, cuBLAS,
PyTorch, or a fused native kernel, a separate agreement statement is needed before the theorem
says anything about that path.

So the scalar interpretation and the actual execution path must match. Numerical tests can compare
selected executions, but a deployment theorem needs an agreement result with the scope its final
claim requires.

In the displayed signatures, the shared shape parameter ensures that the comparison has matching
coordinates, but it doesn't decide which coordinates are supposed to correspond semantically
(comparing two parameter tensors after a permutation, for example, could satisfy the shape
constraint while comparing the wrong weights). Callers must use the same parameter ordering and
scalar interpretation as the computation being analyzed. Once those choices are fixed, the
coordinatewise relation gives later operators a precise premise to consume.

## Comparison With PyTorch Tolerances

A related comparison appears in PyTorch's `torch.allclose` {Informal.citep pytorch2019}[]. For
finite entries, its condition with `rtol` and `atol` is the elementwise inequality

$$`|a-b|\le \mathrm{atol}+\mathrm{rtol}\,|b|`

In `bound`, `abs` plays the role of `atol` and `rel` that of `rtol`. But TorchLean scales by
$`\max(|a|,|b|)`, not by the second argument alone, and it carries a `slack` factor (for proofs
that need to inflate a budget without rewriting it).

Scaling by the maximum makes the relation symmetric, which matters because a tolerance theorem gets
used in both directions. At slack one, it also makes TorchLean's budget the more generous of the two
at identical absolute and relative tolerances:

```lean
-- Nonnegative relative tolerance preserves the inequality
-- when the scale is enlarged.
example (atol rtol x y : ℝ) (h : 0 ≤ rtol) :
    atol + rtol * |y|
      ≤ atol + rtol * max |x| |y| := by
  gcongr
  exact le_max_right _ _
```

Symmetry and slack are where the two formulas differ. Quantification is a separate issue:
`allclose` checks the two supplied arrays, while a theorem about `ApproxTensor` may range
over all inputs, weights, or shapes satisfying its hypotheses. Writing the relation as a `Prop`
doesn't by itself make a claim universal, because the claim's quantifiers determine the scope.

# Forward Graph Approximation

You'll find the forward graph theorem in
{src "TorchLean/Verify/RuntimeApprox/Graph/Forward.lean"}[
TorchLean.Verify.RuntimeApprox.Graph.Forward API]. It mirrors the structure of the autograd
tape proof, but its invariant is approximation instead of derivative soundness.

The forward proof uses five objects:

- `RuntimeApprox.ErrorBounds`: list of scalar error budgets indexed by shape.
- `ApproxCtx`: approximation relation for a whole context.
- `FwdNode`: a node with its executable nodes at `ℝ` and at the runtime scalar, whose forward maps
  are the spec and runtime forward, a bound, and local soundness.
- `SnocGraph (RuntimeApprox.FwdNode toSpec dR dA)`: a snoc list graph of forward nodes that carry
  approximation evidence. `SnocGraph` takes its node type as a parameter, so reverse graphs are the
  same type over `RevNode`.
- `RuntimeApprox.eval_approx`: theorem for the whole forward graph.

On a `FwdNode`, the local theorem says that if each runtime input approximates the corresponding
spec input, then the runtime output approximates the spec output within this node's bound.

`RuntimeApprox.eval_approx` composes those local statements. When a graph appends a node,
the proof uses the node's local `sound` theorem, appends that node's bound to the error context, and
continues. It follows the same architecture as the autograd soundness theorem (local correctness
first, then a global induction over the graph).

Multiplication is a tiny example. Its spec value is the real product, while its runtime value is
the rounded product computed by the chosen scalar model.

If $`x_{\mathrm{run}}` is within $`\varepsilon_x` of $`x_{\mathrm{real}}`, and $`y_{\mathrm{run}}`
is within $`\varepsilon_y` of $`y_{\mathrm{real}}`, the local multiplication lemma supplies a bound
for $`z_{\mathrm{run}}` versus $`z_{\mathrm{real}}`. The graph theorem then lets that bound feed
the next node.

Write the interpreted runtime inputs as $`x+dx` and $`y+dy`,

$$`
(x+dx)(y+dy)-xy=x\,dy+y\,dx+dx\,dy.
`

In the expansion, the first two terms describe how each input error is scaled by the other exact
operand, and the third accounts for the interaction of the two errors. The identity can be checked
directly:

```lean
-- Keep the product of the two incoming errors: it is part
-- of finite error propagation.
example (x y dx dy : ℝ) :
    (x + dx) * (y + dy) - x * y
      = x * dy + y * dx + dx * dy := by
  ring
```

Hence input uncertainty alone contributes at most

$$`|x|\,\varepsilon_y+|y|\,\varepsilon_x
  +\varepsilon_x\varepsilon_y.`

By the triangle inequality, the sum is at most the sum of the three magnitudes, and applying
$`|ab|=|a||b|` and the two input-error bounds gives the estimate:

```lean
example (x y dx dy εx εy : ℝ)
    (hx : |dx| ≤ εx) (hy : |dy| ≤ εy) :
    |(x + dx) * (y + dy) - x * y|
      ≤ |x| * εy + |y| * εx + εx * εy := by
  -- The last `gcongr` needs `εx` on the correct side
  -- of zero, and the hypothesis on `dx` already says so.
  have hεx : 0 ≤ εx := le_trans (abs_nonneg dx) hx
  have h : (x + dx) * (y + dy) - x * y
      = x * dy + y * dx + dx * dy := by ring
  rw [h]
  calc |x * dy + y * dx + dx * dy|
      ≤ |x * dy + y * dx| + |dx * dy| :=
        abs_add_le _ _
    _ ≤ |x * dy| + |y * dx| + |dx * dy| := by
        gcongr
        exact abs_add_le _ _
    _ = |x| * |dy| + |y| * |dx| + |dx| * |dy| := by
        rw [abs_mul, abs_mul, abs_mul]
    _ ≤ |x| * εy + |y| * εx + εx * εy := by
        gcongr
```

If $`x=2`, $`y=3`, $`\varepsilon_x=0.01`, and $`\varepsilon_y=0.02`, that bound is a number:

```lean
-- Evaluate the perturbation budget before adding the
-- multiplication’s rounding term.
example :
    |(2:ℝ)| * 0.02 + |(3:ℝ)| * 0.01 + 0.01 * 0.02
      = 0.0702 := by
  norm_num
```

On top of this number, the local rule adds the rounding error of the multiplication itself. The
number isn't a universal tolerance, though: it shows why the graph carries operand scale and
incoming error instead of attaching one unexplained epsilon to every multiplication.

The graph carries bounds for all available values (not just the newest output), so if a later node
reuses an earlier activation, its local theorem retrieves that activation's bound. The graph's
context invariant follows the same data dependencies as the computation.

# Backward Graph Approximation

The {src "TorchLean/Verify/RuntimeApprox/Graph/Backward.lean"}[backward approximation API]
develops the reverse-mode counterpart of forward runtime approximation.

Its key objects are:

- `RevNode`: a forward node plus a VJP error transformer for the VJPs of its executable nodes.
- `SnocGraph (RuntimeApprox.RevNode toSpec dR dA)`: reverse graph with local approximation
  evidence.
- `RuntimeApprox.eval_approx`: forward approximation, applied to `g.map RevNode.toFwdNode`, the
  forward graph of the same nodes.
- `RuntimeApprox.backprop_approx`: theorem for reverse accumulation across the whole graph.

`RuntimeApprox.backprop_approx` states that the runtime reverse pass approximates the spec
reverse pass, provided the input context, forward tape, and seed cotangents are appropriately
related. Addition during gradient accumulation isn't treated as automatic: the theorem takes
`addBound` and `addSound` as arguments describing how accumulation affects error.

`RuntimeApprox.eval_approx` and `RuntimeApprox.backprop_approx` take the graph as an argument.
No TorchLean model or
`TorchLean.IR.Graph` is lowered to a forward or reverse graph, so the caller builds the graph and
its node certificates.

Backward passes are often dominated by sums (cotangents from fanout, reductions, convolution
gradients, and parameter gradient accumulation). Floating point addition isn't associative, and
accumulation order matters. By making addition soundness a parameter, the theorem states the
arithmetic model being used.

Take a shared parameter. Two individually accurate incoming cotangents still need an accurate
addition before their sum becomes its gradient: their existing errors add, and the rounded addition
introduces another contribution. Forward-tape error also enters the local VJP, since a
multiplication backward rule uses a saved operand (whose rounded value may already differ from the
real one). And the seed has its own budget, because changing the seed changes the linear functional
being differentiated. These three sources explain why the backward theorem asks for more than
approximation of the final forward output.

# Autograd Algebra Correspondence

A bridge file, {src "TorchLean/Verify/RuntimeApprox/Graph/Autograd.lean"}[
TorchLean.Verify.RuntimeApprox.Graph.Autograd API], connects the runtime approximation
graphs to the executable autograd graphs `Tape.GraphData`.

A program recorded once at `ℝ` and once at a runtime scalar `α` gives two `GraphData` values `gR`
and `gA`, which read the environments `dR` and `dA`. `RuntimeApprox.GraphRuns runs gR gA G` says
that the approximation graph `G` has the same nodes in the same order and that each of its nodes
runs as the matching executable nodes: `FwdNode.Runs` equates its exact and rounded forward maps
with those of `gR` at `dR` and of `gA` at `dA`, `RevNode.Runs` also its VJPs, and `TanNode.Runs`
also its JVPs. The passes of the two executable graphs are then those of `G`, and the file reads
the composed bounds on them:

- `RuntimeApprox.GraphRuns.eval_approx` for `GraphData.eval`
- `RuntimeApprox.GraphRuns.backpropCtx_approx` for `GraphData.backpropCtx`
- `RuntimeApprox.GraphRuns.jvpCtx_approx` for `GraphData.jvpCtx`, over a graph of `TanNode`s, whose
  composition `RuntimeApprox.tangent_approx` is in
  {src "TorchLean/Verify/RuntimeApprox/Graph/Tangent.lean"}[the tangent approximation API]

A certificate of one kind serves one pass, so a graph whose nodes have forward bounds but not all
reverse ones still has its forward bound. None of these theorems establishes native kernel
correctness or proves that the maps of the executable nodes are derivatives.

The two layers compose: autograd algebra proves that the reverse pass of `gR` is the ideal VJP,
while runtime approximation proves that the reverse pass of `gA` stays close to the reverse pass
of `gR`. Because the exact maps of `G` are those of `gR`, the bound speaks of the reverse pass that
the autograd theorems identify with the derivative when `gR` is the recording of the program at
`ℝ`. A bound on an arbitrary supplied VJP would establish numerical agreement without establishing
derivative correctness.

`GraphRuns.eq` identifies `gR` and `gA` with the executable graphs of `G`, and
`GraphRuns.eval_approx`, `GraphRuns.backpropCtx_approx` and `GraphRuns.jvpCtx_approx` bound their
passes, so a proof about `G` refers to the passes of the executable graphs without reproving the
traversal. So an application can combine a local derivative certificate and
a local rounding certificate for the same rule. A rounding certificate whose maps are not those of
the recorded node, because it concerns different guards, parameter orders or selected slopes, does
not run as that node.

{src "TorchLean/Verify/RuntimeApprox/Graph/Program.lean"}[The program API] builds `G` with the
program. A certificate program (`RuntimeApprox.CertM`) records one approximation node per recorded
node, and `RuntimeApprox.Certifies runs mR mA mC` says that, wherever the spec builder `mR`
succeeds, the runtime builder `mA` and the certificate program `mC` succeed with the same result on
states whose graphs run as each other. Its rules (`pure`, `bind`, `map`, `push`, `const` and
`apply`, the last on arguments that name the same variables at both scalars) build the relation over
a program, as `KeepsSmooth` builds smoothness for the autograd theorems. `Certifies.lower` lowers
the three programs together, and `LowersTo.forward_approx`, `LowersTo.backpropCtx_approx`,
`LowersTo.vjp_approx` and `LowersTo.jvp_approx` read the bounds of the lowered certificate, which
are expressions of its graph and the runtime inputs, on the forward pass, the reverse pass and the
JVP of the lowered graphs. The single-output reverse pass `vjp` is the dense pass at a runtime
scalar without storage equality; with it, the single-output pass skips nodes unrelated to the
output and need not agree with the dense one.

{src "TorchLean/Verify/RuntimeApprox/Graph/Route.lean"}[Operator routes] give `apply` its nodes. A
forward route (`RuntimeApprox.ForwardRoute fR fA`) bounds the value map of an operator at a runtime
scalar against the one at `ℝ` from the bounds of its inputs and the runtime inputs, a tangent
route (`RuntimeApprox.TangentRoute`) bounds its forward-mode map as well, and a reverse route
(`RuntimeApprox.ReverseRoute`) the contributions of its prepared pullback, which the node emits in
the rule's order and sums with the bound of an `Accumulation`. `Certifies.applyForward`,
`Certifies.applyTangent` and `Certifies.applyReverse` record the node of a route with the operator,
at the bounds of the variables its arguments name, so the bound of a program is composed from the
routes of its operators. TorchLean constructs no such route for any operator: the caller supplies
the route of each operator it records. These graph routes are not the routes that
`#roundoff_coverage` analyzes (below): each of those is one computation of a registered
declaration, such as an operator's arm of `Op.rule?`, a tensor function or a tape constructor, and
an analysis that succeeds gives a theorem on that computation alone, not a graph route. A random
operator (`Certifies.applyRandom`) draws its key from the builder's counter, which the certificate
state carries too, so the three programs draw the same key and the operator at that key is
certified as any other.
{src "TorchLean/Verify/RuntimeApprox/Graph/Eager.lean"}[The eager tape] takes the same forward
routes. `RuntimeApprox.TapeApprox toSpec tS tA eps` says that the CPU tape `tA` at a runtime scalar
holds at each node a value within `eps i` of the value of the tape `tS` at `ℝ` there.
`TapeApprox.leaf` and `TapeApprox.apply` keep it when both tapes record a leaf within its bound, or
an operator (`Tape.apply`) on parents that read the same nodes, with the route's bound at the new
node. The eager reverse sweep has no bound of its own: the reverse bound of a program is that of its
typed graph (`LowersTo.vjp_approx`).

# Numerical Traces For The Canonical IR

The proof-relevant forward and reverse graphs explain how local approximation theorems compose.
Kernel selection, however, plans graphs of registered operators (`IR.Graph`). TorchLean
connects such a graph to executable IEEE arithmetic in any binary format through
{srcDir "TorchLean/Verify/NumericalCertificate"}[the graph numerical
certificate checker], without introducing a second deployment graph or a second interval type.

A certificate contains source enclosures, one derived range per IR node, and the backend selection
audit. A successful `check` stores the profile, the graph and a `Reconstruction` in `Checked`: the
checked source index, the accepted kernel plan and the regenerated ranges, each with the equation
that produced it from the graph, the profile and the artifact's source assumptions, so a record
with another graph or profile needs new proofs. `execute` reads that stored graph (it
accepts no other graph argument), and its `CheckedExecution` keeps the payload, the inputs and the
equation of the run. Checking performs three executable validations:

1. validate that the sources name distinct source nodes and that source and derived endpoints are
   finite and ordered
2. reconstruct every supported range transfer from the graph
3. re-run kernel selection and compare the selected capsules and numerical policies.

`generateChecked` reconstructs once and reads the artifact off the reconstruction, which matches
it by construction; `check` runs the same reconstruction on an imported artifact and compares each
claimed field.

`rangeTransfer?` reads each node's transfer off its constructor of `TorchLean.Op`, never off the
model family. The transfers cover source and shape-only nodes, max, min, sum and average pooling
(the hull over the windows' cell counts and divisors, refusing an average window with nothing to
divide by), arithmetic, inverse, ReLU, SiLU (the hull of its input and zero), absolute value,
directed square root with a checked nonnegative domain, fixed-left sums and means, max and min
reductions, matrix multiplication, the scaled matrix contraction, MSE, LayerNorm, softmax,
sigmoid, tanh, sine, cosine, and interval-hull rules for max, min, and concatenation. Product
reductions and exponential have no transfer. An unsupported operation fails at its node id instead
of receiving an uninformative whole interval.

```lean (name := certEntries)
-- Inspect generation, executable coverage, replay, and
-- semantic evidence separately.
#check @generateChecked
#check @rangeTransfer?
#check @coverage
#check @execute
#check @RealEnclosure
#check @CheckedExecution.errorTrace
#check @TensorErrorLe.of_check
#check @ErrorTrace.of_check
```

```leanOutput certEntries (whitespace := lax)
@generateChecked : {α : Type} →
  {format : FloatFormat} →
    {storage : FloatLib.Floats.Formats.BinaryInterchange.Configured.StoragePlan format} →
      {code : Type} →
        [inst : ConfiguredCarrier α format storage code] →
          [inst_1 : ExecFloat.ModelCodec storage (Model format) code] →
            Backend.Profile → IR.Graph → Array (SourceRange α) → Except String (Checked α)
```

```leanOutput certEntries
@RealEnclosure : {α : Type} →
  {format : FloatFormat} →
    {storage : FloatLib.Floats.Formats.BinaryInterchange.Configured.StoragePlan format} →
      {code : Type} →
        [inst : ConfiguredCarrier α format storage code] →
          [inst_1 : ExecFloat.ModelCodec storage (Model format) code] → Checked α → Type
```

Both are stated once for every configured binary format: `α` is the format's value type
(`ConfiguredCarrier` reads the format, storage plan and code off it), so the same generator,
checker and replay certify a graph in binary32 (`Binary32`) or binary16 (`Binary 5 10`), each
interval rounded outward in that format.

On failure, the generator's `Except` result preserves a diagnostic (such as a node id whose
operation has no range transfer). That message helps locate unsupported operations, but it provides
no semantic evidence about the supported ones.

`RealEnclosure` is indexed by `Checked α`, so its evidence refers to the
same artifact used by replay, which prevents accidental substitution of evidence for another
certificate. The fields still have to prove the required real-semantic facts.

Between these two types sit the stages that the other checked names describe. `coverage`
reports whether each operation has a range transfer, so it can locate a missing transfer before
range propagation begins (a transfer can still reject the actual domain it receives).
`execute` then needs concrete payloads and inputs to produce a checked execution.
`TensorErrorLe.of_check` supplies the coordinatewise interval-width argument,
`ErrorTrace.of_check` applies that argument to related arrays of node values, and
`CheckedExecution.errorTrace` packages it for the certificate's real enclosure and replay. So
operation coverage, successful evaluation, and a proved error trace answer successive, different
questions.

A `RangeTransfer` is an executable range transformer, not a soundness theorem.
`generateChecked` and `check` establish that the stored trace is exactly the trace reconstructed by
the operators' range transfers and the kernel plan. They do not establish that every reconstructed
interval encloses the graph's real denotation.

`execute` evaluates the same `IR.Graph` in the certificate's format through FloatLib's configured
context of that format and checks every intermediate value against the stored ranges (rejecting
NaN and infinity). That's a reference replay, not an agreement theorem for a high-throughput
backend. `RealEnclosure` carries the separate semantic evidence: its fields require both the
real denotation equality and a pointwise real enclosure proof. When that evidence is supplied,
`CheckedExecution.errorTrace` combines the real enclosure with the successful IEEE replay to
prove a pointwise error trace whose bound is the interval width. At each coordinate, the real value
and the interpreted IEEE value both lie between the same two endpoints, so their distance is at
most the upper endpoint minus the lower endpoint. The argument needs enclosure of both values, and
checking the rounded replay alone leaves its real half unproved.

Reduction order is read from the selected capsule. A transfer that folds a reduction names the
policy it requires in its `rangeTransfer?` entry, and the checker reads the policy of the one
kernel the accepted plan has for the node, refusing a plan with two kernels for a node. Ordinary
reference matrix products and sums advertise their own order, by default the fixed left fold used
by the canonical tensor semantics. Grouped scaled products instead advertise `fixedOrExact` in
their order (matching their staged-or-exact recovery), and their certificate rule requires
`fixedOrExact .leftFold`. LibTorch CUDA accumulations are marked implementation-defined, so a
fixed-left certificate can't accidentally certify a cuBLAS, cuDNN, fused-attention, or
parallel-reduction schedule. Those paths need the order-independent reduction
bounds described in the floating-point chapter or a stronger backend-specific contract.

The local interval lemmas for arithmetic and selected nonlinear operations follow the inclusion
principle of IEEE 1788-2015. Those of the ReLU, absolute-value, square-root, reciprocal,
addition, subtraction, multiplication and softmax transfers, and of the scaled contraction of two
matrices in the left fold, are stated on the operator's rule and registered with `op_cert` as
`enclosure` certificates. No theorem composes them into the statement that every
accepted graph trace encloses exact graph semantics, so `RealEnclosure` carries that
enclosure as evidence. The separation between local rounding facts and a composed global error
follows the standard treatment in Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd
edition.

Because the certificate replays forward values only, it shouldn't be described as a backward
certificate of the graph. Backward numerical theorems use a proof-bearing reverse graph, which
bounds the executable autograd `GraphData` it runs as (`RuntimeApprox.GraphRuns`). A backward
certificate of an operator graph would need an additional correspondence theorem.

An interval-width bound is deliberately coarse when the two executions share information that the
interval forgets. If both values lie in `[2,3]`, their distance is at most one (even when they're
actually identical). Narrowing the interval improves this estimate only if both enclosure premises
remain valid, which gives the range producer a concrete objective: keep intervals tight enough for
the downstream margin while preserving the real inclusion proof and successful rounded replay.
Merely shrinking a stored endpoint would invalidate one of those checks.

# MLP Numerical Certificate Example

For the MLP, we can ask a smaller question before working toward a global error bound.
Can we enclose each intermediate value in the binary32 run? The example propagates intervals
through the registered operators and checks the concrete trace.
{src "TorchLeanExamples/DeepDives/Floats/GraphNumericalCertificate.lean"}[
GraphNumericalCertificate.lean]

The model is a matrix pipeline with shapes that remain visible in the IR:

```
-- Each matrix and bias stage contributes its own node
-- range.
input [1,2]
  -> matmul [2,3]
  -> add bias [1,3]
  -> ReLU
  -> matmul [3,1]
  -> add bias [1,1]
```

The file defines two certificates with their replays: a scalar example and this MLP. It also
defines a deliberately corrupted scalar certificate, in which the addition interval is replaced
with `[0,0]`. The checker regenerates the range trace and compares it with the stored one.

`MLP.certificate` checks that all ten graph nodes have a range transfer, derives every range,
selects the CPU capsules, and stores the graph, source assumptions, ranges, and backend audit in
one artifact. `MLP.replay` then supplies concrete weights, biases, and input values, executes the
stored graph with FloatLib binary32, and checks every intermediate tensor. These `Except` values
exercise range reconstruction, concrete replay, and tamper rejection separately. But the example
doesn't construct a `RealEnclosure`, so it isn't by itself a proof that the MLP's exact real
execution is enclosed.

There is no MLP-specific branch in this process. The checker sees input, constant, matrix
multiplication, addition, and ReLU nodes. Other architectures can use the same walk when their
primitive operations are covered. A primitive is covered by its arm of `rangeTransfer?`. A
semantic certificate also needs a theorem connecting that transfer's derived interval to the
operation's real semantics.

The [complete numerical-runtime
walkthrough](https://lean-dojo.github.io/TorchLean/examples/numerical-runtime/) shows the model
definitions, the backend-capsule audit, and the handoff to backward and optimizer bounds. It also
spells out the boundary: an operator graph has checked forward replay, while backward and optimizer
composition begins from a proof-bearing reverse graph.

# Generated Roundoff Theorems

A third route is the `roundoff` tactic: it reads an operator's Lean code and generates an error
theorem from it (an absolute bound or a mixed relative and absolute one) for every IEEE format. The
[numerical-runtime walkthrough](https://lean-dojo.github.io/TorchLean/examples/numerical-runtime/)
describes its theorems, and the {src "TorchLean/Verify/RuntimeApprox/README.md"}[README of
`RuntimeApprox`] runs `roundoff` on a function of one's own. Such a theorem bounds that one
function; TorchLean does not compose these theorems into a bound of a whole model.

Coverage is registered on the operator table ({ref "registered-operators"}[Registered Operators]).
`#roundoff_coverage` runs `roundoff` on every route of the declarations it's given and records the
outcome of each. A constructor of `TorchLean.Op` has the routes of its arm of `Op.rule?`: the
forward value at each output, the tangent of each value output where the arm has a forward-mode
rule and no other route computes it, the gradient of each value input from the dense pullback,
and the prepared pullback where it is other code. We register the remaining operator
specifications, the CPU tape builders, the
gradient accumulation and the general tensor operators alongside, by family. Each route is analyzed
for a configured scalar over an arbitrary format, once for an absolute bound and once for a mixed
one, and once each for native `Float32` and for the rounded reals `Rounded .binary32`. The
configured analysis assumes that the format is IEEE, and a theorem takes that hypothesis, or the
scalar's storage, only where its proof uses it: the others hold at every format, OCP's E4M3 among
them.

A route is proved when its theorem has no premise and its reference and budget decode only inputs,
and conditional when it has premises or caveats. A caveat marks a budget or reference that decodes
computed values, such as a reference that branches on a comparison of computed scalars, or a proof
that uses an enclosure in place of a rounding theorem. In absolute mode most
conditional routes are conditional on computed values: such a theorem holds, but its premises,
budget or reference mention values the computation produces, so it isn't an a priori bound. A route
is unsupported when the analysis met an operation without a numerical rule. For native `Float32`
and for `Rounded .binary32` all but a few routes stop there, because no rule relates their
operations to rounded real arithmetic. Inverse trigonometric functions have unsupported forward
routes as well: the analysis has no rule for the `quietNaN` their code applies, although the
configured formats compute these functions correctly rounded. We don't register the whole-graph
lowerings (which have no fixed routes), the LibTorch tape builders (whose device buffers have no
real semantics here) or the IR evaluator.

A composite route can exceed the heartbeat budget of one declaration. Such a route is then analyzed
once more with the generated theorems of the operations it calls as rules, each stated against real
references for its inputs, so that the composite bound is a chain of its parts' bounds. That route's
outcome names the theorems it was composed from (the two-pass forward of
`Op.scaledDotProductAttention` is conditional in this way).

A failed analysis gives no theorem. It can stop at an integer computed from rounded values, such
as the exponent of `Op.frexp` or a tie count in a max gradient, or exceed its elaboration budget.
The coverage report records the reason for each route. A conditional bound remains a theorem with
the premises it lists; a failed route supplies no numerical guarantee.

The analysis reads a tensor entry through TorchLean's `Storage` class, and it accepts such a read
only with laws that give each method of the class a defining equality through the array observation
`Storage.toArray` (among them `Storage.get_eq_toArray_getElem`, `Storage.uget_eq_toArray_uget` and
`Storage.copyAt_eq_push_uget`). Those laws don't show that a generated reference agrees with a
separately written specification. What remains assumed is stated by FloatLib, in the trust
assumptions of `FloatLib/Tactic/Roundoff.lean`. Among them:
the types a storage class supplies stay abstract to index computations, the types that index data
mentions aren't chosen by a rounded value, and the screen for storage types is syntactic and
doesn't unfold definitions. The analysis also folds over states that are tuples, which is how
`TorchLean/Verify/RuntimeApprox/Roundoff/OnlineSoftmax.lean` generates a bound for FlashAttention's
blocked pass ({ref "attention-roundoff"}[Rounding Error In Attention]). `scripts/lake.sh lint` fails
unless every theorem of the libraries, the generated ones included, depends on at most the axioms
`propext`, `Classical.choice` and `Quot.sound`.

# NF Operations: Rounded Real Arithmetic

The largest collection of local rules sits in
{srcDir "TorchLean/Verify/RuntimeApprox/NF"}[`TorchLean/Verify/RuntimeApprox/NF`]. These
rules use FloatLib's `Floats.Formats.Flocq.NF`, a noncomputable rounded-real model whose radix,
exponent function, and valid rounder determine the representable values and arithmetic. This is the
rounded-real style used by {Informal.citet flocq2011}[] in Rocq. Expressing an operation as
rounding a real result makes its error available directly to real analysis. A bit-level model can
support such reasoning too, but it first needs decoding and a theorem relating the decoded
operation to rounding. For configured IEEE formats, `IEEE754.toRounded` is that decoding of a
finite value into `Rounded format`, and `IEEE754.toRounded_add` and its companions are those
theorems for finite results.

We compose those imported scalar facts in the local tensor, graph, and optimizer rules. Selecting
`ExecFloat.Binary e f` for a program doesn't instantiate an NF error theorem automatically: the
proof must connect the chosen bit format to the same rounding model and account for finite range
and exceptional values. Likewise, an NF exponential denotes rounding the real exponential. It isn't
a theorem about the accuracy of a configured software approximation to that function.

For common operations, the file has scalar and tensor approximation lemmas:

- arithmetic: `approx_add`, `approx_sub`, `approx_mul`,
  `approx_div_of_denominatorError_lt_lowerBound`
- unary functions: `approx_exp`, `approx_tanh`, `approx_neg`
- guarded operations: `clampedLog`, `clampedDiv`
- activations, along the branches they run: `approx_sigmoid`, `approx_log1p`, `approx_softplus`,
  `approx_safeLogSoftplus`
- tensor rules: `ApproxTensor.add`, `ApproxTensor.mul`, `ApproxTensor.exp`,
  `ApproxTensor.relu`

Axis-softmax bounds live in `NF/Softmax.lean`. The sum rule follows `Tensor.sum`'s sequential
addition order, so we cannot apply its budget to a different parallel reduction without a bridge.

Several of these lemmas make the numerical analysis tradeoff visible. Division requires a positive
lower bound on the exact denominator that survives rounding
(`approx_div_of_denominatorError_lt_lowerBound`) or a guarded form (`clampedDiv`). Division's budget
has a name, `divPosErrorBound`: the numerator error divided by the surviving margin, the denominator
error times the numerator magnitude plus its error divided by the squared margin, and half an ULP of
the quotient. We build the sigmoid bounds on that one definition, and
`reciprocalSigmoidBoundScalar_le_one` bounds the budget for the rounded sequence $`1/(1+\exp(-x))`
by one under small-error hypotheses. A mean divides by a count, and the count is a natural number,
not a rounded denominator: `Algebraic.divNat` rounds the exact quotient once. So `approx_divNat`
bounds the quotient by half an ULP of the rounded numerator over the count plus the numerator's
budget over the count, at every positive count, with no denominator margin, and `approx_mean`
applies it to every entry of `Tensor.mean` over a nonempty fiber.

TorchLean's public sigmoid uses $`1/(1+\exp(-x))` on positive inputs and $`\exp(x)/(1+\exp(x))`
otherwise. Both formulas describe the same real function, but their rounded arithmetic differs (the
second sequence also rounds the numerator exponential). `approx_sigmoid` uses the budget for the
branch selected by the rounded input, and its proof allows the real input and rounded input to lie
on different sides of zero, because each branch approximates the same real sigmoid.

Square root and log need domain protection. Exponential uses a mean value bound, and multiplication
propagates both input errors and a product term. Those are the places where a proof over real
numbers would be too optimistic if copied onto a float implementation.

```lean (name := nfOps)
-- The denominator margin links the bound expression to a
-- valid division theorem.
#check @divPosErrorBound
#check @approx_div_of_denominatorError_lt_lowerBound
#check @reciprocalSigmoidBoundScalar_le_one
#check @approx_sigmoid
#check @approx_divNat
```

```leanOutput nfOps (whitespace := lax)
@divPosErrorBound : {β : Radix} →
  {fexp : ℤ → ℤ} → [ValidExp fexp] → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ
```

The displayed `divPosErrorBound` signature spells out what the budget depends on.

Its five real arguments are the exact denominator lower bound `η`, the input-error budgets `epsx`
and `epsy`, and the interpreted runtime operands `xhat` and `yhat`. The associated theorem requires
`epsy < η`: denominator error leaves an effective separation `η - epsy` from zero. The budget
scales the numerator error by the reciprocal of that separation and the denominator error by its
squared reciprocal times `abs xhat + epsx`, then adds rounding of the quotient.

As the surviving separation shrinks, the bound grows. A caller can compare the expression with a
desired margin, but it's a noncomputable real-valued bound, not an executable estimator, and its
ULP terms need not be smooth.

Say the exact denominator lower bound is two and the denominator error is at most one quarter: the
rounded denominator is then at least seven quarters, and that surviving margin is what permits the
reciprocal estimate. Letting the error approach two would remove this argument, even if one
particular rounded denominator happened to remain positive. The theorem's uniform bound must
justify every value admitted by its premises, not only a favorable sample. The squared reciprocal
in the denominator-error term makes this loss of separation especially costly.

A safe division example has three pieces: the mathematical value is a guarded division, the runtime
value is computed by `clampedDivR eps xR yR`, and the theorem states that the runtime value
approximates the guarded spec value under the declared tolerance.

That theorem covers the guarded function, including its declared behavior at $`y=0`, so to use it
for ordinary division, a caller must also show that neither execution activates the guard.

## Error Bounds For Reductions And Softmax

Reductions and normalization layers create coupled error terms, because many inputs flow into one
output. TorchLean's reduction approximation lemmas are in
{src "TorchLean/Verify/RuntimeApprox/NF/ReductionOps.lean"}[
TorchLean.Verify.RuntimeApprox.NF.ReductionOps]:

```lean (name := reductions)
-- One sum and one mean over any axes of any shape, in
-- any reduction order.
#check @ApproxTensor.reduce_sum
#check @ApproxTensor.mean
```
```leanOutput reductions (whitespace := lax)
@reduce_sum : ∀ {β : Radix} {fexp : ℤ → ℤ} [inst : ValidExp fexp] {rnd : ℝ → ℤ}
  [ValidRndToNearest rnd] {s : Shape}
  {xI : Tensor ℝ s} {xR : Tensor (NF β fexp rnd) s} {error : ℝ},
  ApproxTensor NF.toReal xI xR error →
    ∀ (dims : List (Fin s.rank)) (keepdim : Bool) (order : ReduceOrder),
      ApproxTensor NF.toReal (reduce ReduceOp.sum xI dims keepdim ⋯ order)
        (reduce ReduceOp.sum xR dims keepdim ⋯ order)
        (ofCoordFn (reduceSumPointError xR dims keepdim order error)).maxAbs
```
```leanOutput reductions (whitespace := lax)
@ApproxTensor.mean : ∀ {β : Radix} {fexp : ℤ → ℤ} [inst : ValidExp fexp] {rnd : ℝ → ℤ}
  [ValidRndToNearest rnd]
  {s : Shape} {xI : Tensor ℝ s} {xR : Tensor (NF β fexp rnd) s} {error : ℝ},
  ApproxTensor NF.toReal xI xR error →
    ∀ (dims : List (Fin s.rank)) (keepdim : Bool) (order : ReduceOrder),
      0 < (s.selectAxes dims).size →
        ApproxTensor NF.toReal (xI.mean dims keepdim order) (xR.mean dims keepdim order)
          (ofCoordFn (reduceMeanPointError xR dims keepdim order error)).maxAbs
```

Each output entry of the sum adds the entries of its fiber in the order `order` that the executable
reducer uses, and the theorem accounts for every rounded addition of that order. That's the sort of
detail that matters for LayerNorm, attention logits, pooled features, and minibatch losses.

`reduceSumPointError xR dims keepdim order eps o` is the accumulated error budget of the output
entry `o`. It evaluates the order's tree on the rounded terms and their budgets, adding at each
node the budgets of the two children and half an ULP of their exact sum. In the left fold it is
the sequential budget `listSumBoundState` over the fiber (`orderSumBoundState_leftFold`), and a
pairwise or blocked order has the budget of its own tree. The `Tensor.maxAbs` of the tensor of those
entry budgets is the scalar budget in the theorem's conclusion. Its dependence on `xR` records the
magnitudes encountered during the fold. Means use `reduceMeanPointError` to include rescaling and
the division's rounding.

These expressions are derived bounds, and a caller may replace one with a simpler upper bound after
proving that it dominates the derived expression. The budget of one order doesn't automatically
cover another, because the two round different partial sums.

Taking the maximum across coordinate budgets changes the precision of the estimate, not the
quantity being compared: it yields one allowance that works for every output entry, and it doesn't
sum the errors across entries. That suits a later coordinatewise margin argument. If a later
operation does sum those entries, its own reduction rule must propagate their uncertainty and add
the rounding that sum introduces.

Reduction order also affects the computed result. The two test rows have exact sum `2`, but left
and right association need not agree:

```lean (name := raOrder)
section
-- The tame row is exact in binary floating point: every
-- partial sum is representable.
def raTameRow : Tensor Float [4] := [0.5, 0.5, 0.5, 0.5]

-- The wild row is not. `1e16 + 1` rounds back to `1e16`,
-- so one of the two `1.0` terms is absorbed and lost.
def raWildRow : Tensor Float [4] :=
  [1.0e16, 1.0, -1.0e16, 1.0]

def raLeftSum {n : Nat} (xs : Tensor Float [n]) : Float :=
  xs.sum

def raRightSum {n : Nat} (xs : Tensor Float [n]) : Float :=
  let reversed := Tensor.ofFn fun i : Fin n =>
    xs.getScalar i.rev
  Tensor.foldl (fun acc x => x + acc) 0.0 reversed

#eval (raLeftSum raTameRow, raRightSum raTameRow)
#eval (raLeftSum raWildRow, raRightSum raWildRow)
end
```
```leanOutput raOrder
(2.000000, 2.000000)
```
```leanOutput raOrder
(1.000000, 0.000000)
```

Both orders are exact on the small-magnitude row. In the other row, left association loses one unit
contribution when it's added to a much larger value, and right association loses both, so the
outputs are `1` and `0`. That absorption depends on the operands' scale, which is why the local
bound follows the runtime values as well as the number of terms. Our proof follows the same fold
order as the reducer. {Informal.citet goldberg1991}[] explains the underlying rounding effect.

`Shape.NonemptyAxis 1 [m, n]` records that the selected axis has positive length. We require this
evidence in the reduction APIs, and the mean proof uses the resulting `0 < n` fact when bounding
division by the row count.

Softmax needs even more care. Elementwise sigmoid bounds aren't a proof of axis softmax, because
axis softmax couples every coordinate through the denominator. TorchLean's
{src "TorchLean/Verify/RuntimeApprox/NF/Softmax.lean"}[axis softmax approximation API] proves
the conditional NF rounded-real forward theorem `ApproxTensor.softmaxVec`, which accounts for
the subtraction of the pivot (the first largest allowed entry), exponential approximation, the
mask, a sequential denominator sum, and division, under a stated denominator-error margin, with or
without a mask. `ApproxTensor.softmaxVec_of_pivotBounds` also takes the error of the rounded pivot
and a lower bound on the exact denominator, which can exceed one, as on a row of equal logits.
`ApproxTensor.softmax_rows_of_pivotBounds` lifts the results rowwise.

Hard masking uses exact Boolean mask semantics: a blocked entry has a zero numerator in both
semantics, and an all-blocked row is zero in both, with a zero margin. The exact and rounded pivots
may be different keys, since the theorem only needs each to be the largest allowed entry of its
own row. Backward bounds come from
`ApproxTensor.softmaxBackwardFromWeights` and `ApproxTensor.softmaxBackward`. Three analytic facts
(`Vec.sum_softmax`, `Vec.sum_softmaxJVP`, and `Vec.abs_softmaxJVP_le_two_mul`) establish
normalization, zero-sum JVP coordinates, and the dimension-independent bound
$`\lvert\operatorname{jvp}_i\rvert\le 2G`. Since the softmax Jacobian is symmetric, the same
formula also serves as the VJP.

These are NF rounded-real theorems, not automatic claims about FloatLib binary32, a fused attention
kernel, or native binary32. And the numerical certificate's softmax transfer only derives the coarse
range $`[0,1]`, which isn't a forward-error theorem.

The pivot shift gives the real softmax denominator a useful scale. In a row with an allowed entry,
the pivot has shifted score zero and hence exponential one, while the other allowed shifted
exponentials are positive and at most one, which is why the denominator can be bounded away from
zero before rounded errors are introduced. The pivot is itself allowed, so the division proof never
obtains positivity from an entry the mask has excluded, and an all-blocked row, which has no pivot,
follows the separately declared zero convention.

## Normalization And Attention

Normalization and attention compose several domain-sensitive operations, so we record an
intermediate error trace instead of assigning one unexplained tolerance to the layer. The
{src "TorchLean/Verify/RuntimeApprox/NF/Normalization.lean"}[normalization approximation API]
handles arbitrary tensor rank once the selected mean and variance reductions have been certified,
and its stages (centering, variance stabilization, square root, division, and affine) expose the
lower bounds needed to keep the denominator away from zero. In particular,
`ApproxTensor.normalize` assumes approximation evidence for the input, mean, variance, scale,
bias, and epsilon, plus a positive exact stabilized-variance lower bound and strict rounded-error
margins. It doesn't derive the mean and variance reduction bounds itself.

For BatchNorm, the {src "TorchLean/NN/Norm/BatchNorm.lean"}[BatchNorm
autograd proof] connects the ideal reverse rule to the mathematical forward map, and its theorem
`BatchNorm.jvp_backward_adjoint` covers an arbitrary spatial `Shape` and all three
cotangents (input, scale, and bias). So the rounded normalization bounds can be read against a
proved ideal reverse rule, not against an independently written gradient formula.

Our {src "TorchLean/Verify/RuntimeApprox/NF/Attention.lean"}[attention approximation API] builds
scaled dot-product attention {Informal.citep transformer2017}[] from matrix multiplication,
scaling, stable axis softmax, and a second matrix multiplication. A hard attention mask is
semantic: blocked entries have zero softmax numerator. We don't represent it by adding a large
finite negative constant, which would change the function for sufficiently large logits. So backend
capsules must advertise a matching mask convention before their output can inherit this theorem.
One theorem, `ApproxTensor.scaledDotProductAttention_of_pivotBounds`, covers every mask and scale.
Its row evidence is the pivot error, the lower bound of the exact denominator and the softmax
denominator margin of every row of rounded scaled scores under its row of the mask, the premises of
`ApproxTensor.softmax_rows_of_pivotBounds`, and `ApproxTensor.scaledDotProductAttention` takes the
ones that the bound of the scaled scores gives. At the canonical
inverse-square-root scale, `NF.Attention.approx_canonicalScale` proves the scale premise under a
square-root margin. These are conditional NF approximation
theorems, not proofs for arbitrary fused attention implementations. A kernel in the style of
{Informal.citet flashattention2022}[] computes the softmax in one pass over tiles of keys and
accumulates in a different order, so these theorems don't describe it. TorchLean states that
schedule as `Softmax.Schedule.online` and bounds its rounding in
{ref "attention-roundoff"}[Rounding Error In Attention], but a native kernel still needs an
agreement statement with that schedule.

```lean (name := normAttn)
-- The trace records intermediate errors, and the theorems
-- require the domain margins to hold.
#check @normalizeErrorTrace
#check @ApproxTensor.normalize
#check @ApproxTensor.scaledDotProductAttention
```

In `normAttn`, the first signature constructs a trace and the second proves what its final bound
means when the supplied reduction and domain evidence hold. The theorem takes two error margins.
The first asks the error in variance plus epsilon to stay below the exact stabilized-variance lower
bound. The proof doesn't use it, since the square root `Tensor.sqrt _ .clampNegative` takes the
root of `max x 0`. The second, which the proof uses, asks the square-root error to stay below the
square root of that lower bound (keeping the division denominator positive). The theorem also takes
broadcasting evidence for the reduced statistics, scale, and bias, so these quantities are compared
at the coordinates where the normalized tensor uses them.

The attention theorem consumes the row evidence at the softmax stage between its two matrix
products: the first product's error becomes score error, and the second combines uncertain weights
with uncertain values. Under the hard-mask convention a blocked entry contributes an exact zero
softmax weight, whereas an allowed entry participates in the denominator and its error bound.
Keeping that distinction through the composition matters even if both masks happen to produce nearly
identical outputs on an ordinary test sentence.

# Rank-Polymorphic Convolution

Convolution `Tensor.conv` is parameterized by its layout and the number of spatial axes, with one
stride, padding and dilation entry for each axis, so one definition describes sequence, image,
volume, and higher-rank convolutions. The verifier's lowering of a convolution node is connected to
the IR semantics by the convolution step of the recorded typed graph
({src "TorchLean/NN/IR/OpGraph.lean"}[`TorchLean.IR.OpGraph`]), whose erasure evaluates as the typed
graph does.

On the ideal side, {src "TorchLean/NN/Op/Conv.lean"}[the convolution proofs] hold the autograd
proof: `TorchLean.Op.conv_prod_backward_eq_adjoint` proves that the kernel, bias, and input reverse
rules of `Op.conv` are the adjoint of the Fréchet derivative of its forward map.

Then the {src "TorchLean/Verify/RuntimeApprox/NF/Convolution.lean"}[rounded convolution proof]
follows the folds that define each entry. `approx_conv` bounds one entry of `Tensor.conv`, and
`approx_conv_add_broadcast` adds the bias of the forward of `Op.conv`. `approx_convBackwardWeight`,
`approx_reduce_sum` (from the reduction proofs above) and `approx_convBackwardInput` bound the
kernel, bias and input gradients its backward returns: `Tensor.convBackwardWeight`, the sum
`Tensor.reduce .sum` of the cotangent over every axis but the output features, and
`Tensor.convBackwardInput`. Padding branches, multiplication error, and every rounded accumulation
are included. None of the proofs reorders the sums or assumes floating-point associativity.

```lean (name := convLemmas)
-- Match the forward and each of the three returned
-- convolution gradients with its coordinate error theorem.
#check @approx_conv
#check @approx_conv_add_broadcast
#check @approx_convBackwardWeight
#check @approx_reduce_sum
#check @approx_convBackwardInput
```

Those convolution signatures show which operands affect each result. The forward theorem takes
approximations of the input and the kernel, and the bias theorem adds one of the bias, then selects
an output coordinate. A kernel-gradient coordinate instead needs the input and output-cotangent
bounds, because that gradient sums products of those two quantities. The bias gradient needs only
the output-cotangent bound (it sums those cotangents), and the input gradient needs the kernel and
output-cotangent bounds. These different premise lists follow the backward formulas, and they
aren't copies of one undifferentiated layer tolerance.

Each conclusion concerns the chosen coordinate and the fold that computes it. You can get a
tensor-wide budget by bounding these coordinate budgets uniformly, but the coordinate theorems keep
the dependence on channel, location, and padding. Near a padded boundary, some forward products use
the specified zero value, and the proof handles those branches in the same index traversal. An
input-gradient cell whose window cell lands on no output position adds an exact zero, with no
error. The proofs don't replace the convolution by a larger unqualified matrix product whose
accumulation order might differ.

# Rounded Optimizer Steps

The backward theorem produces approximate gradients, but a training claim must still account for
the optimizer arithmetic. The generic
{src "TorchLean/Verify/RuntimeApprox/OptimizerContract.lean"}[optimizer numerical contract] records
an exact state, a rounded state, their relation, a one-step bound transformer, and the proof that
the relation survives one update. `optim.Contract.runApprox_of_stepStreamApprox` then proves the
corresponding finite-run result once, for every optimizer satisfying that interface.

In the concrete {src "TorchLean/Verify/RuntimeApprox/NF/Optimizers.lean"}[NF optimizer proofs], we
work from the optimizer equations themselves:

- SGD propagates learning-rate, gradient, and parameter error.
- Momentum SGD also propagates the momentum-buffer error.
- AdamW records errors for both moments, bias correction, square root, adaptive division, decoupled
  weight decay, and the final subtraction.

For AdamW, we bound the complete denominator, including epsilon, instead of requiring a positive
second moment. The square-root estimate remains valid at zero, while division needs the
denominator's rounding error to stay below its lower bound. This is the numerical counterpart of
the recurrence in Kingma and Ba's Adam paper (https://arxiv.org/abs/1412.6980) and of the decoupled
decay {Informal.citet adamw2019}[] introduced. Alongside those update stages, the theorem records
approximation budgets for the state and derived scalars, and a margin for division.

```lean (name := optimizers)
-- Stateful optimizers must preserve the state relation as
-- well as parameter closeness.
#check @optim.Contract.runApprox_of_stepStreamApprox
#check @AdamW.approxTensor_update
```
```leanOutput optimizers (whitespace := lax)
@optim.Contract.runApprox_of_stepStreamApprox : ∀ {R : Type} {toSpec : R → ℝ} (contract :
  optim.Contract R toSpec)
  {shape : Shape} {exact : optim.Step ℝ shape (contract.ExactState shape)}
  {runtime : optim.Step R shape (contract.RuntimeState shape)}
  {error : optim.Contract.StepError contract.StateError shape} {steps : Array (contract.StepInput
    shape)},
  contract.StepStreamApprox exact runtime error steps →
    contract.stateApprox exact.state runtime.state error.optimizerStateError →
      ApproxTensor toSpec exact.parameters runtime.parameters error.parameterError →
        contract.RunApprox exact runtime error steps
```
```leanOutput optimizers (whitespace := lax)
@approxTensor_update : ∀ {β : Radix} {fexp : ℤ → ℤ} [inst : ValidExp fexp] {rnd : ℝ → ℤ}
  [ValidRndToNearest rnd]
  {s : Shape} {stateS : optim.AdamW.State ℝ s}
      {stateR : optim.AdamW.State (NF β fexp rnd) s} {stateError :
    AdamW.StateError s}
  {derivedErrors : DerivedErrors} {paramsS : Tensor ℝ s} {paramsR : Tensor (NF β fexp rnd) s}
    {paramsError : ℝ}
  {gradsS : Tensor ℝ s} {gradsR : Tensor (NF β fexp rnd) s} {gradsError η : ℝ},
  AdamW.StateApprox stateS stateR stateError →
    ApproxTensor NF.toReal paramsS paramsR paramsError →
      ApproxTensor NF.toReal gradsS gradsR gradsError →
        |(1 - stateR.beta1).toReal - (1 - stateS.beta1)| ≤ derivedErrors.oneMinusBeta1 →
          |(1 - stateR.beta2).toReal - (1 - stateS.beta2)| ≤ derivedErrors.oneMinusBeta2 →
            |(1 / (1 - npowRec (stateR.stepCount + 1) stateR.beta1)).toReal -
                    1 / (1 - npowRec (stateS.stepCount + 1) stateS.beta1)| ≤
                derivedErrors.firstMomentBiasInverse →
              |(1 / (1 - npowRec (stateR.stepCount + 1) stateR.beta2)).toReal -
                      1 / (1 - npowRec (stateS.stepCount + 1) stateS.beta2)| ≤
                  derivedErrors.secondMomentBiasInverse →
                |(stateR.lr * stateR.weightDecay).toReal - stateS.lr * stateS.weightDecay| ≤
                  derivedErrors.decayScale →
                  (have nextStepCount := stateS.stepCount + 1;
                    have moment2 := stateS.secondMoment.scale stateS.beta2 + gradsS.square.scale (1
                      - stateS.beta2);
                    have corrected := moment2.scale (1 / (1 - npowRec nextStepCount stateS.beta2));
                    Forall (fun z => η ≤ z) (corrected.sqrt SqrtPolicy.clampNegative + Tensor.full s
                      stateS.eps)) →
                    (traceStep stateError derivedErrors paramsError gradsError η stateR paramsR
                      gradsR).denominator <
                        η →
                      have trace := traceStep stateError derivedErrors paramsError gradsError η
                        stateR paramsR gradsR;
                      AdamW.StateApprox (optim.AdamW.update stateS paramsS gradsS).state
                          (optim.AdamW.update stateR paramsR gradsR).state
                          { lr := stateError.lr, beta1 := stateError.beta1, beta2 :=
                            stateError.beta2,
                            eps := stateError.eps, weightDecay := stateError.weightDecay,
                            firstMoment := trace.firstMoment, secondMoment := trace.secondMoment } ∧
                        ApproxTensor NF.toReal (optim.AdamW.update stateS paramsS gradsS).parameters
                          (optim.AdamW.update stateR paramsR gradsR).parameters trace.parameterError
```

What state an optimizer retains determines which relations must survive an update.

SGD and momentum SGD take their one-step bounds from their contracts: `optim.Contract.update_sound`
bounds the state and the parameters together, and `optim.Contract.parameters_sound` the parameters
alone. Their step assumptions are `True`, which `trivial` proves. SGD has no momentum buffer or step
counter, so its bound is a single `ApproxTensor` on the updated parameters, and its only state
hypothesis is `SGD.StateApprox` (which relates two learning rates). Momentum SGD keeps one buffer,
and its bound is a conjunction: a bound for the next momentum buffer *and* a bound for the
parameters. Because the next update needs the bound on the buffer produced by the current one,
returning both relations makes the conclusion usable as that update's hypothesis.

```lean
-- One SGD step: the parameter half of the contract's
-- one-step bound.
example {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
    {rnd : ℝ → ℤ} [ValidRndToNearest rnd] {s : Shape}
    {stateS : optim.SGD.State ℝ s}
    {stateR : optim.SGD.State (NF β fexp rnd) s}
    {lrError parameterError gradientError : ℝ}
    {exactParameters exactGradients : Tensor ℝ s}
    {runtimeParameters runtimeGradients :
      Tensor (NF β fexp rnd) s}
    (hstate : SGD.StateApprox stateS stateR lrError)
    (hparameters : ApproxTensor NF.toReal
      exactParameters runtimeParameters parameterError)
    (hgradients : ApproxTensor NF.toReal
      exactGradients runtimeGradients gradientError) :
    ApproxTensor NF.toReal
      (optim.SGD.update stateS exactParameters
        exactGradients).parameters
      (optim.SGD.update stateR runtimeParameters
        runtimeGradients).parameters
      (SGD.stepError lrError parameterError gradientError
        stateR runtimeParameters
        runtimeGradients).parameterError :=
  SGD.contract.parameters_sound () hstate hparameters
    hgradients

-- One momentum-SGD step: the state and parameter bounds
-- together.
example {β : Radix} {fexp : ℤ → ℤ} [ValidExp fexp]
    {rnd : ℝ → ℤ} [ValidRndToNearest rnd] {s : Shape}
    {stateS : optim.MomentumSGD.State ℝ s}
    {stateR : optim.MomentumSGD.State (NF β fexp rnd) s}
    {stateError : MomentumSGD.StateError s}
    {paramsS gradsS : Tensor ℝ s}
    {paramsR gradsR : Tensor (NF β fexp rnd) s}
    {paramsError gradsError : ℝ}
    (hstate :
      MomentumSGD.StateApprox stateS stateR stateError)
    (hparams :
      ApproxTensor NF.toReal paramsS paramsR paramsError)
    (hgrads :
      ApproxTensor NF.toReal gradsS gradsR gradsError) :
    let nextError := MomentumSGD.stepError stateError
      paramsError gradsError stateR paramsR gradsR
    MomentumSGD.StateApprox
        (optim.MomentumSGD.update stateS paramsS
          gradsS).state
        (optim.MomentumSGD.update stateR paramsR
          gradsR).state
        nextError.optimizerStateError ∧
      ApproxTensor NF.toReal
        (optim.MomentumSGD.update stateS paramsS
          gradsS).parameters
        (optim.MomentumSGD.update stateR paramsR
          gradsR).parameters
        nextError.parameterError :=
  MomentumSGD.contract.update_sound () hstate hparams
    hgrads trivial
```

AdamW keeps two buffers, a step counter, and a bias correction, giving it the longest optimizer
signature here. Five of its hypotheses are error budgets for quantities Adam derives but
doesn't store: `1 - beta1`, `1 - beta2`, and the two bias-correction reciprocals
`1 / (1 - beta^(t+1))`, together with `lr * weightDecay`. Those are computed in floating point on
every step, so they carry their own rounding (including the arithmetic used for the powers). The
`Tensor.Forall` hypothesis bounds every entry of the exact denominator,
`sqrt(max correctedSecondMoment 0) + epsilon`, from below by `eta`, and the accumulated denominator
error must stay strictly below `eta`. Because the error bound is nonnegative, this strict margin
also establishes that `eta` is positive.

At a zero-gradient first step, the second moment can be zero, and epsilon supplies the denominator.
Since the square-root estimate uses `|sqrt(a) - sqrt(b)| ≤ sqrt(|a - b|)` for nonnegative
arguments, it needs no positive lower bound on the second moment. But positive epsilon doesn't
settle the whole numerical claim: the application must still show that the denominator error is
smaller than its chosen margin. These are conditions for the NF proof model, which doesn't model
NaNs.

`optim.Contract.runApprox_of_stepStreamApprox` composes updates for any supplied contract. Its
`StepStreamApprox` hypothesis relates the sequence of step inputs, and its conclusion `RunApprox`
relates the resulting states over the finite run. To apply it to an optimizer, you must instantiate
the contract and supply its state and step evidence, which a local update inequality doesn't supply
by itself.

Over several updates, the state relation an update produces is part of the input to the following
one, and resetting the momentum or moment error to zero after an update would discard accumulated
uncertainty. Likewise, selecting the same minibatch sequence doesn't by itself supply
`StepStreamApprox`: the gradients must be related at the exact and rounded states actually reached.
The finite-run theorem organizes this induction once those step premises are available. It doesn't
infer a bound on an evolving gradient stream from a gradient comparison performed only at
initialization.

Weakening an absolute bound to an absolute-plus-relative tolerance needs no magnitude hypothesis:
`ApproxTol.ofReal` builds the tolerance, `ApproxTol.le_bound_absOnly` reads a bound within `eps` as
a bound within the absolute-only tolerance's budget, and `ApproxTol.bound_mono` with
`ApproxTensor.mono` loosens it. But the result retains the full absolute error budget, and dividing
that budget by an upper magnitude bound doesn't establish a relative-only error estimate, especially
for values near zero. The other way needs no lemma: a tolerance bound is an `ApproxTensor` bound at
the budget the tolerance evaluates to at the norms of the two tensors.

# Rounded Reals And Verification Margins

The {src "TorchLean/Verify/RuntimeApprox/NF/Layers.lean"}[linear-layer bounds],
{src "TorchLean/Verify/RuntimeApprox/NF/MLP.lean"}[MLP bounds] and
{src "TorchLean/Verify/RuntimeApprox/NF/CROWN.lean"}[CROWN/IBP box bounds] of the `NF` model connect
the approximation style to layerwise and verifier reasoning. `Rounded format` is their instance on
the grid of a binary format, and `IEEE754.toRounded_add` and its companions read a finite
configured result as the `Rounded format` operation, so an evaluation with finite intermediates is
the same evaluation in `Rounded format`. The `roundoff` routes above analyse the configured
formats themselves, where results can overflow, with finiteness premises and mixed errors.

Runtime approximation meets certification in the CROWN connection. A verifier over the reals may
prove a margin, but a float runtime can differ from ideal real arithmetic. To transfer the claim,
the real margin must dominate the runtime approximation budget: the certified lower margin, after
subtracting the runtime error, still has to be positive.

When that inequality is proved, the runtime prediction stays certified.

The Float32 soundness layer keeps the same separation: `Rounded .binary32` is a proof model,
FloatLib binary32 is an executable bit oriented model, and native hardware remains a named
assumption unless a bridge theorem covers the path being used.

# Classifier Margin Example

Take a two-layer classifier whose hidden layer is $`\operatorname{ReLU}(W_1x+b_1)` and whose output
is $`W_2h+b_2`.

An ideal proof might establish that, for all inputs in a box, the margin over the reals for class
$`0` over class $`1` is at least $`0.05`.

A float deployment theorem adds the runtime approximation statement: for every input in the same
box, $`y_{\mathrm{run}}` approximates $`y_{\mathrm{real}}` within $`0.01` per relevant logit.

Then the margin proof must be adjusted:

$$`f_0^{\mathrm{run}}(x)-f_1^{\mathrm{run}}(x)
\ge 0.05-0.01-0.01
=0.03>0.`

In the unfavorable case, class zero moves down by its error budget and class one moves up by its
budget, and subtracting both leaves a positive margin for every input covered by both premises. A
pointwise error estimate at one sample wouldn't justify this claim over the whole box.

Equal logit budgets are convenient but unnecessary. If the winner's error is bounded by one
quantity and the competitor's by another, their sum is the amount subtracted from the real pairwise
margin, and with several classes the calculation must succeed against each competitor. Unequal
budgets can retain useful information when some output coordinates have much tighter numerical
bounds than others. In every case, the input region and parameter interpretation must agree between
the real margin theorem and the approximation theorem that transfers it.

# End To End Rounded Training

In the rounded-real end-to-end file, we read the bounds of a proof-bearing reverse graph on the
executable autograd `GraphData` it runs as, extract typed parameter gradients, and compose those
gradients with the optimizer contracts:

```lean (name := endToEnd)
-- Follow the bounds from a graph context to one indexed
-- parameter update.
#check @RuntimeApprox.GraphRuns.eval_approx
#check @backprop_approx_graphData
#check @gradient_approx_graphData
#check @update_approx_graphData
#check @traceTrainingStep
```

```leanOutput endToEnd (whitespace := lax)
@update_approx_graphData :
  ∀ {β : Radix} {fexp : ℤ → ℤ} [inst : ValidExp fexp] {rnd : ℝ → ℤ} [ValidRndToNearest rnd]
    {ΔR ΔA : Type} {dR : ΔR} {dA : ΔA} {Γ ss : List Shape} {gR : Tape.GraphData ℝ ΔR Γ ss}
    {gA : Tape.GraphData (NF β fexp rnd) ΔA Γ ss}
    {g : SnocGraph (RuntimeApprox.RevNode NF.toReal dR dA) Γ ss},
  RuntimeApprox.GraphRuns (fun {Δ} {τ} => RuntimeApprox.RevNode.Runs dR dA) gR gA g →
    ∀ (i : Fin Γ.length) (contract : optim.Contract (NF β fexp rnd) NF.toReal)
      (xS : TensorPack ℝ Γ) (xR : TensorPack (NF β fexp rnd) Γ)
      (epsIn : RuntimeApprox.ErrorBounds Γ) (seedS : TensorPack ℝ (Γ ++ ss))
      (seedR : TensorPack (NF β fexp rnd) (Γ ++ ss))
      (epsSeed : RuntimeApprox.ErrorBounds (Γ ++ ss)) (paramsS : Tensor ℝ (Γ.get i))
      (paramsR : Tensor (NF β fexp rnd) (Γ.get i)) (paramsError : ℝ)
      (stateS : contract.ExactState (Γ.get i)) (stateR : contract.RuntimeState (Γ.get i))
      (stateError : contract.StateError (Γ.get i))
      (assumptions : contract.StepAssumptions (Γ.get i)),
      RuntimeApprox.ApproxCtx NF.toReal xS xR epsIn →
        RuntimeApprox.ApproxCtx NF.toReal seedS seedR epsSeed →
          RuntimeApprox.evalPremises
              (SnocGraph.map (fun {Δ} {τ} => RuntimeApprox.RevNode.toFwdNode) g) epsIn xR →
            RuntimeApprox.backpropPremises epsIn xR (fun {Δ} => ctxAddBound) g epsSeed seedR →
              ApproxTensor NF.toReal paramsS paramsR paramsError →
                contract.stateApprox stateS stateR stateError →
                  (have exactGradients := gR.backpropCtx xS dR seedS;
                    have runtimeGradients := gA.backpropCtx xR dA seedR;
                    have gradientError :=
                      Pack.get
                        (RuntimeApprox.backpropBounds g epsIn xR epsSeed seedR fun {Δ} =>
                          ctxAddBound) i;
                    contract.assumptionsHold stateS stateR stateError paramsS paramsR
                      paramsError (Pack.get exactGradients i) (Pack.get runtimeGradients i)
                      gradientError assumptions) →
                    have exactGradients := gR.backpropCtx xS dR seedS;
                    have runtimeGradients := gA.backpropCtx xR dA seedR;
                    have gradientError :=
                      Pack.get
                        (RuntimeApprox.backpropBounds g epsIn xR epsSeed seedR fun {Δ} =>
                          ctxAddBound) i;
                    have nextError :=
                      contract.nextError stateError paramsError gradientError stateR paramsR
                        (Pack.get runtimeGradients i) assumptions;
                    contract.stateApprox
                        (contract.updateExact stateS paramsS (Pack.get exactGradients i)).state
                        (contract.updateRuntime stateR paramsR
                            (Pack.get runtimeGradients i)).state
                        nextError.optimizerStateError ∧
                      ApproxTensor NF.toReal
                        (contract.updateExact stateS paramsS
                            (Pack.get exactGradients i)).parameters
                        (contract.updateRuntime stateR paramsR
                            (Pack.get runtimeGradients i)).parameters
                        nextError.parameterError
```

The statement takes the reverse graph `g` with the proof `GraphRuns` that it runs as the executable
graphs `gR` and `gA`, an input-context index `i`, related exact and runtime contexts, related
seeds, parameter tensors, and optimizer states, and it derives the two gradients and their error
from those graphs and contexts. Callers supply the remaining evidence through
`contract.assumptionsHold` (including any domain margins the optimizer requires).

Applying this as a training theorem takes one more choice. `paramsS` and `paramsR` are separate
arguments: the signature doesn't assert that they equal entry `i` of `xS` and `xR`. The theorem
justifies updating the supplied tensors using the gradient extracted at index `i`. For a training
step that updates the parameters at which the loss was differentiated, instantiate the parameter
arguments with those context entries or provide the corresponding equalities.

These are graph-level bridge theorems:

- `RuntimeApprox.GraphRuns.eval_approx` says evaluating the rounded executable graph is close to
  evaluating the exact one when the local node approximation obligations and their premises have
  been supplied.
- `backprop_approx_graphData` says the same style of statement for reverse accumulation, with the
  accumulation error model of nearest rounding.
- `update_approx_graphData` applies any numerical optimizer contract to one
  typed parameter gradient produced by that executable reverse pass. SGD uses trivial step
  evidence, while AdamW supplies its bias-correction and denominator margins through
  `StepAssumptions`. A model with several parameter tensors applies the same theorem at each
  parameter index.
- `traceTrainingStep` computes a proof-free report of forward, backward, gradient, parameter, and
  optimizer-state bounds. Its interpretation comes from the surrounding approximation theorems, not
  from the report record itself.

In the printed theorem, the index `i` chooses a tensor from the input context, so its gradient has
shape `Γ.get i`, and `gradient_approx_graphData` extracts precisely that component from
the whole-context reverse result. That's why one graph theorem can support parameters of different
shapes without flattening them into a common array. Applying the update theorem at several indices
still requires a consistent step, though: the contexts and seeds must describe the same loss
evaluation, and each optimizer state must belong to the parameter tensor it updates.

## Error Propagation Through An Optimizer Step

Take a parameter tensor at index $`i`, with $`g_{\mathrm{spec}}` from the real reverse pass and
$`g_{\mathrm{run}}` from executable rounded reverse mode. Then `gradient_approx_graphData`
proves

$$`\|\operatorname{toSpec}(g_{\mathrm{run}})-g_{\mathrm{spec}}\|_\infty
\le \varepsilon_g.`

Suppose the current parameters and learning rate have errors $`\varepsilon_p` and
$`\varepsilon_{\mathrm{lr}}`. For SGD,
the two executions perform the same equation in their respective scalar systems,

$$`p' = p-\eta g.`

`SGD.stepError` first bounds the rounded product $`\eta g`, including both input errors and the
multiplication's own rounding, then bounds the final subtraction. From the graph-level theorem we
get

$$`\|\operatorname{toSpec}(p'_{\mathrm{run}})-p'_{\mathrm{spec}}\|_\infty
\le \varepsilon_{p'}`

with $`\varepsilon_{p'}` equal to that computed bound, not a user-chosen test tolerance. Momentum
SGD uses the same theorem and also returns a bound for the updated momentum buffer.

For AdamW the route is longer: update both moments, apply bias correction, take the second-moment
square root, form the adaptive learning rate, apply decoupled decay, and subtract the update.
`AdamW.ErrorTrace` keeps the error after each stage (one field per stage, from `squaredGradient`
through `parameterError`). What makes those numbers meaningful is the evidence in
`StepAssumptions`: `minimumDenominator` lies below every entry of
`sqrt(max correctedSecondMoment 0) + epsilon`, alongside `DerivedErrors` for the rounded
scalars `1 - beta1`, `1 - beta2`, the two reciprocal bias corrections, and the product
`lr * weightDecay`. That margin must stay above the denominator error. A square-root bound valid at
zero accounts for the second-moment error, so a zero-gradient first step isn't excluded (epsilon
supplies its positive denominator). Nonzero moments can supply a larger margin. These are proof
obligations, not executable tests.

These proofs describe numerical recurrences for explicit states, and they don't automatically cover
the native trainer's parameter lookup, mutable moment-buffer allocation, per-parameter clocks, or
checkpoint restore. Before `optim.Contract.runApprox_of_stepStreamApprox` can be cited for a
concrete training process, those runtime mechanisms must be shown to instantiate the same state and
step relation.

# Runtime Agreement

For supported graph and operator fragments, runtime approximation proves that a runtime or rounded
computation stays within a stated tolerance of a spec computation. LibTorch execution,
compiler rewrites, and PyTorch-exported graphs need their own agreement statements when a
claim is about those paths.

For a deployment claim, identify the graph, scalar interpretation, execution path, and input region
in each premise: the numerical bound must apply to that same computation throughout the region used
by the real theorem.

When the approximation theorem is present, the bridge is proved. When it isn't, the claim should
say which runtime path or external producer supplies the remaining evidence.
