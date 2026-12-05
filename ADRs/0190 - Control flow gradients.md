# ADR 0190: Control-flow gradients

## Status

Proposed (2026-11-23). It replaces the zero gradients SameDiff gave every control flow op. It builds on ADR 0105/0106
(`Invoke` sub-functions, whose gradient `Invoke#doDiff` obtains from the sub-function's own backward pass) and ADR 0152
(TensorArray as list-valued DSP slots). It changes the gradient of every graph that contains `ControlFlow#whileLoop`,
`ControlFlow#ifCond`, or an imported TF-style loop or conditional; graphs without control flow are unchanged.

## Context

`whileLoop` and `ifCond` are composed from the TF-style primitives Enter, Merge, Switch, NextIteration, Exit and LoopCond.
Each of these differentiated to `zerosLike` of its inputs (Exit passed its gradient through), and `createGradFunction`
pre-queued every control flow op and forced their inputs into the set of variables that need gradients, so the backward
pass always ran over them, before their output gradients existed. The result:

- `d(loss)/d(x)` through any loop or conditional was zero (`DspInvokeInliningTest#testGradientThroughInvokeWithWhileLoop`
  expected 1 and got 0);
- a value entered into a loop from a constant (Enter copies `isConstant` from its input) was indistinguishable from an
  invariant;
- `DifferentialFunction#diff` threw a `NullPointerException` on a null entry, the "no gradient" value `Invoke#doDiff`
  documents for non-floating-point inputs.

No local rule on a loop primitive can be correct. The gradient of iteration `t` needs the loop variables of iteration
`t`, and the backward pass runs the iterations in reverse.

## Decision

### 1. A while loop is differentiated as one frame (`ControlFlowGradients`)

A frame is found from its Merge ops. The Merge of a loop variable reads that variable's Enter (argument 0) and its
NextIteration (argument 1). From each Merge:

- the Switch on the merged value gives the true output (the body input) and the false output (the Exit input);
- the predicate of the frame is that Switch's argument 1 (the input of a LoopCond, when one is present);
- every other Enter of the frame is an invariant.

Loop variables are told apart structurally, never by `isConstant`. The frame's region is the forward closure of its
Enter outputs, stopping at its Exits. A nested loop is part of the enclosing frame's body whole: a frame absorbs
every frame that enters a value its region computes. Forward reachability alone misses the parts of an inner loop
that start from values created in the body, such as a counter initialised from a constant.

For loop variables `v` (initial values `v0`), invariants `x`, condition `c` and body `f`:

1. **Lift.** The condition and body are copied out of the region into sub-functions of the gradient graph. Constant
   expressions are copied with them. A value the condition reads from outside the frame without an Enter becomes a
   further input: `whileLoop` builds the condition before it installs its argument interceptor, so such reads exist.
   A body that reads an outer value without an Enter is rejected, because its gradient would be lost.
2. **History.** A loop in the gradient graph re-runs the forward iterations from `v0`. It carries `x` and the
   condition's outer reads as unchanged loop variables, so its condition reads only loop variables. It writes
   `v(0) .. v(T)` to one TensorArray per loop variable (index 0 is written before the loop, so a loop that does not
   iterate still has a history) and counts the trip count `T`. Each history list is typed by its writes
   (`new TensorArray(sd)`: no D_ARG, so native `create_list` adopts the first element's dtype, and `B_ARG(1)`
   keeps that across serialization). SameDiff does not coerce a placeholder to its declared dtype, so a loop
   variable can run with another dtype than the one declared, and a list pinned to the declared one rejects
   its first write.
3. **Reverse.** A second loop runs `t = T-1 .. 0`. Each step reads `v(t)` and applies the floating-point body's
   vector-Jacobian product through `Invoke#doDiff` to the running gradient of `v`. That produces the new gradient of
   `v` and each invariant's contribution, which is summed over the iterations. The seed is each Exit's gradient, or
   zeros for an Exit the loss does not read.
4. **Register.** The gradient of each initial value and invariant is registered on its Enter op through
   `DifferentialFunction#accumulateInputGradients`, the same step every op's `diff` uses (constants are skipped there).

Because the body's gradient is the lifted body's own `createGradFunction`, a loop nested in the body is differentiated
the same way, recursively. `createGradFunction` reaches the frame only through its Exits. It builds the frame once,
when the gradient of every Exit the loss depends on is complete, then marks the region differentiated and continues
from the entered values. Values inside the region have no gradient of their own and are exempt from the final
"no gradient was calculated" check.

### 2. Switch and Merge have the selected branch's gradient

- `Merge(a, b)`: input `i` computed on side `s` of a Switch on `p` gets `switch(g, p)[s]`. That value exists exactly
  when that branch ran. The side is found by walking back to the nearest Switch not closed by a Merge on the way; a
  while loop on the way is passed whole, from its Exits to its entered values. An input that no Switch selects (a
  branch of constants) carries no gradient upstream and gets zeros. Two predicates in one Merge are rejected.
- `Switch(x, p)`: `x` gets `merge(gFalse, gTrue)`. Only the branch that ran produces its gradient, so the merge passes
  that one on. A Switch output that no op on the loss path reads gets the standard `zerosLike`, which exists only on
  its own side. `p` has no gradient.

`createGradFunction` no longer pre-queues control flow ops and no longer forces their inputs into the required set.
They are connected exactly as far as the loss reaches them.

### 3. Loop primitives fail closed alone

Enter, Exit, NextIteration and LoopCond (via `BaseCompatOp#doDiff`) throw when differentiated outside a recognised
frame: there is no correct gradient to invent. `DifferentialFunction#accumulateInputGradients` treats a null entry as
"no gradient for this input".

### 4. Loop-carried and list values keep their storage in a frozen DSP plan

The backward loop reads the history through list ops and carries a gradient that its body can pass through
unchanged. A frozen plan needs both at fixed addresses, so that captured graph segments that read them replay
instead of re-capturing on every call:

- A loop Merge whose selected value is its own carried copy (the same view of that storage) keeps it; a different
  view of that storage is rejected, since copying it would overlap the destination.
- A list op's dense result (`gather_list`, `stack_list`, `read_list`, ...) is copied into the array its slot already
  owns while shape, type and order match; the fresh result is retired through the plan's deferred-delete queue.
  Output allocation keeps that held array for list ops, because their inferred output is only a placeholder.

## Consequences

- Gradients through loops and conditionals are correct, including data-dependent trip counts, loops that never
  iterate, nested loops, integer counters and loop variables the loss does not read. `ControlFlowGradientTest` checks
  every case against the closed-form chain rule and against a central finite difference. `DspInvokeInliningTest`
  covers a loop inside an invoked sub-function.
- The backward pass of a loop costs one extra forward pass (the history loop), plus memory for `T + 1` copies of each
  loop variable. Recomputing the forward pass instead of reading values cached by the forward run keeps the gradient
  graph independent of how the forward graph was executed.
- A graph with a loop primitive that is not part of a recognised frame now fails `createGradFunction` with the op and
  frame named, where it used to train silently on zero gradients.
