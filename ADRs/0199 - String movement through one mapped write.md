# ADR 0199: String movement through one mapped write

## Status

- **Accepted (2026-11-27).** Coordinator rulings: fcebbb29 (unit 3: one primitive, R1, R2) and d6194840 (unit 4: P3
  ops, scatter_nd placement, unique equality, unique coherence fix; the DSP host boundary is unit 5).

Related:
- ADR 0198 (string storage is dense 'c' at offset 0: element i's slot is its C index). Every map below relies on it.
- ADR 0128 (scatter and gather index semantics: out-of-range gathers write the zero slice, out-of-range scatters are
  dropped).

## Context

A string element has its own byte length, so string storage (an int64 offset header, then the payload) cannot be
written in place element by element the way a numeric buffer is. Before this ADR each op that moved strings had its own
copy loop (assign, stack/unstack, dynamic_partition/stitch, strided_slice, sparse_to_dense), and every other data-
movement op refused strings: slice, tile, repeat, reverse, concat, select, scatter_update and pad reached a numeric
selector and threw an unnamed type error; gather, gather_nd, split, split_v, unique, where_np, Where, scatter_upd,
scatter_nd, scatter_nd_update, flatten, reverse_sequence and mirror_pad refused them in their descriptors.

## Decision

1. **One primitive.** `strings::writeMapped` (`helpers/StringMovement.h`) rewrites a string output once from an index
   map: output C element o is element `map[o].index` (C order) of source `map[o].source`, or the fill string (the empty
   string without one) when the source is negative. Every op's string branch builds such a map and calls it; no op has
   a string copy loop of its own. (NDArray's own string paths -- permute, assign, e(i), reshape copy -- move onto it as
   unit 3b.)
2. **Maps are pure C-index arithmetic over the live shapes** (`cCoordsOf` / `cIndexOf`). Nothing in a map is baked into
   a compiled artifact.
3. **Coherence** is `NDArray::preparePrimaryUse` / `registerPrimaryUse` only: around the strings themselves (inside
   writeMapped) and around every index, condition, length or padding array an op reads to build its map. No op or
   helper calls syncToHost, syncToDevice or tick*.
4. **Aliasing.** A source sharing the output's storage (the same array, buffer or host allocation: an in-place call)
   is read from a snapshot taken before the write.
5. **Encodings.** Every operand is re-encoded into the output's string dtype, so ops that required one dtype for
   their operands (concat, select, scatter_update, scatter_upd, scatter_nd_update, where_np, Where, flatten, gather)
   accept string operands of different string dtypes. Strings and numbers never convert into each other: a string /
   number mix is refused by name.
6. **Validation before writing.** Every map entry is checked before the output is rewritten, so a refused call leaves
   the output untouched.

### Arithmetic is refused, movement is admitted

Strings have no arithmetic. Where an op's semantics combine values, the string form admits only what is pure movement:

- **R1, scatter_update:** op codes 0-5 (add, subtract, multiply, divide, reverse subtract, reverse divide) are refused
  by name before any write; op code 6 (assign) moves strings. An unknown code, no indices, or a TAD length mismatch
  leaves z = operand, as for numbers.
- **R2, pad:** a CONSTANT pad value given as a number (T argument) is refused for a string input; strings pad with input
  2's string or the empty string.
- **scatter_nd** (the R1 analogue): numbers add their updates onto zeros. Strings are placed onto empty strings: entry e
  moves updates' e-th slice onto the slice its index tuple names. A slice named by two entries would need their sum, so
  that call is refused by name -- naming the index tuple and both entries -- before anything is written.
- **Where** refuses a string condition by name: a string has no truth value.

### Index semantics (ADR 0128 for strings)

- gather / gather_nd: an out-of-range index or coordinate yields the empty string, the string form of the zero slice;
  with checkIndices it is refused before any write, wherever the indices reside (the string branch reads them through
  preparePrimaryUse).
- scatter_upd / scatter_nd_update / scatter_update(6): entries apply serially in ascending order, so the last entry
  naming a slice wins (the numeric lock=true result; numeric lock=false order is unspecified). An out-of-range entry is
  dropped, and refused with checkIndices.
- **Constraint on the host index reads.** The string branches read indices on the host (through preparePrimaryUse)
  to build their maps and to apply checkIndices. That is legitimate ONLY because a string op is a host body that is
  never captured: it runs on every execution, so its read always sees the current indices. That is unit 5's contract
  (Consequences). It is not a pattern for numeric ops: numeric scatter checkIndices must validate on the device and
  report through a status word (INC-ca8e9e89a7d2), and this ADR leaves the numeric path unchanged.

### unique

Order is first occurrence over the input's C-order elements, as for numbers. Two strings are equal when their stored
code units are equal: the values take the input's string dtype, so no re-encoding decides equality, and for valid text
equal code units are equal code points. The string branch lives in the generic op and its shape functions (the numeric
helpers are per backend). The numeric helper (`helpers/impl/unique.cpp`) now keeps coherence through one
prepare/register window and assigns its integer outputs, instead of direct syncs and per-element `p()` (which
synchronizes every element).

## Consequences

- String movement is host work in each op's generic body: it runs on every chip, and no compiled emitter or platform
  helper sees a string (strings have no KernelDType bit; CoverageExemptions E5).
- **Open, unit 5:** DSP declines a whole plan when any external step input is a string
  (`DynamicShapePlanCompiler.java:1061-1080`) but does not catch a string intermediate, and a captured host op body does
  not re-run on replay. A string-I/O op must become a host boundary in the segmenter -- run every execution, never inside
  a capture segment, with numeric segments around it keeping replay -- replacing the whole-plan decline. Acceptance: a
  SameDiff string gather fed by numeric-op indices, under DSP on CPU and nd4j-cuda-12.9, run twice with different
  indices, returns the new strings the second time.

## Witnesses

- `StringMovementP2Test` (unit 3) and `StringMovementP3Test` (unit 4): every op for UTF8, UTF16 and UTF32 against a
  Java String[] index oracle, in-place and mixed-dtype cases, and the refusals above; `numericMovementKeepsItsContract`
  covers numeric unique on a stepped view and BOOL reverse_sequence.
- Regression: `StringStackUnstackTest`, `StringDynamicPartitionStitch*`, `StringAssignBroadcastTest`,
  `SparseToDenseStringsAndIndexWalkTest`.
