# 0198 - String storage is dense C at offset 0

## Status

Proposed (2026-11-27). Unit 2b of the string-movement cleanup, after unit 1 (header-sized fresh string allocation,
string copies at assign/squeeze/strided_slice/e(i)/dup) and unit 2 (no string view claims from
permute/transpose/strided_slice; string permutes materialize).

## Context

A string array (UTF8, UTF16, UTF32) stores an offset header of n + 1 int64 entries, then the payload. Every native
reader (`NDArray::e<std::string>(i)`, `sd::strings::storedStrings`) and writer (`sd::strings::writeStrings`) addresses
header slot i as the array's C-order element i and ignores strides and offset. Java's `getString(i)` read
`data.getString(i)` with no mapping. Strides and offsets on a string array were metadata no reader used, and three
holes followed from it:

1. Java sub-array views (`getRow`, `get(interval...)`, `slice`, `tensorAlongDimension`, strided and transposed views)
   share their parent's storage at an offset or in other strides. `getString` returned the parent's elements
   0..n-1, not the view's.
2. Owned 'f' string arrays (`Nd4j.create(strings, shape, 'f')`, descriptor allocation of an 'f' shape-function
   result, native fresh constructors given 'f') carried dense 'f' strides over storage written in C order. Native
   admission (`stringLayoutRejection`) checked an unflagged layout against the dense strides of its own order, so an
   unflagged dense-'f' layout was admitted. A Java transposed view in dense 'f' strides therefore reached native ops
   and was read in place, untransposed.
3. The 'f' reshape of strings (`reshape_no_copy` and `reshapeas` with an 'f' order, `NDArray::reshape('f')`)
   either aliased the input in 'f' strides, which was refused or misread, or copied through a reversed-axes permute.
   Since unit 2 that permute is a string copy, not a view, so the output was never written. `NDArray::reshape`'s
   copy path used the legacy Assign transform, which throws for strings.

## Decision

One contract: **string storage is dense 'c' at offset 0, and slot i = C index i = memory position i.**

### Writers always store strings dense 'c'

- `Shape.allocationShapeInfo`, the funnel for every descriptor allocation: CPU, CUDA and Vulkan
  `createFromDescriptor`, the executioners, and every SameDiff session memory manager through them, which covers
  `InferenceSession.allocateFromDescriptor`.
- The CPU, CUDA and Vulkan `create(Collection<String>, shape, order)` factories.
- `Nd4j.createFromFlatArray`: a deserialized string array gets the dense 'c' strides of its shape.
- The native fresh-allocation constructors 2, 3, 4 and 7 (`NDArray.hXX`). Constructors 4 and 7 never copy strides
  onto a string array.
- The reshape family: `helpers::reshapeNoAlloc` aliases a string input only in the dense 'c' strides of the new
  shape. The dense fallbacks of `reshape_no_copy` and `reshapeas` are 'c'. `writeReshapedElements` writes a string
  'f' traversal directly: output C-order element o takes the input element at o's F-order position.
  `NDArray::reshape`'s copy path, and `reshapei` through it, route strings through that writer.

### Readers map views

- Java `getString(i)` maps i through the array's own offset and strides (`BaseNDArray.stringSlot`) on CPU, CUDA and
  Vulkan. A Java view reads its own elements. An array that owns its storage maps i to slot i.
- Java copies of a string array (`dup()`, `dup(order)`) are dense 'c' copies read through that map
  (`BaseNDArray.denseStringCopy`), on every backend. Vulkan no longer refuses a string order change.
- `equals` compares every string dtype string by string, and `validateNumericalArray` refuses every string dtype. Both
  used to check UTF8 only.

### Native admission requires dense 'c' at offset 0

`stringLayoutRejection` is called by `setShapeInfo`, the Java admission constructors (16/17), DSP
`viewFitsBackingBuffer` and `stringStorageBytes`. For every string layout, whether or not it is flagged as a view,
it requires offset 0 and the dense 'c' strides of the shape. Extent-1 axes are not compared. A Java view at an
offset, or in any other strides, that reaches a native op is refused, never read. Copy it first (`dup()`).

### An 'f' order request is not a narrowing

An 'f' order request on a string array keeps every logical value. Element (i, j, ...) is the same string before
and after, read through `getString` or `NDArray::e`. Only the stride metadata changes, and no string reader uses it:
every reader addresses slot i as C-order element i. A string array requested in 'f' therefore stores and reports the
dense 'c' strides of its shape. No value, dtype or shape is lost, and no request is refused. For
`Nd4j.create(strings, shape, 'f')`, `getString(i)` is still the collection's i-th string, as it always read; only
`ordering()` now reports 'c'.

An 'f' *reshape* is different: there the order chooses which element goes where. It stays a full 'f' traversal,
written into dense 'c' storage.

### The unflagged dense-'f' hole is closed

Before this decision, an unflagged string layout was checked against the dense strides of its own order. An
unflagged dense-'f' layout over C-written storage was therefore admitted and read untransposed. Now every string
layout must be dense 'c' at offset 0. No writer produces an 'f' string array any more, and any 'f' string layout that
reaches native code is refused, whether flagged or not, dense or strided.

## Consequences

- Java string views read exactly in every UTF dtype. Native ops take only dense string arrays. A Java view goes
  through `dup()`, and the refusal names the layout.
- String arrays saved with 'f' strides by earlier writers load with the same `getString` values as before.
- Witnesses: `StringViewStorageContractTest` (nd4j-native). `StringPermuteTest`'s refusal of a flagged transposed
  view still holds.
- Unit 2c: Java `toFlatArray` serializes a string array from its dense copy whenever the storage is not the array's
  own: offset != 0, strides other than dense 'c', or a buffer that does not end where the header of `length()`
  entries records the last payload's end (a leading sub-array such as `getRow(0)`). Before 2c, `isView()` was false
  for strings, so a view serialized its parent's whole storage under its own shape. The `reshape` op body
  (`reshape.cpp`) traverses the order its shape function parsed through `helpers::writeReshapedElements`, as
  `reshape_no_copy` does. Its `assign` alone paired every non-aliased 'f' reshape in C order, for strings and
  numbers alike. Witness: `StringSerializationAndReshapeOrderTest`.
