# Exact DOUBLE-to-integer conversion for the OpenVINO lane

**Status: design proposal only.** No implementation, compiler qualification, or runtime claim is made here. This document addresses the observed `DOUBLE -> INT64` cast failure: the OpenVINO conversion composition creates a DOUBLE-domain select, but runtime diagnostics show its `StorageBitcastOp` receives `f32` and targets `i64`. Replacing that select with numeric `Select` is rejected: it loses DOUBLE precision before conversion. The required outcome is to preserve the complete DOUBLE bit pattern and produce exact saturated integer results, without OpenVINO seeing an unpreserved f64/i64/u64 numeric value.

## Existing contract and proven boundaries

- `types/saturating_cast.h` defines the conversion for floating source to integer destination: NaN maps to zero; finite values truncate toward zero and clamp to the destination range; infinities saturate. `SaturatingIntBounds` gives the exact bounds for signed/unsigned 8/16/32/64-bit integers.
- `ConversionCompositions.h::composeSaturatingFloatToInt` currently expresses that contract using floating comparisons, selects, and conversion. `saturatingConversionPlan` keeps DOUBLE sources in DOUBLE precision and uses the 53-bit significand precision for the INT64/UINT64 high-bound clamp.
- `OpenVinoKernelExprLane.cpp::exactFloatToInt` calls that shared composition. `OpenVinoRealConversionLane::select` routes through `laneSelect`; the DOUBLE path bitcasts f64 payloads to i64. Runtime diagnostics establish that an f32 value reached a bitcast targeting i64. The exact OpenVINO pass that retypes it is not established and is not a premise of this design.
- `OpenVinoGraphBackend.cpp` already has raw-byte, two-i32-lane staging for BAND_MASK DOUBLE/INT64/UINT64 storage. It is explicitly BAND_MASK-specific (`storageDataSources`, `inputIsBandWideStorage`, `outputIsBandWideStorage`) and is not currently the representation for this cast. The staging comments prohibit numeric `NDArray::assign` as a substitute for bit-preserving transfer.
- The existing shared IEEE helpers `composeTruth` and `composeIeeeCompareBits` implement predicates, not float-to-integer truncation/saturation. They may be reused for proven subroutines, but are not the conversion algorithm.
- The bundled CPU plugin's precision map explicitly contains `i64/u64 -> i32`, `f64 -> f32`, and other precision rewrites, but no `i32 -> f32` mapping (`openvino_external/src/openvino-2026.0.0/src/plugins/intel_cpu/src/transformations/transformation_pipeline.cpp:get_convert_precisions`). The backend selects CPU inference precision f32 (`OpenVinoGraphBackend.cpp:490-498`). The CPU plugin registers integer bitwise And/Not/Or/Xor and shifts (`.../nodes/eltwise.cpp:406-428`); its Eltwise support check excludes those from the Eltwise JIT path (`:743-760`), while the reference executor has explicit bitwise operations (`.../nodes/executors/ref/eltwise.cpp:428-444`). However, the same Eltwise source warns that integer arithmetic fusion may change I32 to FP32 (`:773-780`). This supports i32 pair words as a candidate against the explicit type map, not proof that all i32 operations, comparisons, blends, or graph transformations preserve arbitrary bits. Runtime qualification remains required.

## Proposed central KernelSpec API (new; names are provisional)

Keep the conversion algorithm in `graph/kernelspec/ConversionCompositions.h`, alongside the current conversion rules. Do not add OpenVINO-only conversion math or a backend-specific custom cast op.

```cpp
// Raw words are bit patterns, never signed numeric values. Value is a lane's
// opaque tensor/scalar value. The two words encode one IEEE binary64 payload:
// lo contains bits [31:0], hi contains bits [63:32].
template <class Value>
struct Word32Pair {
  Value lo;
  Value hi;
};

template <class Value>
struct ExactIntegerWords {
  Word32Pair<Value> bits;     // full 64-bit two's-complement / unsigned result
  DataType logicalType;        // one of INT8..UINT64; never inferred from carrier
};

template <class Lane, class Value>
ExactIntegerWords<Value> composeSaturatingF64BitsToInteger(
    Lane& lane, Word32Pair<Value> inputBits, DataType destination);
```

`ExactIntegerWords` uses a canonical **64-bit value encoding**: signed results are sign-extended to 64 bits; unsigned results are zero-extended. `logicalType` says which of the low 8/16/32/64 bits are the actual destination storage value and which signedness governs subsequent conversions. Backend transport may keep the pair axis until it reaches a boundary that can materialize the logical type. No implicit conversion from the pair to a floating-point value is allowed.

The proposed `Word32ConversionLane` is a distinct, unimplemented adapter contract; current `ExprLane` does not provide pair values. Values are logical-shape i32 word tensors or predicates. Do not use numeric add/subtract, comparisons over arbitrary i32, or OpenVINO numeric `Select` carrying arbitrary word payloads: CPU Eltwise source warns I32 arithmetic fusion may become FP32. Required adapter primitives:

```cpp
Value bitAnd32(Value, Value); Value bitOr32(Value, Value); Value bitXor32(Value, Value);
Value bitNot32(Value);
Predicate equalByte(Value, Value);           // each operand proven in [0,255]
Predicate lessUnsignedByte(Value, Value);     // each operand proven in [0,255]
Value boolMask32(Predicate);                  // exact all-zero or all-one bit mask
Value constantWord32(uint32_t);
// No arbitrary-word numeric Select. wordBlend(a,b,mask) is (mask & a) | (~mask & b).
```

Define add/subtract using bitwise primitives only: emit a fixed 32-stage ripple network. At bit j, extract `a_j=(a>>j)&1`, `b_j=(b>>j)&1` using constant logical shifts 0..31; `sum_j=a_j XOR b_j XOR carry`; `carry=(a_j AND b_j) OR (carry AND (a_j XOR b_j))`. Assemble with constant shifts and OR. Subtraction is `a + ~b + 1`. All intermediate bits are 0/1 and each shift is a constant in [0,31]; no signed overflow or shift-by-width occurs. Build `boolMask32` from a tested, exact predicate-to-mask lowering; it must not numerically select arbitrary words. Unsigned full-word comparison is lexicographic over bytes using only `equalByte` and `lessUnsignedByte`, combining predicates; never numerically compare arbitrary i32.

#### Dynamic shift network (the earlier fixed-shift contract was insufficient)

Runtime exponent-dependent shifts require a finite barrel network, not a host `if` or direct variable shift. Represent count as six predicate bits `c[5:0]`. Emit six static stages; stage k conditionally bit-blends the previous pair with a fixed-distance candidate selected by `c[k]`. For `{lo,hi}`:

- k=0..4, d=1,2,4,8,16. Left candidate: `{lo<<d, (hi<<d)|(lo>>(32-d))}`; right candidate: `{(lo>>d)|(hi<<(32-d)), hi>>d}`. Every shift is a compile-time constant 1..16 and logical over bits.
- k=5 is distance 32: swap `{lo,hi}`; emit no shift-by-32.
- Counts >=64 return zero; left-shift overflow is reported if any discarded bit is nonzero. Compute overflow from the pre-stage bits discarded at each selected stage using fixed masks and bitwise reductions. Conversion-specific counts are right `52-e` in 1..52 for `0<=e<52`, or left `e-52` in 0..11 for `52<=e<=63`; exponents beyond 1086 (`e>63`) are classified as overflow before selecting the shifted result. All value-dependent stage choices are graph predicate blends, not host branches.

This is an **IR recipe proposal**, not an assertion that the SDK preserves all its operations. In particular, predicate-to-mask lowering and predicate blends over word tensors must be independently qualified. The explicit CPU precision map has no i32-to-f32 entry and the plugin has bitwise reference ops, but integer arithmetic fusion is warned to change precision. Do not infer blanket i32 exactness from the map. Do not use arbitrary-i32 numeric operations to implement carries, comparisons, or selection.

### Mathematical conversion versus emitted graph

The following algorithm is the mathematical decision procedure only. Its `if`, subtraction, comparisons, clamp, and `u64` notation are not directly emit-ready IR and must not become host conditionals or f64/i64 OpenVINO arithmetic. A valid lowering decodes fields using fixed i32 bitwise ops; derives predicates for exponent and destination cases; uses the six-stage barrel network; implements carries/negation with the ripple bit network; compares magnitudes/limits bytewise; blends words bitwise; and yields an exact pair. Destination `DataType` is a compile-time selector; value-dependent decisions remain graph predicates. `u64` below means a pair of words, never native `uint64_t` or OpenVINO i64.

```text
f64_to_integer(raw = {lo, hi}, destination):
    require destination in {I8,U8,I16,U16,I32,U32,I64,U64}
    sign     = logicalShiftRight(hi, 31)             // exact one-bit predicate
    exponent = logicalShiftRight(hi, 20) AND 0x7ff
    fracHi   = hi AND 0x000fffff
    fracAny  = (fracHi != 0) OR (lo != 0)

    if exponent == 0x7ff:
        if fracAny: return 64-bit zero, destination  // NaN -> 0 (native contract)
        return saturate(sign, destination)           // signed +/-inf; unsigned -inf -> 0

    if exponent == 0:
        // Zero and every subnormal have magnitude < 1; truncation toward zero is 0.
        return 64-bit zero, destination

    e = exponent - 1023                            // unbiased exponent, in [-1022,1023]
    if e < 0: return 64-bit zero, destination       // normal magnitude < 1

    significand = { lo, fracHi OR 0x00100000 }       // 53 bits, hidden bit restored
    if e < 52:
        magnitude = shrU64(significand, 52 - e)      // 1..52; discarded fraction truncates
        overflow = false
    else if e <= 63:
        magnitude, overflow = shlU64(significand, e - 52) // 0..11, checked high bits
    else:
        magnitude = arbitrary; overflow = true       // |x| >= 2^64

    if destination unsigned:
        if sign: return 0, destination               // includes -0; its magnitude is zero
        limit = 2^width(destination) - 1
        if overflow OR magnitude > limit: return max(destination), destination
        return zeroExtendTo64(magnitude, destination)

    // Signed destination: negative magnitude may equal 2^(width-1), positive may not.
    if sign:
        limit = 2^(width(destination)-1)
        if overflow OR magnitude > limit: return min(destination), destination
        return signExtendFromWidth(negU64(magnitude), width(destination)), destination
    else:
        limit = 2^(width(destination)-1) - 1
        if overflow OR magnitude > limit: return max(destination), destination
        return zeroExtendTo64(magnitude, destination)
```

The sign path deliberately negates only after truncating the magnitude. Thus `-0.75` becomes zero; negative unsigned values clamp to zero; negative signed saturation is exact. The zero/subnormal fast path covers both signs of zero. For exponent `0x7ff`, a nonzero fraction distinguishes NaN from infinity using only input bits.

#### Word helper definitions and UB/shift guards

- `shrU64({lo,hi}, n)`: for `n==0`, unchanged; for `0<n<32`, `{(lo>>n)|(hi<<(32-n)), hi>>n}`; for `n==32`, `{hi,0}`; for `32<n<64`, `{hi>>(n-32),0}`; for `n>=64`, `{0,0}`. This function receives unsigned bit-pattern operations, not signed right shift. No expression shifts by 32.
- `shlU64({lo,hi}, n)`: for `n==0`, unchanged; for `0<n<32`, `{lo<<n, (hi<<n)|(lo>>(32-n))}` and set overflow if `hi>>(32-n)` is nonzero; for `n==32`, `{0,lo}` and overflow if `hi!=0`; for `32<n<64`, `{0,lo<<(n-32)}` and overflow if `hi!=0` or `lo>>(64-n)` is nonzero; for `n>=64`, overflow iff input is nonzero and result is zero. The converter invokes it only with 0..11, but the helper must remain total and safe.
- `cmpU64(a,b)`: compare high words unsigned first, then low words unsigned. Do **not** compare an arbitrary word as a signed value or through f32. If only exact byte comparisons are available, compare bytes high-to-low; each byte is 0..255, so numeric compare is exact.
- `addU64` / `negU64`: these are mathematical pair operations only; emitted operations must use the fixed bitwise ripple network above, with carry from low to high and two's-complement complement-plus-one. They are not native `uint64_t`/i64 arithmetic. For widths below 64, retain only the low n bits; explicitly sign-extend signed results. No arbitrary i32 arithmetic, signed overflow, shift-by-width, or unguarded shift count is permitted.
- Limits are constructed from word constants and guarded shifts, not `1ULL << width` in a backend expression. For width 64: unsigned max `{0xffffffff,0xffffffff}`, signed positive max `{0xffffffff,0x7fffffff}`, negative magnitude limit `{0,0x80000000}`. For width `n<64`, mask the low `n` result bits and sign-extend only for signed logical output. Avoid `1 << 32` and signed shifts.

### Decision table

| Source class / condition | Signed destination | Unsigned destination |
|---|---|---|
| NaN (exponent all ones, fraction nonzero) | 0 | 0 |
| +infinity | max | max |
| -infinity | min | 0 |
| +0 / -0 | 0 | 0 |
| subnormal or normal `|x|<1` | 0 after truncation | 0 after truncation |
| finite positive within range | truncate toward zero | truncate toward zero |
| finite negative within signed range | negate truncated magnitude | 0 |
| finite beyond destination range | clamp to min/max | clamp to 0/max |
| exact signed negative endpoint `-2^(n-1)` | exact min | 0 |
| positive `2^(n-1)` for signed / `2^n` unsigned | max | max |

The shared `SaturatingIntBounds`/`saturatingConversionPlan` remains the rule authority. The bit algorithm must be cross-checked against those bounds for all eight destinations; it must not introduce a second, divergent conversion rule.

## OpenVINO physical wire and representation changes (proposed)

Generalize the existing BAND_MASK-only **transport mechanism**, not the BAND_MASK math or admission rule. Suggested private transport enum/metadata: `NONE`, `RAW_F64_WORD32_PAIR`, `INTEGER_WORD32_PAIR`. Replace/extend band-only bookkeeping only where necessary; retain the old BAND_MASK behavior unchanged.

1. **Input binding:** When a registered shared conversion requests raw DOUBLE bits, bind its original `NDArray` as an OpenVINO `i32` parameter with physical shape `physicalLogicalShape + [2]`. The appended axis is the low/high 32-bit word pair and is not a logical tensor axis. No f64 Parameter, `Convert(f64,f32)`, or numeric cast may intervene. For arbitrary C/F order, stepped views, and non-contiguous arrays, first use the existing physical packing/permutation contract (`ovPhysicalOrder` / `ovCopyPhysical`) to produce dense logical elements, then append/split words; keep the pair axis last and identity-mapped in the physical permutation. Track logical dtype/rank/shape separately from the carrier shape.
2. **Host byte transport:** Require IEEE-754 binary64 (`sizeof(double)==8`, `numeric_limits<double>::is_iec559`) at the transport boundary. For each packed element, `memcpy` its bytes into a local `uint64_t` object (no aliasing cast), split numerically into `lo = bits & 0xffffffff` and `hi = bits >> 32`, then copy each word's object representation into the i32 carrier. This defines low/high by significance and is independent of host byte order when host `double`/`uint64_t` use the host's native representation. Do not reinterpret source values through float. For output, reconstruct bits from the words and materialize the requested integer type with bounded, exact host-side integer handling; use physical copy-back for views/order. Document/verify the host representation assumption instead of silently assuming byte order.
3. **Conversion and reshape:** Mark carrier-bearing values with logical `DataType` and logical shape. The KernelSpec converter consumes the pair, returns an integer pair plus logical destination type. Reshape changes only logical dimensions; it must retain the final pair axis and the carrier marker. Never feed the physical `[... ,2]` shape to the ordinary logical reshape as though `2` were a data dimension. When a carrier crosses an island boundary, stage/materialize/rebind it using the same explicit carrier metadata and exact byte/value handling.
4. **Result binding:** Any i64/u64 result must remain two i32 words inside OpenVINO. For uniform implementation of the shared converter, keep all integer results as pairs until a boundary can materialize their declared narrow or wide destination exactly. Never use `NDArray::assign` across mismatched floating/integer dtypes for raw words. Result `ov::Tensor` shapes, `outputSlotMap`, physical-order data and cache records must carry the logical shape/type in addition to the physical pair shape.
5. **Cache and identity:** Include carrier kind/version, logical source/result dtype, logical rank/shape mapping, and appended-pair-axis convention in the graph/topology hash and compiled artifact identity. Runtime input/output carrier flags must participate in request binding and the existing input/output slot mapping. A cached ordinary f32 or non-carrier island must never be reused for a carrier graph solely because logical slot identity/shape matches. Cache values remain data, not part of the topology key. Preserve all existing SDK patch identity, contraction markers, and cache state; do not clear cache as part of development.
6. **SDK preservation prerequisite:** The inspected CPU precision map explicitly narrows i64/u64 to i32 and f64 to f32, with no i32-to-f32 mapping. The CPU plugin has a typed integer bitwise reference path, but its source warns integer arithmetic fusion may change I32 to FP32. Identify every marker and transform boundary used by the pair graph; prove bitwise ops and predicate-to-mask/blend lowering remain exact; inspect compiled parameter/result types and raw word results. The `StorageBitcastOp` diagnostic showed `source=f32,target=i64`; the exact responsible transform remains unproven. Do not assert the pair graph is preserved or qualified until verified against the patched SDK and runtime. The SDK must never receive an unpreserved f64/i64/u64 numeric value.

OpenVINO's role is limited to physical binding, reshape/layout-aware transport, and adapter primitives. The conversion decision procedure and all destination-width semantics belong to the shared KernelSpec composition. Any reusable CUDA/Vulkan or other lane implementation should consume the same shared recipe and provide its own verified exact word primitives/transport; do not add an OpenVINO-only catalog row, op, or alternative math definition.

## Implementation file map and patch skeleton

This is a proposed patch plan, not a claim that existing APIs already support word carriers.

1. `libnd4j/include/graph/kernelspec/ConversionCompositions.h` — add the new pair/result types, documented primitive contract, shift/carry/compare helper templates, and `composeSaturatingF64BitsToInteger`. Derive destination limits from existing `SaturatingIntBounds`/`saturatingConversionPlan`; add a clear rule/type check. Keep existing float-based composition for lanes whose f64 arithmetic is actually precise.
2. `libnd4j/include/graph/kernelspec/impl/ConversionCompositions.cpp` — only if the central plan needs a new shared plan/type helper; preserve the current bounds as the source of truth. Prefer no duplicated bound table.
3. `libnd4j/include/graph/cpu/OpenVinoKernelExprLane.cpp` — implement only the Word32ConversionLane adapter and route DOUBLE-to-integer `tokenNarrow`/`exactFloatToInt` through the shared word composition when its input is a marked carrier. Preserve logical result type and carrier through cast/reshape; do not change general `laneSelect` or its storage semantics.
4. `libnd4j/include/graph/cpu/OpenVinoGraphBackend.h` and `.cpp` — generalize the BAND_MASK-only exact wide storage binding/staging metadata and helpers for DOUBLE input bits and integer pair output, including view/order handling, logical-vs-physical shape, slot mappings, and cache identity. Keep BAND_MASK as an existing independent client of the transport.
5. Tests only after source design approval: add shared KernelSpec conversion coverage and OpenVINO compiled-origin cast/reshape coverage in `platform-tests/`; no Java changes are part of this design artifact.

Before implementation, inspect `KernelExprEmitter.h` and each lane's current `tokenNarrow`/conversion registration so the shared cast remains KernelSpec-derived and routing is based on conversion semantics/carrier metadata, not an OpenVINO-only op definition. The central conversion API is new; do not assume the existing `ConversionLane` can transport a two-value word pair without an explicit extension.

## Proof obligations before calling the design implemented

- **Primitive exactness:** Demonstrate raw i32 word operations and selects survive the exact installed OpenVINO transforms, or use the byte-lane adapter with proven exact 0..255 operations. Confirm no arbitrary 32-bit word is converted to f32 and back. Confirm `StorageExact` marker propagation through clone, reshape, and compilation if relied upon.
- **Math proof / independent oracle:** In `platform-tests`, compare all eight destination types to an independent Java reference. For finite `double x`, use `new BigDecimal(x).toBigInteger()` (the exact binary64 value); do **not** use `BigDecimal.valueOf(x)`, which round-trips through a shortest decimal representation. Clamp the `BigInteger` to exact per-type min/max; handle NaN as zero and ±infinity explicitly. For UINT64, compare the exact 64-bit result as raw bytes/word pairs or unsigned decimal `BigInteger`, never a signed `long` comparison.
- **Required values:** positive/negative zero; positive/negative subnormals; `Math.nextDown(1.0)`, ±1, fractional values around zero and integer boundaries; NaN with positive/negative payloads; ±infinity; each destination's exact min/max and adjacent representable doubles; `2^24` and `Math.nextUp(2^24)` (= `2^24+2`; separately test exact `2^24+1`, which is representable); `2^53`, `Math.nextDown(2^53)`, `Math.nextUp(2^53)` (which is `2^53+2`—`2^53+1` is not representable); `-2^63`, `Math.nextDown(2^63)`, `2^63`, `Math.nextUp(2^63)`; and `Math.nextDown(2^64)`, `2^64`, `Math.nextUp(2^64)`. Explicitly note that `2^53+1` is not a binary64 input; do not claim to test it as one.
- **Carrier/layout:** compile and execute an actual OpenVINO-origin cast followed by reshape; validate C- and F-order inputs, non-contiguous/stepped views, empty/scalar cases where supported, dynamic-plan shape identity, island boundary materialization/rebinding, and raw byte equality. Test that carrier pair axes never leak into logical output shapes.
- **Backend breadth:** run the shared math tests on supported native CPU, CUDA, and Vulkan implementations. Backend adapters may differ; conversion math and test expectations must not. Preserve normal backend selection in tests (`-Dbackend.artifactId=...` as appropriate) and the project's full DSP regression gate when integrating.

## ADR and validation scope

Update **ADR-0154** to specify the exact word-pair DOUBLE-to-integer composition, its NaN/Inf/truncation/saturation contract, and adapter primitive obligations. Update **ADR-0141** to record that OpenVINO transports unsupported wide storage as an exact logical-shape-plus-word-axis carrier and that compiler precision rewrites must preserve the marked carrier. Keep the ADR updates synchronized with implementation and test evidence; this plan does not edit them.

No source, Java, test, build, or SDK files are changed by this artifact. No build/test/syntax validation has been run, and this design is not evidence that the backend currently supports exact word-pair execution.
