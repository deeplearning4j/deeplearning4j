#!/usr/bin/env python3
"""KernelSpec single-source ratchet.

Op math is declared once, in graph/kernelspec (KernelSpec rows, ExprGraph
bodies, the shared KernelExprMath compositions and the *Templates.h
algorithms). A backend lane only maps ExprOp primitives and lowers the shared
contracts. This audit counts, per backend lane file, the shapes that mean a
lane is carrying its own copy of the math or its own op table:

  opname     op-name string dispatch (==, strcmp, compare, find, `{"op", ...}`
             table keys) on a catalog op name -- ADR-0141 bans op-name admission
  const      float literals with >= 6 significant digits (series/polynomial
             coefficients) that are not powers of two, and constants computed
             in place of a literal (std::acos(-1), M_PI, M_SQRT2 ...)
  dupconst   a float literal with >= 4 significant digits, or a computed
             constant, whose value graph/kernelspec also holds -- as a literal
             or through a float macro a kernelspec file names (SELU_LAMBDA):
             the same coefficient written twice is the same math written twice
  composite  composite-math identifiers (digamma, lgamma, erf, gelu, softplus ...)
  recipe     `case <...>Recipe::<NAME>:` arms -- hand recipes keyed by op kind
  sidetable  an ExprLaneTable sealed under an ad-hoc name instead of the
             backend's kernelspec::kEngine* identity: a second primitive table
             for the same backend (a per-program copy of exp/compare/round ...)
  transcribe a lane-local function definition named for a shared KernelExprMath
             composition (emitSdAsinh beside composeAsinh): the lane re-derives
             a body it should expand with lane.compose(ExprOp::...). The keys
             come from the graph/kernelspec compose* names and the row
             <name>Equation helpers (seluDerivativeEquation polices a lane
             emitSeluDerivative), so a new shared composition or equation is
             policed without editing this file
  lanegate   a lane restating the shared row admission (the tArg-bound input
             rejection/count kernelspec applies before a body is checked): every
             lane admits a row through the one kernelspec structural gate and
             keeps only its own expression table
  compositeoutcome  (ADR-0141) a lane's ExprLaneTable declaring a
             `.reject(ExprOp::X, reason)` or `.supply(ExprOp::X)` OUTCOME for
             an op X that already has a shared composition (a case in
             KernelExprMath.cpp's exprComposition()/exprIntegralComposition()
             switches -- kernelspec_math_registry(), the same parse
             inlinecompose below reuses). A lane's ExprLaneTable is supposed
             to declare PRIMITIVES only: compose(X) hands X's legality to the
             central walk, which composes X and, if the expansion bottoms out
             in primitives this lane maps or supplies, returns the native-
             region supply sentinel automatically (ExprLaneTable::legality /
             composedBody, KernelExprEmitter.h) -- no per-lane opinion is
             needed. `.reject(X, ...)` or `.supply(X)` instead hand-declares
             that outcome a second time, next to the one shared derivation,
             for a composite op whose own math a lane has no business
             re-approving or re-running natively. `.map(X, ...)` is a
             per-node statement, never a whole-op outcome, and is not
             counted. Exempt: an explicit `.reject(ExprOp::X, ...)` inside a
             table that calls `delegatingVendorOps()` in the same table
             definition (ADR-0184: a vendor op list states what the vendor
             does not implement, composite ops included, since seal() would
             derive COMPOSE for them and a delegation lane never composes;
             KernelExprEmitter.h's seal() accepts exactly that answer).
             `.supply(...)` and the X-macro entry form stay counted, and so
             does a reject() in a lowering table. Exempt: ROTL/ROTR, the only two ExprOp values
             KernelExprEmitter.h's expandedBeforeWalk auto-expands before any
             walk regardless of what a lane declares (seal()'s own comment:
             "a lane that maps the ops it composes into states nothing for
             it") -- a lane assigns them nothing to satisfy seal(), so
             `.supply(ROTL/ROTR)` only layers an optional native-rotate path
             on top of a legality outcome that was never hand-declarable,
             unlike every other composed op this metric counts.
  inlinecompose  (graph/kernelspec composition files only, not a lane) a
             compose* function reaching another primitive's math by calling
             that primitive's own internal core or full compose* realization
             directly (expCore, composeExpCodyWaite, composeLgammaCore, ...)
             instead of that primitive's own ExprOp token
             (g.unary(ExprOp::X, ...), the pattern composeAsin/composeAcos/
             composeRemainderFloat already use for ATAN/FMOD) -- ADR-0141:
             this inlines one primitive's fixed polynomial into a different
             primitive's body, so a lane with its own accurate libm/libdevice
             realization of the first primitive never actually runs for it.
             Legitimate: a primitive's own composition reaching its own
             internal core (composeExpCodyWaite -> expCore), and a function
             KernelExprMath.h declares for cross-TU use by a lane without
             this primitive (composeExpWithTailAndScale, called directly by
             the Vulkan scalar lane per its own doc comment).
  enginegate (graph/kernelspec/** and graph/impl/NativeSlotRegion*/
             NativeDynamicShapePlan* only, not a lane) shared kernelspec/
             dispatch code deciding a CAPABILITY by comparing an engine's
             NAME (strcmp/== against kEngine* or a literal engine string)
             instead of reading that capability off the lane's own
             LaneTableTraits registration (KernelTemplates.h) -- the third
             shape of a lane's identity leaking into shared code, alongside
             sidetable (a second table sealed under an ad-hoc name) and
             lanegate (restating the row admission gate): this is a runtime
             capability DECISION keyed on engine identity. Legitimate:
             lane-table registration/lookup itself, and a per-engine
             registry of static sample/report data (DeviceProfile.cpp's
             canonicalProfiles(), hand-verified: it answers "what does a
             sample of this engine look like" for offline coverage, never a
             kernelspec admission/emission decision).
  foldorder  (ops/declarable/helpers/cpu/** only, not a lane) a KernelSpec
             row that declares a NAMED fused-kernel reduceBlock
             (rmsNormRowBlock/layerNormRowBlock/softmaxRowBlock --
             ReduceBlock.cpp) states its native CPU helper IS that dedicated
             per-row kernel, so the helper must fold its row loop through
             kernelspec::resolveReduceBlock (RowBlockFold.h), the same tree
             every compiled lane resolves that row's block through, instead
             of its own, possibly-diverging thread/chunk association. A row
             whose .normAuthored(...) is set is tracked separately
             (foldorder_open, never a pass/fail ratchet entry):
             KernelTemplates.h's nativeCpuNormOrder returns early for any
             normAuthored row by design, because that row's native math
             composes the generic NDArray::reduceAlongDimension engine
             directly and there is not yet a dedicated per-row kernel to
             migrate onto the tree (currently softmax_bp/rms_norm_bp/
             log_softmax_bp -- a known open item, fused kernels, not a
             fold-association bug).
  rawcast    (native kernel templates only: math/**, loops/**, ops/ops.h,
             ops/declarable/helpers/**, not a lane) a raw static_cast from a
             floating value to an integer (ADR-0165 Decision 3). C++ leaves
             NaN/+-inf/out-of-range float->int undefined (x86 answers INT_MIN,
             CUDA saturates), so every such narrowing goes through sd::sd_cast
             (types/saturating_cast.h), the one ConversionRule authority.
             Counted: a cast to a concrete integer type whose operand holds a
             floating source (a float/double/half/bfloat16 cast, a float
             literal, a libm/rounding call), and a cast to a template
             parameter (T, X, Y, Z, OutT ...) whose operand was explicitly
             computed in float/double -- the platformmath.h fallback shape
             static_cast<T>(expf(static_cast<float>(v))), which narrows for an
             integer T. A cast to a parameter with no float operand inside is
             not counted; the CONVERSION_RULE conformance block covers those
             at run time.

Modes:
  summary              per-lane totals and the worst files
  detail <LANE> [sub]  per-file evidence (line numbers) for one lane
  check                fail (exit 1) if any (file, metric) grew past the baseline
                       or a new file appeared with hits; print what shrank
  update               rewrite the baseline; refused while anything grew
  update --metric-definition-changed
                       rewrite the baseline after a change to this file widened
                       a metric; lists every pair that grew so the new hits are
                       reviewed rather than absorbed silently

The baseline only ever moves down. A lane that needs a new primitive adds an
ExprOp mapping, not a literal, a name, or a recipe arm.
"""
import collections
import json
import math
import os
import re
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ROOT = os.path.join(REPO, 'libnd4j', 'include')
KS_DIR = os.path.join(ROOT, 'graph', 'kernelspec')
BASELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kernelspec_single_source_baseline.json')
SRC_EXT = ('.h', '.hpp', '.cpp', '.cu', '.cuh', '.mm', '.inc')
METRICS = ('opname', 'const', 'dupconst', 'composite', 'recipe', 'sidetable', 'transcribe', 'lanegate',
           'compositeoutcome', 'inlinecompose', 'enginegate', 'foldorder', 'rawcast')
# Tracked, never gates check()/update(): a known-open item (see foldorder's
# doc above), reported alongside the ratchet totals so it is visible but
# cannot block a baseline write or report a regression on its own.
OPEN_METRICS = ('foldorder_open',)
ALL_METRICS = METRICS + OPEN_METRICS

LANE_RULES = [
    ('VULKAN', re.compile(r'(^|/)vulkan/|Vulkan', re.I)),
    ('TRITON', re.compile(r'Triton')),
    ('JIT', re.compile(r'Jit|Nvrtc|Ptx|NVRTC|PTX')),
    ('OPENVINO', re.compile(r'OpenVino|openvino', re.I)),
    ('ONEDNN', re.compile(r'OneDnn|onednn|Dnnl', re.I)),
    ('MLX', re.compile(r'Mlx|(^|/)mlx/', re.I)),
    ('CPU_MLIR', re.compile(r'CpuIR|CpuMlir|Mlir|CpuKernelExpr|(^|/)mlir/', re.I)),
    ('TPU', re.compile(r'Pjrt|Tpu|StableHlo', re.I)),
    ('HEXAGON', re.compile(r'Hexagon', re.I)),
    ('ACL_NNAPI', re.compile(r'Nnapi|AclGraph|AclKernelExpr|AclLaneMetadata|ArmCompute|armcompute', re.I)),
    ('SPIRV', re.compile(r'(^|/)Spirv(ExprLane|SimtLane|SimtPrimitives|NumericPrimitives)\.h$')),
]
# graph/kernelspec is the single source and is skipped by the lane walk, but a
# lane's own implementation can live there too (the SPIR-V lane shared by
# Vulkan and Level Zero, the ACL/NNAPI metadata lanes). Those files are lanes:
# moving lane code into graph/kernelspec must not take it out of the count.
KERNELSPEC_LANE_FILE = re.compile(
    r'^graph/kernelspec/(Spirv(ExprLane|SimtLane|SimtPrimitives|NumericPrimitives)|AclLaneMetadata|'
    r'NnapiLaneMetadata)\.h$')
# The vendor-library platform helpers (eager overrides) and the native CPU/CUDA
# floor kernels hold op math too, but are not in the baseline yet: `--wide`
# adds them to summary/detail/check so their copies are measured before the
# ratchet takes them in with `update --metric-definition-changed`.
WIDE_LANE_RULES = [
    ('MKLDNN', re.compile(r'^ops/declarable/platform/mkldnn/')),
    ('CUDNN', re.compile(r'^ops/declarable/platform/cudnn/')),
    ('MIOPEN', re.compile(r'^ops/declarable/platform/miopen/')),
    ('ACCELERATE', re.compile(r'^ops/declarable/platform/accelerate/')),
    ('MPS', re.compile(r'^ops/declarable/platform/mps/')),
    ('PJRT', re.compile(r'^ops/declarable/platform/pjrt/')),
    ('NATIVE', re.compile(r'^(ops/|loops/|math/|helpers/)')),
]
WIDE = '--wide' in sys.argv

# Files whose string tables name runtime symbols (libm entry points the JIT
# links against), not framework ops.
OPNAME_EXEMPT = {
    'graph/cpu/MlirParallelRuntime.cpp',
}

COMPOSITE = re.compile(
    r'\b(digamma|lgamma|polygamma|zeta|erfc?|erfinv|gelu|softplus|softsign|mish|swish|'
    r'selu|elu|hardsigmoid|hard_sigmoid|log_sigmoid|logsigmoid|lanczos|stirling|'
    r'betainc|igammac?|bessel)\b', re.I)
FLOAT_LIT = re.compile(r'(?<![\w.])([0-9]*\.[0-9]+(?:[eE][-+]?[0-9]+)?|[0-9]+\.[0-9]*[eE][-+]?[0-9]+)[fFlL]?(?![\w.])')
# `#define SELU_LAMBDA 1.05...`: a kernelspec file naming the macro holds the
# value as surely as one spelling its digits.
FLOAT_MACRO = re.compile(
    r'^[ \t]*#[ \t]*define[ \t]+([A-Z_][A-Z0-9_]*)[ \t]+\(?[ \t]*'
    r'([0-9]*\.[0-9]+(?:[eE][-+]?[0-9]+)?|[0-9]+\.[0-9]*(?:[eE][-+]?[0-9]+)?)[fFlL]?[ \t]*\)?[ \t]*$', re.M)
IDENT = re.compile(r'\b[A-Z_][A-Z0-9_]*\b')
# A constant computed in place of its literal (std::sqrt(2.0 / std::acos(-1.0))
# for sqrt(2/pi)) is the same coefficient without the digits a literal scan sees.
COMPUTED_CONST = re.compile(
    r'\b(?:std::)?(acos)\s*\(\s*-\s*1(?:\.0*)?[fFlL]?\s*\)|'
    r'\bM_(PI_2|PI_4|PI|1_PI|2_PI|2_SQRTPI|SQRT2|SQRT1_2|LOG2E|LOG10E|LN2|LN10|E)\b|'
    r'\bstd::numbers::(\w+?)(?:_v\b|\b)')
COMPUTED_VALUES = {
    'acos': math.pi, 'PI': math.pi, 'PI_2': math.pi / 2, 'PI_4': math.pi / 4, '1_PI': 1 / math.pi,
    '2_PI': 2 / math.pi, '2_SQRTPI': 2 / math.sqrt(math.pi), 'SQRT2': math.sqrt(2), 'SQRT1_2': math.sqrt(0.5),
    'LOG2E': math.log2(math.e), 'LOG10E': math.log10(math.e), 'LN2': math.log(2), 'LN10': math.log(10),
    'E': math.e, 'pi': math.pi, 'e': math.e, 'ln2': math.log(2), 'ln10': math.log(10), 'sqrt2': math.sqrt(2),
    'sqrt3': math.sqrt(3), 'inv_pi': 1 / math.pi, 'inv_sqrtpi': 1 / math.sqrt(math.pi),
    'inv_sqrt3': 1 / math.sqrt(3), 'log2e': math.log2(math.e), 'log10e': math.log10(math.e),
}
# A lane function whose body only forwards to one of the lane's OWN named
# wrapper methods that in turn calls compose*/conversionRuleOf -- verified by
# hand per entry, not a general ".convert(" exemption (a hand-rolled, non-
# delegating same-named method elsewhere must still be caught). Right now:
# StableHloKernelExprEmitter.cpp's StableHloLane::convert() is a one-line
# forward to StableHloLane::convertShaped(), whose own body switches on
# conversionRuleOf(from, to) and calls composeSaturatingFloatToInt/
# composeNarrowFloat/composeIntegerToFloat directly -- so stableHloNarrow's
# (and any sibling's) `lane.convert(...)` already reaches the central
# composition one level of indirection down that CONSUMES_SHARED's direct
# compose*/kspec* match does not see.
TRANSCRIBE_FORWARDER_EXEMPT = {
    'graph/tpu/StableHloKernelExprEmitter.cpp': {'stableHloNarrow', 'stableHloWiden'},
    # TritonKernelExprLane.cpp's kexprStorageRound/tokenNarrow call only
    # castTo(...) (TritonIRBuilder_internal.h), which itself properly
    # delegates the real narrowing/rounding math to the central kspec*
    # family (kspecNarrowsThroughOddFloat/kspecF64ToF32RoundedToOdd/
    # kspecIntegerToF32RoundedToOdd/kspecTruncFDeviceNan, all genuine
    # graph/kernelspec/MlirNarrowing.h code) -- same one-level-of-indirection
    # forwarding gap as StableHLO's lane.convert() above, verified by reading
    # castTo's full body. toFloat@883 in this same file was a separate, real
    # small duplicate (a second hand-rolled UIToFPOp/SIToFPOp choice for the
    # plain INTEGER_TO_FLOAT case) -- migrated onto composeIntegerToFloat
    # directly rather than exempted, so it needs no entry here.
    'graph/gpu/TritonKernelExprLane.cpp': {'kexprStorageRound', 'tokenNarrow'},
    # OpenVinoKernelExprLane.cpp's tokenNarrow/tokenWiden/realOf route through
    # this file's own OpenVinoRealConversionLane (~line 2271), whose
    # narrowRealDeviceNan/exactFloatToInt already call composeNarrowFloat/
    # composeSaturatingFloatToInt -- a real ConversionLane adapter, not a
    # hand-rolled copy (confirmed by reading it; its own kexprStorageRound
    # sibling was the one real gap here and is migrated, not exempted).
    'graph/cpu/OpenVinoKernelExprLane.cpp': {'tokenNarrow'},
    # MlxKernelExprLane.cpp's tokenNarrow forwards to this file's own
    # convertTo (~line 1119), which switches on conversionRuleOf and calls
    # composeSaturatingFloatToInt/composeNarrowFloat/composeIntegerToFloat
    # directly over MlxConversionLane -- the same one-level-of-indirection
    # forwarding gap as Triton's/OpenVINO's tokenNarrow above, verified by
    # reading convertTo's full body. kexprStorageRound@744 in this same file
    # was the one real gap (two bare mx::astype calls instead of this same
    # convertTo dispatcher) -- migrated onto convertTo directly (ADR-0141
    # single-source audit) rather than exempted, so it needs no
    # entry here.
    'graph/cpu/MlxKernelExprLane.cpp': {'tokenNarrow'},
}
# Lane-local dispatch/plumbing confirmed (by reading the body) to contain no
# conversion math of its own, where the match comes from a specific,
# meaningful key (not a PRIMITIVE_HEADS generic head) that happens to also
# name something unrelated in that one function:
#  - jitAppendIeeeCompileOptions: pushes NVRTC/NVCC compiler-flag strings
#    (--ftz=false, --prec-div=true, ...) into an options vector -- "Ieee" in
#    the name, zero IEEE bit-pattern math (unlike composeIeeeCompareBits,
#    whose "ieee" key this is).
#  - narrowReg: packages a TensorOp::NARROW request and dispatches through
#    simtInner().scalarToken(...); whichever concrete lane that resolves to
#    owns the actual narrowing math (already verified separately for NVRTC/
#    PTX/Triton), this is pure token-building plumbing one layer up.
#  - isOvNarrowFloatType: `return type == DataType::HALF || type == DataType::BFLOAT16;`
#    -- a type predicate asking whether a value's storage format needs the
#    narrow path at all, not the narrowing itself.
#  - OneDnnGraphKernelExprLane.cpp's tokenNarrow: covers(TensorOp::NARROW,
#    {FLOAT32, BOOL}) is this lane's whole admitted target set, the BOOL
#    case is declined explicitly (no exact composition: TypeCast cannot
#    reach a boolean destination and GreaterEqual-based CMP_NE is not
#    NaN-exact), and the identity check above both catches the remaining
#    FLOAT32 target directly -- every value this lane ever narrows is
#    already FLOAT32 by the time a NARROW token fires (WIDEN converts every
#    real input to lane.compute == FLOAT32 first). The function holds no
#    narrowing math of its own anymore: it asserts the remaining case is
#    unreachable rather than reproducing composeNarrowFloat's FLOAT_NARROW
#    rule (ConversionCompositions.h) by hand, and could not call that
#    composition correctly here even to assert with it -- the dead branch's
#    direction is not even guaranteed to be a narrowing (FLOAT32 ->
#    narrower), since a target of FLOAT32 reached with x not already
#    FLOAT32 is a FLOAT_WIDEN pair, which composeNarrowFloat's own
#    conversionRuleOf guard rejects as the wrong rule. kexprStorageRound
#    just above it states the identical gap (no NotEqual op::kind, no exact
#    compare/select primitive to build composeNarrowFloat's canonical-NaN-
#    pin adapter from) for STORAGE_ROUND's narrowing case and is admission-
#    declined (admitOneDnnStorageRound), not exempted here, for the same
#    reason.
TRANSCRIBE_DISPATCH_PLUMBING_EXEMPT = {
    'graph/gpu/JitGraphBackendCommon.cu': {'jitAppendIeeeCompileOptions'},
    'graph/gpu/JitSimtLane.h': {'narrowReg'},
    'graph/cpu/OpenVinoGraphBackend.cpp': {'isOvNarrowFloatType'},
    # OneDnnGraphKernelExprLane.cpp, beyond tokenNarrow (each body read):
    #  - select: one of the wholeSpace lane's per-element Index stubs; it only
    #    THROW_EXCEPTIONs, because this lane does no per-element index math.
    #  - emitOrderedSelect: appends a native Maximum/Minimum op for a central
    #    kernelspec::OrderedPick and records it for FusionHazards. It is named
    #    for the select-compare idiom it folds; it emits no Select.
    #  - oneDnnTypeCastNarrowLosesSignZeroOrDenormal: a vendor-conformance
    #    probe that runs a 1-op TypeCast over raw IEEE bits against libdnnl.a.
    #    It measures the vendor; it is not composeNarrowFloat's rule.
    #  - kexprStorageRound: identity when storage == compute, otherwise a
    #    THROW (narrowing is declined at admission).
    #  - admitOneDnnStorageRound: builds the admission decline string from the
    #    probe's measured verdict; no narrowing math.
    #  - oneDnnTypeCastNarrowFailureReason: returns the probe's own
    #    already-recorded reason string (one of the two file-scope strings
    #    the probe itself writes); no narrowing math of its own, same as
    #    admitOneDnnStorageRound just above.
    'graph/cpu/OneDnnGraphKernelExprLane.cpp': {
        'tokenNarrow', 'select', 'emitOrderedSelect', 'oneDnnTypeCastNarrowLosesSignZeroOrDenormal',
        'kexprStorageRound', 'admitOneDnnStorageRound', 'oneDnnTypeCastNarrowFailureReason'},
    # VulkanOpLowerings.cpp's ieee()/selectIeeeBits: "ieee" only in the name,
    # the composeIeeeCompareBits key's leading word. ieee() is a one-line
    # accessor returning IeeeOps, the float/int op-builder this file's own
    # emitLogF32/emitExpF32Core already pass as the Lane to
    # composeLogarithm<32>/composeExpWithTailAndScale (CONSUMES_SHARED's
    # compose*() match already proves those two consume the shared
    # composition; ieee() is their primitive supplier, not a second body of
    # IEEE compare/select math). selectIeeeBits is the SELECT-on-bits
    # primitive the ConversionLane contract's own select() primitive
    # documents (p ? a : b, bits preserved) -- not a comparison;
    # composeIeeeCompareBits (the "ieee" key's actual owner) uses only
    # bitcast/bitsConstant/constant/binary/compare/logical, never select
    # (ConversionCompositions.h's own doc comment on it), so selectIeeeBits
    # carries no part of that composition's algorithm. Confirmed by reading
    # both bodies after the single-source audit moved this file's
    # one real duplicate -- FloatBitOrder/emitFloatBitOrder's hand-rolled
    # sign-magnitude key, used only by emitNanPropagatingMinMax -- onto
    # composeIeeeCompareBits directly (emitNanPropagatingMinMax itself now
    # calls composeIeeeCompareBits + selectIeeeBits, so it is not exempted:
    # its only remaining body is the shared composition plus this lane's own
    # select primitive).
    'graph/vulkan/VulkanOpLowerings.cpp': {'ieee', 'selectIeeeBits'},
    # VulkanLaneMetadata.h's SpirvMetadataLane::valueFromIndex / indexFromValue:
    # "From" only in the name, the leading word composeFromFp8Bits contributes
    # as a bare head key. They are the admission tag domain's Value <-> Index
    # bridge (the relation SpirvSimtLane's mlir::Value register and index have,
    # mirrored on VulkanMetadataRegister): one aggregate wrap and one field
    # read with a scalar-width check, no conversion math -- confirmed by
    # reading both bodies.
    'graph/vulkan/VulkanLaneMetadata.h': {'valueFromIndex', 'indexFromValue'},
    # StableHloKernelExprEmitter.cpp's isFp8Format: "Fp8" only in the name,
    # the key composeFp8StorageRound contributes. It is `type == FLOAT8 ||
    # type == FLOAT8_E5M2`, the type predicate that sends a conversion to the
    # central byte-held FP8 compositions (convertShaped); it holds no rounding
    # or conversion math -- confirmed by reading the whole body.
    'graph/tpu/StableHloKernelExprEmitter.cpp': {'isFp8Format'},
    # fenceOpenVinoSlotFromNeighbors: "From" only in the name, the leading
    # word composeFromFp8Bits (ConversionCompositions.h) contributes as a
    # bare head key. This is an ov::Node graph walk that calls
    # ov::mark_snippets_fusion_boundary on every node reading one of a
    # slot's inputs or producing one of its outputs, so no Snippets Subgraph
    # spans two slots and exhausts shared registers (its own comment cites
    # the compile_model failure this closes). It holds no FP8-bits
    # conversion -- confirmed by reading the whole body -- and is not even a
    # lane ExprOp statement, just segment-chaining register-pressure
    # bookkeeping, OpenVINO's analog of TritonSegmentPlanner.cpp's
    # storageSpanOf/rangeStorageHazard above.
    'graph/cpu/OpenVinoKernelExprLane.cpp': {'fenceOpenVinoSlotFromNeighbors'},
}
# ExprOp::TRUTH's own lane-local realization, verified NOT to be a re-derived
# copy of composeTruth / composeTruthCompare, for two distinct, independently
# confirmed architectural reasons (not "it's just a primitive" -- that framing
# was tried and was wrong, see the detail re-run that still flagged these
# after the generic-head fix below):
#  - NvrtcKernelExprLane.h/PtxKernelExprLane.h/StableHloKernelExprEmitter.cpp:
#    KernelSpec.cpp's validateSignature permits a raw (declared-predicate)
#    operand exactly one consumer -- this TRUTH statement -- and forbids
#    rebuilding it as a real CMP_NE node (which calling composeTruth/
#    composeTruthCompare would do), so the central compositions are
#    structurally unreachable for this specific node, by design (confirmed by
#    reading each file's own ADR-0154 comment on this exact point).
#  - OpenVinoKernelExprLane.cpp/AclKernelExprLane.cpp/NnapiKernelExprLane.cpp:
#    all three `.reject(ExprOp::BITCAST, ...)`, so KernelExprEmitter.h's
#    detail::laneComparesOnBits is unconditionally false for them, so central
#    admission (floatEnvironmentNodeRejection) rejects any flush-sensitive
#    float TRUTH/CMP node before it ever reaches the lane's own kexprTruth --
#    confirmed by grepping the .reject(ExprOp::BITCAST, ...) call in each file
#    and tracing KernelExprEmitter.h's admission path. By the time kexprTruth
#    actually runs, the operand is already provably exact (raw integer/BOOL,
#    or float on a non-flushing device).
TRANSCRIBE_TRUTH_PRIMITIVE_EXEMPT = {
    'graph/gpu/NvrtcKernelExprLane.h': {'nvTruth', 'nvTruthStatement'},
    'graph/gpu/PtxKernelExprLane.h': {'ptxTruth', 'ptxTruthStatement'},
    'graph/tpu/StableHloKernelExprEmitter.cpp': {'emitTruth'},
    'graph/cpu/OpenVinoKernelExprLane.cpp': {'kexprTruth'},
    'graph/cpu/AclKernelExprLane.cpp': {'kexprTruth'},
    'graph/cpu/NnapiKernelExprLane.cpp': {'kexprTruth'},
}
# A lane's primitive supply: each function emits exactly one native
# instruction/op (or forwards to the central kernelspec helper) and is what
# the shared compositions call as their Lane primitive. A 1:1 primitive is the
# mapping this metric requires, not a re-derivation of shared math. Each body
# was read; a function that composes more than one op does not belong here.
#  - OneDnnGraphKernelExprLane.cpp: kexprSelect/tokenSelect append
#    dg::op::kind::Select; kexprRint appends Round (documented ties-to-even).
#  - PtxKernelExprLane.h: mapPosition returns the innermost position register;
#    positionRegister is one mov.s64; selectRegister forwards to ptxSelectTensor.
#  - NvrtcKernelExprLane.h: the same three, JitSimtLane.h's Lane primitives (it
#    calls simtInner().positionRegister / .selectRegister, so neither name is
#    this lane's to choose). mapPosition returns the innermost position
#    register (module->positions.back(), else __row); positionRegister is one
#    `long long __pos = ...` register assignment; selectRegister is one
#    `(c ? a : b)` conditional into a typed register. Each body was read: none
#    composes a second op.
#  - VulkanF64Math.cpp: ceil/select/fromBits/toInt/toFloat/toUnsignedFloat
#    each create one MLIR op (math.ceil, arith.select, arith.bitcast,
#    arith.fptosi, arith.sitofp, arith.uitofp) for the shared f64 templates.
#  - VulkanRowSchedule.h: vulkanRowCeilDiv returns kernelspec::ceilDiv.
#  - NvrtcKernelExprLane.h: nvFastExpApprox emits exactly one call, the
#    __expf hardware intrinsic (double compute falls back to the lane's own
#    exact exp(), never a second realization of FAST_EXP_APPROX).
#  - PtxKernelExprLane.h: ptxFastExpApprox emits `mul.f32`+`ex2.approx.f32`,
#    the two PTX instructions FAST_EXP_APPROX's own KernelExpr.h doc comment
#    names as nvcc's lowering of __expf -- not a second derivation, the
#    documented primitive itself (double compute forwards to the lane's own
#    exact EXP via ptxLibmCallOf, never re-derived).
#  - SpirvExprLane.h: emitFastExpApprox emits one math.Exp2Op over x*log2(e)
#    (f64 instead emits one math.ExpOp) -- GLSL.std.450 Exp2, the SPIR-V
#    hardware primitive FAST_EXP_APPROX's own doc comment names; the log2(e)
#    multiply is the primitive's documented shape, now kLog2EF64 (no second
#    constant), same as PTX above.
#  - TritonKernelExprLane.cpp: kexprFastExpApprox emits one
#    ExternElementwiseOp calling libdevice's __nv_fast_expf (NVIDIA, 32-bit
#    compute); every other case forwards to this SAME lane's own exact EXP
#    realization via emitLibdeviceMath(ExprOp::EXP, ...), the lane's own
#    primitive one level down, not a second FAST_EXP_APPROX derivation.
#  - FMA's native primitive (the explicit ExprOp::FMA node composeFmaTernary
#    expands only for a lane without one): SpirvExprLane.h's kexprFma builds one
#    math.FmaOp (GLSL.std.450 Fma); VulkanF64Math.cpp's MathEmitter::fma builds
#    the same one math.FmaOp for the shared f64 templates;
#    TritonReproducibleArithmetic.cpp's rnFma is the per-target one-instruction
#    form beside rnAdd / rnMul (NVIDIA: one libdevice __nv_fmaf_rn / __nv_fma_rn
#    call, CPU: one math.FmaOp). None computes a product and a sum itself.
#  - StableHloKernelExprEmitter.cpp: the three SELECT statements each emit exactly
#    one stablehlo.select (StableHloConversionLane::select, emitSelect for
#    ExprOp::SELECT, stableHloSelect for TensorOp::SELECT) and StableHloLane's
#    Index select is `condition ? a : b` over compile-time indices; none
#    composes a second op (bodies read).
#  - kernelspec::composeNanFirstPosition's lane policies (NanFirstPosition.h,
#    ADR-0191): MlxNanFirstPositionOps / OvNanFirstPositionOps supply the
#    primitives the shared composition calls. holdsNan only forwards to the
#    central kernelspec::reduceMonoidNanMaskApplies; MLX's isNan is one
#    mx::isnan; OpenVINO's free isNan is one NotEqual(x, x) and the policy's
#    isNan member only forwards to it. The composition itself (mask, pick,
#    first NaN, any NaN, where) lives only in the shared header (bodies read).
TRANSCRIBE_NATIVE_PRIMITIVE_EXEMPT = {
    'graph/cpu/MlxKernelExprLane.cpp': {'holdsNan', 'isNan'},
    'graph/cpu/OpenVinoKernelExprLane.cpp': {'holdsNan', 'isNan'},
    'graph/cpu/OneDnnGraphKernelExprLane.cpp': {'kexprSelect', 'tokenSelect', 'kexprRint'},
    'graph/gpu/NvrtcKernelExprLane.h': {'mapPosition', 'positionRegister', 'selectRegister', 'nvFastExpApprox'},
    'graph/gpu/PtxKernelExprLane.h': {'mapPosition', 'positionRegister', 'selectRegister', 'ptxFastExpApprox'},
    'graph/gpu/TritonKernelExprLane.cpp': {'kexprFastExpApprox'},
    'graph/gpu/TritonReproducibleArithmetic.cpp': {'rnFma'},
    'graph/kernelspec/SpirvExprLane.h': {'emitFastExpApprox', 'kexprFma'},
    'graph/tpu/StableHloKernelExprEmitter.cpp': {'select', 'emitSelect', 'stableHloSelect'},
    'graph/vulkan/VulkanF64Math.cpp': {'ceil', 'select', 'fromBits', 'toInt', 'toFloat', 'toUnsignedFloat', 'fma'},
    'graph/vulkan/VulkanRowSchedule.h': {'vulkanRowCeilDiv'},
}
RECIPE_ARM = re.compile(r'\bcase\s+(?:[\w]+::)*\w*Recipe::(\w+)\s*:')
# The structural admission steps graph/kernelspec owns; a lane calling them is
# carrying its own copy of the row gate.
LANE_GATE = re.compile(r'\b(kernelExprTArgInput(?:Rejection|Count))\s*\(')

# --- compositeoutcome -----------------------------------------------------
# .reject(ExprOp::X, reason) / .supply(ExprOp::X): a lane hand-declaring the
# legality/realization OUTCOME for an op whose composition the shared
# kernelspec_math_registry() (below) already tracks. `.map(X, ...)` is a
# per-node statement, never a whole-op outcome, and is excluded by
# construction -- this only matches the reject/supply method names.
COMPOSITEOUTCOME_DECL = re.compile(r'(?:\.|->)\s*(reject|supply)\s*\(\s*(?:\w+::)*ExprOp::([A-Z][A-Z0-9_]*)')
# for (ExprOp op : {ExprOp::A, ExprOp::B, ...}) lane.reject(op, ...): the same
# hand-declared outcome, batched over a literal op list instead of one call
# per op (StableHloKernelExprEmitter.cpp's FMOD/REMAINDER/ASIN/ACOS/ATAN
# reject loop). The backreference requires the loop body call the SAME loop
# variable the header just bound, so an unrelated `.map(op, ...)` loop (every
# other lane's CMP_*/logical/bitwise loop form) never matches.
COMPOSITEOUTCOME_LOOP = re.compile(
    r'for\s*\(\s*ExprOp\s+(\w+)\s*:\s*\{([^}]*)\}\s*\)\s*\{?\s*(?:lane\s*\.\s*)?(reject|supply)\s*\(\s*\1\b')
COMPOSITEOUTCOME_LOOP_OP = re.compile(r'ExprOp::([A-Z][A-Z0-9_]*)')
# SUPPLY(EXP) / REJECT(BOUNDED_LOOP, "...") inside a lane translation X-macro
# (TRANSLATION_MACRO below): the macro-spelled form of the same declaration.
COMPOSITEOUTCOME_MACRO_ENTRY = re.compile(r'\b(SUPPLY|REJECT)\s*\(\s*([A-Z][A-Z0-9_]*)\b')
# ROTL/ROTR are integral-only ops (exprOpIsIntegralOnly) whose OWN composition
# lives in exprIntegralComposition(), the one combination KernelExprEmitter.h's
# expandedBeforeWalk recognizes: seal()'s own comment says a lane assigns them
# NOTHING to pass admission ("a lane that maps the ops it composes into states
# nothing for it") -- they auto-expand before any walk regardless of any
# per-lane declaration, hand-verified against expandedBeforeWalk/seal().
# MUL_HI/POSITION_WORD/BIT_*/SHL/SHR are also integral-only but
# have no exprIntegralComposition() entry, so they do NOT get this exemption
# and still require a real per-lane map/compose/supply/reject choice like
# every other op this metric counts. A lane's `.supply(ROTL/ROTR)` therefore
# layers an optional native-rotate fast path on top of a legality outcome
# that was never hand-declarable in the first place -- not a restatement of
# something compose() could have derived, unlike LGAMMA/DIGAMMA/POLYGAMMA/
# IGAMMA/IGAMMAC/ERF/EXP/... which all require an actual per-lane choice.
#
# FMOD is exempted for the opposite reason: exprComposition(FMOD) is null --
# there is no FLOAT-side composition at all (only exprIntegralComposition's
# composeIntegralFmod, x - (x/y)*y) -- yet FMOD is not exprOpIsIntegralOnly
# (fmod is a real binary32/64 libm op), so expandedBeforeWalk never exempts
# it the way it does ROTL/ROTR and seal()'s exhaustiveness check still
# requires a genuine per-lane map/supply/reject choice for the FLOAT-compute
# realization. composeExprGraph's own per-node admission (KernelExprMath.cpp,
# `integral && node.computeType == UNKNOWN && exprIntegralComposition(node.op) !=
# nullptr`) auto-expands FMOD under INTEGRAL compute regardless of that
# declaration, same unconditional mechanism ROTL/ROTR get -- so the
# declaration's only live effect is the FLOAT case, which has nothing to
# derive from (seal()'s composite-outcome derivation, KernelExprEmitter.h's
# ensureCompositeOutcome, walks exprComposition reach only; it correctly
# skips FMOD already, since exprComposition(FMOD) == nullptr). A lane's
# `.supply(FMOD)` / `.reject(FMOD)` is therefore exactly as irreducible as
# ROTL/ROTR's declarations, just because no derivation path exists rather
# than because no declaration is needed -- hand-verified against
# ensureCompositeOutcome/exprComposition.
COMPOSITEOUTCOME_EXEMPT_OPS = {'ROTL', 'ROTR', 'FMOD'}


def composed_expr_ops(registry):
    """Every ExprOp with a case in exprComposition()/exprIntegralComposition()
    -- kernelspec_math_registry()'s own parse, reused here rather than
    re-walking KS_DIR a second time: an op the shared kernelspec composition
    tree can already resolve, so a lane hand-declaring reject()/supply() for
    it restates a derivable outcome.

    registry's own EXPR_OP_CASE regex matches ANY `case ExprOp::X: return
    IDENT;` under KS_DIR, not only exprComposition()'s/exprIntegralComposition()'s
    switches -- inlinecompose (the only existing consumer) only reads the key
    SET (fn names actually called elsewhere as a function), so a key that can
    never be a real function name is harmless noise there. Here the VALUES
    (the ExprOp side) feed a whitelist directly, so the same noise leaks in
    unless filtered on the key: `case ExprOp::INPUT_SHIFTED: return true;`
    (a boolean-returning admission helper) is caught by the true/false/digit
    filter below, but a NAMED-CONSTANT-returning helper is not -- e.g.
    ElementwiseBinaryRegion.cpp's classifyBinaryElementwisePolicy has
    `case ExprOp::CMP_NE: ... return kElementwiseComparePolicy;` and
    `case ExprOp::OR: ... return kElementwiseTruthPolicy;`, an UNRELATED
    dtype/overflow classification switch, not a composition registry. Before
    this fix those two cases registered CMP_NE/OR as "composed" and flagged
    OneDnnGraphKernelExprLane.cpp's unrelated, correct `.supply(ExprOp::CMP_NE)`
    / `.supply(ExprOp::OR)` as hand-declared composite outcomes -- a false
    positive (confirmed 2026-10-30: CMP_NE/OR have no case in
    exprComposition()/exprIntegralComposition(), KernelExprMath.cpp's real
    composition switches, and are genuine primitives with no composition to
    derive). Every real compose-fn identifier in KernelExprMath.cpp follows
    the project's own `composeXxx` naming (composeTrunc, composeMinTernary,
    composeAsinh, ..., composeRotl, composeRotr -- the full switch list), so
    requiring that prefix -- not just excluding true/false/digit-leading --
    is what actually isolates the real composition registry from any other
    switch elsewhere in KS_DIR that happens to return one ExprOp's name
    through a bare identifier. inlinecompose's own key-based use (a real
    call into a `compose*`-named function) is unaffected either way."""
    ops = set()
    for fn, fn_ops in registry.items():
        if not fn or fn[0].isdigit() or fn in ('true', 'false') or not fn.startswith('compose'):
            continue
        ops.update(fn_ops)
    return ops


# A vendor op list (ADR-0184, KernelExprEmitter.h `delegatingVendorOps()`): a DELEGATION lane's table states the ops its
# vendor does not implement with reject(), composite ops included, because seal() would otherwise derive COMPOSE for
# an unstated composite op whose shared composition reaches only mapped primitives, and a delegation lane never
# composes. seal() accepts exactly that answer (KernelExprEmitter.h: a rejection is hand-declared only when the table
# is not a vendor op list), so an explicit `.reject(ExprOp::X, ...)` inside a table that calls delegatingVendorOps()
# is that terminal answer and not a copy of an outcome seal() derives. The declaration is found in the SAME table
# definition -- the innermost brace block that holds the delegatingVendorOps() call (a table is built in one function
# or lambda) -- never by file name. Only an explicit reject() is exempt: supply() on a composite op stays illegal in a
# vendor list, a lowering table's reject() is still the restatement this metric counts, and the translation X-macro
# entry form has no table definition to read, so it stays counted too.
DELEGATING_VENDOR_OPS = re.compile(r'(?:\.|->)\s*delegatingVendorOps\s*\(\s*\)')


def brace_blocks(stripped, tokens):
    """(open, close) offsets of every `{ ... }` block, braces inside string, character and raw-string literals skipped."""
    blocks, stack, pos = [], [], 0
    while pos < len(stripped):
        if pos in tokens:
            pos = tokens[pos]
            continue
        if stripped[pos] == '{':
            stack.append(pos)
        elif stripped[pos] == '}' and stack:
            blocks.append((stack.pop(), pos))
        pos += 1
    return blocks


def vendor_op_list_spans(stripped):
    """The table definitions that declare delegatingVendorOps(): for each call, the innermost brace block holding it."""
    calls = [m.start() for m in DELEGATING_VENDOR_OPS.finditer(stripped)]
    if not calls:
        return []
    tokens = {m.start(): m.end() for m in LEX.finditer(stripped)}
    blocks = brace_blocks(stripped, tokens)
    spans = []
    for call in calls:
        holding = [block for block in blocks if block[0] < call < block[1]]
        if holding:
            spans.append(min(holding, key=lambda block: block[1] - block[0]))
    return spans


def compositeoutcome_evidence(stripped, composed_ops):
    ev = []
    vendor_lists = vendor_op_list_spans(stripped)

    def in_vendor_list(method, offset):
        return method == 'reject' and any(start < offset < end for start, end in vendor_lists)

    for m in COMPOSITEOUTCOME_DECL.finditer(stripped):
        method, op = m.group(1), m.group(2)
        if op in composed_ops and op not in COMPOSITEOUTCOME_EXEMPT_OPS and not in_vendor_list(method, m.start()):
            line = stripped.count('\n', 0, m.start()) + 1
            ev.append((line, '%s(ExprOp::%s)' % (method, op)))
    # A lane translation X-macro (AclLaneMetadata.h, NnapiLaneMetadata.h, ...)
    # spells the same hand-declared outcome as SUPPLY(OP) / REJECT(OP, ...);
    # its expansion is exactly the .supply/.reject call above, so moving a
    # table into an X-macro must not hide it from this metric.
    for start, end in translation_macro_bodies(stripped):
        for m in COMPOSITEOUTCOME_MACRO_ENTRY.finditer(stripped, start, end):
            method, op = m.group(1).lower(), m.group(2)
            if op in composed_ops and op not in COMPOSITEOUTCOME_EXEMPT_OPS:
                line = stripped.count('\n', 0, m.start()) + 1
                ev.append((line, '%s(ExprOp::%s)' % (method, op)))
    for m in COMPOSITEOUTCOME_LOOP.finditer(stripped):
        method = m.group(3)
        if in_vendor_list(method, m.start()):
            continue
        line = stripped.count('\n', 0, m.start()) + 1
        for op_m in COMPOSITEOUTCOME_LOOP_OP.finditer(m.group(2)):
            op = op_m.group(1)
            if op in composed_ops and op not in COMPOSITEOUTCOME_EXEMPT_OPS:
                ev.append((line, '%s(ExprOp::%s)' % (method, op)))
    return ev


# A lane table sealed under a string literal rather than kernelspec::kEngine*.
# "acl"/"nnapi" are those backends' canonical lane identities.
SIDE_TABLE_SEAL = re.compile(r'\.\s*seal\s*\(\s*"([^"]+)"\s*\)')
CANONICAL_SEAL_NAMES = {'acl', 'nnapi'}
STR_LIT = re.compile(r'"([A-Za-z][A-Za-z0-9_]{2,})"')
# A kernelspec record schema (`kArtifactIdentityKeys[] = {"cacheAbi", ...}`):
# its literals are key=value field names, not op names, so a lane's own
# key=value parser comparing them is not op-name dispatch.
RECORD_KEY_ARRAY = re.compile(r'\bk\w*Keys\s*\[\s*\]\s*=\s*\{([^}]*)\}')
# ElementTypeTable's own storage-format tags (VulkanLaneMetadata.h's
# vulkanStorageElementType, VulkanOpLowerings.cpp's MLIR type binding:
# `std::strcmp(stored, "f16") == 0`, `storageElement == "bf16"`): no
# declarable op is ever named "f16"/"f32"/"f64"/"bf16", so a lane comparing
# its own dtype tag against these is not catalog op-name dispatch just
# because graph/kernelspec's literal scan happens to hold the same tag
# strings somewhere for an unrelated reason.
DTYPE_FORMAT_TAG_LITERALS = {'f16', 'f32', 'f64', 'bf16'}
# Vendor ABI entry/attribute names bound inside a central ProgramApiMapping /
# ContractSignature attribute-projection table -- see each file's own "central
# CONTRACT region, not a native-op registry" comment (OpenVinoKernelExprLane.cpp
# openVinoApiMappings(): {"RESHAPE","Reshape"} pairs a central VIEW semantic key
# with OpenVINO's own literal opset entry name; "MaxPool"/"AvgPool" are literal
# OpenVINO op-type tags; "input_shape" etc. are vendor attribute field names.
# OneDnnGraphKernelExprLane.cpp has the identical MaxPool/AvgPool/RESHAPE/
# PERMUTE/input_shape table as OpenVinoKernelExprLane.cpp. The literal is the
# vendor's own API name or an ABI field label, never the lane dispatching on
# a catalog op by name -- scoped per file (not a global exemption) so an
# unrelated file's real op-name table stays caught.
# NnapiKernelExprLane.cpp and AclKernelExprLane.cpp used to each enumerate
# the identical CALIBRATED_CONTRACT/1 attribute-name list inline (the same
# field-name-enumeration idiom as above) and both needed a per-file
# exemption for the one literal, "logical", they shared; both now read
# CalibratedContraction.h's calibratedContractAttributeNames() instead of
# restating the list, so neither file has the literal left to exempt.
OPNAME_ABI_TABLE_LITERALS = {
    'graph/cpu/OpenVinoKernelExprLane.cpp': {'RESHAPE', 'PERMUTE', 'BROADCAST', 'input_shape', 'MaxPool', 'AvgPool'},
    'graph/cpu/OneDnnGraphKernelExprLane.cpp': {'MaxPool', 'AvgPool', 'RESHAPE', 'PERMUTE', 'input_shape'},
}
OPNAME_CMP = re.compile(
    r'(?:==\s*"([A-Za-z][A-Za-z0-9_]{2,})"|"([A-Za-z][A-Za-z0-9_]{2,})"\s*==|'
    r'(?:strcmp|strncmp|compare|equals|find)\s*\([^()]*"([A-Za-z][A-Za-z0-9_]{2,})"|'
    r'\{\s*"([A-Za-z][A-Za-z0-9_]{2,})"\s*,|\[\s*"([A-Za-z][A-Za-z0-9_]{2,})"\s*\]\s*=)')
# ProgramApiMapping::entry (graph/kernelspec/KernelTemplates.h:1803: "declarative
# API entry point, not an op identity") is the vendor SDK's own API-surface
# string (what oneDNN Graph/OpenVINO call their op-kind -- "StaticTranspose",
# "Transpose", "MaxPool"), not the catalog op's registered name, even when the
# two happen to share spelling. `row.entry ==`/`eager.entry == row.entry`/an
# if-chain switching on `call.entry` select or compare a vendor API entry
# point, never a catalog op by name -- ADR-0141's op-name-admission ban does
# not apply, so these are excluded by operand shape, not a per-literal or
# per-file exemption.
ENTRY_FIELD_BEFORE = re.compile(r'\.entry\s*$')
ENTRY_FIELD_AFTER = re.compile(r'^\s*\w+(?:\.entry)\b')


def entry_field_operand(line, start, end):
    return bool(ENTRY_FIELD_BEFORE.search(line[:start]) or ENTRY_FIELD_AFTER.match(line[end:]))
# A compare whose operand is an op-name variable is op-name dispatch whatever the
# literal is: Java-side names (conv3d, linspace), framework synonyms and
# capitalised import aliases are not all catalog row names, so these are counted
# without the catalog-membership filter.
OPNAME_VAR = r'(?:\bop|\bopName|\bopname|\bop_name|\bopType|\bname|\bident\.opName|->name|\.name\(\))'
OPNAME_VAR_CMP = re.compile(
    OPNAME_VAR + r'\s*==\s*"([A-Za-z][A-Za-z0-9_]{2,})"|'
    r'"([A-Za-z][A-Za-z0-9_]{2,})"\s*==\s*' + OPNAME_VAR + r'\b')
# Comments are stripped by a lexer that skips string, raw-string and character
# literals, so a "//" or "/*" inside a literal (paths, SPIR-V/MLIR text) cannot
# swallow the code after it.
LEX = re.compile(
    r'(?P<raw>R"(?P<d>[^()\\\s"]{0,16})\(.*?\)(?P=d)")'
    r'|(?P<str>"(?:\\.|[^"\\\n])*")'
    r"|(?P<chr>(?<![\w])'(?:\\.|[^'\\\n])+')"
    r'|(?P<line>//[^\n]*)'
    r'|(?P<block>/\*.*?\*/)', re.S)
# Shared compositions are the compose<Name>( functions in graph/kernelspec.
# composeExprGraph is graph plumbing, and trunc/mulhi/rotl/rotr/integral fmod
# are lane primitives a backend may map natively, so those names are not keys.
# A key is the full composition name plus its leading word (with any digits
# that follow it: Expm1), unless that word is itself a primitive (exp, sin, the
# min/max every lane maps natively -- composeMinTernary is only their select
# form, so maxNreg or setMaxSubKernelIndex is no transcription -- the
# integer `%` every index template maps as remainder, the libm fmod that
# composeFmodExact realizes bit-exactly for MLIR lanes and MLX builds from its
# floor remainder), so composeDigammaAsymptotic polices emitDigamma and
# composeExpCodyWaite polices emitExpCodyWaite but not emitExp. A definition whose body reaches the shared body -- a compose*
# call, lane.compose, exprComposition(op) or emitKernelExpr over a row graph,
# directly or through another such definition in the same file -- is the lane
# consuming the shared composition, not re-deriving it, and is not counted.
COMPOSE_DEF = re.compile(r'\bcompose([A-Z]\w*)\s*\(')
NOT_COMPOSITION = {'exprgraph', 'trunc', 'mulhi', 'rotl', 'rotr', 'integralfmod'}
# A generic head is a signal only when the bare word itself names something a
# lane maps natively, the same way 'exp'/'sin'/'min'/'max' already do below.
# composeFloatToBfloat16Bits/composeIntegerToFloat/composeIntegerQuotient/
# composeIntegerShift/composeIntegerWrap and composePinCanonicalNan/
# composeRoundToOddDoubleToFloat/composeRoundToOddIntegerToFloat would
# otherwise add the bare words 'float'/'integer'/'pin'/'round' as keys --
# every lane's storage/compute TYPE is itself a primitive ('float'/'integer'
# the same way 'min'/'max' are, not an algorithm name), and 'pin'/'round' are
# common English verbs a vast amount of unrelated plumbing is named with
# (GPU/plan-cache resource pinning -- VulkanPipelineCache.cpp's
# deferPinRelease/pollDeferredPinReleases, NativeDynamicShapePlan.cpp's
# platformPinGraphBakedAddress; legacy op-executor dispatch entry points named
# by convention -- execReduceFloat/execTransformFloat; one-line primitive op
# wrappers -- toFloat/toUnsignedFloat/roundEven wrapping a single SIToFPOp/
# UIToFPOp/RoundEvenOp; plain bit-width/type metadata -- integerWidth; a
# config flag -- disableShaderFloat64; a binary-serialization writer --
# VulkanOpLowerings.cpp's putInteger/integer()). The FULL composition names
# (floattobfloat16bits, integertofloat, integerquotient, integershift,
# integerwrap, pincanonicalnan, roundtoodddoubletofloat,
# roundtooddintegertofloat) stay in `keys` unconditionally below, so an exact
# or near-exact lane rename (emitFloatToBfloat16Bits, emitPinCanonicalNan)
# still matches; only the single bare-word fallback key is suppressed.
# 'storage' is the same shape: composeStorageRound/composeIntegralStorageRoundPromoted/
# composeFp8StorageRound give it a head of 'storage', but a buffer's storage
# (NDArray::getDataBuffer/specialBuffer, a device pointer, a byte-range span)
# is plain memory-location vocabulary every backend names constantly --
# holdStorage/storageOf/tokenStorage (OpenVinoKernelExprLane.cpp) and
# storageSpanOf/rangeStorageHazard (TritonSegmentPlanner.cpp, a segment-chain
# hazard check, not a lane at all) hold no rounding math; 'storageround'/
# 'integralstorageroundpromoted'/'fp8storageround' (the FULL names) stay keys
# unconditionally below, so an actual lane copy of that rounding is still caught.
# 'floor' is the same shape as 'exp'/'min'/'max': composeFloorFromRint (FLOOR over a lane's RINT, for a lane with no
# floor op) gives it a head of 'floor', but FLOOR is a primitive every other lane maps natively (ptxFloor, the ACL /
# MLX / Vulkan f64 floor statements), and 'floor' also names unrelated version minima (PtxLibmModule.cu's
# isaFloorTable/checkIsaFloor). The FULL name 'floorfromrint' stays a key, so a lane copy of that composition is
# still caught.
PRIMITIVE_HEADS = {'exp', 'fast', 'integral', 'mul', 'trunc', 'rot', 'expr', 'sin', 'gamma', 'remainder', 'fmod',
                   'min', 'max', 'float', 'integer', 'pin', 'round', 'storage', 'floor'}
# Row equations are the <name>Equation( helpers the KernelSpec rows build their
# bodies from. Each full name is a key unless it names an ExprOp primitive a lane
# maps natively (expEquation, logEquation) or is a word too generic to name an
# op on its own.
EQUATION_DEF = re.compile(r'\b([a-z][A-Za-z0-9]*?)Equation\s*\(')
EXPR_OP_ENUM = re.compile(r'enum\s+class\s+ExprOp\b[^{]*\{(.*?)\};', re.S)
EXPR_OP_NAME = re.compile(r'^\s*([A-Z][A-Z0-9_]*)\s*(?:=[^,]*)?,?', re.M)
GENERIC_EQUATION = {'step', 'epsilon', 'affine'}
# An equation key must end the lane function's name (emitSdRelu6,
# emitMatchConditionPredicate), past only a dtype or form suffix: plumbing named
# for the op (armReluCutoff, matchConditionAttributes, modIdx, a vendor-idiom
# probe) carries no copy of its body.
EQUATION_TAIL = {'f', 'bf', '16', '32', '64', 'ieee', 'predicate'}
CONSUMES_SHARED = re.compile(
    r'\bcompose[A-Z]\w*\s*(?:<[^;{}()]*>)?\s*\(|(?:\.|->)\s*compose\s*\(|'
    r'\bexprComposition\s*\(|\bemitKernelExpr\s*\(|\b[a-z][A-Za-z0-9]*Equation\s*\(|'
    # kspecXxx(...): the MLIR-lane single-source family living in
    # graph/kernelspec/{MlirNarrowing.h,ElementTypeMlir.h,KernelExprMlirEmitter.h}
    # (kspecF64ToF32RoundedToOdd, kspecIntegerToF32RoundedToOdd,
    # kspecTruncFDeviceNan, kspecArithBitcast, kspecConstantOf, ...). A lane
    # function whose body is only a named forward to one of these already
    # consumes the shared composition -- compose*/.compose()/exprComposition()/
    # emitKernelExpr()/*Equation() do not cover this family because it predates
    # (and is called internally by) ConversionCompositionsMlir.h's
    # MlirConversionLane, not the compose* template layer itself.
    r'\bkspec[A-Z]\w*\s*\(')
CALL = re.compile(r'\b([A-Za-z_]\w*)\s*\(')
# What may sit between a parameter list's ')' and the body's '{' of a definition.
DEF_TAIL = re.compile(r'\s*(?:const\b\s*)?(?:noexcept\b\s*)?(?:->\s*[\w:<>*&\s]+?)?\s*\{')
NOT_FUNCTION = {'if', 'for', 'while', 'switch', 'return', 'sizeof', 'catch', 'decltype', 'alignof'}
WORD = re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+')
DECL = re.compile(r'DECLARE_(?:CUSTOM|CONFIGURABLE|BOOLEAN|REDUCTION|BROADCASTABLE|LIST|DIVERGENT|LOGIC|OP)\w*\s*\(\s*([a-z][a-z0-9_]+)')
SYN = re.compile(r'DECLARE_SYN\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)')


def lane_of(rel):
    for lane, pat in LANE_RULES + (WIDE_LANE_RULES if WIDE else []):
        if pat.search(rel):
            return lane
    return None


def _strip_token(m):
    if m.group('line') is not None:
        return ''
    if m.group('block') is not None:
        return '\n' * m.group(0).count('\n')
    return m.group(0)


def _blank_code_token(m):
    # Comments already blank (line) / collapse to newlines (block) via
    # _strip_token; string/raw/char literals are kept verbatim everywhere
    # else (opname/dupconst/sidetable evidence needs their text). Only the
    # transcribe scan below needs them blanked too: a JIT lane's prelude is a
    # C++ string holding generated device source text (NvrtcKernelExprLane.h's
    # sd_half2float/sd_float2half_rn/sd_bf162float CUDA device functions,
    # written out as "__device__ ... sd_half2float(sd_half h) {\n" literals
    # concatenated line by line). CALL + definition_body cannot tell that
    # text apart from a real C++ definition, so a device-code string
    # literal reads as if the host TU defined a same-named function. Comments
    # are already gone by the time this runs, so only str/raw/chr remain.
    if m.group('line') is not None or m.group('block') is not None:
        return _strip_token(m)
    return '\n'.join(' ' * len(line) for line in m.group(0).split('\n'))


def mask_code_literals(stripped):
    """`stripped` with every string/raw/char literal blanked (newlines kept),
    for scans (transcribe's CALL-based definition search) that must see only
    real C++ syntax, never text embedded in a string literal."""
    return LEX.sub(_blank_code_token, stripped)


def strip_comments(text):
    return LEX.sub(_strip_token, text)


def sig_digits(lit):
    mant = re.split(r'[eE]', lit)[0].replace('.', '').lstrip('0').rstrip('0')
    return len(mant)


def is_power_of_two(lit):
    try:
        v = abs(float(lit))
    except ValueError:
        return False
    if v == 0 or v != v:
        return False
    m, _ = __import__('math').frexp(v)
    return m == 0.5


def normalize(lit):
    return '%.9g' % float(lit)


def interesting_const(lit):
    return sig_digits(lit) >= 6 and not is_power_of_two(lit)


def dup_candidate(lit):
    # Matching against kernelspec's own values is precise, so a short
    # coefficient (gelu's 0.044715) counts once kernelspec holds it too.
    return sig_digits(lit) >= 4 and not is_power_of_two(lit)


def computed_value(m):
    name = next(g for g in m.groups() if g)
    return COMPUTED_VALUES.get(name)


def walk(base):
    for dirpath, _, files in os.walk(base):
        for f in files:
            if f.endswith(SRC_EXT):
                yield os.path.join(dirpath, f)


def catalog_op_names():
    literals = set()
    record_keys = set()
    for path in walk(KS_DIR):
        text = open(path, errors='replace').read()
        literals.update(STR_LIT.findall(text))
        for body in RECORD_KEY_ARRAY.findall(text):
            record_keys.update(STR_LIT.findall(body))
    declared = set()
    for path in walk(os.path.join(ROOT, 'ops', 'declarable', 'headers')):
        declared.update(DECL.findall(open(path, errors='replace').read()))
    for path in walk(os.path.join(ROOT, 'ops', 'declarable')):
        for pair in SYN.findall(open(path, errors='replace').read()):
            declared.update(pair)
    # A record-schema key that is also a declared op or synonym stays an op name.
    return (literals - (record_keys - declared)) | declared


def ks_constants():
    consts = set()
    named = set()
    # Native math and KernelExprMath now share this owner outside KS_DIR.
    # Moving a coefficient there must not make a lane's duplicate invisible.
    owners = set(walk(KS_DIR))
    pending = [os.path.join(ROOT, 'math', 'KernelMathConstants.h')]
    includes = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.M)
    visited = set()
    while pending:
        path = os.path.realpath(pending.pop())
        if path in visited or not os.path.isfile(path):
            continue
        visited.add(path)
        owners.add(path)
        text = strip_comments(open(path, errors='replace').read())
        for header in includes.findall(text):
            for candidate in (os.path.join(ROOT, header), os.path.join(os.path.dirname(path), header)):
                candidate = os.path.realpath(candidate)
                if candidate.startswith(ROOT + os.sep) and os.path.isfile(candidate):
                    pending.append(candidate)
                    break
    for path in sorted(owners):
        text = strip_comments(open(path, errors='replace').read())
        for lit in FLOAT_LIT.findall(text):
            if dup_candidate(lit):
                consts.add(normalize(lit))
        for m in COMPUTED_CONST.finditer(text):
            value = computed_value(m)
            if value is not None:
                consts.add('%.9g' % value)
        named.update(IDENT.findall(text))
    for path in walk(ROOT):
        text = open(path, errors='replace').read()
        if '#' not in text:
            continue
        for name, lit in FLOAT_MACRO.findall(text):
            if name in named and dup_candidate(lit):
                consts.add(normalize(lit))
    return consts


def composition_keys():
    keys = set()
    for path in walk(KS_DIR):
        for name in COMPOSE_DEF.findall(strip_comments(open(path, errors='replace').read())):
            full = name.lower()
            if full in NOT_COMPOSITION:
                continue
            keys.add(full)
            words = WORD.findall(name)
            head = words[0].lower()
            if head not in PRIMITIVE_HEADS:
                keys.add(head + words[1] if len(words) > 1 and words[1].isdigit() else head)
    primitives = set()
    enum = EXPR_OP_ENUM.search(strip_comments(open(os.path.join(KS_DIR, 'KernelExpr.h'), errors='replace').read()))
    if enum:
        primitives = {n.replace('_', '').lower() for n in EXPR_OP_NAME.findall(enum.group(1))}
    equations = set()
    for path in walk(KS_DIR):
        for name in EQUATION_DEF.findall(strip_comments(open(path, errors='replace').read())):
            full = name.lower()
            if full not in primitives and full not in GENERIC_EQUATION:
                equations.add(full)
    return keys, equations


def name_matches(name, keys):
    compose_keys, equation_keys = keys
    words = [w.lower() for part in name.split('_') for w in WORD.findall(part)]
    for i in range(len(words)):
        joined = ''
        for j in range(i, len(words)):
            joined += words[j]
            if joined in compose_keys:
                return True
            if joined in equation_keys and all(w in EQUATION_TAIL for w in words[j + 1:]):
                return True
    return False


def definition_body(stripped, open_paren):
    """The body text of the definition whose parameter list opens at
    open_paren, or None when the call site is not a definition."""
    depth = 0
    for i in range(open_paren, len(stripped)):
        ch = stripped[i]
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                tail = DEF_TAIL.match(stripped, i + 1)
                if not tail:
                    return None
                start = tail.end()
                braces = 1
                for j in range(start, len(stripped)):
                    if stripped[j] == '{':
                        braces += 1
                    elif stripped[j] == '}':
                        braces -= 1
                        if braces == 0:
                            return stripped[start:j]
                return stripped[start:]
        elif ch in ';{}' and depth == 1:
            return None
    return None


def transcriptions(stripped, keys):
    defs = []
    for m in CALL.finditer(stripped):
        name = m.group(1)
        if name in NOT_FUNCTION or name.startswith('compose') or not name_matches(name, keys):
            continue
        body = definition_body(stripped, m.end() - 1)
        if body is not None:
            defs.append((stripped.count('\n', 0, m.start()) + 1, name, body))
    consumers = {name for _, name, body in defs if CONSUMES_SHARED.search(body)}
    grew = True
    while grew:
        grew = False
        for _, name, body in defs:
            if name not in consumers and any(re.search(r'\b%s\s*\(' % c, body) for c in consumers):
                consumers.add(name)
                grew = True
    return [(no, name) for no, name, _ in defs if name not in consumers]


DSL_DECLARATION = re.compile(r'(?:\.|->)\s*(?:compose|reject|supply)\s*\(\s*(?:\w+::)*ExprOp::\w+')
# platform_boilerplate.h / mlirUtils.h registration macros: their argument lists
# hold only identifiers (op, engine, legacy enum entry); the body that follows
# is still scanned. kernelspec::<...>Mapping(...) (unaryElementwiseMapping,
# binaryIdiomMapping, sliceLayoutMapping, fillRegionMapping, ...) is the same
# shape one level up: every *Mapping function is declared once in
# graph/kernelspec (RowDispatch.h/LayoutRegionMapping.h/ElementwiseBinaryRegion.h/
# ...) and its ExprOp/entry-name arguments are a declarative "this vendor
# primitive admits as X" registration, never a lane computing anything with X.
REGISTRATION = re.compile(
    r'\b(?:DECLARE_PLATFORM\w*|PLATFORM_\w*?(?:IMPL|CHECK)(?:_F)?|SD_MLIR_(?:LEGACY_)?HELPER'
    r'|kernelspec::\w*Mapping)\s*\(')
# sd::ops::elu, VulkanKernelRecipe::ELU, sd::transform::SoftPlus, &::erf.
QUALIFIED = re.compile(r'(?<![\w:])\w*(?:::\w+)+')
QUALIFIED_USE = re.compile(r'\s*(?:[(<]|[=!]=)')
QUALIFIED_DISPATCH = re.compile(r'(?:\bcase|[=!]=)\s*$')
DIAGNOSTIC_LABEL = re.compile(r'\bRequirements\s+\w+\s*\(\s*("(?:\\.|[^"\\\n])*")')
# {"erf", libmDouble(&::erf)}: a string key bound to a function address.
SYMBOL_BINDING = re.compile(r'\{\s*("\w+")\s*,(?=[^{};]*&\s*\w*::\w+[^{};]*\})')
# const char* name() const override { return "..."; }: a VendorPrimitive's own
# census/diagnostic display label (OpRegistrator reports, log lines) -- never
# read back for admission or math, unlike a case label or a composed call.
PRIMITIVE_NAME_METHOD = re.compile(
    r'\bname\s*\(\s*\)\s*const\s+override\s*\{\s*return\s*("(?:\\.|[^"\\\n])*")')


# A lane's translation X-macro (CpuKernelExprMetadata.h, VulkanLaneMetadata.h):
# `#define SD_<LANE>_..._TRANSLATIONS(...)` whose entries are uppercase
# NAME(OP, ...) tokens. The leading OP argument is an ExprOp/TensorOp
# enumerator the expansion qualifies (COMPOSE(ERF) -> compose(ExprOp::ERF)),
# i.e. the same admission declaration DSL_DECLARATION already exempts. The
# remaining arguments (statement / admission names) stay scanned.
TRANSLATION_MACRO = re.compile(r'#[ \t]*define[ \t]+SD_\w*_TRANSLATIONS[ \t]*\(')
TRANSLATION_ENTRY = re.compile(r'\b[A-Z][A-Z0-9_]*\s*\(\s*([A-Z][A-Z0-9_]*)\b')


def translation_macro_bodies(stripped):
    """(start, end) of each lane translation X-macro definition, continuation lines included."""
    spans = []
    for match in TRANSLATION_MACRO.finditer(stripped):
        line_start = match.start()
        while True:
            newline = stripped.find('\n', line_start)
            line_end = len(stripped) if newline < 0 else newline
            if newline < 0 or not stripped[line_start:line_end].rstrip(' \t').endswith('\\'):
                break
            line_start = newline + 1
        spans.append((match.start(), line_end))
    return spans


def close_paren(stripped, tokens, open_at):
    depth, pos = 1, open_at + 1
    while pos < len(stripped) and depth:
        if pos in tokens:
            pos = tokens[pos]
            continue
        depth += (stripped[pos] == '(') - (stripped[pos] == ')')
        pos += 1
    return pos if depth == 0 else None


def composite_source(stripped):
    """Retain emitted math, excluding names that cannot carry a formula.

    compose(ExprOp::X) consumes the shared body; reject/supply state admission,
    not a lane-local formula. A lane translation X-macro's leading OP argument
    (COMPOSE(ERF), MAP(LGAMMA, ...)) is that same declaration before the
    expansion qualifies it. Registration macro arguments, Requirements labels,
    libm symbol-table keys and scope-qualified names (an op class, a recipe or
    legacy enum entry, a symbol's address) name an op or a symbol. A qualified
    name still counts when it is called (std::erf(x), sd::math::gelu<T>(x)),
    used as a case label or ==/!= operand (dispatch on it), or is an ExprOp
    (map(ExprOp::GELU, <lane formula>) is exactly what this metric polices).
    Do not exempt files (including PtxLibmModule.cu) or map() bodies: an actual
    handwritten emitted math call still counts. Preserve offsets/newlines so
    evidence refers to the original source.
    """
    masked = list(stripped)
    tokens = {m.start(): m.end() for m in LEX.finditer(stripped)}

    def blank(start, end):
        for i in range(start, end):
            if masked[i] != '\n':
                masked[i] = ' '

    for pattern in (DSL_DECLARATION, REGISTRATION):
        for match in pattern.finditer(stripped):
            end = close_paren(stripped, tokens, stripped.index('(', match.start()))
            if end is not None:
                blank(match.start(), end)
    for start, end in translation_macro_bodies(stripped):
        for match in TRANSLATION_ENTRY.finditer(stripped, start, end):
            blank(*match.span(1))
    for match in QUALIFIED.finditer(stripped):
        parts = match.group(0).split('::')
        # EpilogueActivation::<word> is the opposite shape from ExprOp::<word>:
        # ExprOp is a DSP/Triton composition token a lane must never switch on
        # (so it stays counted even in dispatch/use position -- the point is
        # to catch exactly that switch), while EpilogueActivation is the
        # centrally-decoded activation-family label an eager vendor primitive
        # (ACL NEActivationLayer, oneDNN dnnl::algorithm) is REQUIRED to
        # switch on to pick which native call to issue. That switch is the
        # single-source consumption, not a copy, so every qualified
        # reference to it (case label or value use alike) is masked out
        # unconditionally rather than being routed through the
        # dispatch/use checks below.
        if parts[-2] == 'EpilogueActivation' and COMPOSITE.fullmatch(parts[-1]):
            blank(*match.span())
            continue
        if (not COMPOSITE.fullmatch(parts[-1]) or parts[-2] == 'ExprOp'
                or QUALIFIED_USE.match(stripped, match.end())
                or QUALIFIED_DISPATCH.search(stripped, max(0, match.start() - 16), match.start())):
            continue
        blank(*match.span())
    for pattern in (DIAGNOSTIC_LABEL, SYMBOL_BINDING, PRIMITIVE_NAME_METHOD):
        for match in pattern.finditer(stripped):
            blank(*match.span(1))
    return ''.join(masked)


def file_evidence(rel, text, opnames, ks_const, keys, composed_ops):
    stripped = strip_comments(text)
    lines = stripped.splitlines()
    composite_lines = composite_source(stripped).splitlines()
    ev = {m: [] for m in ALL_METRICS}
    ev['compositeoutcome'] = compositeoutcome_evidence(stripped, composed_ops)
    transcribe_exempt = (TRANSCRIBE_FORWARDER_EXEMPT.get(rel, set())
                         | TRANSCRIBE_TRUTH_PRIMITIVE_EXEMPT.get(rel, set())
                         | TRANSCRIBE_DISPATCH_PLUMBING_EXEMPT.get(rel, set())
                         | TRANSCRIBE_NATIVE_PRIMITIVE_EXEMPT.get(rel, set()))
    ev['transcribe'] = [(no, name) for no, name in transcriptions(mask_code_literals(stripped), keys)
                        if name not in transcribe_exempt]
    # Seal names are string literals the lexer keeps; comment-only lines are
    # already blank in the stripped text.
    for no, line in enumerate(lines, 1):
        for m in SIDE_TABLE_SEAL.finditer(line):
            if m.group(1) not in CANONICAL_SEAL_NAMES:
                ev['sidetable'].append((no, m.group(1)))
    abi_table_literals = OPNAME_ABI_TABLE_LITERALS.get(rel, ())
    for no, line in enumerate(lines, 1):
        if rel not in OPNAME_EXEMPT:
            seen = set()
            for m in OPNAME_VAR_CMP.finditer(line):
                name = next(g for g in m.groups() if g)
                seen.add((m.start(), name))
                ev['opname'].append((no, name))
            for m in OPNAME_CMP.finditer(line):
                name = next(g for g in m.groups() if g)
                if (name in opnames and name not in DTYPE_FORMAT_TAG_LITERALS and name not in abi_table_literals
                        and not any(n == name and abs(s - m.start()) < 64 for s, n in seen)
                        and not entry_field_operand(line, m.start(), m.end())):
                    ev['opname'].append((no, name))
        for lit in FLOAT_LIT.findall(line):
            if interesting_const(lit):
                ev['const'].append((no, lit))
            if dup_candidate(lit) and normalize(lit) in ks_const:
                ev['dupconst'].append((no, lit))
        for m in COMPUTED_CONST.finditer(line):
            ev['const'].append((no, m.group(0)))
            value = computed_value(m)
            if value is not None and '%.9g' % value in ks_const:
                ev['dupconst'].append((no, m.group(0)))
        for m in COMPOSITE.finditer(composite_lines[no - 1]):
            ev['composite'].append((no, m.group(1).lower()))
        for m in RECIPE_ARM.finditer(line):
            ev['recipe'].append((no, m.group(1)))
        for m in LANE_GATE.finditer(line):
            ev['lanegate'].append((no, m.group(1)))
    return ev


# --- inlinecompose -----------------------------------------------------
# ExprOp -> the compose* function exprComposition()'s switch returns for it,
# re-derived from source every run (not hand-copied) so a future primitive
# addition or rename needs no edit here.
EXPR_OP_CASE = re.compile(r'\bcase\s+ExprOp::(\w+)\s*:\s*return\s+(\w+)\s*;')

# Hand-verified against each callee's own body and its (lack of) registration
# in the exprComposition() switch (single-source audit): a
# composition's OWN internal core/sub-helper chain, or a cross-TU bridge
# KernelExprMath.h declares for a lane without this primitive. Any OTHER
# caller reaching the same name inlines that primitive's fixed polynomial
# directly, bypassing whatever accurate libm/libdevice realization a lane
# maps to its own ExprOp token instead.
INLINECOMPOSE_OWN_CORE = {
    'composeExpCodyWaite': {'expCore'},
    # exprComposition(ExprOp::EXP_SCALED)'s own registered realization: the
    # "exp(x) * 2^scale" primitive (KernelExpr.h's EXP_SCALED doc comment)
    # reaching its own internal core, the identical legitimate shape
    # composeExpCodyWaite -> expCore already is, just passing `scale`
    # through as expCore's `extraScale` operand instead of leaving it at
    # its default (ADR-0141 single-source fix: this is the
    # primitive the narrow-width composeSinhScalar/composeCoshScalar
    # branches now reach via a token instead of calling expCore directly).
    'composeExpScaled': {'expCore'},
    # KernelExprMath.cpp's own comment: "This bridge has external linkage: it
    # is called by the Vulkan scalar lane." -- not an exprComposition(EXP)
    # target itself, published in KernelExprMath.h precisely so a lane
    # without its own EXP-with-tail-and-scale primitive can reach expCore.
    'composeExpWithTailAndScale': {'expCore'},
    'composeLgamma': {'composeLgammaCore'},
    'composeLgammaCore': {'composeLgammaBody'},
    'composeLgammaBody': {'composeGammaCody', 'composeLgammaStirling', 'composeSinPiReduced', 'composeLgammaBody'},
    'composeDigamma': {'composeDigammaCore'},
    'composeDigammaCore': {'composeDigammaPositiveWithSpecialCases'},
    'composeDigammaPositiveWithSpecialCases': {'composeDigammaPositive'},
    'composeDigammaPositive': {'composeDigammaPositive', 'composeDigammaAsymptotic'},
    # ZETA has no ExprOp/exprComposition entry of its own; composeZeta is
    # polygamma's own math, not borrowed from a registered sibling.
    'composePolygamma': {'composeZeta'},
    'composeIgamma': {'composeIgammaSeries', 'composeIgammaContinuedFraction'},
    'composeIgammac': {'composeIgammaSeries', 'composeIgammaContinuedFraction'},
    'composeIgammaSeries': {'composeIgammaPrefactor'},
    'composeIgammaContinuedFraction': {'composeIgammaPrefactor'},
    # erfTail/erfSmallRatio/erfMidRatio/erfPolyTable are shared, by design,
    # between ERF and ERFC's own compositions. erfTail's own exponential step
    # is now a plain EXP token (g.unary/exp(), ADR-0141 single-
    # source fix), not a direct expCore call -- MLX's EXP is dual
    # compose()+supply() (MlxKernelExprLane.cpp) precisely so that token
    # still resolves through composeExpCodyWaite there too.
    'composeErfFdlibm': {'erfTail', 'erfSmallRatio', 'erfMidRatio', 'erfPolyTable'},
    'composeErfcFdlibm': {'erfTail', 'erfSmallRatio', 'erfMidRatio', 'erfPolyTable'},
    'erfTail': {'erfPolyTable'},
    # ATAN's own registered composition calling the generic Lane-templated
    # algorithm (KernelExprMath.h) that realizes it -- composeAsin/
    # composeAcos/composeAtan2 reach the same algorithm correctly, through
    # g.unary(ExprOp::ATAN, ...), never by calling composeAtan/
    # composeAtanGraph directly.
    'composeAtanGraph': {'composeAtan'},
    # composeTanhScalar's MIN/EXPM1 steps and composeSinhScalar's/
    # composeCoshScalar's wide-width EXP step are now plain tokens (same
    # ADR-0141 fix); each narrow-width (non-64-bit) branch keeps a direct
    # expCore(..., extraScale=-1) call, because that fused "exp of a scaled
    # argument plus an exact power-of-two rescale" capability has no ExprOp
    # token (KernelExprMath.h's composeExpWithTailAndScale doc comment: "Not
    # reachable through exprComposition") -- a genuine missing-primitive gap
    # (a hypothetical LDEXP-style ExprOp), not a borrowed primitive's math,
    # and not one this fix invents a backend-only op to route around.
    'composeSinhScalar': {'expCore'},
    'composeCoshScalar': {'expCore'},
    # composeIntegralRotPromoted (ROTL/ROTR under promoted INTEGRAL compute
    # at a narrow storage C++ promotes, e.g. INT8/UINT8/INT16/UINT16) cannot
    # reach composeRotl/composeRotr through the ROTL/ROTR ExprOp token the
    # way composeAsin/composeAcos reach ATAN above: that path needs the
    # emitted node tagged with the real storage width via
    # ExprGraph::setNodePolicy so a later composeExprGraphWith pass threads
    # it into composeRotl/composeRotr as `width` instead of the promoted
    # width, but setNodePolicy (KernelExpr.cpp) only accepts a known element
    # type as the node's computeType (THROW_EXCEPTION otherwise) -- it is a COMPUTE
    # precision tag (a wide reflection embedded in a narrow row), never an
    # arbitrary storage bit count, and integralStorageBits(Storage) is 8 or
    # 16 for BOOL/INT8/UINT8/INT16/UINT16. composeRotl/composeRotr's own
    # `width` parameter is the only way to thread a sub-32-bit width into
    # them, so composeIntegralRotPromoted calls them directly.
    'composeIntegralRotPromoted': {'composeRotl', 'composeRotr'},
    # exprBoolComputeComposition's three registered meanings of an op computed in
    # BOOL itself (ADD/MAX = OR, SUB = !=, MUL/DIV/MIN = AND) each end in
    # boolComputeValue, the family's own one-node numeric 0/1 result step
    # (select(truth, 1, 0)). It is the shared tail of one meaning table, not
    # another primitive's polynomial borrowed into a different primitive's body:
    # no ExprOp token realizes "a predicate as the numeric 0/1 the row goes on to
    # use", and none of the three reaches a core of any ExprOp it is registered for.
    'composeBoolComputeOr': {'boolComputeValue'},
    'composeBoolComputeAnd': {'boolComputeValue'},
    'composeBoolComputeNe': {'boolComputeValue'},
}


def definition_body_with_offset(stripped, open_paren):
    """Like definition_body, but also returns the body's absolute offset
    into `stripped` (needed to turn a call site inside the body into a line
    number); kept separate so transcriptions()'s existing contract is
    untouched."""
    depth = 0
    for i in range(open_paren, len(stripped)):
        ch = stripped[i]
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                tail = DEF_TAIL.match(stripped, i + 1)
                if not tail:
                    return None
                body_start = tail.end()
                braces = 1
                for j in range(body_start, len(stripped)):
                    if stripped[j] == '{':
                        braces += 1
                    elif stripped[j] == '}':
                        braces -= 1
                        if braces == 0:
                            return body_start, stripped[body_start:j]
                return body_start, stripped[body_start:]
        elif ch in ';{}' and depth == 1:
            return None
    return None


def local_definitions(stripped):
    """name -> (body_start_offset, body_text) for every function defined at
    this file's top level, the same CALL + definition_body walk
    transcriptions() already does."""
    defs = {}
    for m in CALL.finditer(stripped):
        name = m.group(1)
        if name in NOT_FUNCTION or name in defs:
            continue
        found = definition_body_with_offset(stripped, m.end() - 1)
        if found is not None:
            defs[name] = found
    return defs


def all_defined_function_names():
    """Every top-level function name local_definitions() finds anywhere
    under KS_DIR, unioned across files -- the one check kernelspec_math_
    registry() uses below to reject a `case ExprOp::X: return IDENTIFIER;`
    arm whose IDENTIFIER is a local variable or parameter (e.g. a
    registration sample's own `NDArray x(...)` local), not a real
    function. local_definitions() already requires the construct to look
    like a genuine definition (DEF_TAIL's qualifiers-then-`{` after the
    matching close paren, never a bare `;`), so a constructor-call-shaped
    local declaration never qualifies in its own file either; this just
    makes that same rule the registry's OWN admission instead of leaving
    a consumer (inlinecompose_evidence) to inherit whatever the unfiltered
    EXPR_OP_CASE regex happened to catch from an unrelated switch arm."""
    names = set()
    for path in walk(KS_DIR):
        stripped = strip_comments(open(path, errors='replace').read())
        names.update(local_definitions(stripped))
    return names


def kernelspec_math_registry():
    """compose-fn-name -> set(ExprOp), from every exprComposition() switch
    body under KS_DIR, counting a `case ExprOp::X: return IDENTIFIER;` arm
    only when IDENTIFIER is itself a function KS_DIR defines somewhere --
    never a local variable/parameter that happens to share the switch
    arm's bare-identifier return syntax."""
    registry = collections.defaultdict(set)
    defined = all_defined_function_names()
    for path in walk(KS_DIR):
        text = strip_comments(open(path, errors='replace').read())
        for op, fn in EXPR_OP_CASE.findall(text):
            if fn not in defined:
                continue
            registry[fn].add(op)
    return registry


# ExprGraph token-construction primitives (KernelExpr.h operators/free
# functions) every composition calls constantly. Never a borrowed internal
# core -- excluded even though a one-line same-named method sometimes exists
# on a local Lane-adapter struct (AtanGraphLane's c()/abs()/eq()/select()
# wrappers, which local_definitions() cannot tell apart from a real
# top-level function by regex alone).
NOT_A_CORE = {
    'c', 'abs', 'select', 'eq', 'ne', 'lt', 'neg', 'add', 'sub', 'mul', 'div', 'fma', 'isNan',
    'log', 'log1p', 'sqrt', 'floor', 'ceil', 'exp', 'logicalAnd', 'logicalOr', 'logicalNot',
    'shiftLeft', 'shiftRight', 'bitAnd', 'bitOr', 'bitNot', 'bitXor',
    # Generic numeric utilities parametric over their own inputs (a
    # caller-supplied coefficient array/degree, a caller-supplied exponent)
    # with no primitive identity of their own -- unlike expCore/
    # composeLgammaCore/composeDigammaCore, each of which hardcodes ONE
    # primitive's own fixed algorithm, hornerLowFirst evaluates WHATEVER
    # polynomial its caller passes (erfSmallRatio/erfMidRatio's erf tables,
    # expCore's/composeExpm1Fdlibm's own exp tables) and pow2FromExponent
    # builds 2^e for whatever e/steps its caller gives it (expCore,
    # composeExpm1Fdlibm, composeFastExpReproducible). Sharing them is
    # ordinary code reuse of a library routine, not one primitive borrowing
    # another's math.
    'hornerLowFirst', 'pow2FromExponent',
}


def inlinecompose_evidence(stripped, registry):
    """(line, 'caller->callee') for every call from a kernelspec composition
    file's own function body into a REGISTERED compose-fn (another
    primitive's full realization) or into a name some registered compose-fn
    itself calls directly (a candidate internal core -- expCore,
    composeLgammaCore, composeDigammaCore, erfTail, composeAtan, ...),
    unless INLINECOMPOSE_OWN_CORE marks that exact caller->callee edge
    legitimate."""
    defs = local_definitions(stripped)
    registered_names = set(registry)
    candidate_cores = set()
    for name in registered_names:
        if name not in defs:
            continue
        _, body = defs[name]
        for call in CALL.finditer(body):
            callee = call.group(1)
            # Only a name THIS FILE itself defines can be a borrowed internal
            # core: select/log/abs/eq/sqrt/... are ExprGraph primitives
            # (KernelExpr.h) every composition calls, not a primitive's own
            # polynomial core, and excluding names with no local body here
            # keeps them out of the watch set entirely.
            if callee in defs and callee != name and callee not in registered_names and callee not in NOT_A_CORE:
                candidate_cores.add(callee)
    watched = registered_names | candidate_cores
    ev = []
    for caller, (body_start, body) in defs.items():
        allowed = INLINECOMPOSE_OWN_CORE.get(caller, set())
        for call in CALL.finditer(body):
            callee = call.group(1)
            if callee == caller or callee not in watched or callee in allowed:
                continue
            line = stripped.count('\n', 0, body_start + call.start()) + 1
            ev.append((line, '%s->%s' % (caller, callee)))
    return ev


# --- enginegate ----------------------------------------------------------
ENGINE_IDENTITY_CMP = re.compile(
    r'\b(?:engine|engineName)\s*==\s*(?:kEngine\w+|"[a-z_]+")|'
    r'(?:kEngine\w+|"[a-z_]+")\s*==\s*\b(?:engine|engineName)\b|'
    r'\bstrcmp\s*\([^()]*\b(?:engine|engineName)\b[^()]*\)')
# DeviceProfile.cpp's canonicalProfiles(): per-engine offline coverage SAMPLE
# data (hostSample/vulkanSample/cudaSample literal device facts for
# coverageDeviceProfiles' census), never a kernelspec admission/emission
# decision -- confirmed by reading the whole function; every arm only
# builds DeviceProfile literals.
ENGINEGATE_EXEMPT = {
    'graph/kernelspec/impl/DeviceProfile.cpp': {'canonicalProfiles'},
}


def enginegate_evidence(rel, stripped):
    defs = local_definitions(stripped)
    allowed = ENGINEGATE_EXEMPT.get(rel, set())
    ev = []
    for caller, (body_start, body) in defs.items():
        if caller in allowed:
            continue
        for m in ENGINE_IDENTITY_CMP.finditer(body):
            line = stripped.count('\n', 0, body_start + m.start()) + 1
            ev.append((line, caller))
    return ev


# --- foldorder -------------------------------------------------------------
NORM_ROW = re.compile(r'require\(\s*(?:KernelSpecBuilder\(\s*"([a-z_0-9]+)"|categoryRow\(\s*\{\s*"([a-z_0-9]+)")')
NORM_REDUCE_BLOCK = re.compile(r'\.reduceBlock\(\s*(softmaxRowBlock|layerNormRowBlock|rmsNormRowBlock)\s*\(\s*\)\s*\)')
NORM_AUTHORED = re.compile(r'\.normAuthored\(')
RESOLVES_BLOCK = re.compile(r'\bresolveReduceBlock\s*\(\s*(?:kernelspec::)?(softmaxRowBlock|layerNormRowBlock|rmsNormRowBlock)\s*\(')


def norm_rows():
    """row-name -> (declaring rel path, line, spec, normAuthored) for every
    KernelSpec row between one require(...) and the next whose span
    declares a NAMED fused-kernel reduceBlock spec."""
    rows = {}
    for path in walk(KS_DIR):
        rel = os.path.relpath(path, ROOT)
        stripped = strip_comments(open(path, errors='replace').read())
        starts = [(m.start(), m.group(1) or m.group(2)) for m in NORM_ROW.finditer(stripped)]
        for i, (start, name) in enumerate(starts):
            end = starts[i + 1][0] if i + 1 < len(starts) else len(stripped)
            span = stripped[start:end]
            spec_m = NORM_REDUCE_BLOCK.search(span)
            if not spec_m:
                continue
            line = stripped.count('\n', 0, start) + 1
            rows[name] = (rel, line, spec_m.group(1), bool(NORM_AUTHORED.search(span)))
    return rows


def foldorder_evidence():
    """(main, open) dicts of rel -> [(line, text)], attributed to each row's
    OWN declaration site. A spec is folded when at least one
    ops/declarable/helpers/cpu file calls kernelspec::resolveReduceBlock with
    it; this is a per-spec, not per-row, coverage check (a spec shared by
    several rows is marked folded once any one native CPU helper resolves
    it), a known precision limit of this category.

    A row whose spec is folded is compliant regardless of normAuthored: an
    authored row (rms_norm_bp/softmax_bp/log_softmax_bp) that has been
    migrated onto a dedicated per-row CPU kernel calling resolveReduceBlock
    with its declared spec is no longer the composite
    NDArray::reduceAlongDimension case open_ev exists to track (ADR-0141), so
    it is dropped from tracking entirely rather than counted as either a
    violation (main_ev, which is about CLOSED-expansion rows failing to
    fold) or an open item. Only an authored row whose spec is NOT yet folded
    by any native CPU helper stays in open_ev."""
    folded_specs = set()
    for path in walk(os.path.join(ROOT, 'ops', 'declarable', 'helpers', 'cpu')):
        text = strip_comments(open(path, errors='replace').read())
        folded_specs.update(RESOLVES_BLOCK.findall(text))
    main_ev = collections.defaultdict(list)
    open_ev = collections.defaultdict(list)
    for name, (rel, line, spec, authored) in sorted(norm_rows().items()):
        entry = (line, '%s declares %s' % (name, spec))
        if spec in folded_specs:
            continue
        if authored:
            open_ev[rel].append(entry)
        else:
            main_ev[rel].append(entry)
    return main_ev, open_ev


# --- rawcast ---------------------------------------------------------------
RAWCAST_DIRS = ('math', 'loops', os.path.join('ops', 'declarable', 'helpers'))
RAWCAST_FILES = (os.path.join('ops', 'ops.h'),)
STATIC_CAST = re.compile(r'\bstatic_cast\s*<\s*((?:[^<>]|<[^<>]*>)*?)\s*>\s*\(')
INTEGRAL_TARGET = re.compile(
    r'^(?:const\s+)?(?:(?:sd|std)::)?(?:u?int(?:8|16|32|64)_t|int|unsigned(?:\s+int)?|(?:unsigned\s+)?long(?:\s+long)?|'
    r'(?:unsigned\s+)?short|(?:signed\s+|unsigned\s+)?char|LongType|UnsignedLong|Nd4jLong|Nd4jULong|'
    r'u?int(?:8|16|32|64)|size_t|ssize_t|ptrdiff_t)$')
GENERIC_TARGET = re.compile(r'^(?:[A-Z]|Out\w*)$')
FLOAT_CAST_SOURCE = re.compile(
    r'\bstatic_cast\s*<\s*(?:(?:sd|std)::)?(?:float|double|long\s+double|float16|bfloat16|half)\s*>')
FLOAT_CALL_SOURCE = re.compile(
    r'\b(?:std::|(?:sd::)?math::)?(?:p_|sd_)?(?:exp|exp2|expm1|log|log2|log10|log1p|pow|sqrt|rsqrt|cbrt|floor|ceil|'
    r'round|rint|nearbyint|trunc|sin|cos|tan|tanh|sinh|cosh|asin|acos|atan|atan2|sigmoid|erf|erfc|lgamma|tgamma|'
    r'fmod)f?\s*(?:<[^<>()]*>)?\s*\(')


def rawcast_evidence(stripped):
    """(line, target) for each static_cast narrowing a floating operand to an
    integer type without sd::sd_cast."""
    ev = []
    for m in STATIC_CAST.finditer(stripped):
        target = ' '.join(m.group(1).split())
        integral = bool(INTEGRAL_TARGET.match(target))
        if not integral and not GENERIC_TARGET.match(target):
            continue
        depth, end = 1, m.end()
        while end < len(stripped) and depth:
            depth += {'(': 1, ')': -1}.get(stripped[end], 0)
            end += 1
        operand = stripped[m.end():end - 1]
        if FLOAT_CAST_SOURCE.search(operand):
            hit = True
        elif integral:
            hit = bool(FLOAT_LIT.search(operand) or FLOAT_CALL_SOURCE.search(operand))
        else:
            hit = False
        if hit:
            ev.append((stripped.count('\n', 0, m.start()) + 1, target))
    return ev


def rawcast_paths():
    for sub in RAWCAST_DIRS:
        yield from walk(os.path.join(ROOT, sub))
    for rel in RAWCAST_FILES:
        path = os.path.join(ROOT, rel)
        if os.path.exists(path):
            yield path


def scan():
    if not os.path.isdir(ROOT) or not os.path.isdir(KS_DIR):
        raise RuntimeError('audit source roots are missing: %s, %s' % (ROOT, KS_DIR))
    opnames = catalog_op_names()
    if not opnames:
        raise RuntimeError('audit found no central/native op names; scan is unqualified')
    ks_const = ks_constants()
    keys = composition_keys()
    # Built once, up front, so the lane walk below can gate compositeoutcome
    # on it too -- inlinecompose/enginegate (further down) reuse this same
    # dict rather than re-walking KS_DIR a second time.
    registry = kernelspec_math_registry()
    composed_ops = composed_expr_ops(registry)
    rows = {}
    for path in walk(ROOT):
        rel = os.path.relpath(path, ROOT)
        # KernelMathConstants.h is the constants half of the single source:
        # graph/kernelspec includes it rather than restating its values.
        if (rel.startswith('graph/kernelspec') and not KERNELSPEC_LANE_FILE.match(rel)) or \
                rel == 'math/KernelMathConstants.h':
            continue
        # system/config/** holds the per-backend environment/option classes
        # (TritonConfig, VulkanConfig, PjrtConfig ...). They carry a backend's
        # name but no op math, so the filename-keyed lane rules above must not
        # claim them: every config class defines initFromEnvironment, whose
        # `From` word is also the bare head of the shared from* compositions.
        if rel.startswith('system/config/'):
            continue
        lane = lane_of(rel)
        if not lane:
            continue
        ev = file_evidence(rel, open(path, errors='replace').read(), opnames, ks_const, keys, composed_ops)
        # Retain clean files too: zero findings must not hide the scan denominator.
        rows[rel] = {'lane': lane, 'ev': ev}
    if not rows:
        raise RuntimeError('audit matched no backend source files; scan is unqualified')

    # inlinecompose/enginegate: graph/kernelspec/** plus (enginegate only)
    # graph/impl/NativeSlotRegion*/NativeDynamicShapePlan* -- these are the
    # single source itself, not a lane, so they are not in the walk above.
    impl_dir = os.path.join(ROOT, 'graph', 'impl')
    native_shared = [os.path.join(impl_dir, n) for n in sorted(os.listdir(impl_dir))
                     if n.startswith(('NativeSlotRegion', 'NativeDynamicShapePlan'))]
    for path in list(walk(KS_DIR)) + native_shared:
        rel = os.path.relpath(path, ROOT)
        stripped = strip_comments(open(path, errors='replace').read())
        compose_ev = inlinecompose_evidence(stripped, registry) if rel.startswith('graph/kernelspec') else []
        engine_ev = enginegate_evidence(rel, stripped)
        if not compose_ev and not engine_ev:
            continue
        row = rows.setdefault(rel, {'lane': 'KERNELSPEC', 'ev': {m: [] for m in ALL_METRICS}})
        row['ev']['inlinecompose'] = compose_ev
        row['ev']['enginegate'] = engine_ev

    # foldorder: ops/declarable/helpers/cpu/** fold-through compliance for
    # rows that declare a named fused-kernel reduceBlock, attributed to each
    # row's own declaration site (graph/kernelspec/impl).
    main_fold, open_fold = foldorder_evidence()
    for rel, ev in main_fold.items():
        row = rows.setdefault(rel, {'lane': 'KERNELSPEC', 'ev': {m: [] for m in ALL_METRICS}})
        row['ev']['foldorder'] = ev
    for rel, ev in open_fold.items():
        row = rows.setdefault(rel, {'lane': 'KERNELSPEC', 'ev': {m: [] for m in ALL_METRICS}})
        row['ev']['foldorder_open'] = ev

    # rawcast: native kernel templates narrow float->int only through sd_cast.
    for path in rawcast_paths():
        rel = os.path.relpath(path, ROOT)
        ev = rawcast_evidence(mask_code_literals(strip_comments(open(path, errors='replace').read())))
        if not ev:
            continue
        row = rows.setdefault(rel, {'lane': 'NATIVE', 'ev': {m: [] for m in ALL_METRICS}})
        row['ev']['rawcast'] = ev
    return rows


def counts(rows):
    # Keep the ratchet's findings-only schema; scan inventory is separate evidence.
    return {rel: {m: len(r['ev'][m]) for m in ALL_METRICS}
            for rel, r in rows.items() if any(r['ev'].values())}


def summary(rows):
    per_lane = collections.defaultdict(collections.Counter)
    for rel, r in rows.items():
        c = per_lane[r['lane']]
        c['files'] += 1
        for m in ALL_METRICS:
            c[m] += len(r['ev'].get(m, []))
    header = ('lane', 'files') + ALL_METRICS
    print(' '.join('%-9s' % h if i == 0 else '%13s' % h for i, h in enumerate(header)))
    for lane, c in sorted(per_lane.items()):
        row = (lane, c['files']) + tuple(c[m] for m in ALL_METRICS)
        print(' '.join('%-9s' % v if i == 0 else '%13d' % v for i, v in enumerate(row)))
    print('\nScanned %d source files in %d audit groups; files includes zero-finding files.' %
          (len(rows), len(per_lane)))
    print('Heuristic source evidence only: audit groups are not backend/op coverage or emission proof.')
    findings = [(rel, r) for rel, r in rows.items() if any(r['ev'].values())]
    print('Files with findings: %d' % len(findings))
    print('\nworst files (opname*3 + recipe + composite + const + '
          'sidetable/lanegate/compositeoutcome/enginegate/foldorder*10 + transcribe/inlinecompose/rawcast*5):')
    ranked = sorted(findings, key=lambda kv: -score(kv[1]))
    for rel, r in ranked[:40]:
        e = r['ev']
        print('%-9s %s %s' % (
            r['lane'],
            ' '.join('%s=%-3d' % (m[:4], len(e.get(m, []))) for m in ALL_METRICS),
            rel))


def score(r):
    e = r['ev']
    return (len(e['opname']) * 3 + len(e['recipe']) + len(e['composite']) + len(e['const']) +
            len(e['sidetable']) * 10 + len(e['transcribe']) * 5 + len(e['lanegate']) * 10 +
            len(e.get('compositeoutcome', [])) * 10 + len(e.get('inlinecompose', [])) * 5 +
            len(e.get('enginegate', [])) * 10 + len(e.get('foldorder', [])) * 10 +
            len(e.get('rawcast', [])) * 5)


def detail(rows, lane, sub):
    for rel, r in sorted(rows.items()):
        if r['lane'] != lane or (sub and sub not in rel) or not any(r['ev'].values()):
            continue
        e = r['ev']
        print('== %s' % rel)
        for m in ALL_METRICS:
            if e.get(m):
                grouped = collections.defaultdict(list)
                for no, val in e[m]:
                    grouped[val].append(no)
                text = ', '.join('%s@%s' % (val, ','.join(map(str, nos[:4]))) for val, nos in list(grouped.items())[:40])
                print('  %-14s %3d  %s' % (m, len(e[m]), text))


def check(rows, write, definition_changed=False):
    current = counts(rows)
    baseline = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    grew, shrank = [], []
    for rel, c in sorted(current.items()):
        base = baseline.get(rel)
        for m in METRICS:
            before = base.get(m, 0) if base else 0
            if c[m] > before:
                grew.append('%s %s %d -> %d' % (rel, m, before, c[m]))
            elif c[m] < before:
                shrank.append('%s %s %d -> %d' % (rel, m, before, c[m]))
    for rel, base in sorted(baseline.items()):
        if rel not in current:
            for m in METRICS:
                if base.get(m, 0):
                    shrank.append('%s %s %d -> 0' % (rel, m, base[m]))
    totals_now = {m: sum(c.get(m, 0) for c in current.values()) for m in ALL_METRICS}
    totals_base = {m: sum(c.get(m, 0) for c in baseline.values()) for m in ALL_METRICS}
    print('totals baseline -> now: ' + ', '.join('%s %d->%d' % (m, totals_base[m], totals_now[m]) for m in METRICS))
    print('open (tracked, non-gating): ' +
          ', '.join('%s %d->%d' % (m, totals_base[m], totals_now[m]) for m in OPEN_METRICS))
    for line in shrank:
        print('SHRANK ' + line)
    for line in grew:
        print('GREW   ' + line)
    if write:
        if grew and baseline and not definition_changed:
            print('refusing to update: %d (file, metric) pairs grew' % len(grew))
            return 1
        json.dump(current, open(BASELINE, 'w'), indent=1, sort_keys=True)
        print('baseline written: %s' % BASELINE)
        return 0
    return 1 if grew else 0


def rebaseline_metric(rows, metric):
    """Record current counts for ONE metric whose definition was added or
    changed, leaving every other metric's baseline untouched. `update
    --metric-definition-changed` would instead accept growth in every metric
    at once, hiding real regressions in files created since the last baseline."""
    if metric not in ALL_METRICS:
        print('rebaseline-metric: unknown metric %r (one of: %s)' % (metric, ', '.join(ALL_METRICS)))
        return 2
    current = counts(rows)
    baseline = json.load(open(BASELINE)) if os.path.exists(BASELINE) else {}
    for rel, entry in baseline.items():
        if rel not in current:
            entry.pop(metric, None)
    for rel, c in current.items():
        if c.get(metric, 0):
            baseline.setdefault(rel, {})[metric] = c[metric]
        elif rel in baseline:
            baseline[rel].pop(metric, None)
    json.dump(baseline, open(BASELINE, 'w'), indent=1, sort_keys=True)
    print('baseline metric %s rebaselined: %d files, total %d -> %s' % (
        metric, sum(1 for c in current.values() if c.get(metric, 0)),
        sum(c.get(metric, 0) for c in current.values()), BASELINE))
    return 0


def main():
    args = [a for a in sys.argv[1:] if a != '--wide']
    mode = args[0] if args else 'summary'
    rows = scan()
    if mode == 'summary':
        summary(rows)
        return 0
    if mode == 'detail':
        detail(rows, args[1], args[2] if len(args) > 2 else None)
        return 0
    if mode in ('check', 'update'):
        return check(rows, mode == 'update', '--metric-definition-changed' in args[1:])
    if mode == 'rebaseline-metric':
        return rebaseline_metric(rows, args[1] if len(args) > 1 else None)
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main())
