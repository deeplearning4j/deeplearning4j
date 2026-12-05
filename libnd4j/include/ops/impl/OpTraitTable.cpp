/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <ops/OpTraitTable.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <mutex>
#include <string>
#include <unordered_map>

namespace sd {
namespace ops {

// ─── Trait table ───────────────────────────────────────────────────────────────
//
// This table is NOT the trait authority for declarable ops. Every declarable
// op (CUSTOM_OP_IMPL, OP_IMPL, CONFIGURABLE_OP_IMPL, BROADCASTABLE_OP_IMPL,
// BROADCASTABLE_BOOL_OP_IMPL, REDUCTION_OP_IMPL, DIVERGENT_OP_IMPL,
// LOGIC_OP_IMPL, BOOLEAN_OP_IMPL, LIST_OP_IMPL, NATIVE_HOST_LOOP_OP_IMPL, or a
// DECLARE_SYN alias of one) carries its own traits via its own addTraits(),
// or via constructor-derived defaults (BroadcastableOp, BroadcastableBoolOp,
// DeclarableReductionOp). getOpTraitMask() (NativeOpsHelpers_Context.cpp)
// resolves the registered OpDescriptor for the exact queried name FIRST; this
// table's rows are only ever reached, through getOpTraitsByName() below, when
// that exact name has no registered descriptor anywhere.
//
// What remains below are exactly the names for which that is true: classic
// legacy transform/pairwise/scalar/reduce/broadcast op names that were never
// given a declarable wrapper under that exact spelling, plus a handful of
// alternate-casing/no-underscore spellings whose declarable counterpart was
// registered under a different exact string (e.g. "linspace" here vs the
// declarable "lin_space"; "grucell" here vs the declarable "gruCell").
//
// To add an entry here: confirm with a repo-wide search that the EXACT name
// (case-sensitive) does not appear as the first argument of any of the
// registration macros above, nor as a DECLARE_SYN alias target. If it does,
// the op's own addTraits()/constructor already supplies its traits and a row
// here would never be read.
//
// ─────────────────────────────────────────────────────────────────────────────

// Shorthand constants for common trait combinations
static constexpr uint32_t UNARY_EW = OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING;
static constexpr uint32_t UNARY_ACT = UNARY_EW | OP_TRAIT_ACTIVATION;
static constexpr uint32_t BINARY_EW = OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING;
static constexpr uint32_t BINARY_CMP = BINARY_EW | OP_TRAIT_COMPARISON;
static constexpr uint32_t BINARY_LOG = BINARY_EW | OP_TRAIT_LOGICAL;
static constexpr uint32_t TERNARY_EW = OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING;
static constexpr uint32_t REDUCE = OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING;
static constexpr uint32_t NORM = OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING;
static constexpr uint32_t MATMUL = OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING | OP_TRAIT_EXTERNAL_WORKSPACE;
// VIEW_SHAPE_DEP: shape-manipulating view whose output shape is fully determined by
// input shapes + iArgs (no tensor-value read). Examples: expand_dims, squeeze,
// flatten, permute. These ops MUST NOT carry VALUE_DEPENDENT_SHAPE — otherwise
// the SHAPES_FROZEN slot executor treats input-shape changes as value-dep errors
// instead of taking the "shape changed" recovery path (POST_SEAL_SHAPE_CHANGE).
static constexpr uint32_t VIEW_SHAPE_DEP = OP_TRAIT_VIEW_PRODUCING;
// VIEW: view-producing AND value-dependent (shape comes from an input TENSOR,
// e.g., reshape(x, shapeTensor), reshape_no_copy, strided_slice). Use this only
// when the shape fn actually dereferences input tensor data.
static constexpr uint32_t VIEW = OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_VALUE_DEPENDENT_SHAPE;
static constexpr uint32_t VALDEP = OP_TRAIT_VALUE_DEPENDENT_SHAPE;
static constexpr uint32_t DATADEP = OP_TRAIT_DATA_DEPENDENT;
static constexpr uint32_t SHAPE_ONLY = OP_TRAIT_SHAPE_ONLY_OUTPUT;
static constexpr uint32_t IDENT = OP_TRAIT_IDENTITY | OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING;
static constexpr uint32_t DATA_MOVE = OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING;
static constexpr uint32_t DATA_MOVE_VALDEP = DATA_MOVE | OP_TRAIT_VALUE_DEPENDENT_SHAPE;
static constexpr uint32_t CONST_GEN = OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING;
static constexpr uint32_t CONST_GEN_VALDEP = CONST_GEN | OP_TRAIT_VALUE_DEPENDENT_SHAPE;
static constexpr uint32_t ATTN = OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING;
// GATHER / GATHER_ND: DATA_MOVE already includes FULLY_WRITING.
// The gather kernel iterates exactly over output length (numIndices * TAD_size),
// writing every element of the allocated output buffer. In frozen replay, output
// shapes are identical between steps, so the buffer size always matches the logical
// output shape — no stale tail data can leak. needsZeroedOutput=false is correct.
//
// IMPORTANT: gather's output shape is determined by input SHAPES ONLY
// (output = indices.shape + params.shape[1:]). The shape fn does not dereference
// indices tensor DATA. Therefore gather/gather_nd must NOT carry VALUE_DEPENDENT_SHAPE —
// when input shapes change (e.g., batch size 1→18), the SHAPES_FROZEN path should
// hit the non-value-dep branch (POST_SEAL_SHAPE_CHANGE recovery), NOT the value-dep
// shape-match assertion. Same applies to repeat (repeats come from iArgs).
static constexpr uint32_t GATHER = DATA_MOVE | OP_TRAIT_GATHER;
static constexpr uint32_t GATHER_ND = DATA_MOVE | OP_TRAIT_GATHER_ND;
static constexpr uint32_t CONCAT = DATA_MOVE | OP_TRAIT_CONCAT;
static constexpr uint32_t SPLIT = DATA_MOVE | OP_TRAIT_SPLIT;
static constexpr uint32_t SPLIT_V = DATA_MOVE | OP_TRAIT_SPLIT_V;
static constexpr uint32_t STACK = DATA_MOVE | OP_TRAIT_STACK;
static constexpr uint32_t SLICE = DATA_MOVE_VALDEP | OP_TRAIT_SLICE;
static constexpr uint32_t TILE = DATA_MOVE_VALDEP | OP_TRAIT_TILE;
// Partial writers: only write at scatter indices, leave other positions stale.
// Must be zeroed before execution if downstream reads the whole buffer.
static constexpr uint32_t SCATTER_PARTIAL = OP_TRAIT_DATA_MOVEMENT;
// scatter_nd zero-fills the whole output before scattering updates, so every
// element is written — matches the descriptor's FULLY_WRITING and the Vulkan
// indexed-accumulation schedule that requires it.
static constexpr uint32_t SCATTER_ND = SCATTER_PARTIAL | OP_TRAIT_SCATTER_ND | OP_TRAIT_FULLY_WRITING;
// scatter_nd_update is a FULL writer: it does output->assign(input) first (copies
// every element), THEN scatters updates at specific indices. The assign step fully
// writes the output, so no prezero is needed. FULLY_WRITING reflects this.
static constexpr uint32_t SCATTER_ND_UPDATE = SCATTER_PARTIAL | OP_TRAIT_SCATTER_ND_UPDATE | OP_TRAIT_FULLY_WRITING;
// BP: modifier applied to backward / gradient ops. Combined with the primary trait so
// that the category lookup still returns the correct KernelCategory while profiling
// and diagnostic code can distinguish forward from backward via OP_TRAIT_BACKWARD.
static constexpr uint32_t BP = OP_TRAIT_BACKWARD;

static const std::unordered_map<std::string, uint32_t>& getTraitTable() {
    static std::once_flag traitTableFlag;
    static std::unordered_map<std::string, uint32_t> TABLE;
    std::call_once(traitTableFlag, []() { TABLE = {
        // ── Unary elementwise math (legacy names; no declarable descriptor) ─
        {"abs",            UNARY_EW},
        {"neg",            UNARY_EW},
        {"exp",            UNARY_EW},
        {"log",            UNARY_EW},
        {"sqrt",           UNARY_EW},
        {"rsqrt",          UNARY_EW},
        {"reciprocal",     UNARY_EW},
        {"ceil",           UNARY_EW},
        {"round",          UNARY_EW},
        {"sign",           UNARY_EW},
        {"erf",            UNARY_EW},
        {"erfc",           UNARY_EW},
        {"sin",            UNARY_EW},
        {"cos",            UNARY_EW},
        {"asin",           UNARY_EW},
        {"acos",           UNARY_EW},
        {"atan",           UNARY_EW},
        {"sinh",           UNARY_EW},
        {"cosh",           UNARY_EW},
        {"asinh",          UNARY_EW},
        {"acosh",          UNARY_EW},
        {"atanh",          UNARY_EW},

        // ── Activation functions without a declarable wrapper ──────────────
        {"leakyrelu",      UNARY_ACT},
        {"gelu",           UNARY_ACT},
        {"swish",          UNARY_ACT},
        {"mish",           UNARY_ACT},
        {"hard_sigmoid",   UNARY_ACT},

        // ── Binary elementwise (legacy scalar-op family + unregistered aliases) ─
        {"add_scalar",     BINARY_EW},
        {"sub_scalar",     BINARY_EW},
        {"mul_scalar",     BINARY_EW},
        {"div_scalar",     BINARY_EW},
        {"rsub_scalar",    BINARY_EW},
        {"rdiv_scalar",    BINARY_EW},
        {"pow",            UNARY_EW},   // legacy scalar exponent (scalar op 31); distinct from declarable "Pow"
        {"min_pairwise",   BINARY_EW},
        {"max_pairwise",   BINARY_EW},

        // ── Ternary elementwise ────────────────────────────────────────────
        {"where",          TERNARY_EW | OP_TRAIT_DATA_DEPENDENT | OP_TRAIT_DYNAMIC_OUTPUT_SIZE},
        // NOTE: "where" (this lowercase spelling) has no declarable descriptor of its
        //       own — the declarable op is registered as "Where" — so this row is the
        //       only source of traits for callers that query the lowercase spelling.
        //       With 3 inputs it is ternary elementwise (select); with 1 input it is
        //       data-dependent (coordinate extraction) with variable-length output →
        //       non-capturable in CUDA graphs. NativePlanCompiler clears DATA_DEPENDENT
        //       for the 3-input case at compile time (runtime input count check).

        // ── Reduction aggregates (legacy names; no declarable descriptor) ───
        {"sum",            REDUCE},
        {"mean",           REDUCE},
        {"max",            REDUCE},
        {"min",            REDUCE},
        {"prod",           REDUCE},
        {"norm1",          REDUCE},
        {"norm2",          REDUCE},
        {"normmax",        REDUCE},

        // ── Attention (names without their own declarable descriptor) ──────
        {"multi_head_attention",            ATTN},
        {"cross_attention",                 ATTN},
        {"vision_language_cross_attention", ATTN},

        // ── Value-dependent data movement ───────────────────────────────────
        {"linspace",       CONST_GEN_VALDEP | DATADEP},   // shape fn reads steps value from INPUT_VARIABLE(2); distinct from declarable "lin_space"

        // ── Shape-only output (output depends only on input shapes) ────────
        // zeros_as/ones_as fill the device buffer with data (0 or 1); their output
        // SHAPE depends only on input shapes, but they write real device data and
        // must run inside the captured CUDA graph, so they are NOT SHAPE_ONLY.
        // ones_like/oneslike have no declarable descriptor of their own (unlike
        // zeros_like/zeroslike, which are registered DECLARE_SYN aliases of zeros_as)
        // and so rely on this table for the same CONST_GEN classification.
        {"ones_like",      CONST_GEN},
        {"oneslike",       CONST_GEN},

        // ── Activation backward (unregistered alias) ───────────────────────
        {"relugrad",            UNARY_ACT | BP},

        // ── Binary backward (unregistered alias) ───────────────────────────
        {"biasaddgrad",         BINARY_EW | BP},

        // ── Comparison scalar (unregistered alias) ──────────────────────────
        {"greaterorequals",     BINARY_CMP},

        // ── Matrix ops backward (unregistered alias) ───────────────────────
        {"lineargrad",         MATMUL | BP},

        // ── RNN / LSTM / GRU (legacy lowercase names; declarable ops are
        //    registered under the camelCase spellings gruCell/lstmBlock/
        //    lstmBlockCell/lstmCell/lstmLayer/lstmLayer_bp/lstmLayerCell/
        //    lstmLayerCellBp/sruCell — different exact strings, no descriptor
        //    under the spellings below) ────────────────────────────────────
        {"grucell",             OP_TRAIT_FULLY_WRITING},
        {"grucell_bp",          OP_TRAIT_FULLY_WRITING | BP},
        {"lstmblock",           OP_TRAIT_FULLY_WRITING},
        {"lstmblockcell",       OP_TRAIT_FULLY_WRITING},
        {"lstmcell",            OP_TRAIT_FULLY_WRITING},
        {"lstmlayer",           OP_TRAIT_FULLY_WRITING},
        {"lstmlayer_bp",        OP_TRAIT_FULLY_WRITING | BP},
        {"lstmlayercell",       OP_TRAIT_FULLY_WRITING},
        {"lstmlayercellbp",     OP_TRAIT_FULLY_WRITING | BP},
        {"srucell",             OP_TRAIT_FULLY_WRITING},

        // ── Updater ops (unregistered alias) ────────────────────────────────
        // applygradientdescent: 2-in-1-out — true binary elementwise
        {"applygradientdescent",    BINARY_EW},

        // ── Scatter ops ──────────────────────────────────────────────────────
        // scatter_min's own exact name IS registered (OP_IMPL), but the
        // "ScatterMin" traitKey() alias has no descriptor of its own (unlike
        // ScatterMax/ScatterMul/ScatterDiv/etc., which are registered DECLARE_SYN
        // aliases) — callers that query "ScatterMin" still fall through to this row.
        {"scatter_min",         SCATTER_PARTIAL},

        // ── Linear algebra (unregistered alias) ─────────────────────────────
        {"matrixsolvels",       OP_TRAIT_FULLY_WRITING},

        // ── Misc utility ops (unregistered alias; "Assert" capitalized is the
        //    registered declarable op) ───────────────────────────────────────
        {"assert",              OP_TRAIT_FULLY_WRITING | DATADEP},

        // ── Control flow (unregistered alias; "OpScope" and the DECLARE_SYN
        //    "scope" are the registered forms — "opscope" itself is not) ─────
        {"opscope",             DATADEP},

        // ── Aliases (registered with different casing/spacing than the
        //    declarable op; declared mixed-case synonyms resolve through
        //    traitKey(), never through case folding) ─────────────────────────
        {"conditional",         DATADEP},                           // alias: Conditional
        {"diagpart",            DATA_MOVE},                         // alias: DiagPart
        {"invertpermutation",   DATA_MOVE | DATADEP},               // alias: InvertPermutation
        {"matrixdiag",          DATA_MOVE},                         // alias: MatrixDiag
        {"matrixsetdiag",       DATA_MOVE},                         // alias: MatrixSetDiag
        {"maxpool_bp",          OP_TRAIT_FULLY_WRITING | BP},       // alias: MaxPool_bp
        {"parallelconcat",      CONCAT},                            // alias: ParallelConcat
        {"scatteradd",          SCATTER_PARTIAL},                   // alias: ScatterAdd
        {"scatterdiv",          SCATTER_PARTIAL},                   // alias: ScatterDiv
        {"scattermax",          SCATTER_PARTIAL},                   // alias: ScatterMax
        {"scattermin",          SCATTER_PARTIAL},                   // alias: ScatterMin
        {"scattermul",          SCATTER_PARTIAL},                   // alias: ScatterMul
        {"scattersub",          SCATTER_PARTIAL},                   // alias: ScatterSub
        {"softplusgrad",        UNARY_ACT | BP},                    // alias: SoftplusGrad
        {"softsigngrad",        UNARY_ACT | BP},                    // alias: SoftsignGrad
        {"stopgradient",        DATA_MOVE},                         // alias: StopGradient
        {"tanhgrad",            UNARY_ACT | BP},                    // alias: TanhGrad
    }; });
    return TABLE;
}

// Only declared synonyms and mixed-case registered ops may share a trait key.
// Case folding conflates distinct contracts (notably unary pow / binary Pow,
// and scalar Equals / elementwise equals). Unknown casing remains unknown.
static std::string traitKey(const std::string& opName) {
    struct Alias { const char* name; const char* key; };
    static constexpr Alias aliases[] = {
        {"Equals", "eq_scalar"}, {"NotEquals", "neq_scalar"},
        {"GreaterOrEquals", "gte_scalar"}, {"LessOrEquals", "lte_scalar"},
        {"Div", "divide"}, {"Mul", "multiply"}, {"Sub", "subtract"},
        {"RDiv", "reversedivide"}, {"RSub", "reversesubtract"}, {"RealDiv", "realdiv"},
        {"BitCast", "bitcast"}, {"Cast", "cast"},
        {"BroadcastGradientArgs", "broadcastgradientargs"},
        {"BetaInc", "betainc"}, {"MatrixDiag", "diag"}, {"DiagPart", "diag_part"},
        {"MatrixSolveLs", "lstsq"}, {"MatrixSetDiag", "matrix_set_diag"},
        {"PolyGamma", "polygamma"}, {"Zeta", "zeta"},
        {"TensorArrayIdentityV3", "clone_list"}, {"TensorArrayV3", "create_list"},
        {"TensorArrayCreateV3", "create_list"}, {"TensorArrayGatherV3", "gather_list"},
        {"TensorArrayReadV3", "read_list"}, {"TensorArrayScatterV3", "scatter_list"},
        {"TensorArraySizeV3", "size_list"}, {"TensorArraySplitV3", "split_list"},
        {"TensorArrayConcatV3", "stack_list"}, {"TensorArrayWriteV3", "write_list"},
        {"LinearGrad", "identity_bp"}, {"ReluGrad", "relu_bp"},
        {"SoftplusGrad", "softplus_bp"}, {"SoftsignGrad", "softsign_bp"},
        {"TanhGrad", "tanh_bp"}, {"IsMax", "ismax"},
        {"AvgPool2D", "avgpool2d"}, {"AvgPool", "avgpool2d"},
        {"MaxPool2D", "maxpool2d"}, {"MaxPool", "maxpool2d"},
        {"MaxPool2D_bp", "maxpool2d_bp"}, {"MaxPool_bp", "maxpool2d_bp"},
        {"PnormPool2D", "pnormpool2d"}, {"PnormPool", "pnormpool2d"},
        {"ApplyGradientDescent", "apply_sgd"}, {"BiasAddGrad", "biasadd_bp"},
        {"Enter", "expose"}, {"StopGradient", "stop_gradient"},
        {"TestOp2i2o", "testop2i2o"}, {"ClipByValue", "clipbyvalue"},
        {"ParallelConcat", "concat"}, {"InvertPermutation", "invert_permutation"},
        {"MergeMax", "mergemax"}, {"MergeMaxIndex", "mergemaxindex"},
        {"Pack", "stack"}, {"ScatterAdd", "scatter_add"}, {"ScatterSub", "scatter_sub"},
        {"ScatterMul", "scatter_mul"}, {"ScatterDiv", "scatter_div"},
        {"ScatterMax", "scatter_max"}, {"ScatterMin", "scatter_min"},
        {"ScatterUpdate", "scatter_upd"},
        {"Where", "where"}, {"Switch", "switch"}, {"While", "while"},
        {"OpScope", "opscope"}, {"Conditional", "conditional"}, {"Return", "return"},
        {"Log1p", "log1p"}, {"Assert", "assert"}, {"Floor", "floor"},
        {"Reciprocal", "reciprocal"}
    };
    for (const auto& alias : aliases) {
        if (opName == alias.name) return alias.key;
    }
    return opName;
}

uint32_t getOpTraitsByName(const std::string& opName) {
    auto& table = getTraitTable();
    auto it = table.find(traitKey(opName));
    return (it != table.end()) ? it->second : 0;
}

}  // namespace ops
}  // namespace sd
