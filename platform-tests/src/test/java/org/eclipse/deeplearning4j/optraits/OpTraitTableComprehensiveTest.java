/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  *  See the NOTICE file distributed with this work for additional
 *  *  information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.optraits;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.OpTraits;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Comprehensive JUnit 5 coverage for the libnd4j op trait classification system.
 *
 * <p>This test exists to catch the class of regression where ops are misclassified
 * against op-local descriptor declarations using the enum in
 * {@code libnd4j/include/ops/declarable/OpDescriptor.h}. It originally guarded
 * against the drift where {@code gather}, {@code gather_nd}, and {@code repeat}
 * were unconditionally tagged {@code OP_TRAIT_VALUE_DEPENDENT_SHAPE}, causing
 * SHAPES_FROZEN {@code LIFECYCLE_ERROR} false positives on their fixed-arity
 * (iArgs-only) wiring.
 *
 * <p>{@code gather}, {@code permute}, {@code expand_dims} and {@code squeeze} have
 * since been generalized: each also supports an optional tensor-wired control input
 * (axis/permutation) whose runtime VALUE participates in shape inference, declared
 * via {@code OpDescriptor::setShapeValueInputs()}. The op-level trait bit is not
 * per-wiring, so these ops now correctly carry {@code OP_TRAIT_VALUE_DEPENDENT_SHAPE}
 * unconditionally; the per-WIRING answer (false for the fixed-arity form, true only
 * once the control tensor is wired) is resolved by
 * {@code NativePlanCompiler.cpp}'s corrective gate
 * ({@code outputShapeDependsOnInputValues &&= hasShapeValueInputs(numInputs, numIArgs)})
 * and exercised end-to-end in
 * {@code TestValueDependentShapeClassification}. {@code gather_nd} and
 * {@code repeat} have no such tensor-wired control input and remain NOT
 * value-dependent.
 *
 * <p>The mask-bit Java-side constants mirror the C++ enum {@code OpTraits} in
 * {@code OpDescriptor.h}. The tested bits (0..29) are modelled below.
 */
@DisplayName("libnd4j OpTraitTable — comprehensive trait coverage")
public class OpTraitTableComprehensiveTest {

    // ── Trait bits — keep 1:1 with OpDescriptor.h ───────────────────────────────
    private static final int OP_TRAIT_UNARY_ELEMENTWISE     = 1 << 0;
    private static final int OP_TRAIT_BINARY_ELEMENTWISE    = 1 << 1;
    private static final int OP_TRAIT_TERNARY_ELEMENTWISE   = 1 << 2;
    private static final int OP_TRAIT_REDUCTION             = 1 << 3;
    private static final int OP_TRAIT_NORMALIZATION         = 1 << 4;
    private static final int OP_TRAIT_MATMUL                = 1 << 5;
    private static final int OP_TRAIT_FULLY_WRITING         = 1 << 6;
    private static final int OP_TRAIT_VIEW_PRODUCING        = 1 << 7;
    private static final int OP_TRAIT_VALUE_DEPENDENT_SHAPE = 1 << 8;
    private static final int OP_TRAIT_DATA_DEPENDENT        = 1 << 9;
    private static final int OP_TRAIT_SHAPE_ONLY_OUTPUT     = 1 << 10;
    private static final int OP_TRAIT_ACTIVATION            = 1 << 11;
    private static final int OP_TRAIT_COMPARISON            = 1 << 12;
    private static final int OP_TRAIT_LOGICAL               = 1 << 13;
    private static final int OP_TRAIT_IDENTITY              = 1 << 14;
    private static final int OP_TRAIT_DATA_MOVEMENT         = 1 << 15;
    private static final int OP_TRAIT_CONSTANT_GENERATION   = 1 << 16;
    private static final int OP_TRAIT_ATTENTION             = 1 << 17;
    private static final int OP_TRAIT_GATHER                = 1 << 18;
    private static final int OP_TRAIT_GATHER_ND             = 1 << 19;
    private static final int OP_TRAIT_CONCAT                = 1 << 20;
    private static final int OP_TRAIT_SPLIT                 = 1 << 21;
    private static final int OP_TRAIT_SPLIT_V               = 1 << 22;
    private static final int OP_TRAIT_STACK                 = 1 << 23;
    private static final int OP_TRAIT_SLICE                 = 1 << 24;
    private static final int OP_TRAIT_TILE                  = 1 << 25;
    private static final int OP_TRAIT_SCATTER_ND            = 1 << 26;
    private static final int OP_TRAIT_SCATTER_ND_UPDATE     = 1 << 27;
    private static final int OP_TRAIT_CAST                  = 1 << 28;
    private static final int OP_TRAIT_BACKWARD              = 1 << 29;

    // ── Native-op trait query ────────────────────────────────────────────────────

    @BeforeAll
    static void initNd4jBackend() {
        // NativeOpsHolder reads native.ops from the backend properties, which
        // are only loaded once Nd4j backend discovery has run. Force it so
        // this class also passes when run standalone in a fresh JVM.
        Nd4j.getBackend();
    }

    private static int traits(String opName) {
        return NativeOpsHolder.getInstance().getDeviceNativeOps().getOpTraits(opName);
    }

    @ParameterizedTest
    @MethodSource("oneHotInvocationShapes")
    void oneHotDepthArgumentsResolveShapeControls(int numInputs, int numIArgs, boolean valueDependent) {
        assertTrue(has(traits("onehot"), OP_TRAIT_VALUE_DEPENDENT_SHAPE),
                "Tensor-depth OneHot must retain its intrinsic value-dependent trait");
        assertEquals(valueDependent, NativeOpsHolder.getInstance().getDeviceNativeOps()
                .opShapeDependsOnInputValues("onehot", numInputs, numIArgs));
    }

    static Stream<Arguments> oneHotInvocationShapes() {
        return Stream.of(
                Arguments.of(1, 2, false), // indices values never affect shape
                Arguments.of(2, 0, true),
                Arguments.of(2, 1, true),
                Arguments.of(2, 2, false), // IArg depth wins even with a tensor depth
                Arguments.of(4, 1, true),  // on/off tensors do not replace depth
                Arguments.of(4, 2, false));
    }

    private static boolean has(int bits, int bit) {
        return (bits & bit) == bit;
    }

    // ────────────────────────────────────────────────────────────────────────────
    // 1. Trait-bit enumeration — canonical representative per trait bit
    // ────────────────────────────────────────────────────────────────────────────
    static Stream<Arguments> traitBitReps() {
        return Stream.of(
                Arguments.of("UNARY_ELEMENTWISE",     "abs",              OP_TRAIT_UNARY_ELEMENTWISE),
                Arguments.of("BINARY_ELEMENTWISE",    "add",              OP_TRAIT_BINARY_ELEMENTWISE),
                Arguments.of("TERNARY_ELEMENTWISE",   "select",           OP_TRAIT_TERNARY_ELEMENTWISE),
                Arguments.of("REDUCTION",             "reduce_sum",       OP_TRAIT_REDUCTION),
                Arguments.of("NORMALIZATION",         "softmax",          OP_TRAIT_NORMALIZATION),
                Arguments.of("MATMUL",                "matmul",           OP_TRAIT_MATMUL),
                Arguments.of("FULLY_WRITING",         "abs",              OP_TRAIT_FULLY_WRITING),
                Arguments.of("VIEW_PRODUCING",        "reshape",          OP_TRAIT_VIEW_PRODUCING),
                Arguments.of("VALUE_DEPENDENT_SHAPE", "fill",             OP_TRAIT_VALUE_DEPENDENT_SHAPE),
                Arguments.of("DATA_DEPENDENT",        "unique",           OP_TRAIT_DATA_DEPENDENT),
                Arguments.of("SHAPE_ONLY_OUTPUT",     "shape_of",         OP_TRAIT_SHAPE_ONLY_OUTPUT),
                Arguments.of("ACTIVATION",            "relu",             OP_TRAIT_ACTIVATION),
                Arguments.of("COMPARISON",            "equals",           OP_TRAIT_COMPARISON),
                Arguments.of("LOGICAL",               "boolean_and",      OP_TRAIT_LOGICAL),
                Arguments.of("IDENTITY",              "identity",         OP_TRAIT_IDENTITY),
                Arguments.of("DATA_MOVEMENT",         "gather",           OP_TRAIT_DATA_MOVEMENT),
                Arguments.of("CONSTANT_GENERATION",   "range",            OP_TRAIT_CONSTANT_GENERATION),
                Arguments.of("ATTENTION",             "flash_attention",  OP_TRAIT_ATTENTION),
                Arguments.of("GATHER",                "gather",           OP_TRAIT_GATHER),
                Arguments.of("GATHER_ND",             "gather_nd",        OP_TRAIT_GATHER_ND),
                Arguments.of("CONCAT",                "concat",           OP_TRAIT_CONCAT),
                Arguments.of("SPLIT",                 "split",            OP_TRAIT_SPLIT),
                Arguments.of("SPLIT_V",               "split_v",          OP_TRAIT_SPLIT_V),
                Arguments.of("STACK",                 "stack",            OP_TRAIT_STACK),
                Arguments.of("SLICE",                 "slice",            OP_TRAIT_SLICE),
                Arguments.of("TILE",                  "tile",             OP_TRAIT_TILE),
                Arguments.of("SCATTER_ND",            "scatter_nd",       OP_TRAIT_SCATTER_ND),
                Arguments.of("SCATTER_ND_UPDATE",     "scatter_nd_update", OP_TRAIT_SCATTER_ND_UPDATE),
                Arguments.of("CAST",                  "cast",             OP_TRAIT_CAST),
                Arguments.of("BACKWARD",              "silu_bp",          OP_TRAIT_BACKWARD)
        );
    }

    @ParameterizedTest(name = "{0} represented by {1}")
    @MethodSource("traitBitReps")
    @DisplayName("every tested OpTraits bit has a representative op carrying it")
    public void testEveryTraitBitHasRepresentative(String bitName, String opName, int bit) {
        int t = traits(opName);
        assertNotEquals(0, t, "representative op '" + opName + "' returned 0 traits — "
                + "either the op is unregistered or its descriptor is missing traits");
        assertTrue(has(t, bit),
                "op '" + opName + "' should carry " + bitName + " (0x"
                        + Integer.toHexString(bit) + ") but returned 0x" + Integer.toHexString(t));
    }

    // ────────────────────────────────────────────────────────────────────────────
    // 2. Op-local descriptor contracts — declared trait subsets
    //    Each entry asserts the declared shorthand-expanded trait subset.
    //    Auto-derived bits from the class hierarchy may add more — we only check
    //    that ALL declared bits are set.
    // ────────────────────────────────────────────────────────────────────────────

    /** Bundle: op name + the traits its native descriptor declares. */
    static Stream<Arguments> fullTraitTableEntries() {
        // Group the op-local declarations into readable trait subsets.
        final int UNARY_EW          = OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING;
        final int UNARY_ACT         = UNARY_EW | OP_TRAIT_ACTIVATION;
        final int BINARY_EW         = OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING;
        final int BINARY_ACT_BP     = BINARY_EW | OP_TRAIT_ACTIVATION | OP_TRAIT_BACKWARD;
        final int BINARY_CMP        = BINARY_EW | OP_TRAIT_COMPARISON;
        final int BINARY_LOG        = BINARY_EW | OP_TRAIT_LOGICAL;
        final int TERNARY_EW        = OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING;
        final int REDUCE            = OP_TRAIT_REDUCTION | OP_TRAIT_FULLY_WRITING;
        final int NORM              = OP_TRAIT_NORMALIZATION | OP_TRAIT_FULLY_WRITING;
        final int MATMUL            = OP_TRAIT_MATMUL | OP_TRAIT_FULLY_WRITING;
        final int VIEW_SHAPE_DEP    = OP_TRAIT_VIEW_PRODUCING;
        final int VIEW              = OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_VALUE_DEPENDENT_SHAPE;
        final int VALDEP            = OP_TRAIT_VALUE_DEPENDENT_SHAPE;
        final int DATADEP           = OP_TRAIT_DATA_DEPENDENT;
        final int SHAPE_ONLY        = OP_TRAIT_SHAPE_ONLY_OUTPUT;
        final int IDENT             = OP_TRAIT_IDENTITY | OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING;
        final int DATA_MOVE         = OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_FULLY_WRITING;
        final int DATA_MOVE_VALDEP  = DATA_MOVE | OP_TRAIT_VALUE_DEPENDENT_SHAPE;
        final int CONST_GEN         = OP_TRAIT_CONSTANT_GENERATION | OP_TRAIT_FULLY_WRITING;
        final int CONST_GEN_VALDEP  = CONST_GEN | OP_TRAIT_VALUE_DEPENDENT_SHAPE;
        final int ATTN              = OP_TRAIT_ATTENTION | OP_TRAIT_FULLY_WRITING;
        final int GATHER            = DATA_MOVE | OP_TRAIT_GATHER;
        final int GATHER_ND         = DATA_MOVE | OP_TRAIT_GATHER_ND;
        final int CONCAT            = DATA_MOVE | OP_TRAIT_CONCAT;
        final int SPLIT             = DATA_MOVE | OP_TRAIT_SPLIT;
        final int SPLIT_V           = DATA_MOVE | OP_TRAIT_SPLIT_V;
        final int STACK             = DATA_MOVE | OP_TRAIT_STACK;
        final int SLICE             = DATA_MOVE_VALDEP | OP_TRAIT_SLICE;
        final int TILE              = DATA_MOVE_VALDEP | OP_TRAIT_TILE;
        final int SCATTER_PARTIAL   = OP_TRAIT_DATA_MOVEMENT;
        // scatter_nd zero-fills the whole output before scattering → full writer
        final int SCATTER_ND        = SCATTER_PARTIAL | OP_TRAIT_SCATTER_ND | OP_TRAIT_FULLY_WRITING;
        // scatter_nd_update does output->assign(input) → full writer, not partial
        final int SCATTER_ND_UPDATE = SCATTER_PARTIAL | OP_TRAIT_SCATTER_ND_UPDATE | OP_TRAIT_FULLY_WRITING;

        return Stream.of(
                // ── Unary elementwise math ─────────────────────────────
                Arguments.of("abs", UNARY_EW),
                Arguments.of("neg", UNARY_EW),
                Arguments.of("exp", UNARY_EW),
                Arguments.of("log", UNARY_EW),
                Arguments.of("log1p", UNARY_EW),
                Arguments.of("sqrt", UNARY_EW),
                Arguments.of("rsqrt", UNARY_EW),
                Arguments.of("square", UNARY_EW),
                Arguments.of("reciprocal", UNARY_EW),
                Arguments.of("ceil", UNARY_EW),
                Arguments.of("floor", UNARY_EW),
                Arguments.of("round", UNARY_EW),
                Arguments.of("sign", UNARY_EW),
                Arguments.of("erf", UNARY_EW),
                Arguments.of("erfc", UNARY_EW),
                Arguments.of("sin", UNARY_EW),
                Arguments.of("cos", UNARY_EW),
                Arguments.of("asin", UNARY_EW),
                Arguments.of("acos", UNARY_EW),
                Arguments.of("atan", UNARY_EW),
                Arguments.of("sinh", UNARY_EW),
                Arguments.of("cosh", UNARY_EW),
                Arguments.of("asinh", UNARY_EW),
                Arguments.of("acosh", UNARY_EW),
                Arguments.of("atanh", UNARY_EW),

                // ── Activations ────────────────────────────────────────
                Arguments.of("relu", UNARY_ACT),
                Arguments.of("relu6", UNARY_ACT),
                Arguments.of("leakyrelu", UNARY_ACT),
                Arguments.of("elu", UNARY_ACT),
                Arguments.of("selu", UNARY_ACT),
                Arguments.of("gelu", UNARY_ACT),
                Arguments.of("sigmoid", UNARY_ACT),
                Arguments.of("tanh", UNARY_ACT),
                Arguments.of("softsign", UNARY_ACT),
                Arguments.of("softplus", UNARY_ACT),
                Arguments.of("swish", UNARY_ACT),
                Arguments.of("silu", UNARY_ACT),
                Arguments.of("mish", UNARY_ACT),
                Arguments.of("hard_sigmoid", UNARY_ACT),
                Arguments.of("hardtanh", UNARY_ACT),
                Arguments.of("fused_gelu", UNARY_ACT),

                // ── Logical unary ──────────────────────────────────────
                Arguments.of("boolean_not", UNARY_EW | OP_TRAIT_LOGICAL),

                // ── Identity/cast/clip ─────────────────────────────────
                Arguments.of("identity", IDENT),
                Arguments.of("assign", BINARY_EW),
                Arguments.of("cast", UNARY_EW | OP_TRAIT_CAST),
                Arguments.of("clipbyvalue", UNARY_EW),

                // ── Binary elementwise ─────────────────────────────────
                Arguments.of("add", BINARY_EW),
                Arguments.of("subtract", BINARY_EW),
                Arguments.of("multiply", BINARY_EW),
                Arguments.of("divide", BINARY_EW),
                Arguments.of("floormod", BINARY_EW),
                Arguments.of("floordiv", BINARY_EW),
                Arguments.of("reversedivide", BINARY_EW),
                Arguments.of("reversesubtract", BINARY_EW),
                Arguments.of("squaredsubtract", BINARY_EW),
                Arguments.of("add_scalar", BINARY_EW),
                Arguments.of("sub_scalar", BINARY_EW),
                Arguments.of("mul_scalar", BINARY_EW),
                Arguments.of("div_scalar", BINARY_EW),
                Arguments.of("rsub_scalar", BINARY_EW),
                Arguments.of("rdiv_scalar", BINARY_EW),
                Arguments.of("Pow", BINARY_EW),
                Arguments.of("pow", UNARY_EW),
                Arguments.of("min_pairwise", BINARY_EW),
                Arguments.of("max_pairwise", BINARY_EW),
                // atan2 is registered as the broadcastable op tf_atan2 (BroadcastableOp
                // derives BINARY_ELEMENTWISE | FULLY_WRITING on its descriptor).
                Arguments.of("tf_atan2", BINARY_EW),
                Arguments.of("maximum", BINARY_EW),
                Arguments.of("minimum", BINARY_EW),
                Arguments.of("mod", BINARY_EW),
                Arguments.of("swish_mul", BINARY_EW),

                // ── Binary comparison ──────────────────────────────────
                Arguments.of("equals", BINARY_CMP),
                Arguments.of("not_equals", BINARY_CMP),
                Arguments.of("less", BINARY_CMP),
                Arguments.of("less_equal", BINARY_CMP),
                Arguments.of("greater", BINARY_CMP),
                Arguments.of("greater_equal", BINARY_CMP),

                // ── Binary logical ─────────────────────────────────────
                Arguments.of("boolean_and", BINARY_LOG),
                Arguments.of("boolean_or", BINARY_LOG),
                Arguments.of("boolean_xor", BINARY_LOG),

                // ── Ternary elementwise ────────────────────────────────
                Arguments.of("where", TERNARY_EW | OP_TRAIT_DATA_DEPENDENT),
                Arguments.of("select", TERNARY_EW),

                // ── Matrix ops ─────────────────────────────────────────
                Arguments.of("matmul", MATMUL),
                Arguments.of("mmul", MATMUL),
                Arguments.of("batched_gemm", MATMUL),
                Arguments.of("tensormmul", MATMUL),
                Arguments.of("fp8_matmul", MATMUL),
                Arguments.of("smooth_quant", MATMUL),
                Arguments.of("awq_matmul", MATMUL),
                Arguments.of("column_parallel_linear", MATMUL),
                Arguments.of("row_parallel_linear", MATMUL),
                Arguments.of("multi_lora_matmul", MATMUL),
                Arguments.of("fused_gemm_swiglu", MATMUL),

                // ── Reductions ─────────────────────────────────────────
                Arguments.of("reduce_sum", REDUCE),
                Arguments.of("reduce_mean", REDUCE),
                Arguments.of("reduce_max", REDUCE),
                Arguments.of("reduce_min", REDUCE),
                Arguments.of("reduce_prod", REDUCE),
                Arguments.of("reduce_norm1", REDUCE),
                Arguments.of("reduce_norm2", REDUCE),
                Arguments.of("reduce_logsumexp", REDUCE),
                Arguments.of("reduce_variance", REDUCE),
                Arguments.of("reduce_stdev", REDUCE),
                Arguments.of("sum", REDUCE),
                Arguments.of("mean", REDUCE),
                Arguments.of("max", REDUCE),
                Arguments.of("min", REDUCE),
                Arguments.of("prod", REDUCE),
                Arguments.of("norm1", REDUCE),
                Arguments.of("norm2", REDUCE),
                Arguments.of("normmax", REDUCE),
                Arguments.of("argmax", REDUCE),
                Arguments.of("argmin", REDUCE),

                // ── Normalization ──────────────────────────────────────
                Arguments.of("softmax", NORM),
                Arguments.of("log_softmax", NORM),
                Arguments.of("layer_norm", NORM),
                Arguments.of("fused_layer_norm", NORM),
                Arguments.of("batchnorm", NORM),
                Arguments.of("rms_norm", NORM),
                Arguments.of("rms_norm_linear", NORM),
                Arguments.of("normalize_moments", NORM),

                // ── Attention ──────────────────────────────────────────
                Arguments.of("onnx_multi_head_attention", ATTN),
                Arguments.of("dot_product_attention_v2", ATTN),
                Arguments.of("flash_attention", ATTN),
                Arguments.of("multi_head_dot_product_attention", ATTN),
                Arguments.of("multi_head_attention", ATTN),

                // ── Token sampling ─────────────────────────────────────
                Arguments.of("token_sample", OP_TRAIT_FULLY_WRITING),

                // ── View / view-shape-dep ──────────────────────────────
                Arguments.of("reshape", VIEW),
                Arguments.of("reshape_no_copy", VIEW),
                Arguments.of("strided_slice", VIEW | OP_TRAIT_SLICE),
                Arguments.of("expand_dims", VIEW_SHAPE_DEP),
                Arguments.of("squeeze", VIEW_SHAPE_DEP),
                Arguments.of("flatten", CONCAT),
                Arguments.of("flatten_2d", VIEW_SHAPE_DEP),
                Arguments.of("permute", VIEW_SHAPE_DEP),

                // ── Shape-determined data movement ────────────────────
                Arguments.of("gather", GATHER),
                Arguments.of("gather_nd", GATHER_ND),
                Arguments.of("concat", CONCAT),
                Arguments.of("stack", STACK),
                Arguments.of("split", SPLIT),
                Arguments.of("split_v", SPLIT_V),
                Arguments.of("repeat", DATA_MOVE),

                // ── Value-dependent data movement ─────────────────────
                Arguments.of("slice", SLICE),
                Arguments.of("tile", TILE),
                Arguments.of("pad", DATA_MOVE_VALDEP),
                Arguments.of("fill", DATA_MOVE_VALDEP),
                Arguments.of("broadcast_to", DATA_MOVE_VALDEP),
                Arguments.of("scatter_nd", SCATTER_ND),
                Arguments.of("scatter_nd_update", SCATTER_ND_UPDATE),
                Arguments.of("range", CONST_GEN_VALDEP),
                Arguments.of("linspace", CONST_GEN_VALDEP),
                Arguments.of("create", CONST_GEN_VALDEP),

                // ── Data-dependent ops ─────────────────────────────────
                Arguments.of("unique", DATADEP),
                Arguments.of("non_max_suppression", DATADEP),
                Arguments.of("non_max_suppression_v3", DATADEP),

                // ── Shape-only output ─────────────────────────────────
                Arguments.of("shape_of", SHAPE_ONLY | CONST_GEN),
                Arguments.of("size_at", SHAPE_ONLY | CONST_GEN),
                Arguments.of("rank", SHAPE_ONLY | CONST_GEN),
                // Fill ops: CONST_GEN only, without SHAPE_ONLY, so that
                // these ops run inside the captured CUDA graph and _writeSpecial
                // is recorded (preventing spurious H2D zeroing on replay).
                Arguments.of("zeros_like", CONST_GEN),
                Arguments.of("zeros_as", CONST_GEN),
                Arguments.of("zeroslike", CONST_GEN),
                Arguments.of("ones_like", CONST_GEN),
                Arguments.of("ones_as", CONST_GEN),
                Arguments.of("oneslike", CONST_GEN),
                Arguments.of("fill_as", CONST_GEN),
                Arguments.of("fill_like", CONST_GEN),
                Arguments.of("filllike", CONST_GEN),

                // ── LLM attention (fwd + bp) ──────────────────────────
                Arguments.of("dot_product_attention", ATTN),
                Arguments.of("dot_product_attention_bp", ATTN),
                Arguments.of("dot_product_attention_v2_bp", ATTN),
                Arguments.of("multi_head_dot_product_attention_bp", ATTN),
                Arguments.of("flash_attention_bp", ATTN),
                Arguments.of("grouped_query_attention", ATTN),
                Arguments.of("grouped_query_attention_bp", ATTN),
                Arguments.of("sliding_window_attention", ATTN),
                Arguments.of("shared_kv_attention", ATTN),
                Arguments.of("windowed_attention", ATTN),
                Arguments.of("paged_attention_forward", ATTN),
                Arguments.of("turbo_quant_attention", ATTN),
                Arguments.of("two_way_cross_attention", ATTN),
                Arguments.of("two_way_cross_attention_bp", ATTN),
                Arguments.of("vlm_cross_attention", ATTN),
                Arguments.of("apply_alibi", ATTN),
                // The ALiBi form's scalar input carries the sequence length as its VALUE
                // (setShapeValueInputs({0})), so the op is value-dependent-shape; the per-wiring
                // gate resolves the learned (index-table) form per instance.
                Arguments.of("relative_position_bias", ATTN | OP_TRAIT_VALUE_DEPENDENT_SHAPE),

                // ── KV cache ──────────────────────────────────────────
                // kv_cache_update's output shapes are the cache input shapes: DATA_MOVE, not VALDEP.
                Arguments.of("kv_cache_update", DATA_MOVE),
                // kv_cache_quantize quantizes its input: its shape fn reads only shape metadata and
                // iArgs (not VALDEP) and both outputs are functions of the input values, where
                // CONSTANT_GENERATION states an output independent of the inputs. A full-writing
                // kernel and nothing more; testDataConsumingOpsAreNotConstantGeneration pins the
                // absent bits.
                Arguments.of("kv_cache_quantize", OP_TRAIT_FULLY_WRITING),
                // kv_cache_dequantize takes two required inputs (the codes and one scale per row) and an INT4 code
                // holds two elements, so it is not a same-position map of one input: UnaryElementwiseTraitContractTest
                // pins the absent UNARY_ELEMENTWISE bit.
                Arguments.of("kv_cache_dequantize", OP_TRAIT_FULLY_WRITING),
                Arguments.of("fp8_quantize", OP_TRAIT_FULLY_WRITING),
                Arguments.of("fp8_dequantize", OP_TRAIT_FULLY_WRITING),
                // paged_kv_append's output is a VIEW of input 0 (ARRAY_COPY_OFFSET_INPUT_0):
        // shape comes from the input shape only, so it is DATA_MOVE, not VALDEP.
        Arguments.of("paged_kv_append", DATA_MOVE),

                // ── Rotary / positional embedding ─────────────────────
                // Rotary embeddings are pairwise data transforms, not
                // normalizations (no statistics reduced) — DATA_MOVEMENT
                // family, consistent across the whole rope family.
                Arguments.of("rope", DATA_MOVE),
                Arguments.of("rope_bp", DATA_MOVE),
                Arguments.of("fused_rope", DATA_MOVE),
                Arguments.of("fused_rope_bp", DATA_MOVE),
                Arguments.of("dual_rope", DATA_MOVE),

                // ── Normalization backprop / fused variants ───────────
                Arguments.of("rms_norm_bp", NORM),
                Arguments.of("rms_norm_linear_bp", NORM),
                Arguments.of("fused_layer_norm_bp", NORM),
                Arguments.of("fused_rms_norm_swiglu", NORM),
                Arguments.of("fused_rms_norm_swiglu_bp", NORM),

                // ── Fused GEMM / SwiGLU ───────────────────────────────
                Arguments.of("fused_gemm_swiglu_bp", MATMUL),

                // ── Activation backprop + novel activations ───────────
                Arguments.of("silu_bp", BINARY_ACT_BP),
                Arguments.of("fused_gelu_bp", BINARY_ACT_BP),
                Arguments.of("squared_relu", UNARY_ACT),
                Arguments.of("squared_relu_bp", BINARY_ACT_BP),
                Arguments.of("gated_delta_rule", OP_TRAIT_FULLY_WRITING),

                // ── Mamba / selective scan / SSM / causal conv ────────
                Arguments.of("gated_delta_net_block", REDUCE),
                Arguments.of("selective_scan", REDUCE),
                Arguments.of("mamba2_ssm", REDUCE),
                Arguments.of("causal_conv1d", OP_TRAIT_FULLY_WRITING),

                // ── Fused training kernels ────────────────────────────
                Arguments.of("fused_bias_dropout_residual", TERNARY_EW),
                Arguments.of("fused_elementwise_chain", UNARY_EW),
                Arguments.of("swish_mul_bp", BINARY_EW),
                // a row softmax of (input - center) / temperature, not elementwise
                Arguments.of("center_and_sharpen", NORM),
                Arguments.of("center_and_sharpen_bp", NORM | OP_TRAIT_BACKWARD),
                Arguments.of("ema_update", DATA_MOVE),
                Arguments.of("ema_update_bp", DATA_MOVE),
                // dAlpha is a reduction over the input dimensions, so prelu_bp states the reduction category
                // (as maximum_bp and biasadd_bp do), not an elementwise one
                Arguments.of("prelu_bp", REDUCE | OP_TRAIT_ACTIVATION | OP_TRAIT_BACKWARD),
                // crelu concatenates relu(x) and relu(-x) on the last axis (the output's last extent is twice the
                // input's) and crelu_bp takes the gradient of that doubled output as a second required input, so
                // neither is a same-position map of one input: they keep ACTIVATION, not UNARY_ELEMENTWISE
                Arguments.of("crelu", OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION),
                Arguments.of("crelu_bp", OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION | OP_TRAIT_BACKWARD),
                // relu(x * w + b): three required inputs and a matrix-shaped output, an activation epilogue on a GEMM
                Arguments.of("relu_layer", OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION),
                // a GLU output element reads the gate and the up element `half` apart and the last extent halves
                Arguments.of("swiglu", OP_TRAIT_FULLY_WRITING),
                Arguments.of("geglu", OP_TRAIT_FULLY_WRITING),
                Arguments.of("reglu", OP_TRAIT_FULLY_WRITING),
                // bitcast re-reads the same bytes at another width, so the last extent changes with the width ratio
                Arguments.of("bitcast", OP_TRAIT_FULLY_WRITING | OP_TRAIT_CAST),
                // identity_bp returns its gradient input (input 1), not a map of input 0
                Arguments.of("identity_bp", OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD),
                // the dropout family draws a mask and (backward) takes the mask and the gradient as inputs, so none of
                // it is a same-position map of one input: UnaryElementwiseTraitContractTest pins the absent
                // UNARY_ELEMENTWISE bit. These rows are a subset check and pin the full write; any other bit the
                // forward ops declare (CONSTANT_GENERATION, STATEFUL) is neither required nor forbidden here.
                Arguments.of("dropout", OP_TRAIT_FULLY_WRITING),
                Arguments.of("dropout_bp", OP_TRAIT_FULLY_WRITING | OP_TRAIT_BACKWARD),
                Arguments.of("alpha_dropout", OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION),
                Arguments.of("alpha_dropout_bp", OP_TRAIT_FULLY_WRITING | OP_TRAIT_ACTIVATION | OP_TRAIT_BACKWARD),
                // min / max are per-channel operands read at the last-axis coordinate: three required inputs
                Arguments.of("fake_quant_with_min_max_vars_per_channel", TERNARY_EW),
                // a layer normalization of the last axis, and a normalization over channel groups
                Arguments.of("vlm_vision_encode", NORM),
                Arguments.of("group_norm", NORM),

                // ── Audio ─────────────────────────────────────────────
                // a_weighting scales each element by the weight of its own frequency, audio_normalize rescales a
                // signal by its own statistic, and mel_filterbank produces the filter bank from its arguments alone
                Arguments.of("a_weighting", UNARY_EW),
                Arguments.of("audio_normalize", NORM),
                Arguments.of("mel_filterbank", CONST_GEN),
                // chroma_features folds the frequency axis from bins into numChroma bins: a reduction. The spectral
                // transforms below carry OP_TRAIT_SPECTRAL (bit 48, beyond this table's 32-bit masks:
                // testSpectralOpsDeclareTheSpectralCategory), and fully write their outputs.
                Arguments.of("chroma_features", REDUCE),
                Arguments.of("dft", OP_TRAIT_FULLY_WRITING),
                Arguments.of("stft", OP_TRAIT_FULLY_WRITING | OP_TRAIT_VALUE_DEPENDENT_SHAPE),
                Arguments.of("mel_spectrogram", OP_TRAIT_FULLY_WRITING),
                Arguments.of("mfcc", OP_TRAIT_FULLY_WRITING),
                Arguments.of("whisper_mel_spectrogram", OP_TRAIT_FULLY_WRITING),
                Arguments.of("griffin_lim", OP_TRAIT_FULLY_WRITING),
                Arguments.of("audio_resample", OP_TRAIT_FULLY_WRITING),

                // ── Quantization / adapter matmuls ────────────────────
                Arguments.of("quantized_matmul", MATMUL),
                Arguments.of("dora_matmul", MATMUL),
                Arguments.of("dora_matmul_bp", MATMUL),
                Arguments.of("lora_matmul", MATMUL),
                Arguments.of("lora_matmul_bp", MATMUL),
                Arguments.of("loha_matmul", MATMUL),
                Arguments.of("loha_matmul_bp", MATMUL),
                Arguments.of("lokr_matmul", MATMUL),
                Arguments.of("lokr_matmul_bp", MATMUL),

                // ── GGML / per-layer embedding / misc ─────────────────
                // decoding packed GGML blocks is a data movement whose output extents come from iArgs, so it is
                // not a same-position map of its (byte) input; the descriptor declares FULLY_WRITING | DATA_MOVEMENT
                Arguments.of("ggml_dequantize", DATA_MOVE),
                Arguments.of("per_layer_embedding", DATA_MOVE_VALDEP)
        );
    }

    @ParameterizedTest(name = "{0} must declare 0x{1}")
    @MethodSource("fullTraitTableEntries")
    @DisplayName("every OpTraitTable entry declares at least its expected trait subset")
    public void testDeclaredTraitSubset(String opName, int expected) {
        int actual = traits(opName);
        assertNotEquals(0, actual,
                "op '" + opName + "' is missing from the trait table (getOpTraits returned 0)");
        assertEquals(expected, actual & expected,
                () -> "op '" + opName + "' is missing declared trait bits. "
                        + "expected ⊆ actual — expected=0x" + Integer.toHexString(expected)
                        + " actual=0x" + Integer.toHexString(actual)
                        + " missing=0x" + Integer.toHexString(expected & ~actual));
    }

    // ────────────────────────────────────────────────────────────────────────────
    // 3. Regression — gather/gather_nd/repeat must NOT be VALUE_DEPENDENT_SHAPE
    //    (the SHAPES_FROZEN LIFECYCLE_ERROR regression we just fixed)
    // ────────────────────────────────────────────────────────────────────────────

    static List<String> nonValdepOps() {
        return Arrays.asList(
                // gather_nd has no optional tensor-wired control input (indices alone
                // determine output rank via indices.shape, never a VALUE read) — stays
                // NOT value-dependent even after the gather/permute generalization below.
                "gather_nd", "repeat",
                "concat", "stack", "split", "split_v",
                "fill_as", "fill_like", "filllike",
                "flatten", "flatten_2d",
                // in-place KV writes whose output is a view of an input — shape
                // from input shape + iArgs only (SHAPES_FROZEN false-positive
                // regression family, same root cause as gather_nd above)
                "kv_scatter", "paged_kv_append",
                // kv_cache_update's shape fn returns the cache shapes; startPos (iArg 0)
                // only selects the written rows
                "kv_cache_update",
                // kv_cache_quantize's shape fn reads only the input's shape metadata and the
                // inline-scale iArg (INT_ARG(1)); the values being quantized never size an output
                "kv_cache_quantize");
    }

    @ParameterizedTest(name = "{0} is NOT value-dependent")
    @MethodSource("nonValdepOps")
    @DisplayName("regression: shape-determined ops must NOT carry OP_TRAIT_VALUE_DEPENDENT_SHAPE")
    public void testShapeDeterminedOpsAreNotValdep(String opName) {
        int t = traits(opName);
        assertNotEquals(0, t, "op '" + opName + "' is missing from the trait table");
        assertFalse(has(t, OP_TRAIT_VALUE_DEPENDENT_SHAPE),
                "op '" + opName + "' MUST NOT carry OP_TRAIT_VALUE_DEPENDENT_SHAPE. "
                        + "Its output shape comes from input shapes + iArgs only; tagging it as "
                        + "value-dep causes SHAPES_FROZEN LIFECYCLE_ERROR false positives "
                        + "when input shapes change. actual=0x" + Integer.toHexString(t));
    }

    // ────────────────────────────────────────────────────────────────────────────
    // 3b. Regression — ops whose outputs are functions of their input values must NOT
    //     be CONSTANT_GENERATION (an output independent of the inputs)
    // ────────────────────────────────────────────────────────────────────────────

    static List<String> dataConsumingOps() {
        return Arrays.asList(
                // Quantizes input 0 into INT8 codes plus per-row scales. A bulk trait annotation
                // once bucketed it with the create ops as CONSTANT_GENERATION | VALUE_DEPENDENT_SHAPE.
                "kv_cache_quantize");
    }

    @ParameterizedTest(name = "{0} is NOT constant generation")
    @MethodSource("dataConsumingOps")
    @DisplayName("regression: input-consuming ops must NOT carry OP_TRAIT_CONSTANT_GENERATION")
    public void testDataConsumingOpsAreNotConstantGeneration(String opName) {
        int t = traits(opName);
        assertNotEquals(0, t, "op '" + opName + "' is missing from the trait table");
        assertFalse(has(t, OP_TRAIT_CONSTANT_GENERATION),
                "op '" + opName + "' MUST NOT carry OP_TRAIT_CONSTANT_GENERATION. "
                        + "Its outputs are functions of its input values, while the trait states an "
                        + "output independent of the inputs: the plan treats such a slot as transparent "
                        + "when merging small segments and silently rebuilds a stale cached output. "
                        + "actual=0x" + Integer.toHexString(t));
    }

    // ────────────────────────────────────────────────────────────────────────────
    // 4. Positive: ops that SHOULD be VALUE_DEPENDENT_SHAPE
    // ────────────────────────────────────────────────────────────────────────────

    static List<String> valdepOps() {
        // NOTE: scatter_nd / scatter_nd_update are NOT in this list — the C++ table
        // defines them as SCATTER_PARTIAL | OP_TRAIT_SCATTER_ND (no VALDEP). Their
        // output shape equals the `shape` input values ONLY when that arg is a
        // tensor, but the op's first positional input carries the output-shape
        // template, not tensor data. Keeping them value-dep would cause the
        // same SHAPES_FROZEN false positive we are guarding against.
        return Arrays.asList(
                "fill", "broadcast_to", "range", "linspace",
                "pad", "reshape", "reshape_no_copy", "strided_slice",
                "create",
                "slice", "tile",
                "per_layer_embedding",
                // Op-level trait only — each also supports a fixed-arity (iArgs-only)
                // wiring that is NOT value-dependent; the per-wiring answer is resolved
                // by setShapeValueInputs()'s numInputs-aware gating (see
                // TestValueDependentShapeClassification for the wiring-aware assertions).
                "gather", "permute", "transpose", "top_k",
                "expand_dims", "squeeze");
    }

    @ParameterizedTest(name = "{0} IS value-dependent")
    @MethodSource("valdepOps")
    @DisplayName("value-dependent ops MUST carry OP_TRAIT_VALUE_DEPENDENT_SHAPE")
    public void testValdepOpsCarryValdep(String opName) {
        int t = traits(opName);
        assertNotEquals(0, t, "op '" + opName + "' is missing from the trait table");
        assertTrue(has(t, OP_TRAIT_VALUE_DEPENDENT_SHAPE),
                "op '" + opName + "' MUST carry OP_TRAIT_VALUE_DEPENDENT_SHAPE. "
                        + "Its output shape depends on input TENSOR data. actual=0x" + Integer.toHexString(t));
    }

    @ParameterizedTest(name = "data-dependent op: {0}")
    @ValueSource(strings = {"unique", "non_max_suppression", "non_max_suppression_v3"})
    @DisplayName("unique / NMS must be DATA_DEPENDENT (variable-length output)")
    public void testDataDependentOps(String opName) {
        int t = traits(opName);
        assertTrue(has(t, OP_TRAIT_DATA_DEPENDENT),
                "op '" + opName + "' must carry OP_TRAIT_DATA_DEPENDENT");
    }

    // ────────────────────────────────────────────────────────────────────────────
    // 5. Unknown op → 0, no throw
    // ────────────────────────────────────────────────────────────────────────────
    @Test
    @DisplayName("case-sensitive trait lookup distinguishes legacy unary pow and custom binary Pow")
    public void testPowNamesHaveDistinctArityTraits() {
        int unary = traits("pow");
        int binary = traits("Pow");
        assertTrue(has(unary, OP_TRAIT_UNARY_ELEMENTWISE), "legacy pow is unary");
        assertEquals(0, unary & OP_TRAIT_BINARY_ELEMENTWISE, "legacy pow must not inherit binary Pow traits");
        assertTrue(has(binary, OP_TRAIT_BINARY_ELEMENTWISE), "custom Pow is binary");
        assertEquals(0, binary & OP_TRAIT_UNARY_ELEMENTWISE, "custom Pow must not inherit unary pow traits");
        assertEquals(0, traits("POW"), "made-up uppercase POW must remain unknown");
        assertEquals(0, traits("rElU"), "arbitrary casing must not match relu");
        assertEquals(traits("multiply"), traits("Mul"), "declared Mul synonym keeps its traits");
        assertEquals(traits("eq_scalar"), traits("Equals"), "Equals is the scalar predicate synonym");
    }

    @ParameterizedTest(name = "fabricated name {0} is not a trait key")
    @ValueSource(strings = {
            "logical_not", "logical_and", "logical_or",
            "subtract_scalar", "multiply_scalar", "divide_scalar",
            "atan2", "multiply_no_nan", "batch_norm", "fused_two_layer_mlp"})
    @DisplayName("trait lookup answers only exact native op names and declared synonyms")
    public void testFabricatedNamesHaveNoTraits(String fabricatedName) {
        // None of these spellings is a registered declarable op, a legacy op name, or a
        // declared synonym (the native ops are boolean_not/boolean_and/boolean_or,
        // sub_scalar/mul_scalar/div_scalar, tf_atan2 and batchnorm). A table row for them
        // would advertise a classification no runtime op can carry.
        assertEquals(0, traits(fabricatedName),
                "'" + fabricatedName + "' is not a native op name and must not resolve to traits");
    }

    @Test
    @DisplayName("getOpTraits(unknown) returns 0 and does not throw")
    public void testUnknownOpReturnsZero() {
        int t = traits("this_op_does_not_exist_xyz_abc_def");
        assertEquals(0, t, "unknown op should return 0 traits (got 0x"
                + Integer.toHexString(t) + ")");
    }

    // ────────────────────────────────────────────────────────────────────────────
    // 6. Trait combinators — pairs of bits that MUST co-occur
    // ────────────────────────────────────────────────────────────────────────────
    @Test
    @DisplayName("every OP_TRAIT_GATHER op also carries OP_TRAIT_DATA_MOVEMENT")
    public void testGatherImpliesDataMovement() {
        for (String op : new String[]{"gather"}) {
            int t = traits(op);
            assertTrue(has(t, OP_TRAIT_GATHER),    op + " should have GATHER");
            assertTrue(has(t, OP_TRAIT_DATA_MOVEMENT), op + " should have DATA_MOVEMENT");
            assertTrue(has(t, OP_TRAIT_FULLY_WRITING), op + " should have FULLY_WRITING");
        }
        for (String op : new String[]{"gather_nd"}) {
            int t = traits(op);
            assertTrue(has(t, OP_TRAIT_GATHER_ND), op + " should have GATHER_ND");
            assertTrue(has(t, OP_TRAIT_DATA_MOVEMENT), op + " should have DATA_MOVEMENT");
            assertTrue(has(t, OP_TRAIT_FULLY_WRITING), op + " should have FULLY_WRITING");
        }
    }

    /**
     * A Fourier-family transform, a spectrogram built on one, phase recovery and the windowed-sinc resampler fold a
     * whole frame or kernel window per output element: the spectral category, and none of the per-element, reduction
     * or normalization categories a consumer would route them by. The bit is 48, beyond the 32-bit masks the rest of
     * this class compares, so it is read through OpTraits' 64-bit mask.
     */
    @Test
    @DisplayName("spectral transforms declare OP_TRAIT_SPECTRAL and no elementwise/reduction/normalization category")
    public void testSpectralOpsDeclareTheSpectralCategory() {
        String[] ops = {"dft", "stft", "mel_spectrogram", "mfcc", "whisper_mel_spectrogram", "griffin_lim",
                "audio_resample"};
        final int otherCategories = OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_BINARY_ELEMENTWISE
                | OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_REDUCTION | OP_TRAIT_NORMALIZATION;
        for (String op : ops) {
            assertTrue(OpTraits.has(op, OpTraits.SPECTRAL), op + " should declare SPECTRAL");
            assertTrue(OpTraits.has(op, OP_TRAIT_FULLY_WRITING), op + " should declare FULLY_WRITING");
            assertEquals(0, traits(op) & otherCategories,
                    op + " is a spectral transform, not an elementwise/reduction/normalization op");
        }
        // The bit is a category of its own: an op outside the family does not carry it.
        for (String op : new String[]{"mel_filterbank", "a_weighting", "audio_normalize", "chroma_features",
                "relu", "reduce_sum", "layer_norm"}) {
            assertFalse(OpTraits.has(op, OpTraits.SPECTRAL), op + " is not a spectral transform");
        }
        // chroma_features sums spectrogram bins into numChroma bins along the frequency axis.
        assertTrue(has(traits("chroma_features"), OP_TRAIT_REDUCTION), "chroma_features should declare REDUCTION");
    }

    @Test
    @DisplayName("every attention op carries OP_TRAIT_FULLY_WRITING")
    public void testAttentionImpliesFullyWriting() {
        String[] ops = {
                "onnx_multi_head_attention", "dot_product_attention_v2", "flash_attention",
                "multi_head_dot_product_attention", "multi_head_attention",
                "dot_product_attention", "dot_product_attention_bp", "dot_product_attention_v2_bp",
                "multi_head_dot_product_attention_bp", "flash_attention_bp",
                "grouped_query_attention", "grouped_query_attention_bp",
                "sliding_window_attention", "shared_kv_attention", "windowed_attention",
                "paged_attention_forward", "turbo_quant_attention",
                "two_way_cross_attention", "two_way_cross_attention_bp",
                "vlm_cross_attention", "apply_alibi", "relative_position_bias"
        };
        for (String op : ops) {
            int t = traits(op);
            assertTrue(has(t, OP_TRAIT_ATTENTION), op + " should have ATTENTION");
            assertTrue(has(t, OP_TRAIT_FULLY_WRITING), op + " should have FULLY_WRITING");
        }
    }

    @Test
    @DisplayName("forward unary activations carry UNARY_ELEMENTWISE + FULLY_WRITING")
    public void testActivationImpliesUnary() {
        String[] ops = {
                "relu", "relu6", "leakyrelu", "elu", "selu", "gelu", "sigmoid", "tanh",
                "softsign", "softplus", "swish", "silu", "mish", "hard_sigmoid",
                "hardtanh", "fused_gelu", "squared_relu"
        };
        for (String op : ops) {
            int t = traits(op);
            assertTrue(has(t, OP_TRAIT_ACTIVATION), op + " should have ACTIVATION");
            assertTrue(has(t, OP_TRAIT_UNARY_ELEMENTWISE), op + " should have UNARY_ELEMENTWISE");
            assertTrue(has(t, OP_TRAIT_FULLY_WRITING), op + " should have FULLY_WRITING");
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"silu_bp", "fused_gelu_bp", "squared_relu_bp"})
    @DisplayName("activation backprop consumes values and upstream gradients")
    public void testActivationBackwardIsBinary(String op) {
        int t = traits(op);
        assertTrue(has(t, OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_ACTIVATION
                | OP_TRAIT_BACKWARD | OP_TRAIT_FULLY_WRITING),
                op + " must carry binary activation backward traits");
        assertFalse(has(t, OP_TRAIT_UNARY_ELEMENTWISE), op + " must not be unary");
    }

    @Test
    @DisplayName("assignment is broadcastable binary, not unary identity")
    public void testAssignmentIsBinary() {
        int t = traits("assign");
        assertTrue(has(t, OP_TRAIT_BINARY_ELEMENTWISE | OP_TRAIT_FULLY_WRITING));
        assertEquals(0, t & (OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_IDENTITY));
    }

    @Test
    @DisplayName("variadic flatten copies and concatenates rather than producing a view")
    public void testFlattenIsDataMovement() {
        int t = traits("flatten");
        assertTrue(has(t, OP_TRAIT_DATA_MOVEMENT | OP_TRAIT_CONCAT | OP_TRAIT_FULLY_WRITING));
        assertEquals(0, t & (OP_TRAIT_VIEW_PRODUCING | OP_TRAIT_VALUE_DEPENDENT_SHAPE));
    }

    @Test
    @DisplayName("gated delta rule is a recurrent state update, not elementwise activation")
    public void testGatedDeltaRuleIsNotElementwise() {
        int t = traits("gated_delta_rule");
        assertTrue(has(t, OP_TRAIT_FULLY_WRITING));
        assertEquals(0, t & (OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_BINARY_ELEMENTWISE
                | OP_TRAIT_TERNARY_ELEMENTWISE | OP_TRAIT_ACTIVATION));
    }

    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"causal_conv1d", "causal_conv1d_with_prefix"})
    @DisplayName("causal conv reads a window of the time axis, so it is not elementwise; only causal_conv1d writes every output element")
    public void testCausalConvIsNotElementwise(String op) {
        int t = traits(op);
        // causal_conv1d writes every element of every output. causal_conv1d_with_prefix leaves the prefixOut
        // slots at or past min(actualLen, L) untouched (helpers/causal_conv1d.h), so it must not claim
        // FULLY_WRITING: the plan pre-zeroes the outputs of an op that does not.
        assertEquals("causal_conv1d".equals(op), has(t, OP_TRAIT_FULLY_WRITING),
                op + (op.equals("causal_conv1d") ? " writes every output element, so it carries FULLY_WRITING"
                        : " leaves prefixOut slots untouched, so it must not carry FULLY_WRITING"));
        assertEquals(0, t & (OP_TRAIT_UNARY_ELEMENTWISE | OP_TRAIT_BINARY_ELEMENTWISE
                | OP_TRAIT_TERNARY_ELEMENTWISE));
    }

    @Test
    @DisplayName("every matmul op carries OP_TRAIT_FULLY_WRITING")
    public void testMatmulImpliesFullyWriting() {
        String[] ops = {
                "matmul", "mmul", "batched_gemm", "tensormmul", "fp8_matmul", "smooth_quant",
                "awq_matmul", "column_parallel_linear", "row_parallel_linear",
                "multi_lora_matmul", "fused_gemm_swiglu", "fused_gemm_swiglu_bp",
                "quantized_matmul", "dora_matmul", "dora_matmul_bp",
                "lora_matmul", "lora_matmul_bp", "loha_matmul", "loha_matmul_bp",
                "lokr_matmul", "lokr_matmul_bp"
        };
        for (String op : ops) {
            int t = traits(op);
            assertTrue(has(t, OP_TRAIT_MATMUL), op + " should have MATMUL");
            assertTrue(has(t, OP_TRAIT_FULLY_WRITING), op + " should have FULLY_WRITING");
        }
    }

    @Test
    @DisplayName("every scatter_nd* op carries OP_TRAIT_DATA_MOVEMENT")
    public void testScatterImpliesDataMovement() {
        int a = traits("scatter_nd");
        int b = traits("scatter_nd_update");
        assertTrue(has(a, OP_TRAIT_SCATTER_ND), "scatter_nd should have SCATTER_ND");
        assertTrue(has(a, OP_TRAIT_DATA_MOVEMENT), "scatter_nd should have DATA_MOVEMENT");
        assertTrue(has(b, OP_TRAIT_SCATTER_ND_UPDATE), "scatter_nd_update should have SCATTER_ND_UPDATE");
        assertTrue(has(b, OP_TRAIT_DATA_MOVEMENT), "scatter_nd_update should have DATA_MOVEMENT");
        // scatter_nd_update does output->assign(input) which fully writes the output
        // before scattering updates. This makes prezero redundant.
        assertTrue(has(b, OP_TRAIT_FULLY_WRITING),
                "scatter_nd_update should have FULLY_WRITING (assign copies entire input to output)");
        // scatter_nd zeroes the whole output then scatters — every element is
        // written, so it IS a full writer (graph planners rely on the trait to
        // skip prezeroing its output). The true partial writers are the
        // in-place scatter_add/scatter_upd family.
        assertTrue(has(a, OP_TRAIT_FULLY_WRITING),
                "scatter_nd should have FULLY_WRITING (zero-fill + scatter writes every element)");
    }

    @Test
    @DisplayName("comparison binary ops carry BINARY_ELEMENTWISE + FULLY_WRITING")
    public void testComparisonImpliesBinary() {
        for (String op : new String[]{"equals", "not_equals", "less", "less_equal", "greater", "greater_equal"}) {
            int t = traits(op);
            assertTrue(has(t, OP_TRAIT_COMPARISON),         op + " should have COMPARISON");
            assertTrue(has(t, OP_TRAIT_BINARY_ELEMENTWISE), op + " should have BINARY_ELEMENTWISE");
            assertTrue(has(t, OP_TRAIT_FULLY_WRITING),      op + " should have FULLY_WRITING");
        }
    }

    @Test
    @DisplayName("identity ops carry IDENTITY + UNARY_ELEMENTWISE + FULLY_WRITING")
    public void testIdentityImpliesUnary() {
        for (String op : new String[]{"identity"}) {
            int t = traits(op);
            assertTrue(has(t, OP_TRAIT_IDENTITY),           op + " should have IDENTITY");
            assertTrue(has(t, OP_TRAIT_UNARY_ELEMENTWISE),  op + " should have UNARY_ELEMENTWISE");
            assertTrue(has(t, OP_TRAIT_FULLY_WRITING),      op + " should have FULLY_WRITING");
        }
    }

    @Test
    @DisplayName("shape-only ops carry CONSTANT_GENERATION")
    public void testShapeOnlyImpliesConstGen() {
        // Only ops that genuinely have SHAPE_ONLY_OUTPUT: shape_of, size_at, rank.
        // zeros_like/ones_like had SHAPE_ONLY removed so they execute inside the
        // captured CUDA graph (recording _writeSpecial) rather than being routed
        // pre-capture as transparent alias outputs.
        for (String op : new String[]{"shape_of", "size_at", "rank"}) {
            int t = traits(op);
            assertTrue(has(t, OP_TRAIT_SHAPE_ONLY_OUTPUT),
                    op + " should have SHAPE_ONLY_OUTPUT");
            assertTrue(has(t, OP_TRAIT_CONSTANT_GENERATION),
                    op + " should have CONSTANT_GENERATION");
        }
    }

    @Test
    @DisplayName("VIEW ops (reshape/reshape_no_copy/strided_slice) carry VIEW_PRODUCING + VALUE_DEPENDENT_SHAPE")
    public void testViewOpsCarryBothBits() {
        for (String op : new String[]{"reshape", "reshape_no_copy", "strided_slice"}) {
            int t = traits(op);
            assertTrue(has(t, OP_TRAIT_VIEW_PRODUCING),
                    op + " should have VIEW_PRODUCING");
            assertTrue(has(t, OP_TRAIT_VALUE_DEPENDENT_SHAPE),
                    op + " should have VALUE_DEPENDENT_SHAPE");
        }
    }

    @Test
    @DisplayName("VIEW_SHAPE_DEP ops carry VIEW_PRODUCING but NOT VALUE_DEPENDENT_SHAPE")
    public void testShapeDepViewsDoNotCarryValdep() {
        for (String op : new String[]{"expand_dims", "squeeze", "flatten_2d", "permute"}) {
            int t = traits(op);
            assertTrue(has(t, OP_TRAIT_VIEW_PRODUCING),
                    op + " should have VIEW_PRODUCING");
            assertFalse(has(t, OP_TRAIT_VALUE_DEPENDENT_SHAPE),
                    op + " must NOT have VALUE_DEPENDENT_SHAPE "
                            + "(shape is derived from input shapes + iArgs, no tensor data read)");
        }
    }
}
