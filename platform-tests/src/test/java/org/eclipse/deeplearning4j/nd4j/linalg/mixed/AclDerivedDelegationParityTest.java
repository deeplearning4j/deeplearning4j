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
package org.eclipse.deeplearning4j.nd4j.linalg.mixed;

import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.ContractionUlp;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.FoldMagnitude;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.FoldUlp;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogComparison;
import org.eclipse.deeplearning4j.nd4j.autodiff.samediff.MatmulContractionBound;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.image.ResizeNearestNeighbor;
import org.nd4j.linalg.api.ops.impl.transforms.custom.ThresholdRelu;
import org.nd4j.linalg.api.ops.impl.transforms.custom.XwPlusB;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Exp;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Log;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Swish;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.nativeblas.NativeOpsHolder;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Parity for ARM Compute Library (ACL) derived delegation helpers (ADR-0155 Section 9's ACL item). reduce_sum,
 * reduce_mean and reduce_prod, and the CLAMP/RELU/LEAKY_RELU/EXP members of ACL's activation family, are no
 * longer hand-written {@code PLATFORM_IMPL}s: each is a {@code DerivedDelegationHelper} registered from the
 * central REDUCE/1 or ELEMENTWISE/1 region plus ACL's own {@code ProgramApiMapping} table
 * (the rows of {@code platform/armcompute/aclOps.cpp} over the vendor primitives of
 * {@code platform/armcompute/aclPrimitives.cpp}; a vendor op ACL does not carry has no row and runs native).
 *
 * <p>This test class is written against the ACL mapping tables but cannot itself prove anything on this (x86)
 * host: {@code HAVE_ARMCOMPUTE} is never set in this build's {@code buildInfo}, so every case here degenerates
 * to its own "helper never ran, native matches native" assertion and the parameterized/census assertions short
 * -circuit via {@link #assumeTrue}. It becomes a real parity check only on an ARM build with ACL compiled in.
 * Do not read a green run of this class on x86 as evidence the ACL helpers are correct.</p>
 *
 * <ul>
 *     <li>admission: op timing proves the helper ran exactly when the derived admission should take the call,
 *     and never otherwise (no mapping for reduce_max, a DOUBLE operand, keepDims=false, an empty axes input,
 *     reduce_sum with more than one axis);</li>
 *     <li>values: reduce_sum/mean/prod match helpers-off native bit for bit, the fold order included (parity is
 *     bit-exact, ADR-0184 decision 5; a vendor fold that differs from native's is the helper's defect);</li>
 *     <li>the RELU/CLAMP activation members run ACL's clamp kernel on the whole edge-case grid: a call that holds NaN,
 *     a signed zero, an infinity or a subnormal is delegated and must match the helpers-off run bit for bit (NaN
 *     payload canonicalized); a call with |x| in [FLT_MIN, FLT_MAX] is bit-exact too; LEAKY_RELU states no domain;</li>
 *     <li>the legacy "Exp" tuple's EXP member and {@code tanh} run ACL's vendor kernels on every call, each held to
 *     its declared bound (the catalog's COVERAGE_DELEGATION_ULP line, bit-exact where none is declared);</li>
 *     <li>elu, sigmoid and softplus are likewise converted from unconditional hand-written
 *     {@code PLATFORM_IMPL}s (elu.cpp/sigmoid.cpp/softplus.cpp) to {@code AclActivationPrimitive} rows that run the
 *     vendor kernel on every call: each is held to its declared bound on the in-range run and to native bit for bit
 *     on the edge grid;</li>
  *     <li>silu, gelu and swish (ADR-0159 G18) are DERIVED through
  *     {@code AclActivationPrimitive}'s SILU/GELU_SIGMOID/SWISH cases. hardsigmoid and thresholded_relu have no ACL
  *     row (ACL has no single enumerator for either, and each two-call chain would assemble the op's own output from
  *     two vendor results, which ADR-0184 excludes -- unlike a gather's coordinate fold or a comparison's 0xff
  *     canonicalization, which are operand adapters and translation under the 2026-11-21 ruling): they run native
  *     and are absent from the census. The one shape still outside this census
 *     entirely is prelu's per-channel (broadcast) alpha, which runs on the sealed ADR-0155 ACL KernelExpr lane
 *     (an identically shaped alpha is the {@code acl_prelu} IDIOM row and IS DERIVED).</li>
 *     <li>softmax, log_softmax and batchnorm (ADR-0159, the NORM/1 rows of {@code aclOps.cpp}) are no longer
 *     the hand-written softmax.cpp/log_softmax.cpp/batchnorm.cpp {@code PLATFORM_IMPL}s: each is
 *     a NORM/1 {@code DerivedDelegationHelper}. Forward softmax/log_softmax declare
 *     {@code approximateTranscendental} centrally and so run the vendor kernel on the calls the derived admission
 *     takes, held to its declared bound; batchnorm is held to the
  *     ADR-0184 decision-5 rule (bit-exact against native or the centrally declared residual-ULP bound; where a
  *     bound is measured it is declared on the COVERAGE_DELEGATION_ULP line, not a private tolerance in this
  *     file): the assertion this file makes for batchnorm is the census pin. batchnorm with exactly one of gamma/beta
 *     (params == 3) is delegated too -- the call's affine_terms attribute names which one it carries -- and is
 *     UNTESTED (no ACL host runs this suite; delegated and documented per the user's ruling). layer_norm and
 *     l2_normalize have no ACL row (no single ACL function computes either), so they run native.</li>
 *     <li>gather and embedding_lookup (gather.cpp/embedding_lookup.cpp, deleted) are the
 *     {@code acl.index_read "acl_gather"} INDEX_READ/1 row ({@code AclIndexReadPrimitive}, NEGather-backed);
 *     reduce_max and reduce_min (reduce_max.cpp/reduce_min.cpp, deleted) extend the REDUCE/1
 *     {@code AclReductionPrimitive} with a MAX/MIN branch at FLOAT32 and INT32; boolean_not
 *     (logical_not.cpp, deleted) is {@code AclUnaryMathPrimitive}'s {@code ExprOp::NOT} case
 *     ({@code acl.unary_math "acl_not"}, NELogicalNot-backed). batch_to_space, space_to_batch,
 *     depth_to_space and space_to_depth (deleted, no replacement aclOps.cpp row) are claimed instead by
 *     the separate armDerivedEagerHelpers.cpp LANE_COVERAGE provider through the ACL KernelExpr lane's
 *     {@code INPUT_GATHER -> kexprGather} translation (AclLaneMetadata.h) the moment the hand-written
 *     helper that used to block it is gone; that coverage is not part of the
 *     {@code COVERAGE_DELEGATION_EAGER} census at all (same as prelu's broadcast-alpha case above) and is
  *     verified by op timing instead (derivedAclBatchToSpaceIsBitExact and its 3 siblings). identity,
  *     stop_gradient and assign are DERIVED through the CAST/1 {@code acl_cast_identity} row (NECopy); moments is
  *     declined (no row, absent from the census) because its chain assembles the op's own output (mean and square
  *     of deviations, then their quotient) from several vendor results, which ADR-0184 excludes: see
  *     aclOps.cpp's header comment for the structural reason. one_hot.cpp is deleted outright (ARM Compute has no vendor primitive for it; the
 *     deleted body was a host scalar loop, strictly slower than native and not a vendor route at all), so
 *     "onehot" is absent from ENGINE_ARM and from this census.</li>
 *     <li>reshape and expand_dims (reshape.cpp/expand_dims.cpp, deleted) share the same
 *     {@code acl.layout "acl_reshape"/"acl_expand_dims"} flat-copy {@code LayoutExpansion.RESHAPE} row
 *     squeeze/flatten already use, widened from FLOAT32-only to FLOAT32/BOOL/INT32/INT64
 *     ({@code AclLayoutPrimitive}'s existing DSP-view early return handles an already-aliased buffer with
 *     no copy, the same decline every other RESHAPE-family row relies on).</li>
 * </ul>
 */
@Isolated("Toggles the process-wide helper switch and op timing")
public class AclDerivedDelegationParityTest {

    /** The composed ACL backend's device engine: the {@code <device>} of the catalog's COVERAGE_DELEGATION_ULP lines. */
    private static final String ACL_DELEGATION_DEVICE = "acl";

    private static <T> T withHelpers(boolean helpers, Supplier<T> body) {
        Environment env = Nd4j.getEnvironment();
        boolean previous = env.helpersAllowed();
        env.allowHelpers(helpers);
        try {
            return body.get();
        } finally {
            env.allowHelpers(previous);
        }
    }

    private static boolean aclCompiledIn() {
        return Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_ARMCOMPUTE");
    }

    private static INDArray input(DataType type, long[] shape, String op) {
        long length = Arrays.stream(shape).reduce(1, (a, b) -> a * b);
        double[] values = new double[(int) length];
        for (int i = 0; i < values.length; i++) {
            values[i] = op.equals("reduce_prod") ? 1.0 + ((i % 7) - 3) * 0.01 : ((i * 37) % 101) / 17.0 - 2.9;
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    private static INDArray reduce(String op, boolean helpers, INDArray x, int[] axes, boolean keepDims) {
        return withHelpers(helpers, () -> {
            INDArray axesArray = axes.length == 0 ? Nd4j.empty(DataType.INT) : Nd4j.createFromArray(axes);
            DynamicCustomOp reduce = DynamicCustomOp.builder(op)
                    .addInputs(x, axesArray)
                    .addBooleanArguments(keepDims)
                    .build();
            return Nd4j.exec(reduce)[0].dup();
        });
    }

    /**
     * Runs {@code body} with native op timing and returns whether an ARM-engine (ACL) helper executed for the
     * declarable {@code op}. Engine-specific on purpose: on a host without ACL the oneDNN or MLIR helper runs the
     * same op, and an engine-blind probe credited it as "the derived ACL helper ran".
     */
    private static boolean helperRan(String op, Runnable body) {
        return HelperEngineTiming.helperRanOn(op, HelperEngineTiming.ARM, body);
    }

    /**
     * Legacy transforms (Exp) never time a row under their op name: OpRegistrator records a row named by the
     * helper only when one runs, so the ARM engine column of any row is the admission.
     */
    private static boolean legacyHelperRan(Runnable body) {
        return HelperEngineTiming.legacyHelperRanOn(HelperEngineTiming.ARM, body);
    }

    /**
     * {@code admitted} tracks aclReduceDerived.cpp's own capabilityRejection, not oneDNN's: reduce_sum admits
     * only a single collapsed axis (NEReductionOperation folds exactly one per call); reduce_mean and reduce_prod
     * admit any number of axes (NEReduceMean natively, reduce_prod by sequential chaining). All three require
     * keepDims and FLOAT32 storage.
     */
    static Stream<Arguments> reduceCases() {
        List<Arguments> out = new ArrayList<>();
        long[] rank2 = {6, 9};
        long[] rank4 = {2, 3, 4, 5};
        for (String op : new String[]{"reduce_sum", "reduce_mean", "reduce_prod"}) {
            // ADR-0184: NEReduceMean folds multiple axes in one ACL call; NEReductionOperation (sum/prod/max/min)
            // folds exactly one axis per call and declines multi-axis calls rather than chaining.
            boolean multiAxisAdmitted = op.equals("reduce_mean");
            out.add(Arguments.of(op, DataType.FLOAT, rank2, new int[]{1}, true, true));
            out.add(Arguments.of(op, DataType.FLOAT, rank4, new int[]{1, 2}, true, multiAxisAdmitted));
            out.add(Arguments.of(op, DataType.FLOAT, rank4, new int[]{0, 3}, true, multiAxisAdmitted));
            // The mapping's storage is FLOAT32 only.
            out.add(Arguments.of(op, DataType.DOUBLE, rank2, new int[]{1}, true, false));
            // keepDims=false: axes cannot be inferred from the output shape alone (aclReduceDerived.cpp's
            // own narrowing versus the hand files it replaced, which passed keepDims through unconditionally).
            out.add(Arguments.of(op, DataType.FLOAT, rank2, new int[]{1}, false, false));
            // An empty axes input returns the input unchanged.
            out.add(Arguments.of(op, DataType.FLOAT, rank2, new int[0], true, false));
        }
        // reduce_max/reduce_min (aclPrimitives.cpp's AclReductionPrimitive MAX/MIN branch): the FLOAT32
        // and INT32 NEReductionOperation forms are registered rows (aclOps.cpp) for single-axis keepDims=true
        // reductions (ADR-0184 declines multi-axis NEReductionOperation calls).
        for (String op : new String[]{"reduce_max", "reduce_min"}) {
            out.add(Arguments.of(op, DataType.FLOAT, rank2, new int[]{1}, true, true));
            out.add(Arguments.of(op, DataType.FLOAT, rank4, new int[]{1, 2}, true, false));
            out.add(Arguments.of(op, DataType.FLOAT, rank4, new int[]{0, 3}, true, false));
            out.add(Arguments.of(op, DataType.INT32, rank2, new int[]{1}, true, true));
            // The mapping's storage is FLOAT32/INT32 only -- aclOps.cpp registers no DOUBLE row.
            out.add(Arguments.of(op, DataType.DOUBLE, rank2, new int[]{1}, true, false));
            // keepDims=false: axes cannot be inferred from the output shape alone.
            out.add(Arguments.of(op, DataType.FLOAT, rank2, new int[]{1}, false, false));
            // An empty axes input returns the input unchanged.
            out.add(Arguments.of(op, DataType.FLOAT, rank2, new int[0], true, false));
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} shape={2} axes={3} keepDims={4} admitted={5}")
    @MethodSource("reduceCases")
    void derivedAclReduceMatchesNative(String op, DataType type, long[] shape, int[] axes, boolean keepDims,
                                       boolean admitted) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(type, shape, op);
        String what = op + " " + type + " " + Arrays.toString(shape) + " axes=" + Arrays.toString(axes)
                + " keepDims=" + keepDims;

        INDArray nativeOut = reduce(op, false, x, axes, keepDims);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = reduce(op, true, x, axes, keepDims));

        boolean expectRan = admitted && aclCompiledIn();
        assertEquals(expectRan, ran, what + ": derived ACL helper " + (expectRan ? "never ran" : "ran")
                + " (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
        if (expectRan && (op.equals("reduce_sum") || op.equals("reduce_mean") || op.equals("reduce_prod"))) {
            long[] dims = new long[axes.length];
            long n = 1;
            for (int i = 0; i < axes.length; i++) {
                dims[i] = axes[i];
                n *= shape[axes[i]];
            }
            FoldUlp.Family family;
            INDArray magnitude;
            switch (op) {
                case "reduce_sum":
                    family = FoldUlp.Family.SUM;
                    magnitude = FoldMagnitude.absSum(x, keepDims, dims);
                    break;
                case "reduce_mean":
                    family = FoldUlp.Family.MEAN;
                    magnitude = FoldMagnitude.absMean(x, keepDims, dims);
                    break;
                case "reduce_prod":
                    family = FoldUlp.Family.PROD;
                    magnitude = FoldMagnitude.absProduct(x, keepDims, dims);
                    break;
                default:
                    throw new IllegalArgumentException(what + ": no fold family for " + op);
            }
            String engine = ContractionUlp.helperEngine(ACL_DELEGATION_DEVICE, ContractionUlp.inventoryReport());
            assertNotNull(engine, what + ": the catalog inventory carries no CONTRACTION_HELPER_ENGINE alias for "
                    + ACL_DELEGATION_DEVICE);
            KernelCatalogComparison.assertFoldMatchesNative(engine, family, what, nativeOut, helperOut[0], magnitude,
                    n, 0.0);
        } else {
            assertBitExact(nativeOut, helperOut[0], what);
        }
    }

    /**
     * The eager-delegation census (kernelSpecCatalogReport's COVERAGE_DELEGATION_EAGER lines): reduce_sum/mean/
     * prod and relu/relu6/hardtanh/clipbyvalue/lrelu/Exp/tanh/elu/sigmoid/softplus are derived through ACL's
     * two ProgramApiMapping tables; reduce_max has no ACL mapping at all. silu/gelu run on
     * {@code AclActivationPrimitive}'s own SILU/GELU_SIGMOID cases (aclOps.cpp) and swish (generic runtime beta,
     * the central {@code EpilogueActivation::SWISH}) on its SWISH case -- all three are DERIVED below, not
     * unmapped. hardsigmoid, thresholded_relu, layer_norm and l2_normalize have no ACL row (each would be a
     * chain of ACL calls for one op, ADR-0184), so none is in the census. prelu with a
     * per-channel (broadcast) alpha has no eager row: that alpha is a SHARED_AXES broadcast operand, which no
     * central ELEMENTWISE_BINARY/1 or other region expresses, so it runs on the sealed ADR-0155 ACL KernelExpr
     * lane (which needs the graph Context for alignment) and is not part of this census at all; an identically shaped alpha
     * IS part of the census (the acl_prelu IDIOM row, asserted DERIVED below). This assertion is
     * meaningful only when HAVE_ARMCOMPUTE is set -- registration (and therefore the census) is unconditional
     * once the build has ACL, independent of whether any individual call is later admitted.
     */
    @Test
    void eagerDelegationCensusStatesDerivedAndUnmappedRows() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(aclCompiledIn(), "the ACL eager census needs HAVE_ARMCOMPUTE");
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            assertNull(states.put(key, census.group(4)), "the census lists " + key + " twice");
        }
        // Every ACL table registers under the ONE composed backend's device engine "acl" (aclOps.cpp aclDevice);
        // the old per-family "acl_*_eager" keys never matched any census line.
        for (String op : new String[]{"reduce_sum", "reduce_mean", "reduce_prod"})
            assertEquals("DERIVED", states.get(ACL_CENSUS + op), op + ": " + states);
        for (String op : new String[]{"relu", "clipbyvalue", "hardtanh", "lrelu", "tanh", "elu", "sigmoid", "softplus"})
            assertEquals("DERIVED", states.get(ACL_CENSUS + op), op + ": " + states);
        // Legacy rows are named <family>/<functor> (KernelSpecOpTable.cpp legacyRow), not by their op alias.
        assertEquals("DERIVED", states.get(ACL_CENSUS + "transform_strict/Exp"), states.toString());
        for (String op : new String[]{"softmax", "log_softmax", "batchnorm"})
            assertEquals("DERIVED", states.get(ACL_CENSUS + op), op + ": " + states);
        // LAYOUT/1 (ADR-0159 Section 3j): concat/split/unstack/stack
        // (variadic) and transpose/squeeze/flatten/broadcast_to/tile/pad/reverse/slice/strided_slice
        // (fixed-arity) are no longer the hand-written concat.cpp/split.cpp/unstack.cpp/transpose.cpp/
        // squeeze.cpp/flatten.cpp/broadcast_to.cpp/tile.cpp/stack.cpp/pad.cpp/reverse.cpp/slice.cpp/
        // strided_slice.cpp PLATFORM_IMPLs: each is an aclLayoutPrimitives.cpp VendorPrimitive row (slice and
        // strided_slice share one row, registered twice -- see aclLayoutPrimitives.h's SLICE doc paragraph).
        for (String op : new String[]{"concat", "split", "unstack", "transpose", "squeeze", "flatten",
                "broadcast_to", "tile", "stack", "pad", "reverse", "slice", "strided_slice"})
            assertEquals("DERIVED", states.get(ACL_CENSUS + op), op + ": " + states);
        // reshape/expand_dims (reshape.cpp/expand_dims.cpp, deleted) share the same
        // LayoutExpansion.RESHAPE flat-copy row squeeze/flatten already use ("acl_reshape"/
        // "acl_expand_dims"), widened from FLOAT32-only to FLOAT32/BOOL/INT32/INT64.
        for (String op : new String[]{"reshape", "expand_dims"})
            assertEquals("DERIVED", states.get(ACL_CENSUS + op), op + ": " + states);
        // reduce_max/reduce_min, gather/embedding_lookup (acl.index_read "acl_gather",
        // AclIndexReadPrimitive -- one INDEX_READ/1 row serves both op names, the same shared-region
        // idiom onednnIndexReadPrimitives.cpp already uses) and boolean_not (acl.unary_math "acl_not",
        // AclUnaryMathPrimitive's ExprOp::NOT case) are no longer hand-written reduce_max.cpp/
        // reduce_min.cpp/gather.cpp/embedding_lookup.cpp/logical_not.cpp PLATFORM_IMPLs.
        for (String op : new String[]{"reduce_max", "reduce_min", "gather", "embedding_lookup", "boolean_not"})
            assertEquals("DERIVED", states.get(ACL_CENSUS + op), op + ": " + states);
        // batch_to_space/space_to_batch/depth_to_space/space_to_depth (RowDispatchSelect.cpp's
        // describeBlockRearrange, an ExprGraph body whose root is a single ExprOp::INPUT_GATHER node)
        // have no aclOps.cpp ProgramApiMapping row at all: they are claimed by the separate
        // armDerivedEagerHelpers.cpp LANE_COVERAGE provider through AclLaneMetadata.h's
        // INPUT_GATHER->kexprGather translation, the moment the hand-written helper that used to block
        // it (OpRegistrator::hasHelper) is gone. registerDerivedDelegationHelpers only walks the
        // MAPPED_DELEGATION mappings this aclOps.cpp provider itself registers (DerivedDelegationHelper.cpp),
        // so LANE_COVERAGE rows -- like prelu's broadcast-alpha case two paragraphs up -- are not part of
        // this census at all; derivedAclBatchToSpaceIsBitExact (and its 3 siblings) below verify them
        // through op-timing instead, exactly as the lane's own engine-tagged PlatformHelper runs under.
        for (String op : new String[]{"batch_to_space", "space_to_batch", "depth_to_space", "space_to_depth"})
            assertNull(states.get(ACL_CENSUS + op), op + ": claimed by the LANE_COVERAGE provider, not this census: " + states);
        // silu/gelu run through AclActivationPrimitive's SILU/GELU_SIGMOID cases; swish (the
        // central, parameterized EpilogueActivation::SWISH) is an acl_activation_* ELEMENTWISE/1 row the
        // same way.
        for (String op : new String[]{"silu", "swish", "gelu"})
            assertEquals("DERIVED", states.get(ACL_CENSUS + op), op + ": " + states);
        // hardsigmoid (LINEAR then LU_BOUNDED_RELU), thresholded_relu (compare then select), layer_norm and
        // l2_normalize are each a chain of ACL calls for one op, so ACL has no row for them (ADR-0184): neither
        // DERIVED nor HAND_WRITTEN.
        for (String op : new String[]{"hardsigmoid", "thresholdedrelu", "layer_norm", "l2_normalize"})
            assertNull(states.get(ACL_CENSUS + op), op + ": ACL has no row for it: " + states);
        // prelu with an identically shaped alpha: the acl_prelu IDIOM row.
        // A per-channel (broadcast) alpha stays on the sealed KernelExpr lane and is not part of this census.
        assertEquals("DERIVED", states.get(ACL_CENSUS + "prelu"), states.toString());
        // bias_add ("biasadd") and where ("select"): acl_biasadd (binaryElementwiseMapping over the ADD
        // instance) and acl_select (AclSelectPrimitive, NESelect-backed) -- bias-channel alignment and
        // the ternary select resolve centrally (ElementwiseBinaryRegion.h's BROADCAST placement,
        // TernarySelectRegion.h's FULL/FULL/FULL mapping), so neither needs the sealed lane's Context.
        assertEquals("DERIVED", states.get(ACL_CENSUS + "biasadd"), states.toString());
        assertEquals("DERIVED", states.get(ACL_CENSUS + "select"), states.toString());
        // onehot (one_hot.cpp, deleted): the body was NEFill plus a host scalar loop calling output->p()
        // per index -- no ACL vendor call computed the on/off placement at all, and the file's own comment
        // said so ("ARM Compute doesn't have direct one_hot"). KernelSpecOpTable.cpp resolves "onehot"
        // through its own RowProgramKind::ONE_HOT contract (ShapeConstantStageHooks.cpp), never an
        // ExprGraph body, so neither this census (which only ever sees DERIVED/HAND_WRITTEN rows) nor the
        // LANE_COVERAGE provider above can ever list it: there is no row, hand-written or derived, to find.
        assertNull(states.get(ACL_CENSUS + "onehot"), "onehot: deleted, no vendor route exists: " + states);
    }

    /** Census key prefix for the composed ACL delegation backend: its device engine (aclOps.cpp aclDevice). */
    private static final String ACL_CENSUS = "acl ";

    /**
     * xw_plus_b.cpp and resize_nearest.cpp are deleted, so their rows (acl.contract CONTRACT_EPILOGUE/1 BIAS,
     * acl.resample RESAMPLE/1) are DERIVED under the composed backend's device engine ("acl", aclOps.cpp
     * aclDevice). thresholded_relu.cpp and l2_normalize.cpp are deleted with no replacement row: each is a chain of
     * ACL calls for one op (ADR-0184), so neither is in the census.
     */
    @Test
    void roundEightAclRowsAreDerived() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(aclCompiledIn(), "the ACL eager census needs HAVE_ARMCOMPUTE");
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) states.put(census.group(1) + " " + census.group(3), census.group(4));
        for (String op : new String[]{"xw_plus_b", "resize_nearest_neighbor"})
            assertEquals("DERIVED", states.get("acl " + op), op + ": " + states);
        for (String op : new String[]{"thresholdedrelu", "l2_normalize"})
            assertNull(states.get("acl " + op), op + ": ACL has no row for it: " + states);
    }

    /**
     * INDEX_READ/1 (acl.index_read "acl_gather", AclIndexReadPrimitive, NEGather-backed): gather.cpp is
     * deleted, so a plain single-axis gather with no out-of-range checking is a byte-preserving table
     * lookup, bit-exact with native.
     */
    @Test
    void derivedAclGatherIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray table = input(DataType.FLOAT, new long[]{5, 4}, "gather");
        INDArray indices = Nd4j.createFromArray(new int[]{3, 0, 4, 1});
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("gather")
                .addInputs(table, indices).addIntegerArguments(0).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("gather", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("gather").addInputs(table, indices)
                        .addIntegerArguments(0).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL INDEX_READ/1 (gather) row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "gather: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "gather: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * INDEX_READ/1 (acl.index_read "acl_gather", AclIndexReadPrimitive): embedding_lookup.cpp is deleted
     * -- it shares the exact same central IndexReadProgram region as gather (axis fixed at 0, PartitionMode
     * MOD), the same way onednnIndexReadPrimitives.cpp's one row already serves both op names.
     */
    @Test
    void derivedAclEmbeddingLookupIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray table = input(DataType.FLOAT, new long[]{5, 4}, "embedding_lookup");
        INDArray indices = Nd4j.createFromArray(new int[]{3, 0, 4, 1});
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("embedding_lookup")
                .addInputs(table, indices).addIntegerArguments(0).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("embedding_lookup", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("embedding_lookup").addInputs(table, indices)
                        .addIntegerArguments(0).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL INDEX_READ/1 (embedding_lookup) row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "embedding_lookup: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "embedding_lookup: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * acl.unary_math "acl_not" (AclUnaryMathPrimitive's {@code ExprOp::NOT} case, NELogicalNot-backed):
     * logical_not.cpp is deleted. A boolean NOT has no floating point arithmetic, so it must be bit-exact.
     */
    @Test
    void derivedAclBooleanNotIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(new boolean[]{true, false, true, true, false, false, true, false});
        INDArray nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder("boolean_not").addInputs(x).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("boolean_not", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("boolean_not").addInputs(x).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL unary-math NOT row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "boolean_not: shape");
        for (long i = 0; i < nativeOut.length(); i++)
            assertEquals(nativeOut.getDouble(i), helperOut[0].getDouble(i),
                    "boolean_not @ " + i + " (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * batch_to_space/space_to_batch/depth_to_space/space_to_depth are deleted, not re-registered as
     * aclOps.cpp rows: RowDispatchSelect.cpp's describeBlockRearrange always resolves each into an
     * ExprGraph body whose root is a single {@code ExprOp::INPUT_GATHER} node, which
     * {@code AclLaneMetadata.h}'s {@code SD_ACL_EXPR_TRANSLATIONS} table already maps to
     * {@code kexprGather} (a real NEGather-backed primitive, AclKernelExprLane.cpp), so
     * armDerivedEagerHelpers.cpp's LANE_COVERAGE provider claims each the moment the hand-written helper
     * that used to block it (OpRegistrator::hasHelper) is gone. This census-free coverage is verified by
     * op timing ({@link #helperRan}), not {@code COVERAGE_DELEGATION_EAGER} -- see
     * eagerDelegationCensusStatesDerivedAndUnmappedRows' matching {@code assertNull} block above.
     */
    @Test
    void derivedAclBatchToSpaceIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{4, 1, 1, 1}, "batch_to_space");
        INDArray crops = Nd4j.create(new float[]{0, 0, 0, 0}, new int[]{2, 2}).castTo(DataType.INT);
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("batch_to_space")
                .addInputs(x, crops).addIntegerArguments(2).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("batch_to_space", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("batch_to_space").addInputs(x, crops)
                        .addIntegerArguments(2).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL KernelExpr lane (batch_to_space, INPUT_GATHER) did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "batch_to_space: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "batch_to_space: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /** space_to_batch: the inverse shape pair of {@link #derivedAclBatchToSpaceIsBitExact}. */
    @Test
    void derivedAclSpaceToBatchIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{1, 2, 2, 1}, "space_to_batch");
        INDArray padding = Nd4j.create(new float[]{0, 0, 0, 0}, new int[]{2, 2}).castTo(DataType.INT);
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("space_to_batch")
                .addInputs(x, padding).addIntegerArguments(2).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("space_to_batch", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("space_to_batch").addInputs(x, padding)
                        .addIntegerArguments(2).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL KernelExpr lane (space_to_batch, INPUT_GATHER) did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "space_to_batch: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "space_to_batch: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * depth_to_space/space_to_depth: same LANE_COVERAGE INPUT_GATHER claim as batch_to_space/
     * space_to_batch above, NHWC, blockSize=2 (iArgs {@code [blockSize, isNHWC?1:0]} per
     * SpaceToDepth.java/DepthToSpace.java).
     */
    @Test
    void derivedAclSpaceToDepthIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 4, 4, 2}, "space_to_depth");
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("space_to_depth")
                .addInputs(x).addIntegerArguments(2, 1).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("space_to_depth", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("space_to_depth").addInputs(x)
                        .addIntegerArguments(2, 1).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL KernelExpr lane (space_to_depth, INPUT_GATHER) did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "space_to_depth: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "space_to_depth: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /** depth_to_space: the inverse shape pair of {@link #derivedAclSpaceToDepthIsBitExact}. */
    @Test
    void derivedAclDepthToSpaceIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 2, 2, 8}, "depth_to_space");
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("depth_to_space")
                .addInputs(x).addIntegerArguments(2, 1).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("depth_to_space", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("depth_to_space").addInputs(x)
                        .addIntegerArguments(2, 1).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL KernelExpr lane (depth_to_space, INPUT_GATHER) did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "depth_to_space: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "depth_to_space: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * thresholded_relu is a comparison followed by a select (ACL has no THRESHOLDED_RELU enumerator), two ACL calls
     * for one op, so ACL has no row for it (ADR-0184): no ACL helper replaces the op and the helpers-on result is
     * bit-identical to native over the edge grid (NaN, signed zeros, infinities, ties).
     */
    @ParameterizedTest(name = "theta={0}")
    @MethodSource("thresholds")
    void thresholdedReluHasNoAclRowAndIsBitExact(double theta) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput();
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(new ThresholdRelu(x.dup(), theta))[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("thresholdedrelu",
                () -> helperOut[0] = withHelpers(true, () -> Nd4j.exec(new ThresholdRelu(x.dup(), theta))[0].dup()));
        assertFalse(ran, "theta=" + theta + ": an ACL helper replaced thresholded_relu, but ACL has no row for it");
        assertBitExact(nativeOut, helperOut[0], "thresholdedrelu theta=" + theta);
    }

    static Stream<Arguments> thresholds() {
        return Stream.of(Arguments.of(0.0), Arguments.of(1.0), Arguments.of(-1.0), Arguments.of(6.0), Arguments.of(0.1));
    }

    /** CONTRACT_EPILOGUE/1 BIAS with a transposed [N, K] weight: NEFullyConnectedLayer(transpose_weights). */
    @Test
    void derivedAclXwPlusBTransposedWeightMatchesNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{3, 4}, "matmul");
        INDArray w = input(DataType.FLOAT, new long[]{5, 4}, "matmul");
        INDArray bias = input(DataType.FLOAT, new long[]{5}, "matmul");
        INDArray nativeOut = withHelpers(false,
                () -> Nd4j.exec(new XwPlusB(x.dup(), w.dup(), bias.dup(), false, true, false))[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("xw_plus_b", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(new XwPlusB(x.dup(), w.dup(), bias.dup(), false, true, false))[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "xw_plus_b transposed weight: the ACL GEMM row did not run");
        MatmulContractionBound.assertWithin("xw_plus_b transposed weight (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")",
                nativeOut, helperOut[0], MatmulContractionBound.bound(x, w, false, true, false, 1.0,
                        MatmulContractionBound.unitRoundoff(DataType.FLOAT), bias.reshape(1, 5).broadcast(3, 5)));
    }

    /**
     * l2_normalize: native's own steps are a sum of squares along the last axis, + eps, sqrt, divide -- not
     * NEL2NormalizeLayer's max(sum, eps) -- so no single ACL function computes it and ACL has no row (ADR-0184):
     * no ACL helper replaces the op and the helpers-on result equals native. Row 0 is ordinary data; row 1 is small
     * enough that its sum of squares (~1e-2) is close to eps = 1e-3, where max(sum, eps) and sum + eps differ by
     * several percent, so a regression to the vendor formula fails here.
     */
    @Test
    void l2NormalizeHasNoAclRowAndMatchesNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        final int cols = 33;
        float[] values = new float[2 * cols];
        for (int i = 0; i < cols; i++) {
            values[i] = ((i * 37) % 101) / 17.0f - 2.9f;
            values[cols + i] = (((i * 29) % 13) - 6) * 0.004f;
        }
        INDArray x = Nd4j.create(values, new long[]{2, cols});
        for (double eps : new double[]{1e-12, 1e-3}) {
            INDArray nativeOut = withHelpers(false, () -> Nd4j.nn().l2Normalize(x.dup(), eps).dup());
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan("l2_normalize",
                    () -> helperOut[0] = withHelpers(true, () -> Nd4j.nn().l2Normalize(x.dup(), eps).dup()));
            assertFalse(ran, "eps=" + eps + ": an ACL helper replaced l2_normalize, but ACL has no row for it");
            assertBitExact(nativeOut, helperOut[0],
                    "l2_normalize eps=" + eps + " (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
        }
    }

    /**
     * LAYOUT/1 PERMUTE/TRANSPOSE (acl.layout "acl_transpose", AclLayoutPrimitive): arm_compute::NEPermute is a pure
     * data-movement copy with no floating point arithmetic, so it must be bit-exact with native, not merely close.
     * No permutation argument -> transpose.cpp's own "full reverse when none is given" default.
     */
    @Test
    void derivedAclTransposeIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 3, 4}, "transpose");
        INDArray nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder("transpose").addInputs(x).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("transpose", () -> helperOut[0] =
                withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("transpose").addInputs(x).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 TRANSPOSE row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "transpose: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "transpose: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 RESHAPE (acl.layout "acl_squeeze", AclLayoutPrimitive): NEReshapeLayer flat copy of a dense
     * row-major pair, bit-exact. x has no size-1 axis itself but is built with one so squeeze has work to do.
     */
    @Test
    void derivedAclSqueezeIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 1, 3, 4}, "squeeze");
        INDArray nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder("squeeze").addInputs(x).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("squeeze", () -> helperOut[0] =
                withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("squeeze").addInputs(x).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 RESHAPE (squeeze) row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "squeeze: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "squeeze: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 RESHAPE (acl.layout "acl_flatten", AclLayoutPrimitive): same NEReshapeLayer flat-copy row as
     * squeeze (iArg 0 = 'c' order, 99, so fortran_order_flatten is false and the row admits it), bit-exact.
     */
    @Test
    void derivedAclFlattenIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 3, 4}, "flatten");
        INDArray nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder("flatten").addInputs(x).addIntegerArguments(99).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("flatten", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("flatten").addInputs(x).addIntegerArguments(99).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 RESHAPE (flatten) row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "flatten: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "flatten: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 RESHAPE (acl.layout "acl_reshape", AclLayoutPrimitive): reshape.cpp/expand_dims.cpp are deleted;
     * this is the same flat-copy row squeeze/flatten already use, bit-exact. {@code newShape} is a genuine
     * non-trivial flatten ([3,4,5] -> [4,15]), never the -1 negative-order sentinel.
     */
    @Test
    void derivedAclReshapeIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{3, 4, 5}, "reshape");
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(
                DynamicCustomOp.builder("reshape").addInputs(x).addIntegerArguments(4, 15).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("reshape", () -> helperOut[0] = withHelpers(true, () -> Nd4j.exec(
                DynamicCustomOp.builder("reshape").addInputs(x).addIntegerArguments(4, 15).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 RESHAPE (reshape) row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "reshape: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "reshape: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 RESHAPE (acl.layout "acl_expand_dims", AclLayoutPrimitive): same flat-copy row as
     * {@link #derivedAclReshapeIsBitExact}, over expand_dims's own axis=0 default (a new leading dim).
     */
    @Test
    void derivedAclExpandDimsIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{3, 4}, "expand_dims");
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(
                DynamicCustomOp.builder("expand_dims").addInputs(x).addIntegerArguments(0).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("expand_dims", () -> helperOut[0] = withHelpers(true, () -> Nd4j.exec(
                DynamicCustomOp.builder("expand_dims").addInputs(x).addIntegerArguments(0).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 RESHAPE (expand_dims) row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "expand_dims: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "expand_dims: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 BROADCAST (acl.layout "acl_broadcast_to", AclLayoutPrimitive): arm_compute::NETile with Multiples
     * derived from the resolved call's own shapes, bit-exact (rank-mismatched numpy-style broadcast: {@code [3,1,4]
     * -> [2,3,5,4]}).
     */
    @Test
    void derivedAclBroadcastToIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{3, 1, 4}, "broadcast_to");
        INDArray targetShape = Nd4j.createFromArray(new long[]{2, 3, 5, 4});
        INDArray nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder("broadcast_to").addInputs(x, targetShape).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("broadcast_to", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("broadcast_to").addInputs(x, targetShape).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 BROADCAST row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "broadcast_to: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "broadcast_to: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 TILE (acl.layout "acl_tile", AclLayoutPrimitive): arm_compute::NETile, same rank on both sides
     * (reps = {@code [2, 1, 3]}), bit-exact.
     */
    @Test
    void derivedAclTileIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 3, 4}, "tile");
        INDArray nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder("tile").addInputs(x).addIntegerArguments(2, 1, 3).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("tile", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("tile").addInputs(x).addIntegerArguments(2, 1, 3).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 TILE row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "tile: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "tile: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 CONCAT (acl.layout "acl_concat", AclLayoutPrimitive): arm_compute::NEConcatenateLayer, bit-exact.
     */
    @Test
    void derivedAclConcatIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x0 = input(DataType.FLOAT, new long[]{2, 3, 4}, "concat");
        INDArray x1 = input(DataType.FLOAT, new long[]{2, 5, 4}, "concat").addi(1.0);
        INDArray nativeOut = withHelpers(false, () -> Nd4j.concat(1, x0.dup(), x1.dup()).dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("concat", () -> helperOut[0] = withHelpers(true, () -> Nd4j.concat(1, x0.dup(), x1.dup()).dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 CONCAT row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "concat: shape");
        assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                "concat: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 SPLIT (acl.layout "acl_split", AclLayoutPrimitive): arm_compute::NESplit, bit-exact. iArgs are
     * (numSplits, axis) per parity_ops.h's split doc comment.
     */
    @Test
    void derivedAclSplitIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 6, 4}, "split");
        INDArray[] nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder("split").addInputs(x).addIntegerArguments(3, 1).build()));
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = helperRan("split", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("split").addInputs(x).addIntegerArguments(3, 1).build())));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 SPLIT row did not run");
        assertEquals(nativeOut.length, helperOut[0].length, "split: output count");
        for (int i = 0; i < nativeOut.length; i++) {
            assertArrayEquals(nativeOut[i].shape(), helperOut[0][i].shape(), "split chunk " + i + ": shape");
            assertArrayEquals(nativeOut[i].dup().data().asFloat(), helperOut[0][i].dup().data().asFloat(),
                    "split chunk " + i + ": bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
        }
    }

    /**
     * LAYOUT/1 UNSTACK (acl.layout "acl_unstack", AclLayoutPrimitive): arm_compute::NESplit reused with the
     * axis squeezed away, bit-exact. iArg 0 is the unstacked axis (parity_ops.h's unstack doc comment).
     */
    @Test
    void derivedAclUnstackIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 3, 4}, "unstack");
        INDArray[] nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder("unstack").addInputs(x).addIntegerArguments(1).build()));
        INDArray[][] helperOut = new INDArray[1][];
        boolean ran = helperRan("unstack", () -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("unstack").addInputs(x).addIntegerArguments(1).build())));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 UNSTACK row did not run");
        assertEquals(nativeOut.length, helperOut[0].length, "unstack: output count");
        for (int i = 0; i < nativeOut.length; i++) {
            assertArrayEquals(nativeOut[i].shape(), helperOut[0][i].shape(), "unstack slice " + i + ": shape");
            assertArrayEquals(nativeOut[i].dup().data().asFloat(), helperOut[0][i].dup().data().asFloat(),
                    "unstack slice " + i + ": bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
        }
    }

    /**
     * LAYOUT/1 STACK (acl.layout "acl_stack", AclLayoutPrimitive): arm_compute::NEStackLayer, bit-exact. iArg 0
     * is the stacking axis (parity_ops.h's stack doc comment; stack.cpp's generic op defaults it to 0).
     * RowDispatch.cpp sets variadicInputs for STACK, so every stacked operand reaches the primitive.
     */
    @Test
    void derivedAclStackIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x0 = input(DataType.FLOAT, new long[]{2, 3, 4}, "stack");
        INDArray x1 = input(DataType.FLOAT, new long[]{2, 3, 4}, "stack").addi(1.0);
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("stack")
                .addInputs(x0.dup(), x1.dup()).addIntegerArguments(1).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("stack", () -> helperOut[0] = withHelpers(true, () -> Nd4j.exec(
                DynamicCustomOp.builder("stack").addInputs(x0.dup(), x1.dup()).addIntegerArguments(1).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 STACK row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "stack: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "stack: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 PAD (acl.layout "acl_pad", AclLayoutPrimitive): arm_compute::NEPadLayer, CONSTANT mode with a
     * host-constant fill value, bit-exact. iArg 0 is the pad mode (0=CONSTANT, transforms.h's pad doc comment);
     * tArg 0 is the fill value (pad.cpp's generic op CONSTANT-mode tArg branch). The row declines a runtime
     * pad_value_input and mirror_pad's padLinear branch, neither of which this call exercises.
     */
    @Test
    void derivedAclPadConstantIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 3, 4}, "pad");
        INDArray paddings = Nd4j.createFromArray(new int[]{0, 0, 1, 1, 1, 1}).reshape(3, 2).castTo(DataType.INT32);
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("pad")
                .addInputs(x.dup(), paddings.dup()).addIntegerArguments(0).addFloatingPointArguments(7.0)
                .build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("pad", () -> helperOut[0] = withHelpers(true, () -> Nd4j.exec(
                DynamicCustomOp.builder("pad").addInputs(x.dup(), paddings.dup()).addIntegerArguments(0)
                        .addFloatingPointArguments(7.0).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 PAD row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "pad: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "pad: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 REVERSE (acl.layout "acl_reverse", AclLayoutPrimitive): arm_compute::NEReverse over every
     * host-constant axis in one call, bit-exact. Axes are iArgs directly (transforms.h's reverse doc comment /
     * reverse.cpp's generic op iArgs branch) -- never the runtime-axes-input form the row declines.
     */
    @Test
    void derivedAclReverseIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 3, 4}, "reverse");
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(
                DynamicCustomOp.builder("reverse").addInputs(x.dup()).addIntegerArguments(1).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("reverse", () -> helperOut[0] = withHelpers(true, () -> Nd4j.exec(
                DynamicCustomOp.builder("reverse").addInputs(x.dup()).addIntegerArguments(1).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 REVERSE row did not run");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "reverse: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "reverse: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * Asserts the eager-delegation census (COVERAGE_DELEGATION_EAGER) reports {@code op} DERIVED under the
     * composed ACL backend's device engine. This is a REGISTRATION check, independent of the per-call
     * capability() decision the individual slice/strided_slice tests below exercise separately -- a row stays
     * DERIVED in the census even on a call it declines (slice.cpp/strided_slice.cpp no longer exist either way).
     */
    private static void assertCensusDerived(String op) {
        if (!aclCompiledIn()) return;
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) states.put(census.group(1) + " " + census.group(3), census.group(4));
        assertEquals("DERIVED", states.get(ACL_CENSUS + op), op + ": " + states);
    }

    /**
     * strided_slice iArg layout (StridedSlice.java's addArguments(), strided_slice.cpp's own iArgs branch):
     * [beginMask, ellipsisMask, endMask, newAxisMask, shrinkAxisMask, begin..., end..., strides...].
     */
    private static INDArray stridedSliceExec(boolean helpers, INDArray x, int beginMask, int ellipsisMask,
                                             int endMask, int newAxisMask, int shrinkAxisMask, int[] begin,
                                             int[] end, int[] strides) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder("strided_slice").addInputs(x.dup())
                .addIntegerArguments(beginMask, ellipsisMask, endMask, newAxisMask, shrinkAxisMask)
                .addIntegerArguments(begin).addIntegerArguments(end).addIntegerArguments(strides)
                .build())[0].dup());
    }

    /**
     * LAYOUT/1 SLICE, BEGIN_SIZE convention (acl.layout "acl_slice", AclLayoutPrimitive): arm_compute::NESlice,
     * unit stride, no shrink -- slice.cpp's own convention, now deleted in favor of this row. iArgs are
     * begin... then size... (Slice.java's addArguments()).
     */
    @Test
    void derivedAclSlicePositiveIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 3, 4}, "slice");
        int[] begin = {0, 1, 1};
        int[] size = {2, 2, 2};
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("slice")
                .addInputs(x.dup()).addIntegerArguments(begin).addIntegerArguments(size).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("slice", () -> helperOut[0] = withHelpers(true, () -> Nd4j.exec(
                DynamicCustomOp.builder("slice").addInputs(x.dup()).addIntegerArguments(begin)
                        .addIntegerArguments(size).build())[0].dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL LAYOUT/1 SLICE (acl_slice) row did not run");
        assertCensusDerived("slice");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "slice: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * LAYOUT/1 SLICE, MASKED_BEGIN_END_STRIDE convention, plain positive unit stride (acl.layout
     * "acl_strided_slice", AclLayoutPrimitive): unit stride and no shrink route through the same
     * arm_compute::NESlice fast path as BEGIN_SIZE (AclSliceSpec::simple), exercised here under the
     * strided_slice op name/census key specifically.
     */
    @Test
    void derivedAclStridedSlicePositiveStrideIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{6}, "strided_slice");
        int[] begin = {1}, end = {5}, strides = {1};
        INDArray nativeOut = stridedSliceExec(false, x, 0, 0, 0, 0, 0, begin, end, strides);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("strided_slice",
                () -> helperOut[0] = stridedSliceExec(true, x, 0, 0, 0, 0, 0, begin, end, strides));
        if (aclCompiledIn()) assertTrue(ran, "positive-stride strided_slice: the ACL row did not run");
        assertCensusDerived("strided_slice");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "positive-stride strided_slice: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "positive-stride strided_slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * MASKED_BEGIN_END_STRIDE, negative stride (begin=4, end=-1, stride=-1 over a size-6 axis -- reverses
     * indices 4,3,2,1,0): routes through arm_compute::NEStridedSlice (AclSliceSpec::simple is false whenever
     * any stride != 1), the path armcompute/strided_slice.cpp's own armStridedSliceSpec existed for.
     */
    @Test
    void derivedAclStridedSliceNegativeStrideIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{6}, "strided_slice");
        int[] begin = {4}, end = {-1}, strides = {-1};
        INDArray nativeOut = stridedSliceExec(false, x, 0, 0, 0, 0, 0, begin, end, strides);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("strided_slice",
                () -> helperOut[0] = stridedSliceExec(true, x, 0, 0, 0, 0, 0, begin, end, strides));
        if (aclCompiledIn()) assertTrue(ran, "negative-stride strided_slice: the ACL row did not run");
        assertCensusDerived("strided_slice");
        assertBitExactAllowingUnbackedViews(nativeOut, helperOut[0],
                "negative-stride strided_slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /** begin_mask alone (dense begin forced to 0 on a positive-stride axis): indices 0..3 of a size-6 axis. */
    @Test
    void derivedAclStridedSliceBeginMaskIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{6}, "strided_slice");
        int[] begin = {999}, end = {4}, strides = {1};
        INDArray nativeOut = stridedSliceExec(false, x, 0b1, 0, 0, 0, 0, begin, end, strides);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("strided_slice",
                () -> helperOut[0] = stridedSliceExec(true, x, 0b1, 0, 0, 0, 0, begin, end, strides));
        if (aclCompiledIn()) assertTrue(ran, "begin_mask strided_slice: the ACL row did not run");
        assertCensusDerived("strided_slice");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "begin_mask strided_slice: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "begin_mask strided_slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /** end_mask alone (dense end forced to the axis size on a positive-stride axis): indices 2..5 of a size-6 axis. */
    @Test
    void derivedAclStridedSliceEndMaskIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{6}, "strided_slice");
        int[] begin = {2}, end = {999}, strides = {1};
        INDArray nativeOut = stridedSliceExec(false, x, 0, 0, 0b1, 0, 0, begin, end, strides);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("strided_slice",
                () -> helperOut[0] = stridedSliceExec(true, x, 0, 0, 0b1, 0, 0, begin, end, strides));
        if (aclCompiledIn()) assertTrue(ran, "end_mask strided_slice: the ACL row did not run");
        assertCensusDerived("strided_slice");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "end_mask strided_slice: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "end_mask strided_slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * ellipsis_mask on a rank-3 input (sparse dims [ellipsis, axis2-slice]): the ellipsis spans axes 0 and 1 in
     * full, sparse dim 1 slices axis 2 to [1,3) -- output shape [2,3,2].
     */
    @Test
    void derivedAclStridedSliceEllipsisMaskIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{2, 3, 4}, "strided_slice");
        int[] begin = {0, 1}, end = {0, 3}, strides = {1, 1};
        INDArray nativeOut = stridedSliceExec(false, x, 0, 0b1, 0, 0, 0, begin, end, strides);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("strided_slice",
                () -> helperOut[0] = stridedSliceExec(true, x, 0, 0b1, 0, 0, 0, begin, end, strides));
        if (aclCompiledIn()) assertTrue(ran, "ellipsis_mask strided_slice: the ACL row did not run");
        assertCensusDerived("strided_slice");
        assertBitExactAllowingUnbackedViews(nativeOut, helperOut[0],
                "ellipsis_mask strided_slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /** shrink_axis_mask on axis 0 of a rank-2 input (index 1): output is the remaining full axis 1, shape [5]. */
    @Test
    void derivedAclStridedSliceShrinkAxisIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{3, 5}, "strided_slice");
        int[] begin = {1, 0}, end = {0, 5}, strides = {1, 1};
        INDArray nativeOut = stridedSliceExec(false, x, 0, 0, 0, 0, 0b01, begin, end, strides);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("strided_slice",
                () -> helperOut[0] = stridedSliceExec(true, x, 0, 0, 0, 0, 0b01, begin, end, strides));
        if (aclCompiledIn()) assertTrue(ran, "shrink_axis (axis 0) strided_slice: the ACL row did not run");
        assertCensusDerived("strided_slice");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "shrink_axis (axis 0) strided_slice: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "shrink_axis (axis 0) strided_slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * shrink_axis_mask on the LAST axis of a rank-2 input (index 2 of axis 1): output is the remaining full
     * axis 0, shape [3]. Exercises the same sliceKeptAxesMatchOutputRank admission path at the opposite end of
     * the axis order ACL reverses (rank - 1 - axis) from the middle-axis shrink case above.
     */
    @Test
    void derivedAclStridedSliceShrinkAxisLastAxisIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{3, 5}, "strided_slice");
        int[] begin = {0, 2}, end = {3, 0}, strides = {1, 1};
        INDArray nativeOut = stridedSliceExec(false, x, 0, 0, 0, 0, 0b10, begin, end, strides);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("strided_slice",
                () -> helperOut[0] = stridedSliceExec(true, x, 0, 0, 0, 0, 0b10, begin, end, strides));
        if (aclCompiledIn()) assertTrue(ran, "shrink_axis (last axis) strided_slice: the ACL row did not run");
        assertCensusDerived("strided_slice");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "shrink_axis (last axis) strided_slice: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "shrink_axis (last axis) strided_slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * stride magnitude larger than the axis extent (begin=0, end=5, stride=10 over a size-5 axis): selects a
     * single element (index 0). Exercises AclSliceSpec's non-unit-stride path with no shrink/mask involved.
     */
    @Test
    void derivedAclStridedSliceStrideLargerThanExtentIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{5}, "strided_slice");
        int[] begin = {0}, end = {5}, strides = {10};
        INDArray nativeOut = stridedSliceExec(false, x, 0, 0, 0, 0, 0, begin, end, strides);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("strided_slice",
                () -> helperOut[0] = stridedSliceExec(true, x, 0, 0, 0, 0, 0, begin, end, strides));
        if (aclCompiledIn()) assertTrue(ran, "stride > extent strided_slice: the ACL row did not run");
        assertCensusDerived("strided_slice");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "stride > extent strided_slice: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "stride > extent strided_slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * An empty dense axis (begin==end, size-0 output): ACL's TensorInfo/Dimensions have no zero-sized-dimension
     * form, so AclLayoutPrimitive::capability() declines centrally (aclLayoutPrimitives.cpp, the
     * {@code output->lengthOf() == 0} check) rather than reach NEStridedSlice::configure with one. The row
     * must NOT run here even when HAVE_ARMCOMPUTE is set; the native op's own empty-output early return is the
     * only thing exercised, and must still produce a correct (size-0) result.
     */
    @Test
    void derivedAclStridedSliceEmptySliceDeclinesIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{4}, "strided_slice");
        int[] begin = {2}, end = {2}, strides = {1};
        INDArray nativeOut = stridedSliceExec(false, x, 0, 0, 0, 0, 0, begin, end, strides);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("strided_slice",
                () -> helperOut[0] = stridedSliceExec(true, x, 0, 0, 0, 0, 0, begin, end, strides));
        assertFalse(ran && aclCompiledIn(), "empty-slice strided_slice: the ACL row ran on a zero-extent output");
        assertCensusDerived("strided_slice");
        assertBitExactAllowingUnbackedViews(nativeOut, helperOut[0],
                "empty-slice strided_slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * new_axis_mask (sparse dims [new-axis, full-real-axis] over a size-4 1-D input, output shape [1,4]):
     * AclLayoutPrimitive::capability() declines centrally (sliceKeptAxesMatchOutputRank -- no NESlice/
     * NEStridedSlice form inserts a dimension), so this always falls back to the native op regardless of
     * HAVE_ARMCOMPUTE. Still must be bit-exact (there is no other row to compare against once slice.cpp/
     * strided_slice.cpp are deleted -- this is purely the generic CPU/CUDA strided_slice implementation).
     */
    @Test
    void derivedAclStridedSliceNewAxisDeclinesIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{4}, "strided_slice");
        int[] begin = {0, 0}, end = {0, 4}, strides = {1, 1};
        INDArray nativeOut = stridedSliceExec(false, x, 0, 0, 0, 0b01, 0, begin, end, strides);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("strided_slice",
                () -> helperOut[0] = stridedSliceExec(true, x, 0, 0, 0, 0b01, 0, begin, end, strides));
        assertFalse(ran && aclCompiledIn(), "new_axis strided_slice: the ACL row ran on a rank-inserting call");
        assertCensusDerived("strided_slice");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), "new_axis strided_slice: shape");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut[0].dup().data().asFloat(),
                "new_axis strided_slice: bit-exact (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /** RESAMPLE/1 NEAREST: bit-exact where admitted (NEScale's index equals the op's on every output index). */
    @ParameterizedTest(name = "alignCorners={0} halfPixelCenters={1}")
    @MethodSource("nearestModes")
    void derivedAclResizeNearestIsBitExact(boolean alignCorners, boolean halfPixelCenters) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray image = input(DataType.FLOAT, new long[]{1, 4, 6, 3}, "resize");
        INDArray size = Nd4j.createFromArray(8, 12);
        INDArray sameSize = Nd4j.createFromArray(4, 6);
        for (INDArray target : new INDArray[]{size, sameSize}) {
            INDArray nativeOut = withHelpers(false, () -> resizeNearest(image, target, alignCorners, halfPixelCenters));
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan("resize_nearest_neighbor",
                    () -> helperOut[0] = withHelpers(true, () -> resizeNearest(image, target, alignCorners, halfPixelCenters)));
            // Every nearest rule reads source index y for output index y at the same size, so the row must run.
            if (aclCompiledIn() && target == sameSize)
                assertTrue(ran, "same-size resize: the ACL RESAMPLE/1 row did not run");
            assertBitExact(nativeOut, helperOut[0], "resize_nearest_neighbor alignCorners=" + alignCorners
                    + " halfPixelCenters=" + halfPixelCenters + " target=" + target);
        }
    }

    static Stream<Arguments> nearestModes() {
        return Stream.of(Arguments.of(false, false), Arguments.of(true, false), Arguments.of(false, true));
    }

    private static INDArray resizeNearest(INDArray image, INDArray size, boolean alignCorners, boolean halfPixelCenters) {
        ResizeNearestNeighbor op = new ResizeNearestNeighbor();
        op.addInputArgument(image.dup(), size);
        op.addBArgument(alignCorners, halfPixelCenters);
        return Nd4j.exec(op)[0].dup();
    }

    /**
     * NaN, signed zeros, subnormals, infinities, bound ties and the exp and sigmoid tails: the edge grid every
     * activation is compared on, helpers-off native against the ACL vendor kernel.
     */
    private static float[] activationValues() {
        return new float[]{
                Float.NaN, -Float.NaN, 0.0f, -0.0f, Float.MIN_VALUE, -Float.MIN_VALUE,
                Float.MIN_NORMAL, -Float.MIN_NORMAL, 1.0f, -1.0f, 6.0f, -6.0f, 0.5f, -0.5f,
                Float.MAX_VALUE, -Float.MAX_VALUE, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY,
                10f, -10f, 88f, -88f, 100f, -100f
        };
    }

    private static INDArray activationInput() {
        return Nd4j.createFromArray(activationValues()).castTo(DataType.FLOAT);
    }

    /**
     * Elements inside [FLT_MIN, FLT_MAX] for the RELU/CLAMP rows, relu6's upper
     * bound tie (6) and the clip bound ties of clipbyvalue (-2, 3) included.
     */
    private static final float[] CLAMP_DOMAIN_VALUES = {
            1f, -1f, 6f, -6f, 0.5f, -0.5f, 10f, -10f, 88f, -88f, 100f, -100f, 2f, -2f, 3f, -3f, 2.5f,
            Float.MAX_VALUE, -Float.MAX_VALUE, Float.MIN_NORMAL, -Float.MIN_NORMAL};

    /** Elements inside the exp domain (-87 &lt; x &lt; 88). */
    private static final float[] EXP_DOMAIN_VALUES = {-50f, -1f, 0f, 1f, 50f, 80f, 87.9f};

    /** Elements inside the elu domain (x &gt; -87): signed zeros, subnormals, +inf and the positive branch included. */
    private static final float[] ELU_DOMAIN_VALUES = {
            0f, -0f, Float.MIN_VALUE, -Float.MIN_VALUE, Float.MIN_NORMAL, -Float.MIN_NORMAL, 1f, -1f, 6f, -6f, 0.5f,
            -0.5f, Float.MAX_VALUE, Float.POSITIVE_INFINITY, 10f, -10f, 88f, 100f};

    /**
     * Elements inside the sigmoid and silu domain (x &gt; -87, zero or normal and finite), and inside the swish
     * domain (x &gt; -87 / beta) for every beta the swish test uses.
     */
    private static final float[] SIGMOID_DOMAIN_VALUES = {
            0f, -0f, Float.MIN_NORMAL, -Float.MIN_NORMAL, 1f, -1f, 6f, -6f, 0.5f, -0.5f, Float.MAX_VALUE, 10f, -10f,
            88f, 100f};

    /** Elements inside the softplus domain (-1 &lt;= x &lt; 88, zero or normal). */
    private static final float[] SOFTPLUS_DOMAIN_VALUES = {
            0f, -0f, Float.MIN_NORMAL, -Float.MIN_NORMAL, 1f, -1f, 6f, 0.5f, -0.5f, 10f, 87f};

    private static INDArray activation(String op, boolean helpers, INDArray x, double[] tArgs) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(op).addInputs(x);
            if (tArgs.length > 0) {
                Double[] boxed = new Double[tArgs.length];
                for (int i = 0; i < tArgs.length; i++) boxed[i] = tArgs[i];
                builder.addFloatingPointArguments(boxed);
            }
            return Nd4j.exec(builder.build())[0].dup();
        });
    }

    private static void assertBitExact(INDArray expected, INDArray actual, String what) {
        KernelCatalogComparison.assertBitExact(what, expected, actual);
    }

    /**
     * A contraction row's native result over the absolute values of its operands (bias included): the sum of
     * {@code |x||w|} per element that {@link MatmulContractionBound#boundFromMagnitude} builds its bound from.
     */
    private static INDArray absoluteMagnitude(String op, int[] iArgs, INDArray x, INDArray w, INDArray b) {
        return withHelpers(false, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder(op).addInputs(Transforms.abs(x, true), Transforms.abs(w, true));
            if (b != null) builder.addInputs(Transforms.abs(b, true));
            return Nd4j.exec(builder.addIntegerArguments(iArgs).build())[0].dup();
        });
    }

    /**
     * Runs {@code call} with helpers on over an edge grid, and the result must be the helpers-off native one, bit
     * for bit. With ACL compiled in the helper delegates the call: the vendor kernel runs on it. A legacy transform
     * (Exp, Swish) never times a row under its op name, so {@code legacy} selects the engine-wide probe, and
     * {@code row} is then the registered {@code <family>/<functor>} name.
     */
    private static void assertRunsOnEdgeGrid(String row, boolean legacy, Function<Boolean, INDArray> call) {
        INDArray nativeOut = call.apply(false);
        INDArray[] helperOut = new INDArray[1];
        Runnable body = () -> helperOut[0] = call.apply(true);
        boolean ran = legacy ? legacyHelperRan(body) : helperRan(row, body);
        if (aclCompiledIn()) {
            assertTrue(ran, row + ": the ACL helper did not run");
            // Exact rows (relu/relu6/hardtanh/clipbyvalue) are held bit-exact; approximate-transcendental
            // rows (Exp/elu/sigmoid/softplus/Swish/Log) follow the central delegation comparison on interior
            // NEON points while structural edges (NaN, +-Inf, +-0, tails) are handled by native fixup.
            KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE, row,
                    row + ": edge grid", nativeOut, helperOut[0]);
        } else {
            assertBitExact(nativeOut, helperOut[0], row + ": the helper result is native's result");
        }
    }

    /**
     * strided_slice's own MASKED_BEGIN_END_STRIDE preprocessing (strided_slice.cpp's
     * {@code _preprocess_strided_slice}) sets {@code indicesList} non-empty whenever the dense begin/end/stride
     * triples describe a plain strided interval -- LayoutContract.cpp's SLICE case mirrors this into
     * {@code c.viewResult = !dense.empty()}, i.e. both the native op and the derived ACL/oneDNN/MLIR row treat
     * the result as a view that shares the input's backing storage rather than a materialized copy. A view
     * INDArray has no {@code .data()} of its own until something densifies it; on some stride/offset
     * combinations (zero-extent slices, and negative-stride or ellipsis-expanded slices whose dense triples
     * still describe a non-contiguous reinterpretation of the same buffer) {@code .dup()} does not allocate one
     * either, so {@code .data()} is legitimately null on BOTH sides -- that is parity, not a bug. Only a null on
     * exactly one side (native materializes a buffer and the derived row does not, or vice versa) is a real
     * divergence between the two execution paths and must fail loudly instead of NPE-ing on {@code .data()}.
     */
    private static void assertBitExactAllowingUnbackedViews(INDArray nativeOut, INDArray helperOut, String what) {
        assertArrayEquals(nativeOut.shape(), helperOut.shape(), what + ": shape");
        boolean nativeHasData = nativeOut.data() != null;
        boolean helperHasData = helperOut.data() != null;
        if (!nativeHasData && !helperHasData) return;
        assertTrue(nativeHasData && helperHasData,
                what + ": one path materialized a backing buffer and the other did not (native="
                        + nativeHasData + " helper=" + helperHasData + ") -- not a legal shared-view case");
        assertArrayEquals(nativeOut.dup().data().asFloat(), helperOut.dup().data().asFloat(), what + ": bit-exact");
    }

    /**
     * The RELU/CLAMP rows and their tArgs: relu (threshold 0: RELU, run as LU_BOUNDED_RELU(+inf, 0)), relu with another
     * threshold (max(x, t): the one-sided clamp [t, +inf]), relu6 and hardtanh (fixed bounds), clipbyvalue.
     */
    static Stream<Arguments> clampFamilyRows() {
        return Stream.of(Arguments.of("relu", new double[]{0.0}), Arguments.of("relu", new double[]{-1.5}),
                Arguments.of("relu", new double[]{0.5}), Arguments.of("relu", new double[]{-0.0}),
                Arguments.of("relu6", new double[]{0.0}), Arguments.of("hardtanh", new double[0]),
                Arguments.of("clipbyvalue", new double[]{-2.0, 3.0}));
    }

    /**
     * relu (RELU/CLAMP family, threshold 0), relu6 and hardtanh (CLAMP, fixed bounds) and clipbyvalue (CLAMP,
     * runtime bounds) run NEActivationLayer on every call they have a program for. The edge-case grid
     * holds NaN, signed zeros, infinities and subnormals: with ACL compiled in the helper delegates the whole grid to
     * the vendor kernel, and the result must equal helpers off, bit-for-bit, independent of HAVE_ARMCOMPUTE (helpers
     * off is also "native" when ACL is not compiled in, so the comparison alone degenerates to a tautology on this
     * host rather than failing).
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("clampFamilyRows")
    void derivedAclClampFamilyRunsOutsideItsDomain(String op, double[] tArgs) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput();
        assertRunsOnEdgeGrid(op, false, helpers -> activation(op, helpers, x, tArgs));
    }

    /**
     * Inside the domain (finite, normal, nonzero elements, the clip and relu6 bound ties included) the same rows
     * are delegated to ACL and the vendor result equals native bit for bit.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("clampFamilyRows")
    void derivedAclClampFamilyRunsInsideItsDomain(String op, double[] tArgs) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(CLAMP_DOMAIN_VALUES);
        INDArray nativeOut = activation(op, false, x, tArgs);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = activation(op, true, x, tArgs));
        assertBitExact(nativeOut, helperOut[0], op);
        if (aclCompiledIn()) assertTrue(ran, op + ": the ACL row must be delegated");
    }

    /** lrelu (LEAKY_RELU) declares no domain: the whole edge grid is delegated and bit-exact. */
    @Test
    void derivedAclLeakyReluIsBitExactOnTheEdgeGrid() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput();
        assertBitExact(activation("lrelu", false, x, new double[]{0.01}), activation("lrelu", true, x, new double[]{0.01}),
                "lrelu");
    }

    /**
     * The legacy "Exp" tuple's EXP member runs ACL's vendor exp on a call
     * (-87 &lt; x &lt; 88, EXP_DOMAIN_VALUES), held to its declared bound (the COVERAGE_DELEGATION_ULP line, bit-exact
     * where none is declared).
     */
    @Test
    void derivedAclExpRunsWithinItsDeclaredBound() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(EXP_DOMAIN_VALUES);

        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(new Exp(x.dup(), x.dup())).dup());

        INDArray[] helperOut = new INDArray[1];
        boolean ran = legacyHelperRan(() -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(new Exp(x.dup(), x.dup())).dup()));
        if (aclCompiledIn()) {
            assertTrue(ran, "the ACL Exp mapping did not run");
            KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE,
                    "transform_strict/Exp", "Exp", nativeOut, helperOut[0]);
        }
    }

    /**
     * Exp outside -87 &lt; x &lt; 88, where the NEON exp overflows or underflows and sd_exp clamps, and on NaN and
     * the infinities: the helper delegates the whole call to the vendor, and the result must equal native bit for bit.
     */
    @Test
    void derivedAclExpRunsOutsideItsDomain() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(new float[]{-90f, -87f, 88f, 100f, 0f, 1f, Float.NaN,
                Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY});
        assertRunsOnEdgeGrid("transform_strict/Exp", true,
                helpers -> withHelpers(helpers, () -> Nd4j.exec(new Exp(x.dup(), x.dup())).dup()));
    }

    /**
     * tanh: an approximate-transcendental ELEMENTWISE/1 entry (NEActivationLayer TANH) with no domain
     * stated, so the whole edge grid is delegated and held to the declared bound (no domain is proven for ACL's NEON
     * tanh against native, same as cuDNN's and MIOpen's own tanh conversions elsewhere in this ADR item). Mirrors
     * {@link #derivedAclExpRunsWithinItsDeclaredBound} exactly, for the unary "tanh" op.
     */
    @Test
    void derivedAclTanhRunsWithinItsDeclaredBound() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput();

        INDArray nativeOut = activation("tanh", false, x, new double[0]);

        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("tanh", () -> helperOut[0] = activation("tanh", true, x, new double[0]));
        if (aclCompiledIn()) {
            assertTrue(ran, "the ACL tanh mapping did not run on the edge grid");
            KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE, "tanh", "tanh",
                    nativeOut, helperOut[0]);
        }
    }

    /**
     * elu: converted from the unconditional hand-written {@code PLATFORM_IMPL(elu, ENGINE_ARM)}
     * (elu.cpp) to an approximate-transcendental ELEMENTWISE/1 entry on {@code AclActivationPrimitive} that runs on every
     * call it has a program for and is held to its declared bound (bit-exact where none is declared) on the
     * ELU_DOMAIN_VALUES inputs. Mirrors {@link #derivedAclTanhRunsWithinItsDeclaredBound} for "elu".
     */
    @Test
    void derivedAclEluRunsWithinItsDeclaredBound() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(ELU_DOMAIN_VALUES);
        double[] alpha = {1.0};

        INDArray nativeOut = activation("elu", false, x, alpha);

        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("elu", () -> helperOut[0] = activation("elu", true, x, alpha));
        if (aclCompiledIn()) {
            assertTrue(ran, "the ACL elu mapping did not run");
            KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE, "elu", "elu",
                    nativeOut, helperOut[0]);
        }
    }

    /**
     * elu on the edge grid (NaN, signed zeros, the infinities and the exp tail below -87): the helper delegates the
     * whole grid to the vendor, and the result must equal native bit for bit.
     */
    @Test
    void derivedAclEluRunsOutsideItsDomain() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput();
        assertRunsOnEdgeGrid("elu", false, helpers -> activation("elu", helpers, x, new double[]{1.0}));
    }

    /**
     * sigmoid: converted from the unconditional hand-written {@code PLATFORM_IMPL(sigmoid,
     * ENGINE_ARM)} (sigmoid.cpp) to an approximate-transcendental ELEMENTWISE/1 entry on
     * {@code AclActivationPrimitive} that runs on every call it has a program for, held to its declared bound on the
     * SIGMOID_DOMAIN_VALUES inputs. Mirrors {@link #derivedAclTanhRunsWithinItsDeclaredBound} for "sigmoid".
     */
    @Test
    void derivedAclSigmoidRunsWithinItsDeclaredBound() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(SIGMOID_DOMAIN_VALUES);

        INDArray nativeOut = activation("sigmoid", false, x, new double[0]);

        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("sigmoid", () -> helperOut[0] = activation("sigmoid", true, x, new double[0]));
        if (aclCompiledIn()) {
            assertTrue(ran, "the ACL sigmoid mapping did not run");
            KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE, "sigmoid", "sigmoid",
                    nativeOut, helperOut[0]);
        }
    }

    /**
     * sigmoid on the edge grid (NaN, infinities, subnormals, the tail below -87): the helper delegates the whole grid
     * to the vendor, and the result must equal native bit for bit.
     */
    @Test
    void derivedAclSigmoidRunsOutsideItsDomain() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput();
        assertRunsOnEdgeGrid("sigmoid", false, helpers -> activation("sigmoid", helpers, x, new double[0]));
    }

    /**
     * softplus: converted from the unconditional hand-written {@code PLATFORM_IMPL(softplus,
     * ENGINE_ARM)} (softplus.cpp) to an approximate-transcendental ELEMENTWISE/1 entry on
     * {@code AclActivationPrimitive} that runs on every call it has a program for, held to its declared bound on the
     * SOFTPLUS_DOMAIN_VALUES inputs. Mirrors {@link #derivedAclTanhRunsWithinItsDeclaredBound} for "softplus".
     */
    @Test
    void derivedAclSoftplusRunsWithinItsDeclaredBound() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(SOFTPLUS_DOMAIN_VALUES);

        INDArray nativeOut = activation("softplus", false, x, new double[0]);

        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("softplus", () -> helperOut[0] = activation("softplus", true, x, new double[0]));
        if (aclCompiledIn()) {
            assertTrue(ran, "the ACL softplus mapping did not run");
            KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE, "softplus", "softplus",
                    nativeOut, helperOut[0]);
        }
    }

    /**
     * softplus on the edge grid (NaN, infinities, subnormals, values below -1 and from 88): the helper delegates the
     * whole grid to the vendor, and the result must equal native bit for bit.
     */
    @Test
    void derivedAclSoftplusRunsOutsideItsDomain() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput();
        assertRunsOnEdgeGrid("softplus", false, helpers -> activation("softplus", helpers, x, new double[0]));
    }

    /**
     * hardsigmoid (ACL has no HARD_SIGMOID {@code ActivationFunction} enumerator in the pinned release): the op
     * would be LINEAR then LU_BOUNDED_RELU, two ACL calls for one op, so ACL has no row for it (ADR-0184). No ACL
     * helper replaces the op, and the helpers-on result is bit-identical to native.
     */
    @Test
    void hardSigmoidHasNoAclRow() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = activationInput();

        INDArray nativeOut = activation("hardsigmoid", false, x, new double[0]);

        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("hardsigmoid", () -> helperOut[0] = activation("hardsigmoid", true, x, new double[0]));
        assertFalse(ran, "an ACL helper replaced hardsigmoid, but ACL has no row for it");
        assertBitExact(nativeOut, helperOut[0], "hardsigmoid must match native exactly");
    }

    /** swish(beta, x) = x * sigmoid(beta * x): 1.0 is SILU's own shape, 1.702 is GELU_SIGMOID's, 0.5 is neither. */
    static Stream<Arguments> swishBetas() {
        return Stream.of(Arguments.of(1.0), Arguments.of(1.702), Arguments.of(0.5));
    }

    /**
     * swish (generic runtime beta, ADR-0159 G18): the central, parameterized {@code
     * EpilogueActivation::SWISH} row on {@code AclActivationPrimitive} -- ACL's own SWISH {@code
     * ActivationFunction} enumerator, the same one SILU/GELU_SIGMOID use at their own fixed betas, now with a
     * runtime beta read from {@code offered.activationAlpha}. Runs the vendor on every call, for every
     * beta the task names, held to its declared bound. Mirrors {@link #derivedAclEluRunsWithinItsDeclaredBound} for
     * "swish".
     */
    @ParameterizedTest(name = "beta={0}")
    @MethodSource("swishBetas")
    void derivedAclSwishRunsWithinItsDeclaredBound(double beta) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        // "swish" has no CustomOp registration -- the central EpilogueActivation::SWISH row
        // (acl_activation_swish, aclOps.cpp) is a DSP fusion target keyed off the legacy Swish op
        // (KernelSpecFusedMembers.cpp), never a standalone op callable by that name, so
        // DynamicCustomOp.builder("swish") throws "Unknown operations requested". Invoke the legacy
        // Swish op directly, with beta carried through its own extraArgs (mirroring Stabilize's
        // idiom, Swish.java), and detect the ACL run through legacyHelperRan, exactly as the Exp
        // test above does for another legacy transform. The call uses SIGMOID_DOMAIN_VALUES
        // for every beta.
        INDArray x = Nd4j.createFromArray(SIGMOID_DOMAIN_VALUES);

        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(new Swish(x.dup(), x.dup(), beta)).dup());

        INDArray[] helperOut = new INDArray[1];
        boolean ran = legacyHelperRan(() -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(new Swish(x.dup(), x.dup(), beta)).dup()));
        if (aclCompiledIn()) {
            assertTrue(ran, "the ACL swish mapping did not run");
            KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE,
                    "transform_strict/Swish", "swish beta=" + beta, nativeOut, helperOut[0]);
        }
    }

    /**
     * swish on the edge grid (NaN, infinities, subnormals, the sigmoid tail), for every beta: the helper delegates the
     * whole grid to the vendor, and the result must equal native bit for bit. Mirrors
     * {@link #derivedAclEluRunsOutsideItsDomain} for the legacy Swish transform.
     */
    @ParameterizedTest(name = "beta={0}")
    @MethodSource("swishBetas")
    void derivedAclSwishRunsOutsideItsDomain(double beta) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(activationValues());
        assertRunsOnEdgeGrid("transform_strict/Swish", true,
                helpers -> withHelpers(helpers, () -> Nd4j.exec(new Swish(x.dup(), x.dup(), beta)).dup()));
    }

    /** Forces x == z (same backing array) so the op runs through the in-place branch. */
    private static INDArray activationInPlace(String op, boolean helpers, INDArray x, double[] tArgs) {
        return withHelpers(helpers, () -> {
            INDArray buffer = x.dup();
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder(op).addInputs(buffer).addOutputs(buffer);
            if (tArgs.length > 0) {
                Double[] boxed = new Double[tArgs.length];
                for (int i = 0; i < tArgs.length; i++) boxed[i] = tArgs[i];
                builder.addFloatingPointArguments(boxed);
            }
            Nd4j.exec(builder.build());
            return buffer.dup();
        });
    }

    /**
     * Alias safety (a recurring bug class in this codebase): elu/sigmoid/softplus run the vendor on every call, so an
     * exact in-place call (z == x) must produce exactly the same result as the out-of-place call; a partial overlap
     * is not an exact in-place call and is not covered here. The helpers-on in-place result over the edge grid must
     * equal the helpers-off one bit for bit. Checked with helpers on so the ACL path (not just native) is actually
     * exercised whenever {@code HAVE_ARMCOMPUTE} is set; the assertions still hold trivially (both sides native) on
     * this x86 host.
     */
    @Test
    void derivedAclEluSigmoidSoftplusInPlaceMatchesOutOfPlace() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        Object[][] cases = {
                {"elu", new double[]{1.0}, ELU_DOMAIN_VALUES},
                {"sigmoid", new double[0], SIGMOID_DOMAIN_VALUES},
                {"softplus", new double[0], SOFTPLUS_DOMAIN_VALUES}};
        for (Object[] c : cases) {
            String op = (String) c[0];
            double[] tArgs = (double[]) c[1];
            INDArray inside = Nd4j.createFromArray((float[]) c[2]);
            INDArray[] inPlace = new INDArray[1];
            boolean ran = helperRan(op, () -> inPlace[0] = activationInPlace(op, true, inside, tArgs));
            assertBitExact(activation(op, true, inside, tArgs), inPlace[0],
                    op + " in-place (x == z) must match the out-of-place helper result");
            if (aclCompiledIn())
                assertTrue(ran, op + ": an exact in-place call must run the ACL path");
            INDArray edge = Nd4j.createFromArray(activationValues());
            INDArray edgeInPlace = activationInPlace(op, true, edge, tArgs);
            assertBitExact(activation(op, true, edge, tArgs), edgeInPlace,
                    op + " in-place over the edge grid must match the out-of-place helper result bit for bit");
            if (aclCompiledIn()) {
                KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE, op,
                        op + " in-place edge grid", activationInPlace(op, false, edge, tArgs), edgeInPlace);
            } else {
                assertBitExact(activationInPlace(op, false, edge, tArgs), edgeInPlace,
                        op + " in-place over the edge grid must match native bit for bit");
            }
        }
    }

    // ── ADR-0159 Section 3a rows: the composed DelegationBackend.h builder ────
    //
    // aclOps.cpp moved every row above onto kernelspec::registerDelegationBackendProvider
    // (DelegatedOp + VendorPrimitive + OperandAdapter, DelegationBackend.h) and added new
    // ELEMENTWISE_BINARY/1 (arithmetic/compare/logical), POOL/1, CONTRACT/1 and FILL/1 rows.
    // Every case below follows the SAME degenerate-but-still-useful shape the rest of this
    // class documents: on this (x86) host HAVE_ARMCOMPUTE is unset, so helpers-on can never
    // actually dispatch to ACL and the assertion is "helpers on == helpers off == native";
    // on an ARM build with ACL compiled in it becomes a real parity check for each new row.

    private static INDArray binaryOp(String op, boolean helpers, INDArray x, INDArray y) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x, y).build())[0].dup());
    }

    private static INDArray unaryOp(String op, boolean helpers, INDArray x) {
        return withHelpers(helpers, () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x).build())[0].dup());
    }

    /** acl_add/acl_subtract/acl_multiply/acl_divide/acl_minimum/acl_maximum: FULL/FULL, FLOAT32, exact. */
    static Stream<Arguments> arithmeticBinaryOps() {
        return Stream.of(Arguments.of("add"), Arguments.of("subtract"), Arguments.of("multiply"),
                Arguments.of("divide"), Arguments.of("minimum"), Arguments.of("maximum"));
    }

    @ParameterizedTest(name = "{0} helpers-on vs helpers-off")
    @MethodSource("arithmeticBinaryOps")
    void derivedAclArithmeticBinaryMatchesNative(String op) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{4, 5}, op);
        INDArray y = input(DataType.FLOAT, new long[]{4, 5}, op).add(0.37);
        INDArray nativeOut = binaryOp(op, false, x.dup(), y.dup());
        INDArray helperOut = binaryOp(op, true, x.dup(), y.dup());
        assertArrayEquals(nativeOut.data().asFloat(), helperOut.data().asFloat(),
                op + ": helpers on must match helpers off on this host (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * acl_minimum/acl_maximum are ordered picks: native's sd_min/sd_max return the SECOND operand on a NaN and on
     * a +0/-0 tie, while NEElementwiseMin/Max use NEON FMIN/FMAX (NaN propagates, -0 &lt; +0) on the vector body
     * and std::min/std::max on the tail. The pick is delegated on the NaN and signed-zero edges too: the vendor runs
     * on every call, and helpers on must equal helpers off bit-for-bit (sign of zero included).
     */
    static Stream<Arguments> pickOps() {
        return Stream.of(Arguments.of("minimum"), Arguments.of("maximum"));
    }

    @ParameterizedTest(name = "{0} NaN and signed-zero pick edges, helpers-on vs helpers-off")
    @MethodSource("pickOps")
    void derivedAclPickEdgesMatchNativeBitForBit(String op) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        float[][][] cases = {
                {{Float.NaN, 1f, 0f, -0f, Float.POSITIVE_INFINITY, 2f, -3f, 4f},
                        {1f, Float.NaN, -0f, 0f, 1f, 2f, -4f, 5f}},
                {{0f, -0f, 1.5f, 0f, -0f, 7f, -7f, 0f}, {-0f, 0f, -1.5f, 0f, -0f, 7f, 8f, -0f}},
        };
        for (float[][] c : cases) {
            INDArray x = Nd4j.createFromArray(c[0]);
            INDArray y = Nd4j.createFromArray(c[1]);
            float[] e = binaryOp(op, false, x.dup(), y.dup()).data().asFloat();
            INDArray[] helperOut = new INDArray[1];
            boolean ran = helperRan(op, () -> helperOut[0] = binaryOp(op, true, x.dup(), y.dup()));
            if (aclCompiledIn()) assertTrue(ran, op + ": the ACL pick must run on the NaN and signed-zero edges");
            float[] a = helperOut[0].data().asFloat();
            int[] eBits = new int[e.length];
            int[] aBits = new int[a.length];
            for (int i = 0; i < e.length; i++) {
                eBits[i] = Float.floatToIntBits(e[i]);
                aBits[i] = Float.floatToIntBits(a[i]);
            }
            assertArrayEquals(eBits, aBits, op + " " + Arrays.toString(c[0]) + " vs " + Arrays.toString(c[1])
                    + ": helpers on must match native bit-for-bit (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
        }
    }

    /** acl_greater/acl_greater_equal/acl_less/acl_less_equal/acl_equals/acl_not_equals: FLOAT32 in, BOOL out. */
    static Stream<Arguments> comparisonBinaryOps() {
        return Stream.of(Arguments.of("greater"), Arguments.of("greater_equal"), Arguments.of("less"),
                Arguments.of("less_equal"), Arguments.of("equals"), Arguments.of("not_equals"));
    }

    @ParameterizedTest(name = "{0} helpers-on vs helpers-off")
    @MethodSource("comparisonBinaryOps")
    void derivedAclComparisonBinaryMatchesNative(String op) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{4, 5}, op);
        INDArray y = input(DataType.FLOAT, new long[]{4, 5}, op).add(0.37);
        INDArray nativeOut = binaryOp(op, false, x.dup(), y.dup());
        INDArray helperOut = binaryOp(op, true, x.dup(), y.dup());
        assertEquals(DataType.BOOL, nativeOut.dataType(), op + ": expected a BOOL result");
        assertArrayEquals(nativeOut.data().asBoolean(), helperOut.data().asBoolean(),
                op + ": helpers on must match helpers off on this host (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /** acl_logical_and/acl_logical_or ("boolean_and"/"boolean_or"): BOOL throughout. */
    static Stream<Arguments> logicalBinaryOps() {
        return Stream.of(Arguments.of("boolean_and"), Arguments.of("boolean_or"));
    }

    @ParameterizedTest(name = "{0} helpers-on vs helpers-off")
    @MethodSource("logicalBinaryOps")
    void derivedAclLogicalBinaryMatchesNative(String op) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(new boolean[]{true, false, true, false, true, false}).reshape(2, 3);
        INDArray y = Nd4j.createFromArray(new boolean[]{true, true, false, false, true, true}).reshape(2, 3);
        INDArray nativeOut = binaryOp(op, false, x.dup(), y.dup());
        INDArray helperOut = binaryOp(op, true, x.dup(), y.dup());
        assertArrayEquals(nativeOut.data().asBoolean(), helperOut.data().asBoolean(),
                op + ": helpers on must match helpers off on this host (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * bias_add ("biasadd", ADR-0159 G18): acl_biasadd, {@code binaryElementwiseMapping}
     * over the existing {@code AclArithmeticPrimitive} ADD instance with FULL/BROADCAST placements (the bias
     * operand aligned on the trailing/channel axis, {@code NEArithmeticAddition}'s own numpy-style
     * broadcast) -- exact, a plain ADD.
     */
    @Test
    void derivedAclBiasAddIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{4, 5}, "biasadd");
        INDArray bias = Nd4j.createFromArray(new float[]{0.1f, -0.2f, 0.3f, -0.4f, 0.5f});
        INDArray nativeOut = binaryOp("biasadd", false, x.dup(), bias.dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("biasadd", () -> helperOut[0] = binaryOp("biasadd", true, x.dup(), bias.dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL biasadd mapping did not run");
        assertBitExact(nativeOut, helperOut[0], "biasadd");
    }

    /**
     * where ("select", ADR-0159 G18): acl_select, the new {@code AclSelectPrimitive}
     * ({@code NESelect}-backed) over {@code TernarySelectRegion.h}'s FULL/FULL/FULL three-stream mapping --
     * exact ({@code NESelect} copies bits, never computes).
     */
    @Test
    void derivedAclSelectIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray condition = Nd4j.createFromArray(new boolean[]{true, false, true, false, true, false}).reshape(2, 3);
        INDArray x = input(DataType.FLOAT, new long[]{2, 3}, "select");
        INDArray y = input(DataType.FLOAT, new long[]{2, 3}, "select").add(10.0);
        INDArray nativeOut = selectOp(false, condition.dup(), x.dup(), y.dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("select", () -> helperOut[0] = selectOp(true, condition.dup(), x.dup(), y.dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL select mapping did not run");
        assertBitExact(nativeOut, helperOut[0], "select");
    }

    private static INDArray selectOp(boolean helpers, INDArray condition, INDArray x, INDArray y) {
        return withHelpers(helpers,
                () -> Nd4j.exec(DynamicCustomOp.builder("select").addInputs(condition, x, y).build())[0].dup());
    }

    /**
     * prelu (identically shaped alpha, ADR-0159 G18): acl_prelu, the
     * {@code ELEMENTWISE_BINARY/1} IDIOM row over {@code NEPReluLayer} (AclIdiomPrimitive) -- FULL/FULL
     * FLOAT32. {@code NEPReluLayer}'s {@code x > 0 ? x : alpha * x} differs from native's
     * {@code x < 0 ? alpha * x : x} only at x = +-0, so admission (capability()) proves every alpha element
     * finite with a clear sign bit before it ever reaches ACL; alpha here is non-negative for that reason,
     * and exact. A broadcast/per-channel alpha stays
     * on the separate ADR-0155 KernelExpr lane, not this row (see
     * {@link #eagerDelegationCensusStatesDerivedAndUnmappedRows}).
     */
    @Test
    void derivedAclPreluIsBitExact() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        // Rank-1 x: prelu's own default alpha contract (preluAlphaShape, prelu.cpp) is
        // inputShape[1:] -- the batch (leading) dimension always broadcasts unless the input
        // is rank 1, so a rank>=2 x (e.g. [4, 5]) can never take a FULL-shaped alpha matching
        // its own full shape (native itself rejects alpha length 20 against its expected [5]).
        // Rank 1 is the one shape where "identically shaped" (this IDIOM row's own admission)
        // coincides with prelu's real contract: expectedAlphaShape == inputShape == [5].
        INDArray x = input(DataType.FLOAT, new long[]{5}, "prelu");
        INDArray alpha = Transforms.abs(input(DataType.FLOAT, new long[]{5}, "prelu_alpha"), false);
        INDArray nativeOut = binaryOp("prelu", false, x.dup(), alpha.dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("prelu", () -> helperOut[0] = binaryOp("prelu", true, x.dup(), alpha.dup()));
        if (aclCompiledIn()) assertTrue(ran, "the ACL prelu mapping did not run");
        assertBitExact(nativeOut, helperOut[0], "prelu");
    }

    /**
     * acl_pow runs on the vendor (NEElementwisePower, not proven correctly-rounded against native's libm powf), so
     * KernelCatalogComparison holds the call to its declared bound (bit-exact where none is declared). On this host
     * it is always native either way.
     */
    @Test
    void derivedAclPowRunsWithinItsDeclaredBound() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{4, 5}, "Pow").add(3.1);
        INDArray y = Nd4j.valueArrayOf(new long[]{4, 5}, 2.0, DataType.FLOAT);
        INDArray nativeOut = binaryOp("Pow", false, x.dup(), y.dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("Pow", () -> helperOut[0] = binaryOp("Pow", true, x.dup(), y.dup()));
        if (aclCompiledIn()) {
            assertTrue(ran, "the ACL pow mapping did not run");
            KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE, "Pow", "Pow", nativeOut,
                    helperOut[0]);
        }
    }

    /** acl_square (MUL(x,x) idiom): exact. */
    @Test
    void derivedAclSquareMatchesNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{4, 5}, "square");
        INDArray nativeOut = unaryOp("square", false, x.dup());
        INDArray helperOut = unaryOp("square", true, x.dup());
        assertArrayEquals(nativeOut.data().asFloat(), helperOut.data().asFloat(),
                "square: helpers on must match helpers off on this host (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    /**
     * acl_log runs on the vendor (NELogLayer) for every call and is held to its declared bound by
     * KernelCatalogComparison (bit-exact where none is declared). On this host it is native either way, so this case
     * proves the mapping only under ACL; it is exercised anyway for helpers-on/off parity.
     */
    @Test
    void derivedAclLogRunsWithinItsDeclaredBound() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        // "log" is a legacy transform op (Log.java, opNum 24), never a CustomOp -- DynamicCustomOp.builder("log")
        // throws "Unknown operations requested" because the CustomOperations map never holds it. Invoke the
        // legacy op class directly, exactly as derivedAclExpRunsWithinItsDeclaredBound does for "Exp" above.
        INDArray x = input(DataType.FLOAT, new long[]{4, 5}, "log").add(3.1);
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(new Log(x.dup(), x.dup())).dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = legacyHelperRan(() -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(new Log(x.dup(), x.dup())).dup()));
        if (aclCompiledIn()) {
            assertTrue(ran, "the ACL log mapping did not run");
            KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE,
                    "transform_strict/Log", "log", nativeOut, helperOut[0]);
        } else {
            assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                    "log: helpers on must match helpers off on this host (HAVE_ARMCOMPUTE=false)");
        }
    }

    /** Elements inside the log domain (FLT_MIN &lt;= x &lt;= FLT_MAX: positive, normal and finite). */
    private static final float[] LOG_DOMAIN_VALUES = {1f, 2f, 0.5f, 10f, 100f, 0.01f, 1e-30f, 1e30f, 3.1f, 7.7f};

    /**
     * acl_log with every element inside [FLT_MIN, FLT_MAX]: with ACL compiled in the helper runs, and NELogLayer
     * stays within its declared bound of native (bit-exact where none is declared).
     */
    @Test
    void derivedAclLogRunsInsideItsDomain() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(LOG_DOMAIN_VALUES);
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(new Log(x.dup(), x.dup())).dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = legacyHelperRan(() -> helperOut[0] = withHelpers(true,
                () -> Nd4j.exec(new Log(x.dup(), x.dup())).dup()));
        if (aclCompiledIn()) {
            assertTrue(ran, "the ACL log mapping did not run");
            KernelCatalogComparison.assertDelegationMatchesNative(ACL_DELEGATION_DEVICE,
                    "transform_strict/Log", "log", nativeOut, helperOut[0]);
        } else {
            assertArrayEquals(nativeOut.data().asFloat(), helperOut[0].data().asFloat(),
                    "log: helpers on must match helpers off on this host (HAVE_ARMCOMPUTE=false)");
        }
    }

    /**
     * acl_log on the edge grid (zero, where native returns log(SD_EPSILON) and the kernel -inf; negatives, NaN,
     * infinities and subnormals): the helper runs the whole grid on the vendor, and the result must equal native bit
     * for bit. Mirrors {@link #derivedAclExpRunsOutsideItsDomain} for the legacy Log transform.
     */
    @Test
    void derivedAclLogRunsOutsideItsDomain() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = Nd4j.createFromArray(activationValues());
        assertRunsOnEdgeGrid("transform_strict/Log", true,
                helpers -> withHelpers(helpers, () -> Nd4j.exec(new Log(x.dup(), x.dup())).dup()));
    }

    /** acl_avgpool2d / acl_maxpool2d (POOL/1): NCHW, rank 4, dilation pinned to 1 centrally. */
    static Stream<Arguments> poolOps() {
        return Stream.of(Arguments.of("avgpool2d"), Arguments.of("maxpool2d"));
    }

    @ParameterizedTest(name = "{0} helpers-on vs helpers-off")
    @MethodSource("poolOps")
    void derivedAclPoolMatchesNative(String op) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{1, 2, 6, 6}, op);
        // kH, kW, sH, sW, pH, pW, dH, dW, isSameMode, extraParam0 (avg: exclude-pad toggle), isNCHW.
        int[] iArgs = {2, 2, 2, 2, 0, 0, 1, 1, 0, 0, 1};
        INDArray nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x.dup()).addIntegerArguments(iArgs).build())[0].dup());
        INDArray helperOut = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x.dup()).addIntegerArguments(iArgs).build())[0].dup());
        if (aclCompiledIn() && op.equals("avgpool2d")) {
            INDArray absMagnitude = withHelpers(false,
                    () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(Transforms.abs(x, true))
                            .addIntegerArguments(iArgs).build())[0].dup());
            String engine = ContractionUlp.helperEngine(ACL_DELEGATION_DEVICE, ContractionUlp.inventoryReport());
            assertNotNull(engine, op + ": the catalog inventory carries no CONTRACTION_HELPER_ENGINE alias for "
                    + ACL_DELEGATION_DEVICE);
            KernelCatalogComparison.assertFoldMatchesNative(engine, FoldUlp.Family.MEAN, op, nativeOut, helperOut,
                    absMagnitude, 4L, 0.0);
        } else {
            assertArrayEquals(nativeOut.data().asFloat(), helperOut.data().asFloat(),
                    op + ": helpers on must match helpers off on this host (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
        }
    }

    /** acl_matmul (CONTRACT/1): plain, untransposed, rank-2 GEMM only -- armPlainMatmul's own restriction. */
    @Test
    void derivedAclMatmulMatchesNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{3, 4}, "matmul");
        INDArray y = input(DataType.FLOAT, new long[]{4, 5}, "matmul");
        INDArray nativeOut = binaryOp("matmul", false, x.dup(), y.dup());
        INDArray helperOut = binaryOp("matmul", true, x.dup(), y.dup());
        MatmulContractionBound.assertWithin("matmul: helpers on must match helpers off on this host "
                + "(HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")", nativeOut, helperOut,
                MatmulContractionBound.bound(x, y, false, false, false, 1.0,
                        MatmulContractionBound.unitRoundoff(DataType.FLOAT)));
    }

    /**
     * matmul + fused bias (CONTRACT_EPILOGUE/1: the region's own bias epilogue, run in {@code AclGemmPrimitive}'s
     * one NEGEMM call over {@code armGemmEpilogueProfile()}). There is no single ND4J op for "matmul with a fused
     * bias": native expresses it as {@code xw_plus_b} (one op, rank-2 only), and an activation after it is a
     * separate op that runs on its own row -- delegation never fuses one op's vendor call into the next op's
     * (ADR-0184). These two cases pin parity of {@code xw_plus_b} and of {@code xw_plus_b} followed by relu
     * (helpers on vs off) exactly as {@code OneDnnContractParityTest#xwPlusBStillAgreesWithNative} does for
     * oneDNN.
     */
    @Test
    void derivedAclMatmulBiasMatchesNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{3, 4}, "matmul");
        INDArray w = input(DataType.FLOAT, new long[]{4, 5}, "matmul");
        INDArray bias = input(DataType.FLOAT, new long[]{5}, "matmul");
        INDArray nativeOut = withHelpers(false,
                () -> Nd4j.exec(DynamicCustomOp.builder("xw_plus_b").addInputs(x.dup(), w.dup(), bias.dup()).build())[0].dup());
        INDArray helperOut = withHelpers(true,
                () -> Nd4j.exec(DynamicCustomOp.builder("xw_plus_b").addInputs(x.dup(), w.dup(), bias.dup()).build())[0].dup());
        MatmulContractionBound.assertWithin("xw_plus_b (matmul + fused bias): helpers on must match helpers off on "
                + "this host (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")", nativeOut, helperOut,
                MatmulContractionBound.bound(x, w, false, false, false, 1.0,
                        MatmulContractionBound.unitRoundoff(DataType.FLOAT), bias.reshape(1, 5).broadcast(3, 5)));
    }

    @Test
    void derivedAclMatmulBiasReluMatchesNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray x = input(DataType.FLOAT, new long[]{3, 4}, "matmul");
        INDArray w = input(DataType.FLOAT, new long[]{4, 5}, "matmul");
        INDArray bias = input(DataType.FLOAT, new long[]{5}, "matmul");
        INDArray nativeOut = withHelpers(false, () -> {
            INDArray biased = Nd4j.exec(DynamicCustomOp.builder("xw_plus_b").addInputs(x.dup(), w.dup(), bias.dup()).build())[0];
            return Nd4j.exec(DynamicCustomOp.builder("relu").addInputs(biased).build())[0].dup();
        });
        INDArray helperOut = withHelpers(true, () -> {
            INDArray biased = Nd4j.exec(DynamicCustomOp.builder("xw_plus_b").addInputs(x.dup(), w.dup(), bias.dup()).build())[0];
            return Nd4j.exec(DynamicCustomOp.builder("relu").addInputs(biased).build())[0].dup();
        });
        MatmulContractionBound.assertWithin("xw_plus_b + relu (matmul + fused bias + activation): helpers on must "
                + "match helpers off on this host (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")", nativeOut, helperOut,
                MatmulContractionBound.bound(x, w, false, false, false, 1.0,
                        MatmulContractionBound.unitRoundoff(DataType.FLOAT), bias.reshape(1, 5).broadcast(3, 5)));
    }

    // ───────────── RELU zero-bounds regression pin ─────────────
    //
    // The RELU EpilogueDescriptor carries clampLow = clampHigh = 0 (EpilogueDescriptor.h): only CLAMP reads its
    // bounds. AclActivationPrimitive and AclGemmPrimitive once built CLAMP(clampLow, clampHigh) for RELU too, i.e.
    // ACL's LU_BOUNDED_RELU(0, 0), which writes 0 to EVERY element. RELU is CLAMP(+0, +inf). Most edge-grid elements
    // are zero, negative, NaN or out of range, so the grid alone barely shows that bug. Every case below therefore
    // also runs a plain row of positive normals: relu is the identity there, so a zeroed result fails against the
    // input itself, not only against native.

    /** Positive normal floats: relu(x) == x, bit for bit. */
    private static final float[] POSITIVE_NORMAL_VALUES = {
            Float.MIN_NORMAL, 0.5f, 1f, 2.5f, 6f, 10f, 88f, 100f, 1.0e30f, Float.MAX_VALUE};

    /** relu with its cutoff left at the default and with an explicit 0: both classify as RELU, not CLAMP. */
    static Stream<Arguments> reluZeroBoundsRows() {
        return Stream.of(Arguments.of("default cutoff", new double[0]), Arguments.of("cutoff 0", new double[]{0.0}));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("reluZeroBoundsRows")
    void aclReluIsNotZeroedByItsZeroClampBounds(String name, double[] tArgs) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray edge = activationInput();
        assertRunsOnEdgeGrid("relu", false, helpers -> activation("relu", helpers, edge, tArgs));

        INDArray positive = Nd4j.createFromArray(POSITIVE_NORMAL_VALUES);
        INDArray nativeOut = activation("relu", false, positive, tArgs);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("relu", () -> helperOut[0] = activation("relu", true, positive, tArgs));
        if (aclCompiledIn()) assertTrue(ran, "relu " + name + ": the ACL row did not run on the positive-normal row");
        assertBitExact(nativeOut, helperOut[0], "relu " + name + " on positive normals");
        assertBitExact(positive, helperOut[0], "relu " + name + " on positive normals: relu is the identity here, not 0");
    }

    /**
     * The same pin through matmul followed by relu. The GEMM runs on acl_matmul and relu on its own ACL activation
     * row. AclGemmPrimitive's own RELU epilogue (which carries the same CLAMP(+0, +inf) fix) is reachable neither
     * eagerly nor through DSP. Eagerly: a CONTRACT_EPILOGUE/1 call carries only its op row's own epilogue
     * (RowDispatch.cpp), and no matmul row's own epilogue has an activation (xw_plus_b and the GEMM rows are bias /
     * linear only). Through DSP: FusionPass's MATMUL_BIAS_ACTIVATION offer is claimed only by the native matmul
     * helpers, cuBLASLt and Vulkan (the only claimEpilogue callers; MatmulEpilogueBinding.h: a delegated op is one
     * vendor call, ADR-0184, so no delegation backend claims an offer). armGemmEpilogueProfile is the
     * CONTRACT_EPILOGUE/1 rows' own-region admission (DelegatedOp::epilogue), not a DSP offer consumer. A DSP
     * matmul + bias + relu on ACL therefore runs as three ops, as this case does eagerly. Both ACL rows must run. The relu result must be native relu of
     * the helper GEMM's own product, bit for bit, over the edge grid. The GEMM itself is held to its contraction
     * bound by {@link #derivedAclMatmulMatchesNative}. With K = 1 and a unit weight each product is x * 1 + 0, which
     * is exact for a nonzero x, so on the positive-normal row both the product and the relu output must equal x.
     */
    @Test
    void aclMatmulThenReluIsNotZeroedByItsZeroClampBounds() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        for (float[] values : new float[][]{activationValues(), POSITIVE_NORMAL_VALUES}) {
            boolean positiveRow = values == POSITIVE_NORMAL_VALUES;
            String what = "matmul + relu (" + (positiveRow ? "positive normals" : "edge grid") + ")";
            INDArray x = Nd4j.createFromArray(values).reshape(values.length, 1);
            INDArray w = Nd4j.ones(DataType.FLOAT, 1, 1);
            INDArray[] product = new INDArray[1];
            INDArray[] helperOut = new INDArray[1];
            List<HelperEngineTiming.Row> rows = HelperEngineTiming.capture("matmul_relu", () -> withHelpers(true, () -> {
                product[0] = Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(x.dup(), w.dup()).build())[0].dup();
                helperOut[0] = Nd4j.exec(DynamicCustomOp.builder("relu").addInputs(product[0].dup()).build())[0].dup();
                return helperOut[0];
            }));
            if (aclCompiledIn()) {
                assertTrue(HelperEngineTiming.opRow(rows, "matmul").ranOn(HelperEngineTiming.ARM),
                        what + ": the ACL GEMM row did not run: " + rows);
                assertTrue(HelperEngineTiming.opRow(rows, "relu").ranOn(HelperEngineTiming.ARM),
                        what + ": the ACL relu row did not run: " + rows);
            }
            assertBitExact(activation("relu", false, product[0], new double[0]), helperOut[0],
                    what + ": relu of the GEMM product is native relu of that product");
            if (positiveRow) {
                assertBitExact(x, product[0], what + ": x * 1 is exact for a positive normal");
                assertBitExact(x, helperOut[0], what + ": relu is the identity on positive normals, not 0");
            }
        }
    }

    // ── CONVOLUTION/1 (AclConvolutionPrimitive: conv2d, depthwise_conv2d, conv1d, deconv2d) ──
    // These are the same degenerate-but-still-useful shape as every other case in this class:
    // HAVE_ARMCOMPUTE is unset on this (x86) host, so helpers-on can never actually dispatch to
    // ACL, and the assertion is "helpers on == helpers off == native"; on an ARM build with ACL
    // compiled in each becomes a real parity check for that row. Weight-format permutations
    // mirror ConvolutionShapeAndKernelResolutionRegressionTest's own verified wFormat-sweep
    // pattern (permute the canonical layout, never hand-build a second tensor). depthwise_conv2d
    // and deconv2d fix dilation at 1 -- AclConvolutionPrimitive::capability() declines any other
    // value for those two entries (depthwiseConv2d.cpp's / deconv2d.cpp's own original
    // restriction, ported verbatim); conv2d and conv1d keep dilation out of
    // windowRegionMapping's rank-pinning (rank=0 in the WindowRegionTuple), so conv2d alone
    // sweeps dilation != 1 here -- conv1d's own dW argument is swept too since conv1d shares
    // CONV_IM2COL_GEMM with conv2d and carries the same freedom.

    private static INDArray conv2dWeights(long kH, long kW, long iC, long oC, int wFormat) {
        INDArray base = input(DataType.FLOAT, new long[]{kH, kW, iC, oC}, "conv2d");
        switch (wFormat) {
            case 0: return base;                                  // [kH, kW, iC, oC]
            case 1: return base.permute(3, 2, 0, 1).dup('c');      // [oC, iC, kH, kW]
            case 2: return base.permute(3, 0, 1, 2).dup('c');      // [oC, kH, kW, iC]
            default: throw new IllegalArgumentException("wFormat " + wFormat);
        }
    }

    static Stream<Arguments> conv2dCases() {
        List<Arguments> cases = new ArrayList<>();
        for (int isNCHW : new int[]{0, 1})
            for (int wFormat : new int[]{0, 1, 2})
                for (boolean bias : new boolean[]{false, true})
                    for (int dilation : new int[]{1, 2})
                        cases.add(Arguments.of(isNCHW, wFormat, bias, dilation));
        return cases.stream();
    }

    @ParameterizedTest(name = "conv2d isNCHW={0} wFormat={1} bias={2} dilation={3}")
    @MethodSource("conv2dCases")
    void derivedAclConv2dMatchesNative(int isNCHW, int wFormat, boolean bias, int dilation) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long bS = 2, iC = 3, oC = 4, kH = 3, kW = 3, iH = 8, iW = 8;
        INDArray x = isNCHW == 0
                ? input(DataType.FLOAT, new long[]{bS, iC, iH, iW}, "conv2d")
                : input(DataType.FLOAT, new long[]{bS, iH, iW, iC}, "conv2d");
        INDArray w = conv2dWeights(kH, kW, iC, oC, wFormat);
        INDArray b = bias ? input(DataType.FLOAT, new long[]{oC}, "conv2d") : null;
        int[] iArgs = {(int) kH, (int) kW, 1, 1, 0, 0, dilation, dilation, 0, isNCHW, wFormat};

        INDArray nativeOut = withHelpers(false, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("conv2d").addInputs(x.dup(), w.dup());
            if (b != null) builder.addInputs(b.dup());
            return Nd4j.exec(builder.addIntegerArguments(iArgs).build())[0].dup();
        });
        INDArray helperOut = withHelpers(true, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("conv2d").addInputs(x.dup(), w.dup());
            if (b != null) builder.addInputs(b.dup());
            return Nd4j.exec(builder.addIntegerArguments(iArgs).build())[0].dup();
        });
        assertArrayEquals(nativeOut.shape(), helperOut.shape(), "conv2d: shape mismatch");
        MatmulContractionBound.assertWithin("conv2d (NCHW=" + isNCHW + " wFormat=" + wFormat + " bias=" + bias
                + " dilation=" + dilation + "): helpers on must match helpers off on this host (HAVE_ARMCOMPUTE="
                + aclCompiledIn() + ")", nativeOut, helperOut, MatmulContractionBound.boundFromMagnitude(
                absoluteMagnitude("conv2d", iArgs, x, w, b), kH * kW * iC,
                MatmulContractionBound.unitRoundoff(DataType.FLOAT)));
    }

    private static INDArray depthwiseWeights(long kH, long kW, long iC, long mC, int wFormat) {
        INDArray base = input(DataType.FLOAT, new long[]{kH, kW, iC, mC}, "depthwise_conv2d");
        switch (wFormat) {
            case 0: return base;                                  // [kH, kW, iC, mC]
            case 1: return base.permute(3, 2, 0, 1).dup('c');      // [mC, iC, kH, kW]
            case 2: return base.permute(3, 0, 1, 2).dup('c');      // [mC, kH, kW, iC]
            default: throw new IllegalArgumentException("wFormat " + wFormat);
        }
    }

    static Stream<Arguments> depthwiseConv2dCases() {
        List<Arguments> cases = new ArrayList<>();
        for (int isNCHW : new int[]{0, 1})
            for (int wFormat : new int[]{0, 1, 2})
                for (boolean bias : new boolean[]{false, true})
                    cases.add(Arguments.of(isNCHW, wFormat, bias));
        return cases.stream();
    }

    @ParameterizedTest(name = "depthwise_conv2d isNCHW={0} wFormat={1} bias={2}")
    @MethodSource("depthwiseConv2dCases")
    void derivedAclDepthwiseConv2dMatchesNative(int isNCHW, int wFormat, boolean bias) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long bS = 2, iC = 3, mC = 2, oC = iC * mC, kH = 3, kW = 3, iH = 8, iW = 8;
        INDArray x = isNCHW == 0
                ? input(DataType.FLOAT, new long[]{bS, iC, iH, iW}, "depthwise_conv2d")
                : input(DataType.FLOAT, new long[]{bS, iH, iW, iC}, "depthwise_conv2d");
        INDArray w = depthwiseWeights(kH, kW, iC, mC, wFormat);
        INDArray b = bias ? input(DataType.FLOAT, new long[]{oC}, "depthwise_conv2d") : null;
        int[] iArgs = {(int) kH, (int) kW, 1, 1, 0, 0, 1, 1, 0, isNCHW, wFormat};

        INDArray nativeOut = withHelpers(false, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder("depthwise_conv2d").addInputs(x.dup(), w.dup());
            if (b != null) builder.addInputs(b.dup());
            return Nd4j.exec(builder.addIntegerArguments(iArgs).build())[0].dup();
        });
        INDArray helperOut = withHelpers(true, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder =
                    DynamicCustomOp.builder("depthwise_conv2d").addInputs(x.dup(), w.dup());
            if (b != null) builder.addInputs(b.dup());
            return Nd4j.exec(builder.addIntegerArguments(iArgs).build())[0].dup();
        });
        assertArrayEquals(nativeOut.shape(), helperOut.shape(), "depthwise_conv2d: shape mismatch");
        MatmulContractionBound.assertWithin("depthwise_conv2d (NCHW=" + isNCHW + " wFormat=" + wFormat + " bias="
                + bias + "): helpers on must match helpers off on this host (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")",
                nativeOut, helperOut, MatmulContractionBound.boundFromMagnitude(
                        absoluteMagnitude("depthwise_conv2d", iArgs, x, w, b), kH * kW,
                        MatmulContractionBound.unitRoundoff(DataType.FLOAT)));
    }

    private static INDArray conv1dWeights(long kW, long iC, long oC, int wFormat) {
        INDArray base = input(DataType.FLOAT, new long[]{kW, iC, oC}, "conv1d");
        switch (wFormat) {
            case 0: return base;                             // [kW, iC, oC]
            case 1: return base.permute(2, 1, 0).dup('c');    // [oC, iC, kW]
            case 2: return base.permute(2, 0, 1).dup('c');    // [oC, kW, iC]
            default: throw new IllegalArgumentException("wFormat " + wFormat);
        }
    }

    static Stream<Arguments> conv1dCases() {
        List<Arguments> cases = new ArrayList<>();
        for (int isNCW : new int[]{0, 1})
            for (int wFormat : new int[]{0, 1, 2})
                for (boolean bias : new boolean[]{false, true})
                    for (int dilation : new int[]{1, 2})
                        cases.add(Arguments.of(isNCW, wFormat, bias, dilation));
        return cases.stream();
    }

    @ParameterizedTest(name = "conv1d isNCW={0} wFormat={1} bias={2} dilation={3}")
    @MethodSource("conv1dCases")
    void derivedAclConv1dMatchesNative(int isNCW, int wFormat, boolean bias, int dilation) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long bS = 2, iC = 3, oC = 4, kW = 3, iW = 8;
        INDArray x = isNCW == 0
                ? input(DataType.FLOAT, new long[]{bS, iC, iW}, "conv1d")
                : input(DataType.FLOAT, new long[]{bS, iW, iC}, "conv1d");
        INDArray w = conv1dWeights(kW, iC, oC, wFormat);
        INDArray b = bias ? input(DataType.FLOAT, new long[]{oC}, "conv1d") : null;
        int[] iArgs = {(int) kW, 1, 0, dilation, 0, isNCW, wFormat};

        INDArray nativeOut = withHelpers(false, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("conv1d").addInputs(x.dup(), w.dup());
            if (b != null) builder.addInputs(b.dup());
            return Nd4j.exec(builder.addIntegerArguments(iArgs).build())[0].dup();
        });
        INDArray helperOut = withHelpers(true, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("conv1d").addInputs(x.dup(), w.dup());
            if (b != null) builder.addInputs(b.dup());
            return Nd4j.exec(builder.addIntegerArguments(iArgs).build())[0].dup();
        });
        assertArrayEquals(nativeOut.shape(), helperOut.shape(), "conv1d: shape mismatch");
        MatmulContractionBound.assertWithin("conv1d (NCW=" + isNCW + " wFormat=" + wFormat + " bias=" + bias
                + " dilation=" + dilation + "): helpers on must match helpers off on this host (HAVE_ARMCOMPUTE="
                + aclCompiledIn() + ")", nativeOut, helperOut, MatmulContractionBound.boundFromMagnitude(
                absoluteMagnitude("conv1d", iArgs, x, w, b), kW * iC,
                MatmulContractionBound.unitRoundoff(DataType.FLOAT)));
    }

    private static INDArray deconvWeights(long kH, long kW, long oC, long iC, int wFormat) {
        // deconv2d's channel order is reversed vs conv2d's (gradient-shaped op): format 0 is
        // [kH, kW, oC, iC], not [kH, kW, iC, oC].
        INDArray base = input(DataType.FLOAT, new long[]{kH, kW, oC, iC}, "deconv2d");
        switch (wFormat) {
            case 0: return base;                                  // [kH, kW, oC, iC]
            case 1: return base.permute(3, 2, 0, 1).dup('c');      // [iC, oC, kH, kW]
            case 2: return base.permute(3, 0, 1, 2).dup('c');      // [iC, kH, kW, oC]
            default: throw new IllegalArgumentException("wFormat " + wFormat);
        }
    }

    static Stream<Arguments> deconv2dCases() {
        List<Arguments> cases = new ArrayList<>();
        for (int isNCHW : new int[]{0, 1})
            for (int wFormat : new int[]{0, 1, 2})
                for (boolean bias : new boolean[]{false, true})
                    cases.add(Arguments.of(isNCHW, wFormat, bias));
        return cases.stream();
    }

    @ParameterizedTest(name = "deconv2d isNCHW={0} wFormat={1} bias={2}")
    @MethodSource("deconv2dCases")
    void derivedAclDeconv2dMatchesNative(int isNCHW, int wFormat, boolean bias) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long bS = 2, iC = 3, oC = 4, kH = 3, kW = 3, iH = 6, iW = 6;
        INDArray x = isNCHW == 0
                ? input(DataType.FLOAT, new long[]{bS, iC, iH, iW}, "deconv2d")
                : input(DataType.FLOAT, new long[]{bS, iH, iW, iC}, "deconv2d");
        INDArray w = deconvWeights(kH, kW, oC, iC, wFormat);
        INDArray b = bias ? input(DataType.FLOAT, new long[]{oC}, "deconv2d") : null;
        int[] iArgs = {(int) kH, (int) kW, 1, 1, 0, 0, 1, 1, 0, isNCHW, wFormat};

        INDArray nativeOut = withHelpers(false, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("deconv2d").addInputs(x.dup(), w.dup());
            if (b != null) builder.addInputs(b.dup());
            return Nd4j.exec(builder.addIntegerArguments(iArgs).build())[0].dup();
        });
        INDArray helperOut = withHelpers(true, () -> {
            DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder("deconv2d").addInputs(x.dup(), w.dup());
            if (b != null) builder.addInputs(b.dup());
            return Nd4j.exec(builder.addIntegerArguments(iArgs).build())[0].dup();
        });
        assertArrayEquals(nativeOut.shape(), helperOut.shape(), "deconv2d: shape mismatch");
        MatmulContractionBound.assertWithin("deconv2d (NCHW=" + isNCHW + " wFormat=" + wFormat + " bias=" + bias
                + "): helpers on must match helpers off on this host (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")",
                nativeOut, helperOut, MatmulContractionBound.boundFromMagnitude(
                        absoluteMagnitude("deconv2d", iArgs, x, w, b), kH * kW * iC,
                        MatmulContractionBound.unitRoundoff(DataType.FLOAT)));
    }

    /** acl_fill (FILL/1): output-only, the central region's own "value" real attribute. */
    @Test
    void derivedAclFillMatchesNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("fill")
                .addInputs(Nd4j.createFromArray(new long[]{3, 4}))
                .addFloatingPointArguments(2.5)
                .build())[0].dup());
        INDArray helperOut = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("fill")
                .addInputs(Nd4j.createFromArray(new long[]{3, 4}))
                .addFloatingPointArguments(2.5)
                .build())[0].dup());
        assertArrayEquals(nativeOut.data().asFloat(), helperOut.data().asFloat(),
                "fill: helpers on must match helpers off on this host (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
    }

    // ───────────────────────── argmax / argmin: REDUCE index rows (ADR-0159 G16) ─────────────────────────
    //
    // The hand PLATFORM_IMPL(argmax/argmin, ENGINE_ARM) files (armcompute/argmax.cpp, argmin.cpp) are deleted.
    // aclOps.cpp registers indexReduceRegionMapping rows (FLOAT32 storage as acl_argmax/acl_argmin, INT32 storage
    // as acl_argmax_s32/acl_argmin_s32, each for declared index type INT64 and INT32) on the composed "acl"
    // device, binding the result through denseAs(INT32): NEArgMinMaxLayer writes S32 into the core's dense
    // scratch and the core casts it into the op's index dtype on commit. AclIndexReducePrimitive::capability()
    // asks the central reduceMonoidLegality with NEArgMinMaxLayer's semantics {nan: UNPROVEN, tie: FIRST}; the NaN
    // rule is discharged per call only by a host proof that the operand holds no NaN. Expected: a single-axis
    // reduction of NaN-free FLOAT or INT input admits (first tie wins); any NaN declines to native. Skipped
    // without HAVE_ARMCOMPUTE.

    private static INDArray indexReduce(String op, boolean helpers, INDArray x, int axis, DataType indexType) {
        return withHelpers(helpers, () -> {
            DynamicCustomOp call = DynamicCustomOp.builder(op).addInputs(x)
                    .addBooleanArguments(false).addIntegerArguments(axis).build();
            if (indexType != null) call.addDArgument(indexType);
            return Nd4j.exec(call)[0].dup();
        });
    }

    /**
     * Native's NaN-first fold (ADR-0182) along one axis of a rank-2 matrix: the first NaN's position when the slice
     * has any NaN, else strict improvement on a -inf/+inf seed at position 0 (the first extreme wins a tie).
     */
    private static long[] referenceIndexReduce(double[][] values, boolean max, int axis) {
        int rows = values.length, cols = values[0].length;
        int outer = axis == 1 ? rows : cols;
        int inner = axis == 1 ? cols : rows;
        long[] out = new long[outer];
        for (int o = 0; o < outer; o++) {
            double current = max ? Double.NEGATIVE_INFINITY : Double.POSITIVE_INFINITY;
            long position = 0;
            for (int k = 0; k < inner; k++) {
                double v = axis == 1 ? values[o][k] : values[k][o];
                if (Double.isNaN(v)) {
                    position = k;
                    break;
                }
                if (max ? v > current : v < current) {
                    current = v;
                    position = k;
                }
            }
            out[o] = position;
        }
        return out;
    }

    /**
     * The exact in-place alias (x == z) through AclActivationPrimitive: kernelspec::packedOperandsDisjointOrIdentical
     * (DelegationBackend.h, ADR-0201 DWU-1.2) admits it, and the RELU fix-up reads the pre-vendor operand, so relu in
     * place must equal the out-of-place native result bit for bit (NaN for NaN).
     */
    @Test
    void derivedAclReluInPlaceEqualsNative() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(aclCompiledIn(), "needs HAVE_ARMCOMPUTE");
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("relu")
                .addInputs(activationInput()).addFloatingPointArguments(0.0).build())[0].dup());
        INDArray x = activationInput();
        boolean ran = helperRan("relu", () -> withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("relu")
                .addInputs(x).addOutputs(x).addFloatingPointArguments(0.0).build())));
        assertTrue(ran, "relu in place: the ACL activation helper did not run on the exact in-place alias");
        double[] e = nativeOut.castTo(DataType.DOUBLE).data().asDouble();
        double[] a = x.castTo(DataType.DOUBLE).data().asDouble();
        for (int i = 0; i < e.length; i++) {
            String where = "relu in place @ " + i + ": native=" + e[i] + " ACL=" + a[i];
            assertEquals(Double.isNaN(e[i]), Double.isNaN(a[i]), where);
            if (!Double.isNaN(e[i]))
                assertEquals(Double.doubleToRawLongBits(e[i]), Double.doubleToRawLongBits(a[i]), where);
        }
    }

    /** NaN-free {3, 6} with interior ties, ties at both ends, a constant row and a constant column. */
    private static final double[][] ACL_INDEX_TIES = {
            {1, 3, 3, 2, 3, 0},
            {4, 4, 4, 4, 4, 4},
            {-2, 7, 4, 7, -2, 4}};

    static Stream<Arguments> aclIndexAdmitCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"argmax", "argmin"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.INT32})
                for (int axis : new int[]{1, 0})
                    for (DataType indexType : new DataType[]{null, DataType.INT32})
                        out.add(Arguments.of(op, type, axis, indexType));
        return out.stream();
    }

    @ParameterizedTest(name = "{0} {1} axis={2} dArg={3} admits")
    @MethodSource("aclIndexAdmitCases")
    void derivedAclIndexReduceAdmitsNaNFreeTies(String op, DataType type, int axis, DataType indexType) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(aclCompiledIn(), "needs HAVE_ARMCOMPUTE");
        INDArray x = Nd4j.createFromArray(ACL_INDEX_TIES).castTo(type);
        String what = op + " " + type + " axis=" + axis + " dArg=" + indexType;
        DataType expectedType = indexType == null ? DataType.INT64 : indexType;

        INDArray nativeOut = indexReduce(op, false, x, axis, indexType);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = indexReduce(op, true, x, axis, indexType));
        assertTrue(ran, what + ": the derived ACL index-reduce row did not admit NaN-free input");

        assertEquals(expectedType, nativeOut.dataType(), what + ": native index dtype");
        assertEquals(expectedType, helperOut[0].dataType(), what + ": helper index dtype (the core's translation)");
        assertArrayEquals(nativeOut.shape(), helperOut[0].shape(), what + ": shape mismatch");
        long[] expected = referenceIndexReduce(ACL_INDEX_TIES, op.equals("argmax"), axis);
        assertArrayEquals(expected, nativeOut.castTo(DataType.LONG).data().asLong(),
                what + ": native disagrees with the first-tie fold");
        assertArrayEquals(expected, helperOut[0].castTo(DataType.LONG).data().asLong(),
                what + ": NEArgMinMaxLayer disagrees with native");
    }

    static Stream<Arguments> aclIndexNaNCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"argmax", "argmin"})
            for (String label : new String[]{"NaN mixed", "all NaN row", "NaN after the extreme"})
                for (int axis : new int[]{1, 0})
                    out.add(Arguments.of(op, label, axis));
        return out.stream();
    }

    /**
     * ADR-0201 Decision 4: the ACL index-reduce row no longer declines a NaN operand on a host proof. Its run()
     * implements ADR-0182's NaN-first over the reduced axis (a slice holding a NaN reports its first NaN; the
     * NEArgMinMaxLayer pick stands for every other slice), so the helper runs and equals native on every slice.
     */
    @ParameterizedTest(name = "{0} {1} axis={2} is NaN-first")
    @MethodSource("aclIndexNaNCases")
    void derivedAclIndexReduceIsNaNFirst(String op, String label, int axis) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(aclCompiledIn(), "needs HAVE_ARMCOMPUTE");
        double nan = Double.NaN;
        double[][] values = label.equals("NaN mixed")
                ? new double[][]{{nan, 2, 5, 5}, {3, nan, -4, -4}}
                : label.equals("all NaN row")
                ? new double[][]{{1, 2, 2, 0}, {nan, nan, nan, nan}}
                : new double[][]{{9, 2, nan, -9}, {-1, 7, 7, nan}};
        INDArray x = Nd4j.createFromArray(values).castTo(DataType.FLOAT);
        String what = op + " " + label + " axis=" + axis;

        INDArray nativeOut = indexReduce(op, false, x, axis, null);
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> helperOut[0] = indexReduce(op, true, x, axis, null));
        assertTrue(ran, what + ": the derived ACL index-reduce row must run on a NaN operand (NaN-first is lowered)");
        long[] expected = referenceIndexReduce(values, op.equals("argmax"), axis);
        assertArrayEquals(expected, nativeOut.castTo(DataType.LONG).data().asLong(),
                what + ": native disagrees with the NaN-first fold");
        assertArrayEquals(expected, helperOut[0].castTo(DataType.LONG).data().asLong(),
                what + ": the ACL helper disagrees with the NaN-first fold");
    }

    /**
     * moments (mean + variance, ADR-0159 Section 5 gap G5): DECLINED, not derived. Hand-writing variance as
     * square/reduce_mean/reduce_mean/square/subtract (E[x^2] - E[x]^2) from ACL calls is several vendor calls for
     * one op (ADR-0184) and a second, independent variance formula outside the single MOMENTS monoid definition
     * (the Chan/Welford (n, mean, M2) port of SummaryStatsReduce::update(), ReduceContract.h:55, :372, :448), and
     * one that cancels catastrophically (and can return a negative variance) when |mean| >> stddev -- the
     * identical bug the deleted armcompute/moments.cpp hand formula had. "moments" therefore has no path to a
     * registered ACL helper at all: sampleResolvesMapping declines its single-call shape (uncoveredOutput,
     * DerivedDelegationHelper.cpp, rejects any resolved call that does not write every output, and REDUCE/1's
     * single-pass no-extras projection -- RowDispatch.cpp's REDUCE case -- cannot express variance's multi-pass
     * MOMENTS program). No DerivedDelegationHelper is ever constructed for it, so no COVERAGE_DELEGATION_EAGER
     * line (DERIVED or HAND_WRITTEN) is ever emitted for "acl moments", and native libnd4j (the single correct
     * MOMENTS implementation) serves every call.
     */
    @Test
    void aclMomentsDeclinesPendingCentralReduceProjection() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            states.put(census.group(1) + " " + census.group(3), census.group(4));
        }
        assertNull(states.get("acl moments"), "acl moments must be neither DERIVED nor HAND_WRITTEN "
                + "until the central G5 MOMENTS projection (ADR-0159 G-A) lands: " + states);

        long[] shape = {6, 9};
        int[] axes = {1};
        INDArray x = input(DataType.FLOAT, shape, "moments");
        withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("moments")
                .addInputs(x).addIntegerArguments(axes).addBooleanArguments(true).build()));
        boolean ran = helperRan("moments", () -> Nd4j.exec(DynamicCustomOp.builder("moments")
                .addInputs(x).addIntegerArguments(axes).addBooleanArguments(true).build()));
        assertFalse(ran, "moments: no ACL helper is registered for this row, so a helpers-on call must "
                + "never report as ARM-engine-served (it runs through native)");
    }

    @Test
    void derivedAclIndexReduceRowsAreDerived() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(aclCompiledIn(), "needs HAVE_ARMCOMPUTE");
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            assertNull(states.put(key, census.group(4)), "the census lists " + key + " twice");
        }
        // HAND_WRITTEN means a hand PLATFORM_IMPL came back and shadows the row; absent means registration
        // rejected it (e.g. delegateUniform's index-result guard, or a missing "acl.index_reduce" api).
        for (String op : new String[]{"argmax", "argmin"})
            assertEquals("DERIVED", states.get("acl " + op), op + ": " + states);
    }

    private static void assertExactMatch(DataType type, INDArray expected, INDArray actual, String what) {
        if (type == DataType.BOOL) {
            assertArrayEquals(expected.data().asBoolean(), actual.data().asBoolean(), what);
        } else if (type == DataType.INT32 || type == DataType.INT64) {
            assertArrayEquals(expected.data().asLong(), actual.data().asLong(), what);
        } else {
            assertArrayEquals(expected.data().asFloat(), actual.data().asFloat(), what);
        }
    }

    static Stream<Arguments> aclIdentityCastCases() {
        List<Arguments> out = new ArrayList<>();
        for (String op : new String[]{"identity", "stop_gradient"})
            for (DataType type : new DataType[]{DataType.FLOAT, DataType.BOOL, DataType.INT32, DataType.INT64})
                out.add(Arguments.of(op, type));
        return out.stream();
    }

    /**
     * identity / stop_gradient (identity.cpp, deleted): CAST/1 same-storage-type passthrough
     * ({@code acl_cast_identity}, aclCastPrimitive()/NECopy, aclOps.cpp), from == to, across every
     * storage type ACL's eager delegation device admits (aclDevice().storageTypes: FLOAT32, BOOL,
     * INT32, INT64) -- forwardingRow's three signatures (float/integer/bool, KernelSpecOpTable.cpp)
     * each resolve to one of them.
     */
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("aclIdentityCastCases")
    void derivedAclIdentityMatchesNative(String op, DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long[] shape = {3, 4};
        INDArray x = input(DataType.FLOAT, shape, op).castTo(type);
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder(op)
                .addInputs(x.dup()).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan(op, () -> {
            INDArray[] out = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder(op).addInputs(x.dup()).build()));
            helperOut[0] = out[0].dup();
        });
        assertEquals(aclCompiledIn(), ran, op + " " + type + ": derived ACL CAST/1 "
                + (aclCompiledIn() ? "never ran" : "ran") + " (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
        assertEquals(nativeOut.dataType(), helperOut[0].dataType(), op + " " + type + ": dtype mismatch");
        assertExactMatch(type, nativeOut, helperOut[0], op + " " + type + ": helpers on must match helpers off");
    }

    /**
     * assign (copy.cpp, deleted): the same CAST/1 {@code acl_cast_identity} registration
     * derivedAclIdentityMatchesNative exercises, reached through assign's own two-input
     * category(IDENTITY) row (body {@code g.input(1)}, KernelSpecOpTable.cpp). Unlike
     * identity/stop_gradient's forwardingRow, assign's row declares only
     * {@code .signature(builtinNativeFloatSignature(2))} under {@code .dtypes(KDT_FLOAT_TYPES)} --
     * it never added the integer/bool signatures forwardingRow carries, even though the ACL
     * execution underneath (aclCastPrimitive()/NECopy) is the identical dtype-agnostic storage
     * copy and aclDevice().storageTypes (aclOps.cpp) already admits BOOL/INT32/INT64 for every
     * other IDENTITY-category row. KernelSpecOpTable.cpp is a shared, propose-only file for this
     * task (dispatch_common_wave1.md); this test locks in the CURRENT behavior (ACL runs only for
     * FLOAT32, native fallback is still correct for BOOL/INT32/INT64) and the parity it already
     * exercises on the fallback path is the regression guard for applying the proposed widening
     * below without re-deriving it from scratch:
     * <pre>
     *   .dtypes(KDT_FLOAT_TYPES | KDT_INTEGER_TYPES | KDT_BOOL)
     *   .signature(builtinNativeFloatSignature(2))
     *   .signature(builtinIntegerSignature(2))
     *   .signature(builtinBoolSignature(2, "assign on bool/integer storage"))
     * </pre>
     */
    @ParameterizedTest(name = "{0}")
    @EnumSource(value = DataType.class, names = {"FLOAT", "BOOL", "INT", "LONG"})
    void derivedAclAssignMatchesNative(DataType type) {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        long[] shape = {3, 4};
        INDArray x = input(DataType.FLOAT, shape, "assign").castTo(type);
        INDArray y = input(DataType.FLOAT, shape, "assign").add(1.5).castTo(type);
        INDArray nativeOut = withHelpers(false, () -> Nd4j.exec(DynamicCustomOp.builder("assign")
                .addInputs(x.dup(), y.dup()).build())[0].dup());
        INDArray[] helperOut = new INDArray[1];
        boolean ran = helperRan("assign", () -> {
            INDArray[] out = withHelpers(true, () -> Nd4j.exec(DynamicCustomOp.builder("assign")
                    .addInputs(x.dup(), y.dup()).build()));
            helperOut[0] = out[0].dup();
        });
        // Only FLOAT32 is reachable today: assign's row has no integer/bool signature (see the
        // proposed widening above). BOOL/INT32/INT64 must still fall back to a correct native
        // result -- the derivation framework declines rather than mis-executing.
        boolean expectAclRan = aclCompiledIn() && type == DataType.FLOAT;
        assertEquals(expectAclRan, ran, "assign " + type + ": derived ACL CAST/1 "
                + (expectAclRan ? "never ran" : "ran") + " (HAVE_ARMCOMPUTE=" + aclCompiledIn() + ")");
        assertEquals(nativeOut.dataType(), helperOut[0].dataType(), "assign " + type + ": dtype mismatch");
        assertExactMatch(type, nativeOut, helperOut[0], "assign " + type + ": helpers on must match helpers off");
    }

    /**
     * platform/armcompute census: identity.cpp ({@code identity}/{@code stop_gradient}) and copy.cpp
     * ({@code assign}) are both deleted -- the CAST/1 same-storage-type registration
     * ({@code acl_cast_identity}, aclCastPrimitive()/NECopy, aclOps.cpp) derives every one of them, so
     * {@code permittedHandWritten} is EMPTY: no ENGINE_ARM PLATFORM_IMPL is a documented, permanent
     * exception anymore. {@code moments} is not HAND_WRITTEN either (moments.cpp is deleted too), but it
     * is also not DERIVED -- it is simply absent from the census, pending the central G5 MOMENTS
     * projection (ADR-0159 G-A); see {@link #aclMomentsDeclinesPendingCentralReduceProjection()}.
     */
    @Test
    void platformArmcomputeHasNoHandWrittenPlatformImpl() {
        assumeTrue(Nd4j.getEnvironment().isCPU());
        assumeTrue(aclCompiledIn(), "needs HAVE_ARMCOMPUTE");
        Map<String, String> states = new HashMap<>();
        Matcher census = Pattern.compile("^COVERAGE_DELEGATION_EAGER (\\S+) (\\S+) (\\S+) (DERIVED|HAND_WRITTEN)$",
                Pattern.MULTILINE).matcher(Nd4j.getNativeOps().kernelSpecDelegationCensusReport());
        while (census.find()) {
            String key = census.group(1) + " " + census.group(3);
            assertNull(states.put(key, census.group(4)), "the census lists " + key + " twice");
        }
        Set<String> permittedHandWritten = new HashSet<>();
        for (Map.Entry<String, String> entry : states.entrySet()) {
            if (!entry.getKey().startsWith("acl ") || !"HAND_WRITTEN".equals(entry.getValue())) continue;
            String op = entry.getKey().substring("acl ".length());
            assertTrue(permittedHandWritten.contains(op),
                    op + ": a new HAND_WRITTEN ENGINE_ARM PLATFORM_IMPL appeared; permittedHandWritten is "
                            + "EMPTY now that copy.cpp and identity.cpp are both deleted: " + states);
        }
        for (String op : new String[]{"identity", "stop_gradient", "assign"})
            assertEquals("DERIVED", states.get("acl " + op), op + ": " + states);
    }
}
