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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.lang.reflect.Constructor;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.IntFunction;
import java.util.function.Supplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.functions.DifferentialFunction;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DynamicShapeSlot;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.serde.LegacyOpMapper;
import org.nd4j.imports.converters.DifferentialFunctionClassHolder;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.Op;
import org.nd4j.linalg.api.ops.impl.broadcast.NativeBroadcastOp;
import org.nd4j.linalg.api.ops.impl.reduce.floating.NormP;
import org.nd4j.linalg.api.ops.impl.scalar.NativeScalarOp;
import org.nd4j.linalg.api.ops.impl.summarystats.StandardDeviation;
import org.nd4j.linalg.api.ops.impl.summarystats.Variance;
import org.nd4j.linalg.api.ops.impl.transforms.same.NativePairwiseOp;
import org.nd4j.linalg.api.ops.impl.transforms.same.NativeTransformSameOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryMinimalRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.BinaryRelativeError;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.Axpy;
import org.nd4j.linalg.api.ops.impl.transforms.strict.SetRange;
import org.nd4j.linalg.api.ops.impl.transforms.strict.Stabilize;
import org.nd4j.linalg.api.ops.random.impl.AlphaDropOut;
import org.nd4j.linalg.api.ops.random.impl.BernoulliDistribution;
import org.nd4j.linalg.api.ops.random.impl.BinomialDistribution;
import org.nd4j.linalg.api.ops.random.impl.BinomialDistributionEx;
import org.nd4j.linalg.api.ops.random.impl.Choice;
import org.nd4j.linalg.api.ops.random.impl.DropOut;
import org.nd4j.linalg.api.ops.random.impl.DropOutInverted;
import org.nd4j.linalg.api.ops.random.impl.ExponentialDistribution;
import org.nd4j.linalg.api.ops.random.impl.ExponentialDistributionInv;
import org.nd4j.linalg.api.ops.random.impl.GammaDistribution;
import org.nd4j.linalg.api.ops.random.impl.GaussianDistribution;
import org.nd4j.linalg.api.ops.random.impl.Linspace;
import org.nd4j.linalg.api.ops.random.impl.LogNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.PoissonDistribution;
import org.nd4j.linalg.api.ops.random.impl.ProbablisticMerge;
import org.nd4j.linalg.api.ops.random.impl.TruncatedNormalDistribution;
import org.nd4j.linalg.api.ops.random.impl.UniformDistribution;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.conditions.Condition;
import org.nd4j.linalg.indexing.conditions.Conditions;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.*;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Executes every {@code legacy/<FAMILY>/<opNumber>} native identity that {@code
 * kernelSpecCatalogReport()}'s {@code COVERAGE_NATIVE_LANE} lines report as admitted (the lane's own
 * typed translation) or as supplied (the native op running as a native region: a {@code SUPPLY}
 * cell is never admitted, so its admitted flag is 0, and it is executed under the supply oracle all
 * the same), whether or not it carries a KernelSpec row. A {@code hasRow == 0} identity runs here; a
 * {@code hasRow == 1} identity runs exactly once, in {@link KernelSpecLaneRowParityTest#laneRowParity}, and
 * stays listed here only when {@link #rowParityGap} names why that class would not run it
 * ({@link #rowBackedLegacyCellsRunInRowParity} then fails RED on it). The
 * {@code hasRow == 0} identities are structurally invisible to {@link
 * KernelSpecLaneRowParityTest#casesStream()}, whose {@code buildGenericGraph} recipe is
 * declarable-identity-only (see {@code /tmp/full-sweep-ledger-stage-design.md} Part C). The
 * {@code hasRow == 1} identities DO have a KernelSpec row, but {@code
 * classifyKernelBuildCoverage}'s native classifier (KernelLaneCoverage.cpp) marks every
 * LEGACY-identityKind row unconditionally {@code NEEDS_BUILDER}: the native census has no Java
 * builder. This class IS that builder: {@link KernelSpecLaneRowParityTest#laneRowParity} runs every
 * LEGACY-identityKind cell through {@link #runLegacyRowCell} (the row's own COVERAGE_BUILD
 * {@code (family,opNum)}), rather than building a second legacy construction path there, so this one
 * mechanism below is the sole executor for both shapes. Resolves the concrete legacy op class purely from {@code (family, opNum)} via {@link
 * LegacyOpMapper}, builds a minimal SameDiff graph via a reflective, family-arity-driven
 * constructor search (never a per-op table), and reuses {@link KernelSpecLaneRowParityTest}'s own
 * lane-forcing / oracle-comparison machinery for the actual proof.
 */
public class KernelSpecLegacyIdentityParityTest {

    private static final Pattern NATIVE_LANE_LINE = Pattern.compile(
            "^COVERAGE_NATIVE_LANE (\\S+) legacy/([A-Z_]+)/(-?\\d+) (\\S+) (0|1) (0|1) (0|1) (0|1) (\\S+) (\\S+) (.*)$");

    /** {@code COVERAGE_NATIVE <identity> LEGACY <primary> <cpu> <cuda> <mask> <row>}: the KernelSpec
     *  row (KernelLaneCoverage.cpp) a legacy identity resolves to, {@code -} when none names it. */
    private static final Pattern NATIVE_IDENTITY_LINE = Pattern.compile(
            "^COVERAGE_NATIVE (legacy/[A-Z_]+/-?\\d+) LEGACY \\S+ \\S+ \\S+ \\S+ (\\S+)$");

    /**
     * Rows to sweep instead of the full catalog census: comma-separated KernelSpec row names of
     * legacy identities ({@code scalar/LogicalOr,pairwise/LogicalOr,...}). Set, the cases come from
     * {@code kernelSpecRowSweepReport(rows)} -- those rows on every registered lane -- so a check of
     * a few rows costs their sweep, not the whole catalog's.
     */
    private static final String SCOPED_ROWS_PROPERTY = "kernelspec.legacyIdentity.rows";

    /** {@code COVERAGE_BUILD <row> <op> LEGACY ... (family=<code>,opNum=<n>)}: a legacy row's identity. */
    private static final Pattern ROW_SWEEP_BUILD_LINE = Pattern.compile(
            "^COVERAGE_BUILD (\\S+) \\S+ LEGACY .*\\(family=(-?\\d+),opNum=(-?\\d+)\\).*$");

    /** {@code BuildRow.reason} of a LEGACY-identity row ({@code classifyKernelBuildCoverage},
     *  KernelLaneCoverage.cpp): {@code LEGACY identity (family=<code>,opNum=<n>): ...}. */
    private static final Pattern LEGACY_BUILD_REASON = Pattern.compile(
            "^LEGACY identity \\(family=(-?\\d+),opNum=(-?\\d+)\\).*$", Pattern.DOTALL);

    /** LegacyOpTypeCodes.h:70-72's integer alias families; DynamicShapeSlot has no constants for them. */
    private static final int LEGACY_BROADCAST_INT = -1;
    private static final int LEGACY_PAIRWISE_INT = -2;
    private static final int LEGACY_SCALAR_INT = -3;

    /**
     * {@code graph::LegacyOpTypeCodes} family code (a KernelSpec row's {@code legacyFamily}, mirrored by
     * {@link DynamicShapeSlot}'s {@code LEGACY_*} constants) -&gt; the census family name
     * ({@code KernelLaneCoverage.cpp}'s {@code SD_COVERAGE_LEGACY} list) that {@link #FAMILY_TO_OP_TYPE}
     * and the family-arity construction key on. One entry per family, never per op.
     */
    private static final Map<Integer, String> FAMILY_CODE_TO_NAME = new HashMap<>();
    static {
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_TRANSFORM_SAME, "TRANSFORM_SAME");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_TRANSFORM_STRICT, "TRANSFORM_STRICT");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_TRANSFORM_FLOAT, "TRANSFORM_FLOAT");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_TRANSFORM_BOOL, "TRANSFORM_BOOL");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_TRANSFORM_ANY, "TRANSFORM_ANY");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_SCALAR, "SCALAR");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_SCALAR_BOOL, "SCALAR_BOOL");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_PAIRWISE_TRANSFORM, "PAIRWISE");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_PAIRWISE_BOOL, "PAIRWISE_BOOL");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_BROADCAST, "BROADCAST");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_BROADCAST_BOOL, "BROADCAST_BOOL");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_REDUCE_SAME, "REDUCE_SAME");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_REDUCE_FLOAT, "REDUCE_FLOAT");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_REDUCE_BOOL, "REDUCE_BOOL");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_REDUCE_LONG, "REDUCE_LONG");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_REDUCE_3, "REDUCE3");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_INDEX_REDUCE, "INDEX_REDUCE");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_STATS, "STATS");
        FAMILY_CODE_TO_NAME.put(DynamicShapeSlot.LEGACY_RANDOM, "RANDOM");
        FAMILY_CODE_TO_NAME.put(LEGACY_BROADCAST_INT, "BROADCAST_INT");
        FAMILY_CODE_TO_NAME.put(LEGACY_PAIRWISE_INT, "PAIRWISE_INT");
        FAMILY_CODE_TO_NAME.put(LEGACY_SCALAR_INT, "SCALAR_INT");
    }

    /** {@link #FAMILY_CODE_TO_NAME}'s name for {@code code}; an unknown code is RED, never a skip. */
    private static String familyName(int code, String context) {
        String name = FAMILY_CODE_TO_NAME.get(code);
        if (name == null) {
            throw new AssertionError(context + ": LegacyOpTypeCodes family code " + code + " has no census "
                    + "family name -- add it to FAMILY_CODE_TO_NAME from LegacyOpTypeCodes.h");
        }
        return name;
    }

    /** {@code COVERAGE <engine> <row> <dtype> <verdict> [<cause> ...]}: one lane cell of the row sweep. */
    private static final Pattern ROW_SWEEP_CELL_LINE = Pattern.compile(
            "^COVERAGE (\\S+) (\\S+) (\\S+) (\\S+)(?: (\\S+))?.*$");

    /**
     * Native family ({@code KernelLaneCoverage.cpp}'s {@code SD_COVERAGE_LEGACY} list, 23 entries)
     * -&gt; {@link Op.Type} {@link LegacyOpMapper} actually has a resolver for.
     * {@code BROADCAST_BOOL} is now resolved: {@code LegacyOpMapper.broadcastBoolOpClass(int)}
     * maps its 6 Java-reachable opNums (0,1,2,4,6,11) to the {@code
     * org.nd4j.linalg.api.ops.impl.broadcast.bool} classes, reusing
     * {@code BROADCAST_BOOL_OPS}' (= {@code SCALAR_BOOL_OPS}/{@code PAIRWISE_BOOL_OPS}) numbering
     * (libnd4j/include/loops/legacy_ops.h:30-32); its remaining 6 opNums (3,5,7,8,9,10) throw
     * {@code UnsupportedOperationException} from that resolver, same as every other partially
     * mapped family, so they surface as a named {@code AssertionError} in
     * {@link #legacyIdentityParity} rather than a silent skip.
     * <p>
     * Three families remain genuinely unresolvable BY {@link LegacyOpMapper}, confirmed by reading
     * its switch plus an exhaustive search of the Java op tree: {@code SCALAR_INT}, {@code
     * PAIRWISE_INT}, {@code BROADCAST_INT} have neither an {@link Op.Type} constant nor a resolver,
     * and -- unlike {@code BROADCAST_BOOL} -- there is no Java class anywhere in {@code nd4j} whose
     * {@code getOpType()} would be one of them: no class named {@code ShiftLeft}/{@code
     * ShiftRight}/{@code CyclicShiftLeft}/{@code CyclicShiftRight}/{@code IntAnd}/{@code IntOr}/
     * {@code IntXor} exists (grepped the whole tree), and {@code DynamicShapeSlot} (nd4j-api) has
     * no {@code LEGACY_SCALAR_INT}/{@code LEGACY_PAIRWISE_INT}/{@code LEGACY_BROADCAST_INT}
     * constant, even though the native side does carry {@code LEGACY_SCALAR_INT}/{@code
     * LEGACY_PAIRWISE_INT}/{@code LEGACY_BROADCAST_INT} codes (KernelLaneCoverage.cpp:562,566,569)
     * -- these bitwise/shift ops are only ever invoked from Java indirectly, through the modern
     * {@code CUSTOM_OP}s {@code ShiftBits}/{@code RShiftBits}/{@code CyclicShiftBits}/{@code
     * CyclicRShiftBits}/{@code BitwiseAnd}/{@code BitwiseOr}/{@code BitwiseXor}
     * (org.nd4j.linalg.api.ops.impl.transforms.custom), never through a legacy {@code
     * BaseScalarOp}/{@code BasePairwiseTransformOp}/{@code BaseBroadcastOp} subclass. Adding a
     * resolver that aliased these to {@code scalarOpClass}/{@code pairwiseOpClass}/{@code
     * broadcastOpClass} would be wrong, not just incomplete: those methods' opNum 0 is
     * {@code Add}/{@code AddOp}, while {@code SCALAR_INT_OPS}/{@code PAIRWISE_INT_OPS}/{@code
     * BROADCAST_INT_OPS} opNum 0 is {@code ShiftLeft} -- same number, unrelated op, in the
     * unrestricted sibling family's own numbering. ({@code SCALAR_STRING} used to join these three
     * as a fourth, differently-unresolvable family -- {@code KernelLaneCoverage.cpp:547} documented
     * it had no DSP wire family code at all -- but no kernel anywhere ever ran it, so the native
     * census dropped it entirely; it no longer appears in {@link #casesStream}'s input.) These
     * three families are intentionally absent from this map; {@link #legacyIdentityParity} does not
     * skip them, though -- see {@link #resolveLegacyAliasDeclarable} below.
     * <p>
     * <b>Reachability was re-checked below Java/SameDiff, not just at it, for SCALAR_INT/
     * PAIRWISE_INT/BROADCAST_INT.</b> {@code libnd4j/include/legacy/NativeOps.h} (the one header
     * JavaCPP parses into {@code Nd4j.getNativeOps()}'s JNI surface) exposes {@code
     * execScalarBool}/{@code execBroadcastBool}/{@code execPairwiseTransformBool} by name, but has
     * NO {@code execScalarInt}/{@code execBroadcastInt}/{@code execPairwiseIntTransform} entry at
     * all (grepped the whole file) -- unlike their BOOL siblings, these three
     * {@code NativeOpExecutioner} functions (legacy/cpu/NativeOpExecutioner_integer.cpp,
     * NativeOpExecutioner_pairwise_int.cpp) are never exposed through the JNI boundary, so even a
     * raw, SameDiff-bypassing {@code Nd4j.getNativeOps()} call cannot reach an externally-chosen
     * {@code SCALAR_INT_OPS}/{@code PAIRWISE_INT_OPS}/{@code BROADCAST_INT_OPS} opNum. Their only
     * callers anywhere in {@code libnd4j} are {@code NDArray::applyScalarArr}/{@code
     * applyBroadcast}/{@code applyPairwiseTransform}'s int-enum overloads (array/NDArray.hXX), and
     * THEIR only callers are the seven {@code ops/declarable/generic/bitwise/*.cpp} TUs
     * ({@code shift}/{@code rshift}/{@code cyclic_shift}/{@code cyclic_rshift}/{@code bitwise_and}/
     * {@code bitwise_or}/{@code bitwise_xor}.cpp) backing exactly the seven modern {@code CUSTOM_OP}s
     * named above -- each passing one HARDCODED {@code scalar::IntOps}/{@code pairwise::IntOps}/
     * {@code broadcast::IntOps} enum literal (e.g. {@code BroadcastIntOpsTuple::custom(scalar::
     * IntOps::IntAnd, pairwise::IntOps::IntAnd, broadcast::IntOps::IntAnd)} in bitwise_and.cpp), never
     * a runtime-selectable opNum parameter. So the {@code legacy/SCALAR_INT/&lt;opNum&gt;}/{@code
     * legacy/PAIRWISE_INT/&lt;opNum&gt;}/{@code legacy/BROADCAST_INT/&lt;opNum&gt;} identity space is
     * provably unreachable as a DYNAMICALLY-ADDRESSED identity from EVERY path (Java/SameDiff,
     * LegacyOpMapper, raw NativeOps JNI, and the native declarable-op layer alike) -- not merely
     * missing a Java resolver. This does not leave the underlying kernel untested, though: the same
     * seven opNums (0-6 in all three families, confirmed identical across {@code SCALAR_INT_OPS}/
     * {@code PAIRWISE_INT_OPS}/{@code BROADCAST_INT_OPS}, legacy_ops.h:27-28,87-88,158-159) are
     * already exercised, by their modern op names (never by {@code legacy/<FAMILY>/<opNum>}), in
     * {@code KernelExprLaneDtypeParityTest}, {@code TritonUnsignedIntegerRawBitParityTest}, {@code
     * TritonBoolRawBitParityTest}, {@code IntegerShiftSaturationTest}, and {@code
     * VulkanGeneralOpCoverageTest} (all in {@code platform-tests}) -- so this is a dead identity
     * NUMBERING in the legacy coverage census, not a dead or untested KERNEL. {@link
     * #legacyIdentityParity} exploits exactly this fallback: {@link #resolveLegacyAliasDeclarable}
     * resolves the modern op name from the census line's own {@code LEGACY_ALIAS:declarable/<name>}
     * cause (KernelLaneCoverage.cpp's {@code legacyIntKernelDeclarable} table, never duplicated
     * here) and {@link #buildLegacyIntAliasGraph} builds that declarable with the family's own
     * operand shape, so this test executes the real kernel through its one reachable route instead
     * of skipping the identity.
     */
    private static final Map<String, Op.Type> FAMILY_TO_OP_TYPE = new HashMap<>();
    static {
        FAMILY_TO_OP_TYPE.put("TRANSFORM_SAME", Op.Type.TRANSFORM_SAME);
        FAMILY_TO_OP_TYPE.put("TRANSFORM_STRICT", Op.Type.TRANSFORM_STRICT);
        FAMILY_TO_OP_TYPE.put("TRANSFORM_FLOAT", Op.Type.TRANSFORM_FLOAT);
        FAMILY_TO_OP_TYPE.put("TRANSFORM_BOOL", Op.Type.TRANSFORM_BOOL);
        FAMILY_TO_OP_TYPE.put("TRANSFORM_ANY", Op.Type.TRANSFORM_ANY);
        FAMILY_TO_OP_TYPE.put("SCALAR", Op.Type.SCALAR);
        FAMILY_TO_OP_TYPE.put("SCALAR_BOOL", Op.Type.SCALAR_BOOL);
        FAMILY_TO_OP_TYPE.put("PAIRWISE", Op.Type.PAIRWISE);
        FAMILY_TO_OP_TYPE.put("PAIRWISE_BOOL", Op.Type.PAIRWISE_BOOL);
        FAMILY_TO_OP_TYPE.put("BROADCAST", Op.Type.BROADCAST);
        FAMILY_TO_OP_TYPE.put("BROADCAST_BOOL", Op.Type.BROADCAST_BOOL);
        FAMILY_TO_OP_TYPE.put("REDUCE_SAME", Op.Type.REDUCE_SAME);
        FAMILY_TO_OP_TYPE.put("REDUCE_FLOAT", Op.Type.REDUCE_FLOAT);
        FAMILY_TO_OP_TYPE.put("REDUCE_BOOL", Op.Type.REDUCE_BOOL);
        FAMILY_TO_OP_TYPE.put("REDUCE_LONG", Op.Type.REDUCE_LONG);
        FAMILY_TO_OP_TYPE.put("REDUCE3", Op.Type.REDUCE3);
        FAMILY_TO_OP_TYPE.put("INDEX_REDUCE", Op.Type.INDEXREDUCE);
        FAMILY_TO_OP_TYPE.put("STATS", Op.Type.SUMMARYSTATS);
        FAMILY_TO_OP_TYPE.put("RANDOM", Op.Type.RANDOM);
        // SCALAR_INT, PAIRWISE_INT, BROADCAST_INT: intentionally absent, see the field javadoc
        // above -- resolved through resolveLegacyAliasDeclarable instead of this map.
    }

    /** KernelLaneCoverage.cpp's effectiveCause prefix naming the declarable that runs a legacy
     * SCALAR_INT/PAIRWISE_INT/BROADCAST_INT kernel ({@code LEGACY_ALIAS:declarable/<name>}). */
    private static final String LEGACY_ALIAS_PREFIX = "LEGACY_ALIAS:";

    private static boolean isLegacyIntAliasFamily(String family) {
        return "SCALAR_INT".equals(family) || "PAIRWISE_INT".equals(family) || "BROADCAST_INT".equals(family);
    }

    /**
     * How a case's operands and reduction axes are built. {@link KernelCatalogConstruction#operand}
     * overlays its {@code EDGES} catalog (+-inf, NaN, +-3e38, 1e6, ...) on the first 60 elements of
     * operand 0, which is all of row 0 of the {@code ROWS x COLS = 4 x 64} operand. A reduction over every
     * axis of that operand therefore folds NaN into every FP result: reference and lane both return NaN, so
     * the comparison proves NaN propagation and nothing about the arithmetic. Every FP reduction case is
     * instead proven twice (see {@link #legacyVariants}).
     */
    private enum LegacyVariant {
        /** {@link KernelCatalogConstruction#operand} as is, the constructor's own default axes. */
        BASE(false),
        /**
         * The edge-overlaid operand reduced along axis 1 (one result per row): row 0 holds every edge
         * (NaN/inf propagation per kernel), rows 1-3 hold the finite sweep (real arithmetic wherever the dtype
         * can hold the sweep's magnitudes up to 1e6).
         */
        EDGE_ROWS(true),
        /**
         * {@link #finiteOperand}: distinct, positive, exactly representable values in every FP dtype, reduced
         * over every axis. Proves the arithmetic of the full reduction (sum/prod/norm/entropy/variance/index
         * of extremum/...) in the dtypes whose range cannot hold the edge operand's finite rows.
         */
        FINITE_FULL(false);

        /** Select a constructor that takes the dimensions and pass axis 1. */
        final boolean axisReduce;

        LegacyVariant(boolean axisReduce) {
            this.axisReduce = axisReduce;
        }
    }

    /** The census family names whose native kernel folds a tensor along axes: every reduction family. */
    private static boolean isReductionFamily(String family) {
        return "REDUCE_FLOAT".equals(family) || "REDUCE_SAME".equals(family) || "REDUCE_BOOL".equals(family)
                || "REDUCE_LONG".equals(family) || "INDEX_REDUCE".equals(family) || "REDUCE3".equals(family)
                || "STATS".equals(family);
    }

    /**
     * One rule for every reduction family: an integral/bool operand has no NaN/inf, so the full reduction of
     * {@link KernelCatalogConstruction#operand} is already real arithmetic ({@link LegacyVariant#BASE});
     * an FP case is proven by the per-row edge reduction and the finite full reduction.
     */
    private static List<LegacyVariant> legacyVariants(LegacyCase c) {
        if (isReductionFamily(c.family) && c.dtype.isFPType()) {
            return Arrays.asList(LegacyVariant.EDGE_ROWS, LegacyVariant.FINITE_FULL);
        }
        return Collections.singletonList(LegacyVariant.BASE);
    }

    /**
     * {@code rows*cols} distinct positive values {@code 2^e * (1 + m/128)}, {@code e} in [-2, 1], {@code m} in
     * [0, 127]: seven mantissa bits, so every one is exact in DOUBLE/FLOAT/HALF/BFLOAT16. Element {@code i} takes
     * code {@code (i*stride + 101*operandIndex) mod 512} with an odd stride, a permutation of the 512 codes, so no two
     * elements of a {@code rows*cols <= 512} operand are equal (an index reduction has no ties to break). The
     * mean of {@code ln v} over the 512 codes is about +0.04, so a 256-element product stays near 2^15 at most --
     * inside HALF's range for typical subsets -- and the spread (0.25..2) makes variance, norms and entropies
     * non-trivial. Positive on purpose: entropy/log-entropy are defined, and the signed edge cases are the other
     * variant's job.
     */
    private static INDArray finiteOperand(DataType dtype, int rows, int cols, int operandIndex) {
        int n = rows * cols;
        if (n > 512) {
            throw new IllegalArgumentException("finiteOperand needs rows*cols <= 512 distinct codes, got " + n);
        }
        // The class's own finiteOperand shadows the static import, so the shared one is named by its class.
        return KernelCatalogConstruction.finiteOperand(dtype, rows, cols, operandIndex, 0);
    }

    /** The operand of {@code operandIndex} for this variant: {@link #finiteOperand} or the catalog's edge operand. */
    private static INDArray legacyOperand(LegacyCase c, int rows, int cols, int operandIndex, LegacyVariant variant) {
        if (variant == LegacyVariant.FINITE_FULL) {
            return finiteOperand(c.dtype, rows, cols, operandIndex);
        }
        // The row's own sample contract, so a row declaring whole-slice relations gets slices that are finite and
        // exactly representable (EDGES stay on slice 0); any other row gets the catalog's edge operand unchanged.
        RowSample sample = rowSample(c);
        return sweepOperand(sample == null ? SampleArgs.NONE : sample.sample,
                c.dtype, rows, cols, operandIndex, 0);
    }

    private static final class LegacyCase {
        final LaneUnderTest lane;
        final String family;
        final int opNum;
        final DataType dtype;
        final String nativeVerdict;
        final String cause;
        /** The identity's own KernelSpec row, {@code null} when the census names none. */
        final String rowName;
        /** The cell's alternative set ("alt&lt;i&gt;" of a {@code <row>@alt<i>} token, ADR-0194), {@code null} for
         *  the row's own call. */
        final String extentSet;
        /** The cell's own sample (its alternative set's for one) and its row's scalar params, from which
         *  {@link #legacyCallTArgs} places the call's tArgs; both {@code null} when the case comes from the census,
         *  whose row sample {@link #rowSample} reads from the row's sweep report. */
        final SampleArgs sample;
        final List<ScalarRow> scalars;

        LegacyCase(LaneUnderTest lane, String family, int opNum, DataType dtype, String nativeVerdict,
                   String cause, String rowName) {
            this(lane, family, opNum, dtype, nativeVerdict, cause, rowName, null, null, null);
        }

        LegacyCase(LaneUnderTest lane, String family, int opNum, DataType dtype, String nativeVerdict,
                   String cause, String rowName, String extentSet, SampleArgs sample, List<ScalarRow> scalars) {
            this.lane = lane;
            this.family = family;
            this.opNum = opNum;
            this.dtype = dtype;
            this.nativeVerdict = nativeVerdict;
            this.cause = cause;
            this.rowName = rowName;
            this.extentSet = extentSet;
            this.sample = sample;
            this.scalars = scalars;
        }

        @Override
        public String toString() {
            // "legacy_<family lowercase>_<opNum>" must satisfy coverage_ledger.py's CASE_TIER1_RE
            // row-name character class ([a-z][a-z0-9_]*) -- a negative opNum's '-' is not in that
            // class, so it is spelled "m<magnitude>" instead of "-<magnitude>" here. An alternative
            // set's "_alt<i>" stays inside that class. A case with no lane is a reference sample.
            String opNumToken = opNum < 0 ? "m" + (-opNum) : String.valueOf(opNum);
            return (lane == null ? "reference" : lane.name()) + "/legacy_" + family.toLowerCase(Locale.ROOT) + "_"
                    + opNumToken + (extentSet == null ? "" : "_" + extentSet) + "/" + dtype + "/" + nativeVerdict;
        }
    }

    /**
     * The cases of {@link #SCOPED_ROWS_PROPERTY}'s rows, from their row sweep: the same lane, verdict
     * and cause the full census's {@code COVERAGE_NATIVE_LANE} line states for the row's identity.
     * The family and opNum are the row's {@code COVERAGE_BUILD} {@code (family,opNum)} identity -- never
     * the row name's prefix, which does not name a legacy family for every row (a {@code transform/...}
     * row may be any of five transform families). A row that is not a legacy identity fails the case
     * source rather than sweeping nothing.
     */
    private static List<LegacyCase> scopedCases(String rows) {
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(rows);
        if (report.contains("ROW_SWEEP_ERROR")) {
            throw new AssertionError(SCOPED_ROWS_PROPERTY + "=" + rows + ": " + report);
        }
        Map<String, int[]> identities = new HashMap<>();
        for (String line : report.split("\n")) {
            Matcher build = ROW_SWEEP_BUILD_LINE.matcher(line);
            if (build.matches()) {
                identities.put(build.group(1),
                        new int[] {Integer.parseInt(build.group(2)), Integer.parseInt(build.group(3))});
            }
        }
        for (String row : rows.split(",")) {
            if (!identities.containsKey(row.trim())) {
                throw new AssertionError(SCOPED_ROWS_PROPERTY + ": row '" + row.trim()
                        + "' has no LEGACY COVERAGE_BUILD identity in its row sweep");
            }
        }
        List<LegacyCase> cases = new ArrayList<>();
        for (String line : report.split("\n")) {
            Matcher m = ROW_SWEEP_CELL_LINE.matcher(line);
            if (!m.matches()) continue;
            int[] identity = identities.get(m.group(2));
            if (identity == null) continue;
            if ("DECLINE".equals(m.group(4))) {
                // A declined cell has no case to run; its reason is the evidence of what is left.
                System.out.println("KernelSpecLegacyIdentityParityTest scoped decline: " + line);
                continue;
            }
            LaneUnderTest lane = KernelSpecLaneRowParityTest.laneForEngineName(m.group(1));
            if (lane == null) continue; // out-of-LaneUnderTest-scope engine, as in the full census
            DataType dtype = dtypeFromCode(m.group(3));
            if (dtype == null) continue;
            String row = m.group(2);
            String family = familyName(identity[0], SCOPED_ROWS_PROPERTY + " row '" + row + "'");
            cases.add(new LegacyCase(lane, family, identity[1], dtype, m.group(4),
                    m.group(5) != null ? m.group(5) : "-", row));
        }
        return cases;
    }

    private static Stream<LegacyCase> casesStream() {
        String scopedRows = System.getProperty(SCOPED_ROWS_PROPERTY, "").trim();
        if (!scopedRows.isEmpty()) return scopedCases(scopedRows).stream();
        // The coverage section only (COVERAGE_NATIVE_LANE, COVERAGE_NATIVE, COVERAGE_BUILD): the batch may share it.
        String report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.COVERAGE);
        List<LegacyCase> cases = new ArrayList<>();
        Map<String, String> identityRows = identityRows(report);
        Map<String, BuildRow> builds = parseBuildRows(report);
        for (String line : report.split("\n")) {
            Matcher m = NATIVE_LANE_LINE.matcher(line);
            if (!m.matches()) continue;
            // The admitted flag is a CENTRAL_TYPED_ADMISSION alone; a SUPPLY cell (verdict m.group(9)) has the
            // flag 0 and is the lane running the native op as a native region on the production route
            // (m.group(8)), which this class executes under the supply oracle (runLegacyEmitVariant), so it
            // is enumerated by its verdict.
            boolean admitted = "1".equals(m.group(6));
            boolean supplied = "SUPPLY".equals(m.group(9)) && "1".equals(m.group(8));
            // hasRow (m.group(5)) is not a filter by itself (rowParityGap below decides): this class now
            // enumerates EVERY admitted or supplied legacy/<FAMILY>/<opNumber> identity, both the bare
            // hasRow==0 identities (structurally invisible to KernelSpecLaneRowParityTest's
            // casesStream(), which only walks registered KernelSpec rows) and the hasRow==1
            // identities that DO have a KernelSpec row but whose row is unconditionally
            // NEEDS_BUILDER (classifyKernelBuildCoverage's "LEGACY identity -> always
            // NEEDS_BUILDER" rule, KernelLaneCoverage.cpp). KernelSpecLaneRowParityTest's own
            // laneRowParity runs every LEGACY-identityKind cell through runLegacyRowCell instead of
            // building a second legacy construction path there -- this single (family,opNum) ->
            // LegacyOpMapper -> SameDiff construction plus lane forcing below is the one mechanism for
            // both shapes.
            if (!admitted && !supplied) continue;
            LaneUnderTest lane = KernelSpecLaneRowParityTest.laneForEngineName(m.group(1));
            if (lane == null) continue; // out-of-LaneUnderTest-scope engine, not this test's concern
            DataType dtype = dtypeFromCode(m.group(4));
            if (dtype == null) continue;
            String rowName = identityRows.get("legacy/" + m.group(2) + "/" + m.group(3));
            // A row-backed (hasRow==1) cell runs exactly once, in KernelSpecLaneRowParityTest#laneRowParity
            // (runLegacyRowCell). It stays listed here only when rowParityGap names why that class would not run
            // it, so coverage never narrows; rowBackedLegacyCellsRunInRowParity fails RED on every such cell.
            if ("1".equals(m.group(5)) && rowParityGap(lane, rowName, dtype, builds) == null) continue;
            cases.add(new LegacyCase(lane, m.group(2), Integer.parseInt(m.group(3)), dtype, m.group(9),
                    m.group(10), rowName));
        }
        return cases.stream();
    }

    /** {@code legacy/<FAMILY>/<opNum>} -&gt; the KernelSpec row its {@code COVERAGE_NATIVE} line names (absent: none). */
    private static Map<String, String> identityRows(String report) {
        Map<String, String> identityRows = new HashMap<>();
        for (String line : report.split("\n")) {
            Matcher identity = NATIVE_IDENTITY_LINE.matcher(line);
            if (identity.matches() && !"-".equals(identity.group(2))) {
                identityRows.put(identity.group(1), identity.group(2));
            }
        }
        return identityRows;
    }

    /**
     * Why {@link KernelSpecLaneRowParityTest#laneRowParity} would NOT run a row-backed legacy lane cell, or
     * {@code null} when it runs it: that class's {@code casesStream} lists a case for every COVERAGE cell a lane
     * serves ({@code CENTRAL_TYPED_ADMISSION} or {@code SUPPLY}), and {@code laneRowParity} sends a row whose
     * {@code COVERAGE_BUILD} identityKind is {@code LEGACY} to {@link #runLegacyRowCell}.
     */
    private static String rowParityGap(LaneUnderTest lane, String rowName, DataType dtype,
                                       Map<String, BuildRow> builds) {
        if (rowName == null) return "hasRow=1 but no COVERAGE_NATIVE line names the identity's KernelSpec row";
        BuildRow build = builds.get(rowName);
        if (build == null) return "row '" + rowName + "' has no COVERAGE_BUILD entry, which laneRowParity skips";
        if (!"LEGACY".equals(build.identityKind)) {
            return "row '" + rowName + "' COVERAGE_BUILD identity is " + build.identityKind
                    + ", not LEGACY, so laneRowParity does not run it through runLegacyRowCell";
        }
        String verdict = lane.coverageVerdict(rowName, dtype);
        if (!"CENTRAL_TYPED_ADMISSION".equals(verdict) && !"SUPPLY".equals(verdict)) {
            return "row '" + rowName + "' COVERAGE cell is " + verdict + " (" + lane.coverageCause(rowName, dtype)
                    + "), so laneRowParity lists no case for it";
        }
        return null;
    }

    /**
     * The dedup guard: every row-backed (hasRow==1) admitted or supplied legacy lane cell that {@link #casesStream}
     * leaves to {@link KernelSpecLaneRowParityTest#laneRowParity} must actually be run there. A cell
     * {@link #rowParityGap} names is still executed by {@link #legacyIdentityParity}, and fails here by name.
     */
    @Test
    void rowBackedLegacyCellsRunInRowParity() {
        // The same section casesStream reads, from the same source.
        String report = SharedCatalogReport.catalogSectionReport(SharedCatalogReport.COVERAGE);
        Map<String, String> identityRows = identityRows(report);
        Map<String, BuildRow> builds = parseBuildRows(report);
        List<String> gaps = new ArrayList<>();
        for (String line : report.split("\n")) {
            Matcher m = NATIVE_LANE_LINE.matcher(line);
            if (!m.matches() || !"1".equals(m.group(5))) continue;
            boolean admitted = "1".equals(m.group(6));
            boolean supplied = "SUPPLY".equals(m.group(9)) && "1".equals(m.group(8));
            if (!admitted && !supplied) continue;
            LaneUnderTest lane = KernelSpecLaneRowParityTest.laneForEngineName(m.group(1));
            if (lane == null) continue;
            DataType dtype = dtypeFromCode(m.group(4));
            if (dtype == null) continue;
            String identity = "legacy/" + m.group(2) + "/" + m.group(3);
            String rowName = identityRows.get(identity);
            BuildRow build = rowName != null ? builds.get(rowName) : null;
            // A legacyAlias pointing to a CANONICAL declarable row (e.g. legacy/BROADCAST/0 -> add)
            // is intentionally owned by legacyIdentityParity because laneRowParity exercises the
            // canonical declarable op rather than the legacy op wrapper.
            if (build != null && "CANONICAL".equals(build.identityKind)) continue;
            String gap = rowParityGap(lane, rowName, dtype, builds);
            if (gap != null) gaps.add(lane.name() + " " + identity + " " + dtype + " " + m.group(9) + ": " + gap);
        }
        assertTrue(gaps.isEmpty(), () -> gaps.size() + " row-backed legacy cell(s) that laneRowParity does not run "
                + "(each still runs in legacyIdentityParity):\n" + String.join("\n", gaps));
    }

    /** The nine same-type {@code LogicalAnd}/{@code LogicalOr}/{@code LogicalXor} rows of the scalar, pairwise and
     *  broadcast families. Over float storage each is {@code (Z)(bitwiseOperand(x) OP bitwiseOperand(y))}: both
     *  operands saturate to an int, the bitwise op runs on those ints, and the result converts back to the
     *  storage type ({@code KernelSpecOpTable.cpp}'s {@code legacyIntBitwiseRow}). That body holds integer-scoped
     *  nodes inside a float-scoped walk. The Triton lane has emitted such nodes from the start; the NVRTC and
     *  PTX float walks declined the row until they emitted them with the same exact integer semantics. */
    private static final List<String> INTEGER_SCOPED_LOGICAL_ROWS = Collections.unmodifiableList(Arrays.asList(
            "scalar/LogicalAnd", "scalar/LogicalOr", "scalar/LogicalXor",
            "pairwise/LogicalAnd", "pairwise/LogicalOr", "pairwise/LogicalXor",
            "broadcast/LogicalAnd", "broadcast/LogicalOr", "broadcast/LogicalXor"));

    /** The float storage types of {@link #INTEGER_SCOPED_LOGICAL_ROWS}' float signature. */
    private static final List<DataType> INTEGER_SCOPED_LOGICAL_DTYPES = Collections.unmodifiableList(Arrays.asList(
            DataType.FLOAT, DataType.DOUBLE, DataType.HALF, DataType.BFLOAT16));

    /**
     * One case per (NVRTC or PTX lane, {@link #INTEGER_SCOPED_LOGICAL_ROWS} row,
     * {@link #INTEGER_SCOPED_LOGICAL_DTYPES} dtype), whether or not the lane serves the cell. A cell the lane
     * declines is absent from {@link #scopedCases}, so the sweep every other legacy case source runs would pass
     * over it without a case; this source keeps the case with a {@code null} served cell and
     * {@link #integerScopedLogicalAdmitsAndMatchesNative} fails it with the lane's own decline cause.
     */
    private static Stream<Object[]> integerScopedLogicalCases() {
        Map<String, LegacyCase> served = new HashMap<>();
        for (LegacyCase c : scopedCases(String.join(",", INTEGER_SCOPED_LOGICAL_ROWS)))
            served.put(c.lane.name() + "/" + c.rowName + "/" + c.dtype, c);
        List<Object[]> cases = new ArrayList<>();
        for (LaneUnderTest lane : Arrays.asList(LaneUnderTest.NVRTC, LaneUnderTest.PTX))
            for (String row : INTEGER_SCOPED_LOGICAL_ROWS)
                for (DataType dtype : INTEGER_SCOPED_LOGICAL_DTYPES) {
                    String key = lane.name() + "/" + row + "/" + dtype;
                    cases.add(new Object[] {key + "/integer-scoped", lane, row, dtype, served.get(key)});
                }
        return cases.stream();
    }

    /**
     * The lane admits the row at the float storage type: the row sweep reports the cell as a
     * CENTRAL_TYPED_ADMISSION (not a decline, an absent cell or a native supply), and the case then runs as
     * {@link #legacyIdentityParity} runs every legacy identity -- DSP forced to the lane, the native functor's
     * helpers-off eager run as the oracle, the lane's compiled kernel proven to have executed, equal raw bits.
     * Select it with {@code -Dtest=KernelSpecLegacyIdentityParityTest#integerScopedLogicalAdmitsAndMatchesNative*};
     * the trailing wildcard is what makes Surefire match a parameterized method.
     */
    @ParameterizedTest(name = "{0}")
    @MethodSource("integerScopedLogicalCases")
    void integerScopedLogicalAdmitsAndMatchesNative(String label, LaneUnderTest lane, String row, DataType dtype,
                                                    LegacyCase served) {
        lane.requireRunnable();
        assertNotNull(served, () -> label + ": the row sweep has no served cell, the lane declined it: "
                + lane.coverageCause(row, dtype));
        assertEquals("CENTRAL_TYPED_ADMISSION", served.nativeVerdict,
                () -> label + ": the lane must emit the row, not supply the native op");
        runLegacyIdentity(served);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("casesStream")
    void legacyIdentityParity(LegacyCase c) {
        runLegacyIdentity(c);
    }

    /**
     * One cell of {@link KernelSpecLaneRowParityTest#laneRowParity} whose KernelSpec row is a LEGACY
     * identity, run by this class's one legacy builder. The {@code (family,opNum)} identity is the row's
     * own {@code COVERAGE_BUILD} reason ({@link #LEGACY_BUILD_REASON}); the cause is the lane cell's own
     * census cause token, which names the declarable for an integer alias family
     * ({@code LEGACY_ALIAS:declarable/<name>}). A reason without the identity, or a family code with no
     * census name, is RED: a legacy row the builder cannot build fails with its reason, never skips.
     * Returns the row op's registerPressureCuts per variant ({@link #runLegacyEmitCase}). {@code extentSet},
     * {@code sample} and {@code scalars} are the cell's own call: an alternative set's TArgs
     * (COVERAGE_EXTENT_SAMPLE_TARGS) and the row's declared sample relations reach the legacy graph from them.
     */
    static List<Integer> runLegacyRowCell(LaneUnderTest lane, String rowName, String buildReason, DataType dtype,
                                          String verdict, String extentSet, SampleArgs sample,
                                          List<ScalarRow> scalars) {
        String context = lane.name() + "/" + rowName + "/" + dtype;
        Matcher identity = LEGACY_BUILD_REASON.matcher(buildReason == null ? "" : buildReason);
        if (!identity.matches()) {
            throw new AssertionError(context + ": LEGACY row's COVERAGE_BUILD reason does not carry its "
                    + "(family,opNum) identity: '" + buildReason + "'");
        }
        String family = familyName(Integer.parseInt(identity.group(1)), context);
        int opNum = Integer.parseInt(identity.group(2));
        String cause = lane.coverageCause(rowName, dtype).split(" ", 2)[0];
        return runLegacyIdentity(new LegacyCase(lane, family, opNum, dtype, verdict, cause, rowName, extentSet,
                sample, scalars));
    }

    /**
     * The one legacy builder and proof: {@code (family,opNum)} -&gt; {@link LegacyOpMapper} class (or the
     * integer alias family's declarable) -&gt; family-arity SameDiff graph, DSP forced to the lane, the
     * helpers-off native run as the oracle, RANDOM reseeded before each run (ADR-0126). A family with no
     * resolver is RED.
     */
    private static List<Integer> runLegacyIdentity(LegacyCase c) {
        // Named before any native call: a native abort kills the fork with no JUnit record of the case.
        System.out.println("KernelSpecLegacyIdentityParityTest case: " + c);
        c.lane.requireRunnable();
        return runLegacyEmitCase(c, resolveLegacyOpClass(c));
    }

    /** The class {@link #buildLegacyGraph} builds {@code c} with: an alternative call's by-number class, the
     *  integer alias family's declarable, or the family's resolved class. */
    private static Class<?> resolveLegacyOpClass(LegacyCase c) {
        if (c.extentSet != null) return legacyAlternativeOpClass(c);
        if (isLegacyIntAliasFamily(c.family)) {
            return resolveLegacyAliasDeclarable(c);
        }
        Op.Type opType = FAMILY_TO_OP_TYPE.get(c.family);
        if (opType == null) {
            throw new AssertionError(c + ": LegacyOpMapper has no Op.Type/resolver for family '" + c.family
                    + "' -- nd4j-api gap (LegacyOpMapper.java); a legacy family the builder cannot build is "
                    + "RED, never skipped");
        }
        Class<?> opClass;
        try {
            // The census PAIRWISE family is native PAIRWISE_TRANSFORM_OPS (legacy_ops.h:185-193).
            // LegacyOpMapper.pairwiseOpClass is the pre-renumbering table kept for old serialized
            // graphs (PAIRWISE/7 there is scalar Pow, native 7 is MaxPairwise); the Java classes that run
            // a native pairwise transform today are TRANSFORM_SAME with two inputs, plus PowPairwise (4)
            // and RemainderOp (14), which are TRANSFORM_ANY. pairwiseTransformOpClass resolves the native
            // number across those families, matching each class's own opNum to the native number rather
            // than aliasing TRANSFORM_ANY's separate numbering (its 0 is Assign, native pairwise 0 is Add).
            if ("PAIRWISE".equals(c.family)) {
                // Dedicated pairwise classes span TRANSFORM_SAME and TRANSFORM_ANY, so only the number is checked.
                opClass = nativeNumberedKernelClass(c, null, LegacyOpMapper::pairwiseTransformOpClass,
                        NativePairwiseOp.class);
            } else if ("SCALAR".equals(c.family)) {
                opClass = nativeNumberedKernelClass(c, Op.Type.SCALAR,
                        n -> LegacyOpMapper.getLegacyOpClassForId(Op.Type.SCALAR, n), NativeScalarOp.class);
            } else if ("BROADCAST".equals(c.family)) {
                opClass = nativeNumberedKernelClass(c, Op.Type.BROADCAST,
                        n -> LegacyOpMapper.getLegacyOpClassForId(Op.Type.BROADCAST, n), NativeBroadcastOp.class);
            } else if ("TRANSFORM_SAME".equals(c.family)) {
                // Native TRANSFORM_SAME_OPS (legacy_ops.h) has kernels LegacyOpMapper.transformSameOpClass
                // does not map (2 Ones, 19 ClipByValue, 21 Copy); NativeTransformSameOp runs them by number.
                opClass = nativeNumberedKernelClass(c, Op.Type.TRANSFORM_SAME,
                        n -> LegacyOpMapper.getLegacyOpClassForId(Op.Type.TRANSFORM_SAME, n),
                        NativeTransformSameOp.class);
            } else {
                opClass = LegacyOpMapper.getLegacyOpClassForId(opType, c.opNum);
            }
        } catch (UnsupportedOperationException notMapped) {
            throw new AssertionError(c + ": LegacyOpMapper could not resolve opNum " + c.opNum
                    + " for family " + c.family + " -- fix LegacyOpMapper (nd4j-api), do not skip a "
                    + "mapped family's unmapped opNum silently", notMapped);
        }
        return opClass;
    }

    /**
     * An alternative call of a legacy row (KernelSpec::alternativeSampleTArgs) is the row's own call under its
     * set's TArgs: the legacy builder's operands are fixed (ROWS x COLS), so a set of other extents is RED, never
     * built as the row's own call again. A SCALAR call's TArgs are its kernel's extraParams, which {@link
     * NativeScalarOp} passes by number whatever dedicated class the number has; no other legacy family states an
     * alternative call, so one is RED too.
     */
    private static Class<?> legacyAlternativeOpClass(LegacyCase c) {
        if (c.sample == null || c.sample.callTArgs == null) {
            throw new AssertionError(c + ": alternative " + c.extentSet + " of a legacy row states no TArgs of its "
                    + "own (COVERAGE_EXTENT_SAMPLE_TARGS); the legacy builder builds only the row's own operands, "
                    + "never another extent set");
        }
        if (!"SCALAR".equals(c.family)) {
            throw new AssertionError(c + ": a legacy " + c.family + " row's alternative TArgs have no by-number "
                    + "builder here; only a SCALAR kernel's (NativeScalarOp's extraParams) do");
        }
        return NativeScalarOp.class;
    }

    /**
     * A legacy row's sample call ({@code rowToken}: the row, or one of its {@code <row>@alt<i>} sets) at
     * {@code dtype}, built as a lane cell builds it ({@link #buildLegacyGraph}: the row's sample relations and the
     * call's tArgs applied) on the case's first variant (the per-row EDGE_ROWS reduction for an FP reduction family),
     * and run with DSP off. Returns {@code {in0, output}}. A token whose row is not a LEGACY identity is RED.
     */
    static INDArray[] legacyReferenceSample(String rowToken, DataType dtype) {
        String row = baseRowOf(rowToken);
        String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(row);
        if (report.contains("ROW_SWEEP_ERROR")) {
            throw new AssertionError(rowToken + ": row sweep: " + report);
        }
        BuildRow build = parseBuildRows(report).get(row);
        assertNotNull(build, rowToken + ": the row sweep reports no COVERAGE_BUILD line");
        Matcher identity = LEGACY_BUILD_REASON.matcher(build.reason == null ? "" : build.reason);
        if (!identity.matches()) {
            throw new AssertionError(rowToken + ": not a LEGACY identity: '" + build.reason + "'");
        }
        String family = familyName(Integer.parseInt(identity.group(1)), rowToken);
        int opNum = Integer.parseInt(identity.group(2));
        SampleArgs sample = parseSampleArgs(report).get(rowToken);
        String extentSet = extentSetOf(rowToken);
        if (extentSet != null) assertNotNull(sample, rowToken + ": the row sweep reports no sample for the set");
        LegacyCase c = new LegacyCase(null, family, opNum, dtype, "REFERENCE", "", row, extentSet,
                extentSet == null ? null : sample,
                parseBuildScalars(report).getOrDefault(row, Collections.emptyList()));
        Class<?> opClass = resolveLegacyOpClass(c);
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            SDVariable out = buildLegacyGraph(sd, c, opClass, legacyVariants(c).get(0));
            INDArray output = sd.output(Collections.emptyMap(), out.name()).get(out.name()).dup();
            return new INDArray[] {sd.getArrForVarName("in0").dup(), output};
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    /** {@code type}'s public constructor with exactly these parameters, or null. */
    private static Constructor<?> publicConstructor(Class<?> type, Class<?>... parameters) {
        try {
            return type.getConstructor(parameters);
        } catch (NoSuchMethodException absent) {
            return null;
        }
    }

    /**
     * The class that runs native {@code SCALAR_OPS}/{@code BROADCAST_OPS}/{@code PAIRWISE_TRANSFORM_OPS}/
     * {@code TRANSFORM_SAME_OPS} kernel {@code c.opNum}. A dedicated Java class is used only when it is a
     * legacy op of that family whose own {@code opNum()} is that native number and whose built instance
     * has the kernel's input count ({@link #legacyKernelInputs}): the {@code LegacyOpMapper} tables still
     * carry pre-renumbering and cross-family entries (scalar 7 is ScalarLessThan, a SCALAR_BOOL op
     * numbered 2, while native SCALAR 7 is ELU; broadcast 7 is EqualTo while native BROADCAST 7 is Pow;
     * broadcast 19 is the custom floordiv declarable), and a same-type class built with two inputs runs
     * the pairwise kernel of its number, not the one-input transform (transform-same 15 is FModOp, native
     * TRANSFORM_SAME 15 is Identity). Every other kernel is addressed by number through {@link
     * NativeScalarOp}/{@link NativeBroadcastOp}/{@link NativePairwiseOp}/{@link NativeTransformSameOp}, as
     * native's own {@code LegacyScalarOp}/{@code LegacyBroadcastOp}/{@code LegacyPairwiseTransformOp}/
     * {@code LegacyTransformSameOp} wrappers address it.
     */
    private static Class<?> nativeNumberedKernelClass(LegacyCase c, Op.Type family, IntFunction<Class<?>> table,
                                                      Class<?> byNumber) {
        Class<?> dedicated;
        try {
            dedicated = table.apply(c.opNum);
        } catch (UnsupportedOperationException noDedicatedClass) {
            return byNumber;
        }
        if (!Op.class.isAssignableFrom(dedicated)) return byNumber;
        // The number is read from an instance built exactly as the case's graph builds it: a class's
        // opNum() can depend on its constructor arguments (CompareAndSet is native pairwise 12 with a
        // second operand and 13 without; its no-arg instance says 13), so a no-arg prototype would
        // route native 12 to NativePairwiseOp, which carries none of the kernel's parameters.
        SameDiff scratch = SameDiff.create();
        SDVariable out = buildLegacyGraph(scratch, c, dedicated, legacyVariants(c).get(0));
        DifferentialFunction built = scratch.getVariableOutputOp(out.name());
        if (built == null || built.getClass() != dedicated) {
            throw new AssertionError(c + ": the graph built for " + dedicated + " is not produced by an "
                    + "instance of it (" + (built == null ? "no producing op" : built.getClass()) + ")");
        }
        boolean familyMatches = family == null || built.opType() == family;
        boolean arityMatches = built.args().length == legacyKernelInputs(c);
        return familyMatches && arityMatches && ((Op) built).opNum() == c.opNum ? dedicated : byNumber;
    }

    /**
     * The operands native's legacy kernel of {@code c.family} reads: x and y for a pairwise or broadcast
     * kernel, x alone for a scalar kernel (its scalar is an argument, not a graph input) and for a
     * same-type transform.
     */
    private static int legacyKernelInputs(LegacyCase c) {
        switch (c.family) {
            case "SCALAR":
            case "TRANSFORM_SAME":
                return 1;
            case "PAIRWISE":
            case "BROADCAST":
                return 2;
            default:
                throw new AssertionError(c + ": no legacy kernel input count for family '" + c.family + "'");
        }
    }

    /** A legacy row's own sample: its {@link SampleArgs} and the tArgs its call passes. */
    private static final class RowSample {
        final SampleArgs sample;
        final double[] tArgs;

        RowSample(SampleArgs sample, double[] tArgs) {
            this.sample = sample;
            this.tArgs = tArgs;
        }
    }

    /** {@link #rowSample} per row, read once from the row's sweep report. */
    private static final Map<String, RowSample> ROW_SAMPLES = new ConcurrentHashMap<>();

    /**
     * The sample {@code c}'s call is built from: the cell's own ({@link LegacyCase#sample}, an alternative set's
     * included), else its row's from the row's sweep report, with the tArgs {@link #legacyCallTArgs} places. Null
     * for a case with no row.
     */
    private static RowSample rowSample(LegacyCase c) {
        if (c.sample != null) {
            return new RowSample(c.sample,
                    legacyCallTArgs(c.sample, c.scalars == null ? Collections.emptyList() : c.scalars));
        }
        if (c.rowName == null) return null;
        return ROW_SAMPLES.computeIfAbsent(c.rowName, row -> {
            String report = Nd4j.getNativeOps().kernelSpecRowSweepReport(row);
            if (report.contains("ROW_SWEEP_ERROR")) {
                throw new AssertionError(c + ": row sweep of '" + row + "': " + report);
            }
            SampleArgs sample = parseSampleArgs(report).getOrDefault(row, SampleArgs.NONE);
            return new RowSample(sample, legacyCallTArgs(sample,
                    parseBuildScalars(report).getOrDefault(row, Collections.emptyList())));
        });
    }

    /**
     * The tArgs a legacy row's call passes, placed as the native sample's slot places them
     * (buildKernelCoverageProbeSlot): an alternative call's own (COVERAGE_EXTENT_SAMPLE_TARGS), else the row's
     * sampleTArgs, else each scalar param's default at its tArg ordinal, 0 at an ordinal no scalar names. A kernel's
     * functor reads its extraParams by ordinal (CompareAndSet: compare 0, eps 2, mode 3), so the declared-order list
     * {@link KernelCatalogConstruction#tArgDefaultsFor} builds would put the mode at 2.
     */
    private static double[] legacyCallTArgs(SampleArgs sample, List<ScalarRow> scalars) {
        if (sample.callTArgs != null) return sample.callTArgs.clone();
        if (sample.tArgs.length > 0) return sample.tArgs.clone();
        int count = 0;
        for (ScalarRow s : scalars) if (s.tArgIndex >= 0) count = Math.max(count, s.tArgIndex + 1);
        double[] values = new double[count];
        for (ScalarRow s : scalars) if (s.tArgIndex >= 0) values[s.tArgIndex] = s.defaultValue;
        return values;
    }

    /** {@code tArgs} boxed as an op's extraArgs, null for none. */
    private static Object[] boxedExtraArgs(double[] tArgs) {
        if (tArgs.length == 0) return null;
        Object[] boxed = new Object[tArgs.length];
        for (int i = 0; i < tArgs.length; i++) boxed[i] = tArgs[i];
        return boxed;
    }

    /**
     * The extraArgs {@link NativeTransformSameOp} gives native TRANSFORM_SAME kernel {@code c.opNum}: its
     * {@link #rowSample}'s tArgs, so this graph passes the kernel the arguments the row registers (ClipByValue:
     * clipValueMin, clipValueMax, tArgs 0 and 1). Null when the row registers none. A case with no row is RED:
     * nothing states which extraParams the kernel's functor reads.
     */
    private static Object[] legacyTransformSameExtraArgs(LegacyCase c) {
        RowSample sample = rowSample(c);
        if (sample == null) {
            throw new AssertionError(c + ": native TRANSFORM_SAME " + c.opNum + " has no Java class and no "
                    + "KernelSpec row, so nothing states the extraParams its functor reads -- register its "
                    + "legacy row (KernelSpecOpTable.cpp) or map it in LegacyOpMapper");
        }
        return boxedExtraArgs(sample.tArgs);
    }

    /**
     * The extraArgs {@link NativeScalarOp} gives native SCALAR kernel {@code c.opNum}: its {@link #rowSample}'s
     * tArgs (an alternative call's own, CompareAndSet's compare, eps and mode), as the native sample's slot passes
     * them. Null for a case with no row or a row that registers none: the kernel is then called as before, with no
     * extraParams.
     */
    private static Object[] legacyScalarExtraArgs(LegacyCase c) {
        RowSample sample = rowSample(c);
        return sample == null ? null : boxedExtraArgs(sample.tArgs);
    }

    /**
     * SCALAR_INT/PAIRWISE_INT/BROADCAST_INT opNums are never addressed by number from any Java
     * path (see the class javadoc); {@code KernelLaneCoverage.cpp}'s {@code effectiveCause} names
     * the ONE declarable that actually runs this kernel as {@code LEGACY_ALIAS:declarable/<name>}
     * (ADR-0167's identity-key format) instead of a real per-lane decline cause. Resolve that
     * declarable from the census line itself -- never a second, Java-side copy of {@code
     * KernelLaneCoverage.cpp}'s {@code legacyIntKernelDeclarable} kernel-&gt;declarable table -- so
     * a future kernel added to that table needs no matching edit here. A line with no such cause
     * is a real gap (either this family needs a Java resolver after all, or the native alias is
     * missing), so it fails the case outright rather than skipping it.
     */
    private static Class<?> resolveLegacyAliasDeclarable(LegacyCase c) {
        if (!c.cause.startsWith(LEGACY_ALIAS_PREFIX)) {
            throw new AssertionError(c + ": census line has no " + LEGACY_ALIAS_PREFIX + " cause for "
                    + "a legacy " + c.family + " identity (cause='" + c.cause + "') -- this identity "
                    + "needs a real fix (either a Java resolver or a native LEGACY_ALIAS), not a "
                    + "silent skip");
        }
        String declarableIdentity = c.cause.substring(LEGACY_ALIAS_PREFIX.length());
        String opName = declarableIdentity.substring(declarableIdentity.lastIndexOf('/') + 1);
        DifferentialFunction prototype = DifferentialFunctionClassHolder.getInstance(opName);
        if (prototype == null) {
            throw new AssertionError(c + ": declarable '" + opName + "' named by cause '" + c.cause
                    + "' has no registered DifferentialFunction -- cannot build the aliased graph");
        }
        return prototype.getClass();
    }

    /**
     * Builds operands generically from {@code family} alone (never from the resolved class's
     * identity), via the SAME generic numeric content {@link KernelCatalogConstruction#operand}
     * already uses for every declarable row's generic sweep. {@code SCALAR}/{@code SCALAR_BOOL}
     * need an explicit {@link Number} argument (every resolved class in that family shares this
     * constructor shape, confirmed by reading {@code ScalarAdd}); {@code RANDOM} has no uniform
     * per-family operand shape (heterogeneous distribution parameters: min/max vs mean/std vs
     * prob/shape vs trials/prob), so {@link #buildRandomLegacyGraph} derives each opNum's recipe
     * from its own resolved class's REAL constructor instead (opNum 3, {@code ProbablisticMerge},
     * is the sole proven-unconstructible exception, named and skipped there rather than guessed).
     * Every other family resolves its constructor via {@link #instantiateGeneric}, a
     * reflective search over the resolved class's REAL constructors (never a per-op or per-family
     * hardcoded exact signature) -- confirmed against one representative class per family while
     * designing this test ({@code AddOp}, {@code BroadcastAddOp}, {@code Sum},
     * {@code EuclideanDistance}, {@code Sin}, {@code IsFinite}, {@code IsInf}); a family whose
     * resolved class does not fit the reflective search's shape is itself a finding this test
     * surfaces as a named {@code AssertionError}, not a silently wrong guess.
     */
    private static SDVariable buildLegacyGraph(SameDiff sd, LegacyCase c, Class<?> opClass, LegacyVariant variant) {
        SDVariable out = buildUnrelatedLegacyGraph(sd, c, opClass, variant);
        RowSample sample = rowSample(c);
        if (sample == null || sample.sample.relations.isEmpty()) return out;
        // The row's declared equal operand parts (COVERAGE_BUILD_SAMPLE_RELATION), as the native sample applies them
        // after every other fill: written onto the graph's in<operand> arrays; a scalar family's y is the call's Number.
        boolean scalarFamily = "SCALAR".equals(c.family) || "SCALAR_BOOL".equals(c.family);
        Set<Integer> targets = new HashSet<>();
        for (SampleArgs.Relation r : sample.sample.relations) targets.add(r.operand);
        for (int operand : targets) {
            SDVariable target = sd.getVariable("in" + operand);
            if (target == null || target.getArr() == null) {
                throw new AssertionError(c + ": the row's sample relation writes operand " + operand
                        + ", which the legacy graph does not hold as in" + operand);
            }
            INDArray related = relatedOperand(c.rowName, sample.sample, operand, target.getArr(),
                    of -> legacyRelationSource(sd, c, of, scalarFamily), of -> scalarFamily && of == 1);
            sd.associateArrayWithVariable(related, target);
        }
        return out;
    }

    /** Operand {@code of} of {@code c}'s legacy graph as a relation reads it: the call's Number for a scalar family's y. */
    private static INDArray legacyRelationSource(SameDiff sd, LegacyCase c, int of, boolean scalarFamily) {
        if (scalarFamily && of == 1) return Nd4j.scalar(c.dtype, legacyNumber(c.dtype));
        SDVariable source = sd.getVariable("in" + of);
        if (source == null || source.getArr() == null) {
            throw new AssertionError(c + ": the row's sample relation reads operand " + of
                    + ", which the legacy graph does not hold as in" + of);
        }
        return source.getArr();
    }

    /** {@link #buildLegacyGraph} before the row's declared sample relations. */
    private static SDVariable buildUnrelatedLegacyGraph(SameDiff sd, LegacyCase c, Class<?> opClass,
                                                        LegacyVariant variant) {
        SDVariable in0 = sd.var("in0", legacyOperand(c, ROWS, COLS, 0, variant));
        if ("SCALAR".equals(c.family) || "SCALAR_BOOL".equals(c.family)) {
            Number scalar = legacyNumber(c.dtype);
            if (opClass == NativeScalarOp.class) {
                return new NativeScalarOp(sd, in0, scalar, legacyScalarExtraArgs(c), c.opNum).outputVariable();
            }
            try {
                // The scalar is a Number or, for a class whose scalar is a named parameter (LogX's base), a double.
                Constructor<?> numberCtor = publicConstructor(opClass, SameDiff.class, SDVariable.class, Number.class);
                if (numberCtor != null) {
                    return ((DifferentialFunction) numberCtor.newInstance(sd, in0, scalar)).outputVariable();
                }
                Constructor<?> doubleCtor = publicConstructor(opClass, SameDiff.class, SDVariable.class, double.class);
                if (doubleCtor != null) {
                    return ((DifferentialFunction) doubleCtor.newInstance(sd, in0, scalar.doubleValue())).outputVariable();
                }
            } catch (ReflectiveOperationException e) {
                throw new AssertionError(c + ": constructing " + opClass + " failed", e);
            }
            throw new AssertionError(c + ": " + opClass + " has neither a (SameDiff,SDVariable,Number) nor a "
                    + "(SameDiff,SDVariable,double) constructor -- VERIFY this family's actual SameDiff constructor signature");
        }
        if ("RANDOM".equals(c.family)) {
            return buildRandomLegacyGraph(sd, c, opClass, in0);
        }
        if (isLegacyIntAliasFamily(c.family)) {
            return buildLegacyIntAliasGraph(sd, c, opClass, in0);
        }
        boolean twoOperands = "PAIRWISE".equals(c.family) || "PAIRWISE_BOOL".equals(c.family)
                || "BROADCAST".equals(c.family) || "BROADCAST_BOOL".equals(c.family) || "REDUCE3".equals(c.family);
        boolean broadcastLike = "BROADCAST".equals(c.family) || "BROADCAST_BOOL".equals(c.family);
        if (twoOperands) {
            SDVariable in1 = sd.var("in1",
                    broadcastLike ? operand(c.dtype, 1, COLS, 1, 0) : legacyOperand(c, ROWS, COLS, 1, variant));
            if (opClass == NativePairwiseOp.class) {
                return new NativePairwiseOp(sd, in0, in1, c.opNum).outputVariable();
            }
            if (opClass == NativeBroadcastOp.class) {
                // The same broadcast dimension instantiateGeneric gives a dedicated broadcast class.
                return new NativeBroadcastOp(sd, in0, in1, new long[] {1}, c.opNum).outputVariable();
            }
            DifferentialFunction fn = instantiateGeneric(opClass, sd, new SDVariable[] {in0, in1}, c.dtype,
                    broadcastLike, variant.axisReduce);
            if (fn != null) return fn.outputVariable();
        } else {
            if (opClass == NativeTransformSameOp.class) {
                return new NativeTransformSameOp(sd, in0, legacyTransformSameExtraArgs(c), c.opNum).outputVariable();
            }
            DifferentialFunction fn = instantiateGeneric(opClass, sd, new SDVariable[] {in0}, c.dtype, false,
                    variant.axisReduce);
            if (fn != null) return fn.outputVariable();
            // TRANSFORM_SAME's own documented ambiguity (LegacyOpMapper.java:90-95): the resolved
            // class may actually be the pairwise-numbered sibling. Retry with a second operand
            // before giving up -- never guess which, let the reflective search prove it either way.
            SDVariable in1 = sd.var("in1", operand(c.dtype, ROWS, COLS, 1, 0));
            fn = instantiateGeneric(opClass, sd, new SDVariable[] {in0, in1}, c.dtype, false, false);
            if (fn != null) return fn.outputVariable();
        }
        throw new AssertionError(c + ": " + opClass + " has no constructor matching family '" + c.family
                + "'s expected (SameDiff, SDVariable[, SDVariable][, long[]|boolean|double defaults]) "
                + "shape -- VERIFY this family's actual SameDiff constructor signature and extend "
                + "buildLegacyGraph, do not guess a cast");
    }

    /**
     * {@code ops/declarable/generic/bitwise/*.cpp} runs {@code x->applyTrueBroadcast(...)}, which
     * dispatches to exactly the {@code scalar}/{@code pairwise}/{@code broadcast}{@code ::IntOps}
     * kernel matching {@code y}'s shape against {@code x}'s: a true scalar {@code y} runs the
     * SCALAR_INT kernel, a same-shape {@code y} runs PAIRWISE_INT, and a {@code [1, COLS]}
     * broadcastable {@code y} runs BROADCAST_INT. Building the ONE declarable {@link
     * #resolveLegacyAliasDeclarable} resolved with the family's own {@code y} shape therefore
     * exercises the exact legacy kernel this census line names, through its only reachable route,
     * reusing {@link #instantiateGeneric}'s reflective constructor search like every other
     * two-operand family above.
     */
    private static SDVariable buildLegacyIntAliasGraph(SameDiff sd, LegacyCase c, Class<?> opClass, SDVariable in0) {
        INDArray yOperand;
        boolean broadcastLike;
        switch (c.family) {
            case "SCALAR_INT":
                yOperand = scalarIntOperand(c.dtype);
                broadcastLike = false;
                break;
            case "PAIRWISE_INT":
                yOperand = pairwiseIntOperand(c.dtype);
                broadcastLike = false;
                break;
            case "BROADCAST_INT":
                yOperand = broadcastIntOperand(c.dtype);
                broadcastLike = true;
                break;
            default:
                throw new AssertionError(c + ": not a legacy int-alias family");
        }
        SDVariable in1 = sd.var("in1_legacyIntAlias", yOperand);
        DifferentialFunction fn = instantiateGeneric(opClass, sd, new SDVariable[] {in0, in1}, c.dtype,
                broadcastLike, false);
        if (fn == null) {
            throw new AssertionError(c + ": " + opClass + " has no (SameDiff,SDVariable,SDVariable) "
                    + "constructor -- every bitwise/shift declarable has exactly this shape, so this "
                    + "is a real gap, not an unmapped family");
        }
        return fn.outputVariable();
    }

    /**
     * In range, at the width's edge (the saturating count {@link #pairwiseIntOperand}/{@link
     * #broadcastIntOperand} also cover below), and one count PAST the edge -- the saturating/wrap
     * case {@code IntegerShiftSaturationTest} documents: a count whose unsigned value is at least
     * the dtype's bit width saturates (left shift gives 0, right shift gives the sign fill) instead
     * of wrapping around to a small in-range shift. Equally valid, ordinary int content for {@code
     * bitwise_and}/{@code bitwise_or}/{@code bitwise_xor}'s {@code y}, which has no such rule.
     */
    private static long[] legacyIntYCounts(DataType dtype) {
        int bits = 8 * dtype.width();
        return new long[] {0, 1, bits - 1, bits};
    }

    /** A true scalar {@code y}: the widest in-range shift count for this dtype's width, so {@code
     * ops/declarable/generic/bitwise/*.cpp}'s broadcast dispatch sees a length-1 operand and runs
     * the SCALAR_INT kernel. */
    private static INDArray scalarIntOperand(DataType dtype) {
        return Nd4j.scalar((long) (8 * dtype.width() - 1)).castTo(dtype);
    }

    /** Same shape as {@code in0} ({@code ROWS x COLS}), so the broadcast dispatch runs PAIRWISE_INT. */
    private static INDArray pairwiseIntOperand(DataType dtype) {
        long[] counts = legacyIntYCounts(dtype);
        double[] values = new double[ROWS * COLS];
        for (int i = 0; i < values.length; i++) values[i] = counts[i % counts.length];
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(dtype);
    }

    /** {@code [1, COLS]}, matching this file's existing BROADCAST-family operand convention, so the
     * broadcast dispatch runs BROADCAST_INT (not SCALAR_INT or PAIRWISE_INT). */
    private static INDArray broadcastIntOperand(DataType dtype) {
        long[] counts = legacyIntYCounts(dtype);
        double[] values = new double[COLS];
        for (int i = 0; i < values.length; i++) values[i] = counts[i % counts.length];
        return Nd4j.createFromArray(values).reshape(1, COLS).castTo(dtype);
    }

    /**
     * Fixed seed shared by every RANDOM-family case below. Each case rebuilds the op fresh --
     * once for {@code runLegacyEmitCase}'s reference graph (DSP off), once for its lane-forced
     * graph (DSP on) -- and nothing touches {@code Nd4j.getRandom()} between this reset and the
     * single {@code .output(...)} call that follows in either graph (confirmed by re-reading
     * {@code runLegacyEmitCase}: {@code operand(...)}'s generic numeric sweep used for {@code in0}
     * is a closed-form formula, not an RNG draw). {@code RandomFamilyRawBitParityTest}'s own class
     * javadoc confirms this is a sound bit-exact gate: {@code CpuNativeRandom}/{@code
     * CudaNativeRandom}/{@code VulkanNativeRandom}.setSeed all derive {@code rootState=seed},
     * {@code nodeState=seed^0xdeadbeefL} identically, so the SAME seed produces bit-identical
     * draws on every backend/lane -- there is no lane-specific RNG divergence here that would
     * need a moment/support check instead.
     */
    private static final long RANDOM_FAMILY_SEED = 20261110L;

    /**
     * Per-distribution operand recipe for the RANDOM family, derived from each resolved class's
     * OWN real {@code (SameDiff, ...)} constructor -- never guessed. Every signature below was
     * confirmed by reading the class directly AND cross-checked against {@code SDRandom.java}'s
     * own production callers ({@code bernoulli}/{@code binomial}/{@code gamma}/{@code lognormal}/
     * {@code normal}/{@code normalTruncated}/{@code poisson}/{@code uniform} construct these exact
     * classes with this exact argument order -- {@code new BernoulliDistribution(sd, p, datatype,
     * shape).outputVariable()} etc.). {@code DropOut}/{@code DropOutInverted}/{@code Choice}/
     * {@code BinomialDistributionEx}/{@code AlphaDropOut} have no {@code SDRandom} wrapper, so
     * their recipe comes from reading the class's own constructor and {@code BaseRandomOp}'s
     * shared constructor bodies directly.
     * <p>
     * opNum 3 ({@code ProbablisticMerge}) now has a real {@code (SameDiff, SDVariable, SDVariable,
     * double)} constructor (added alongside this widening, mirroring {@code Choice}'s own
     * two-tensor-operand constructor): {@code ProbablisticMerge::op} in {@code random_ops.h} reads
     * BOTH x and y unconditionally, so both are required tensor operands, never guessed defaults.
     * opNums 13/14 ({@code ExponentialDistribution}/{@code ExponentialDistributionInv}) likewise
     * gained real classes (previously unmapped by {@link LegacyOpMapper#randomOpClass}), following
     * the same {@code (SameDiff, double, DataType, long[])} shape as {@code PoissonDistribution}/
     * {@code GammaDistribution} above them.
     */
    private static SDVariable buildRandomLegacyGraph(SameDiff sd, LegacyCase c, Class<?> opClass, SDVariable in0) {
        long[] shape2d = new long[] {ROWS, COLS};
        // Reset right before construction, not before in0's creation above: in0 comes from
        // operand(...)'s closed-form formula (no RNG draw), so resetting here vs a few lines
        // earlier reaches the real random op's construction with identical RNG state either way,
        // but doing it here keeps the seed-to-draw distance minimal and auditable.
        Nd4j.getRandom().setSeed(RANDOM_FAMILY_SEED);
        switch (c.opNum) {
            case 0:
                return new UniformDistribution(sd, -2.0, 2.0, c.dtype, shape2d).outputVariable();
            case 1:
                return new DropOut(sd, in0, 0.5).outputVariable();
            case 2:
                return new DropOutInverted(sd, in0, 0.5).outputVariable();
            case 3: {
                // ProbablisticMerge(SameDiff, SDVariable x, SDVariable y, double probability):
                // random_ops.h's ProbablisticMerge::op(valueX, valueY, idx, length, helper,
                // extraParams) reads BOTH x and y unconditionally (never an optional operand,
                // confirmed by reading the native op directly) -- x=in0, y is a second same-shape
                // same-dtype operand.
                SDVariable y = sd.var("in1_probablisticMerge_y", operand(c.dtype, ROWS, COLS, 1, 0));
                return new ProbablisticMerge(sd, in0, y, 0.5).outputVariable();
            }
            case 4:
                // Linspace now has a (SameDiff,double,double,long,DataType) constructor (added
                // alongside this widening) that plumbs c.dtype into BaseRandomOp's dataType field,
                // which Linspace#calculateOutputDataTypes now honours (previously hardcoded to
                // BaseRandomOp's default FLOAT regardless of this field) -- so every dtype row now
                // really exercises its own claimed dtype, not a fixed default.
                return new Linspace(sd, 0.0, 10.0, (long) (ROWS * COLS), c.dtype).outputVariable();
            case 5: {
                // Choice(SameDiff, SDVariable source, SDVariable probabilities): source=in0,
                // probabilities must be the per-element weight special_random_ops.h's CPU/CUDA
                // specialOp accumulates into a running cumProb itself (confirmed by reading that
                // accumulation loop directly) -- so a plain non-negative weight vector summing to
                // 1 across source's length is the correct operand shape, not a pre-cumulated CDF.
                SDVariable weights = sd.var("in1_choice_weights", categoricalWeightsOperand(c.dtype));
                return new Choice(sd, in0, weights).outputVariable();
            }
            case 6:
                return new GaussianDistribution(sd, 0.0, 1.0, c.dtype, shape2d).outputVariable();
            case 7:
                return new BernoulliDistribution(sd, 0.5, c.dtype, shape2d).outputVariable();
            case 8:
                return new BinomialDistribution(sd, 10, 0.5, c.dtype, shape2d).outputVariable();
            case 9: {
                // BinomialDistributionEx(SameDiff, SDVariable template, SDVariable probabilities,
                // long trials): template=in0 (BaseRandomOp's two-SDVariable constructor derives
                // both shape and dataType from it), probabilities is one per-element trial
                // probability, bounded to [0.05, 0.95] to stay a well-formed probability.
                SDVariable probabilities = sd.var("in1_binomialEx_prob", boundedProbabilityOperand(c.dtype));
                return new BinomialDistributionEx(sd, in0, probabilities, 5L).outputVariable();
            }
            case 10:
                return new LogNormalDistribution(sd, 0.0, 1.0, c.dtype, shape2d).outputVariable();
            case 11:
                return new TruncatedNormalDistribution(sd, 0.0, 1.0, c.dtype, shape2d).outputVariable();
            case 12:
                // AlphaDropOut now has a (SameDiff,SDVariable,DataType,double,double,double,double)
                // constructor (added alongside this widening) that plumbs c.dtype into
                // BaseRandomOp's dataType field, which AlphaDropOut#calculateOutputDataTypes now
                // honours (previously hardcoded to BaseRandomOp's default FLOAT regardless of this
                // field) -- so every dtype row now really exercises its own claimed dtype.
                return new AlphaDropOut(sd, in0, c.dtype, 0.5, 1.0, 0.0, 1.0).outputVariable();
            case 13:
                // ExponentialDistribution(SameDiff, double lambda, DataType, long[]): new class
                // (added alongside this widening), following PoissonDistribution/GammaDistribution's
                // own (SameDiff, double..., DataType, long[]) shape above. Only the no-operand
                // (shared scalar lambda) native form is used -- see the class javadoc for why the
                // one-operand (x) form is a materially different, out-of-scope per-element contract.
                return new ExponentialDistribution(sd, 1.0, c.dtype, shape2d).outputVariable();
            case 14:
                // ExponentialDistributionInv: same shape as case 13, new class (added alongside
                // this widening).
                return new ExponentialDistributionInv(sd, 1.0, c.dtype, shape2d).outputVariable();
            case 15:
                return new PoissonDistribution(sd, 3.0, c.dtype, shape2d).outputVariable();
            case 16:
                return new GammaDistribution(sd, 2.0, 1.0, c.dtype, shape2d).outputVariable();
            default:
                throw new AssertionError(c + ": " + opClass + " is a resolved RANDOM-family class "
                        + "with no operand recipe in buildRandomLegacyGraph -- VERIFY its constructor "
                        + "and extend this switch, do not guess a cast");
        }
    }

    /**
     * Non-negative per-element weights summing to 1 across {@code ROWS*COLS} elements, for
     * {@code Choice}'s probabilities operand (see {@link #buildRandomLegacyGraph} case 5's
     * comment for why this is a raw weight vector, not a pre-cumulated CDF).
     */
    private static INDArray categoricalWeightsOperand(DataType dtype) {
        int n = ROWS * COLS;
        double[] raw = new double[n];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            raw[i] = 1.0 + (i % 5);
            sum += raw[i];
        }
        double[] normalized = new double[n];
        for (int i = 0; i < n; i++) normalized[i] = raw[i] / sum;
        return Nd4j.createFromArray(normalized).reshape(ROWS, COLS).castTo(dtype);
    }

    /**
     * Independent per-element probabilities in [0.05, 0.95], for {@code BinomialDistributionEx}'s
     * probabilities operand (one trial-success probability per output element, not a CDF).
     */
    private static INDArray boundedProbabilityOperand(DataType dtype) {
        int n = ROWS * COLS;
        double[] values = new double[n];
        for (int i = 0; i < n; i++) {
            values[i] = 0.05 + 0.9 * ((i * 17 + 3) % 97) / 97.0;
        }
        return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(dtype);
    }

    /**
     * The one value every extra {@code double} constructor parameter takes unless a class is listed
     * in {@link #LEGACY_DOUBLE_OVERRIDES}; the same {@code 2.5} the {@code SCALAR}/{@code
     * SCALAR_BOOL} recipe in {@link #buildLegacyGraph} uses for its floating-point scalar. It is
     * deliberately neither {@code 0} (which collapses {@code NormP}'s {@code pow(sum, 1/p)} to
     * {@code inf} and {@code Stabilize}'s {@code d1*k} band test to the identity) nor {@code 1}/
     * {@code 2} (which coincide with {@code Norm1}/{@code Norm2} and with a plain multiply).
     */
    private static final double LEGACY_DOUBLE_DEFAULT = 2.5;

    /**
     * Every resolved legacy class whose constructor {@link #instantiateGeneric} can select with an
     * extra {@code double}, for which {@link #LEGACY_DOUBLE_DEFAULT} was checked against the class
     * itself to be valid AND non-degenerate (enumerated from {@code LegacyOpMapper}'s per-family
     * resolvers; the operand content is {@link KernelCatalogConstruction#operand}, which spans
     * +-1e6 and +-0.25 steps in [-5, 5]):
     * <ul>
     * <li>{@code NormP} (REDUCE_FLOAT 6) -- {@code p}: must be {@code > 0}; {@code 2.5} runs
     * {@code pow(|x|, 2.5)} then {@code pow(sum, 1/2.5)}, distinct from Norm1/Norm2.</li>
     * <li>{@code Axpy} (TRANSFORM_SAME 10 / PAIRWISE 17) -- {@code p} (alpha): any real non-zero;
     * {@code 0} would reduce {@code p*x + y} to {@code y}.</li>
     * <li>{@code Variance}/{@code StandardDeviation} (VARIANCE 0/1) -- {@code mean}: a stored-only
     * Java field, never read by the native kernel or {@code doDiff}; any finite value is valid.</li>
     * </ul>
     * {@code MatchCondition} (REDUCE_LONG 2) is deliberately absent: {@link #instantiateGeneric} selects its
     * {@code Condition} constructor (see {@link #legacyCondition}), so no double of it is ever filled.
     */
    private static final Set<Class<?>> LEGACY_DOUBLE_DEFAULT_VERIFIED = new HashSet<>();

    /**
     * Resolved legacy classes whose {@code double} parameters are NOT all valid at {@link
     * #LEGACY_DOUBLE_DEFAULT}: one value per extra {@code double} of the selected constructor, in
     * declaration order.
     * <ul>
     * <li>{@code SetRange(sd, v, inPlace, min, max)} (TRANSFORM_STRICT 25) -- needs {@code min <
     * max}; {@code 2.5, 2.5} clamps every element to a constant. {@code {0, 1}} is the class's own
     * no-argument convention ({@code SetRange(INDArray x)} calls {@code this(x, 0, 1)}) and the
     * operand has values below 0, inside [0, 1] and above 1.</li>
     * <li>{@code Stabilize(sd, v, inPlace, realMin, cutOff, k)} (TRANSFORM_STRICT 19) -- the native
     * op reads only {@code k} (extraArgs {@code {k}}); {@code realMin}/{@code cutOff} are
     * Java-only fields whose own defaults are {@code Float.MIN_NORMAL} and its natural log, which
     * are kept; {@code k = 2.5} puts {@code |d1*k|} past the 3.79 band edge for {@code |x| > 1.52},
     * so both the inside (identity) and clamped branches run ({@code k = 0} is the identity).</li>
     * <li>{@code BinaryRelativeError(sd, x, y, threshold)} (PAIRWISE 25) -- output is {@code sd_re(x, y) >
     * threshold}; {@code sd_re} lies in [0, 1] (libnd4j/include/math/templatemath.h), so {@code 0.5} splits the
     * operand pairs into both outputs where {@code 0} would only separate equal from unequal.</li>
     * <li>{@code BinaryMinimalRelativeError(sd, x, y, thresholdRelative, thresholdAbsolute)} (PAIRWISE 26) --
     * 1 where {@code sd_re > thresholdRelative} and {@code |x - y| >= thresholdAbsolute}: {@code {0.5, 1.0}}
     * exercises the relative gate and the absolute gate independently on this operand ({@code 0, 0} reduces
     * to the plain relative test).</li>
     * </ul>
     */
    private static final Map<Class<?>, double[]> LEGACY_DOUBLE_OVERRIDES = new HashMap<>();

    /**
     * Classes whose zero-extra-parameter constructor leaves the op's threshold(s) at a degenerate default
     * (0), and which also expose a constructor taking those thresholds: {@link #instantiateGeneric} picks the
     * parameterised constructor, whose values come from {@link #LEGACY_DOUBLE_OVERRIDES}.
     */
    private static final Set<Class<?>> LEGACY_PREFER_PARAMETER_CTOR = new HashSet<>();

    static {
        LEGACY_DOUBLE_DEFAULT_VERIFIED.add(NormP.class);
        LEGACY_DOUBLE_DEFAULT_VERIFIED.add(Axpy.class);
        LEGACY_DOUBLE_DEFAULT_VERIFIED.add(Variance.class);
        LEGACY_DOUBLE_DEFAULT_VERIFIED.add(StandardDeviation.class);
        LEGACY_DOUBLE_OVERRIDES.put(SetRange.class, new double[] {0.0, 1.0});
        LEGACY_DOUBLE_OVERRIDES.put(Stabilize.class,
                new double[] {Float.MIN_NORMAL, Math.log(Float.MIN_NORMAL), LEGACY_DOUBLE_DEFAULT});
        LEGACY_DOUBLE_OVERRIDES.put(BinaryRelativeError.class, new double[] {0.5});
        LEGACY_DOUBLE_OVERRIDES.put(BinaryMinimalRelativeError.class, new double[] {0.5, 1.0});
        LEGACY_PREFER_PARAMETER_CTOR.add(BinaryRelativeError.class);
        LEGACY_PREFER_PARAMETER_CTOR.add(BinaryMinimalRelativeError.class);
    }

    /**
     * The one {@link Condition} every {@code Condition} constructor parameter takes: {@code x > threshold}
     * ({@link Conditions#greaterThan}). {@link KernelCatalogConstruction#operand} is symmetric around 0 with
     * both signs, so any threshold in range splits it; {@code 1} also splits {@link #finiteOperand}
     * (values 0.25..2, about half above 1) and BOOL operands (0/1) need {@code 0.5}. The condition is generic
     * on purpose: MatchCondition, CompareAndSet, CompareAndReplace, MatchConditionTransform, FirstIndex and
     * LastIndex all read it as "which elements are selected", whatever they then do with the selection.
     */
    private static Condition legacyCondition(DataType dtype) {
        return Conditions.greaterThan(dtype == DataType.BOOL ? 0.5 : 1.0);
    }

    /** The one {@link Number} every {@code Number} constructor parameter takes: the SCALAR recipe's value. */
    private static Number legacyNumber(DataType dtype) {
        return dtype.isFPType() ? (Number) 2.5 : (Number) 2;
    }

    /**
     * The value for the {@code index}-th (0-based) extra {@code double} parameter of {@code opClass}'s
     * selected constructor, which has {@code doubleCount} of them. Throws for any class outside
     * {@link #LEGACY_DOUBLE_DEFAULT_VERIFIED} / {@link #LEGACY_DOUBLE_OVERRIDES}: a new resolvable
     * class with a {@code double} must be reviewed and added, never silently defaulted.
     */
    private static double legacyDoubleValue(Class<?> opClass, int index, int doubleCount) {
        double[] override = LEGACY_DOUBLE_OVERRIDES.get(opClass);
        if (override != null) {
            if (override.length != doubleCount) {
                throw new AssertionError(opClass + ": LEGACY_DOUBLE_OVERRIDES has " + override.length
                        + " value(s) but the selected constructor has " + doubleCount
                        + " extra double parameter(s) -- VERIFY the constructor and update the override");
            }
            return override[index];
        }
        if (LEGACY_DOUBLE_DEFAULT_VERIFIED.contains(opClass)) {
            return LEGACY_DOUBLE_DEFAULT;
        }
        throw new AssertionError(opClass + ": selected constructor has " + doubleCount
                + " extra double parameter(s) but the class is in neither LEGACY_DOUBLE_DEFAULT_VERIFIED"
                + " nor LEGACY_DOUBLE_OVERRIDES -- read the class, decide each parameter's valid"
                + " non-degenerate value, and add it; do not default it");
    }

    /** How many parameters of {@code type} {@code ctor} declares after {@code (SameDiff, SDVariable x vars)}. */
    private static int countParameters(Constructor<?> ctor, int varCount, Class<?> type) {
        Class<?>[] p = ctor.getParameterTypes();
        int count = 0;
        for (int i = 1 + varCount; i < p.length; i++) {
            if (p[i] == type) count++;
        }
        return count;
    }

    /**
     * Whether {@code candidate} should replace {@code incumbent} as the constructor {@link
     * #instantiateGeneric} uses, in this order of precedence (a deterministic total order -- {@code
     * Class#getConstructors} has none, so "first iterated wins" depended on the JVM):
     * <ol>
     * <li>takes a {@link Condition}: the constructor that carries the op's selection semantics over a
     * comparand-only one (MatchCondition's {@code (sd, x, double compare)} family never set a mode);</li>
     * <li>for an axis-reduction variant, takes the dimensions ({@code long[]});</li>
     * <li>for a class in {@link #LEGACY_PREFER_PARAMETER_CTOR}, more {@code double} parameters;</li>
     * <li>fewer extra parameters;</li>
     * <li>the signature string, as the final tie-break.</li>
     * </ol>
     */
    private static boolean preferredConstructor(Constructor<?> candidate, Constructor<?> incumbent, Class<?> opClass,
                                                int varCount, boolean axisReduce) {
        int byCondition = Integer.compare(countParameters(candidate, varCount, Condition.class),
                countParameters(incumbent, varCount, Condition.class));
        if (byCondition != 0) return byCondition > 0;
        if (axisReduce) {
            int byAxes = Integer.compare(countParameters(candidate, varCount, long[].class),
                    countParameters(incumbent, varCount, long[].class));
            if (byAxes != 0) return byAxes > 0;
        }
        if (LEGACY_PREFER_PARAMETER_CTOR.contains(opClass)) {
            int byDoubles = Integer.compare(countParameters(candidate, varCount, double.class),
                    countParameters(incumbent, varCount, double.class));
            if (byDoubles != 0) return byDoubles > 0;
        }
        int byExtra = Integer.compare(candidate.getParameterCount(), incumbent.getParameterCount());
        if (byExtra != 0) return byExtra < 0;
        return candidate.toGenericString().compareTo(incumbent.toGenericString()) < 0;
    }

    /**
     * Reflectively picks the resolved class's own constructor whose leading parameters are exactly
     * {@code (SameDiff, SDVariable...vars)} and whose every remaining parameter is a type this
     * harness can safely default ({@code long[]} -- a dimensions/axes array, filled {@code {1}} for
     * a broadcast-shaped call matching this harness's own {@code [1, COLS]} operand convention,
     * else {@code {}} for the common "reduce over every axis" convention; {@code boolean} ->
     * {@code false}; {@code double} -> {@link #legacyDoubleValue}: {@link #LEGACY_DOUBLE_DEFAULT}
     * or a per-class override, an {@link AssertionError} for an unreviewed class; {@link Number} ->
     * {@link #legacyNumber}; {@link Condition} -> {@link #legacyCondition}). {@code axisReduce} fills a
     * {@code long[]} with {@code {1}} too (reduce along axis 1, see {@link LegacyVariant#EDGE_ROWS}).
     * The constructor is chosen by {@link #preferredConstructor}: Condition-carrying, then (axis
     * variants) dimension-carrying, then the FEWEST defaulted extras. Returns {@code null} (never throws) when
     * no constructor matches this shape, so the caller can retry at a different arity or report a
     * named gap instead of guessing.
     */
    private static DifferentialFunction instantiateGeneric(Class<?> opClass, SameDiff sd, SDVariable[] vars,
                                                             DataType dtype, boolean broadcastLike,
                                                             boolean axisReduce) {
        Constructor<?> best = null;
        for (Constructor<?> ctor : opClass.getConstructors()) {
            Class<?>[] p = ctor.getParameterTypes();
            if (p.length < 1 + vars.length || p[0] != SameDiff.class) continue;
            boolean varsMatch = true;
            for (int i = 0; i < vars.length; i++) {
                if (p[1 + i] != SDVariable.class) { varsMatch = false; break; }
            }
            if (!varsMatch) continue;
            boolean fillable = true;
            for (int i = 1 + vars.length; i < p.length; i++) {
                Class<?> t = p[i];
                if (t != long[].class && t != boolean.class && t != double.class && t != Number.class
                        && t != Condition.class) {
                    fillable = false;
                    break;
                }
            }
            if (!fillable) continue;
            if (best == null || preferredConstructor(ctor, best, opClass, vars.length, axisReduce)) {
                best = ctor;
            }
        }
        if (best == null) return null;
        Class<?>[] p = best.getParameterTypes();
        Object[] args = new Object[p.length];
        args[0] = sd;
        for (int i = 0; i < vars.length; i++) args[1 + i] = vars[i];
        int doubleCount = countParameters(best, vars.length, double.class);
        int doubleIndex = 0;
        for (int i = 1 + vars.length; i < p.length; i++) {
            Class<?> t = p[i];
            if (t == long[].class) args[i] = (broadcastLike || axisReduce) ? new long[] {1} : new long[0];
            else if (t == boolean.class) args[i] = Boolean.FALSE;
            else if (t == Condition.class) args[i] = legacyCondition(dtype);
            else if (t == Number.class) args[i] = legacyNumber(dtype);
            else args[i] = legacyDoubleValue(opClass, doubleIndex++, doubleCount);
        }
        try {
            return (DifferentialFunction) best.newInstance(args);
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(opClass + " constructor " + best + " threw on instantiation", e);
        }
    }

    /**
     * Lane-execution proof without a replay-pointer-stability loop (that stays in
     * {@code KernelSpecLaneRowParityTest#runEmitCase}): a warmup call that compiles and seals the
     * plan, the lane pin, then {@link DspPlanCompilation#executeUntilLaneExecuted} until every
     * segment's lane really executed post-freeze (EMIT) or one post-pin call plus
     * {@link LaneUnderTest#assertSuppliedNative} (SUPPLY). One call can never prove execution: the
     * lane's first call only warms up. A native-DSP-off
     * reference run against a lane-forced run, compared through the SAME oracle-comparison policy
     * {@code KernelCatalogComparison} uses for every other catalog case, via a minimal synthetic
     * {@link KernelCatalogConstruction.BuildRow}/{@link KernelCatalogConstruction.CatalogRow} this
     * identity has no real KernelSpec row to supply ({@code category=""} so
     * {@code assertOutputMatches} never routes it through the MATMUL/CONVOLUTION contraction bound,
     * correct for every plain SCALAR/PAIRWISE/TRANSFORM/REDUCE legacy op).
     */
    private static List<Integer> runLegacyEmitCase(LegacyCase c, Class<?> opClass) {
        final List<Integer> registerPressureCuts = new ArrayList<>();
        for (LegacyVariant variant : legacyVariants(c)) {
            registerPressureCuts.add(runLegacyEmitVariant(c, opClass, variant));
        }
        return registerPressureCuts;
    }

    /**
     * One {@link LegacyVariant} of {@link #runLegacyEmitCase}: its own reference run, lane run and comparison. Returns
     * the op's registerPressureCuts in the lane's emitted run
     * ({@link KernelSpecLaneRowParityTest#laneRegisterPressureCuts}); null for a SUPPLY cell.
     */
    private static Integer runLegacyEmitVariant(LegacyCase c, Class<?> opClass, LegacyVariant variant) {
        Integer registerPressureCuts = null;
        final boolean previousPrimitiveHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(false);
        try {
        final boolean previousDspRef = InferenceSession.isDynamicShapePlanEnabled();
        INDArray expected;
        String resolvedOpName;
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            SDVariable out = buildLegacyGraph(reference, c, opClass, variant);
            resolvedOpName = reference.getVariableOutputOp(out.name()).opName();
            expected = reference.output(Collections.emptyMap(), out.name()).get(out.name()).dup();
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDspRef);
        }

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        DspDiagnostics.Scope diagScope = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            DspDiagnostics.clear();
            diagScope = KernelSpecLaneRowParityTest.openDiagnosticsScope(c.lane);
            Runnable restoreLaneEnvironment = c.lane.applyEnvironment();
            LaneUnderTest.LanePin pin = null;
            try {
                SDVariable out = buildLegacyGraph(sd, c, opClass, variant);
                sd.setGraphExecutionMode(c.lane.mode);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                String context = variant == LegacyVariant.BASE ? c.toString() : c + "/" + variant;
                // Every call draws from the same RNG state the reference run used, so RANDOM-family
                // cases stay bit-comparable across the warmup, pin and settle calls below.
                Runnable resetRng = () -> Nd4j.getRandom().setSeed(RANDOM_FAMILY_SEED);
                Supplier<INDArray> call = () -> sd.output(Collections.emptyMap(), out.name()).get(out.name());
                // The lane is pinned before call 1 (LaneUnderTest#pinBeforeFirstCompile), so no other
                // backend's admission or emission probe runs on, or decides, this identity. Call 1 compiles
                // the plan and seals it; the lane artifact is compiled but its execution is deferred, and
                // frozenExecCount() only advances on a call that starts frozen. selectForPlan after it is
                // the decline proof; then settle until the lane really executed.
                pin = c.lane.pinBeforeFirstCompile(sd, context);
                resetRng.run();
                try {
                    call.get();
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, "legacy/" + c.family + "/" + c.opNum, context);
                }
                List<String> declines = c.lane.selectForPlan(sd.dsp(), context);
                assertTrue(declines.isEmpty(), context + ": registry said this identity is reachable "
                        + "but the lane declined: " + declines);
                INDArray actual;
                if ("SUPPLY".equals(c.nativeVerdict)) {
                    // SUPPLY: the math runs through a native slot region inside this lane's plan, so
                    // no segment reports the lane's own compiled body; mirror runSupplyCase.
                    resetRng.run();
                    actual = call.get();
                    c.lane.assertSuppliedNative(sd.dsp(), resolvedOpName, context);
                } else {
                    actual = DspPlanCompilation.executeUntilLaneExecuted(sd.dsp(), resetRng, call, context);
                    c.lane.assertEmittedInLane(sd.dsp(), resolvedOpName, DspDiagnostics.getJsonReport(), context);
                    registerPressureCuts =
                            KernelSpecLaneRowParityTest.laneRegisterPressureCuts(sd, c.lane, resolvedOpName);
                }
                List<INDArray> legacyInputsList = new ArrayList<>();
                for (int idx = 0; ; idx++) {
                    SDVariable inVar = sd.getVariable("in" + idx);
                    if (inVar == null || inVar.getArr() == null) break;
                    legacyInputsList.add(inVar.getArr());
                }
                INDArray[] legacyInputs = legacyInputsList.toArray(new INDArray[0]);
                List<IArgRow> syntheticIArgs = variant.axisReduce
                        ? Collections.singletonList(new IArgRow(0, "axis", 0, 1L))
                        : Collections.emptyList();
                // The identity's own registered row, when the census names one: the comparison reads
                // that row's declared facts (fmaSum=, CONTRACT_ROW_ULP) on lanes whose policy asks.
                String buildRowName = c.rowName != null ? c.rowName : "legacy/" + c.family + "/" + c.opNum;
                BuildRow syntheticBuild = new BuildRow(buildRowName, resolvedOpName,
                        "LEGACY", "", legacyInputs.length, 0, "GENERIC", false, 0, "");
                CatalogRow row = new CatalogRow(c.lane, c.dtype, syntheticBuild, Collections.emptyList(),
                        syntheticIArgs, Collections.emptyList(), null, Collections.emptyList(), null,
                        SampleArgs.NONE);
                KernelCatalogComparison.assertOutputMatches(row, context, legacyInputs, expected, actual, 0);
            } finally {
                if (pin != null) pin.close();
                restoreLaneEnvironment.run();
            }
        } finally {
            if (diagScope != null) diagScope.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousPrimitiveHelpers);
        }
        return registerPressureCuts;
    }
}
