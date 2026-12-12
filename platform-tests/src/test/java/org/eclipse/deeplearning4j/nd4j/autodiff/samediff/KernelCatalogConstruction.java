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

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.DefaultOpExecutioner;
import org.nd4j.linalg.api.ops.impl.transforms.custom.GGMLDequantize;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.function.IntPredicate;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ONE shared catalog-row construction recipe, extracted from {@link KernelSpecLaneRowParityTest}
 * (moved, not copied -- that class now calls through here via a static-import-on-demand) so
 * {@link org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationCatalogParityTest} can build the
 * SAME eager {@code DynamicCustomOp} per (row, dtype) case, instead of maintaining its own
 * narrower, plain-[3,4]-tensor construction that excluded almost every row.
 *
 * <p>Covers: parsing every {@code COVERAGE_BUILD*} report section
 * ({@code Nd4j.getNativeOps().kernelSpecCatalogReport()}, {@code KernelLaneCoverage.cpp}) into the
 * {@link BuildRow}/{@link ScalarRow}/{@link IArgRow}/{@link LiteralIntRow}/{@link IndexMovementRow}/
 * {@link AlignmentRow}/{@link MatmulRow}/{@link SampleArgs} data model, and building the per-(row,
 * dtype) eager sample inputs/tArgs/iArgs/bArgs/sArgs those rows declare ({@link #operandFor}/
 * {@link #sampleInputsFor}/{@link #tArgDefaultsFor}/{@link #iArgValuesFor}/{@link #buildEagerOp}).
 */
public final class KernelCatalogConstruction {
    private KernelCatalogConstruction() {}

    // ── Report parsing ──────────────────────────────────────────────────────────

    // "cell=in:<i>"/"cell=out:<i>" (KernelLaneCoverage.cpp's formatKernelBuildCoverageReport,
    // kernelCoverageDtypeCell/NativeTypePolicy.h): the one operand this row's own native admission
    // probe sweeps the harness's dtype across -- group 8 "in"|"out", group 9 the operand index.
    // Always emitted (kernelCoverageDtypeCell never declines a row), so it is required here, not an
    // optional trailing token the way the NEEDS_BUILDER reason (group 10) still is.
    private static final Pattern COVERAGE_BUILD_ROW = Pattern.compile(
            "^COVERAGE_BUILD (\\S+) (\\S+) (\\S+) (\\S+) (\\d+) (\\d+) (GENERIC|NEEDS_BUILDER) cell=(in|out):(-?\\d+)(?: (.*))?$",
            Pattern.MULTILINE);
    private static final Pattern COVERAGE_BUILD_SCALAR_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SCALAR (\\S+) (\\d+) (\\S+) (-?\\d+) (\\S+) (true|false) (true|false)$",
            Pattern.MULTILINE);
    // <row> <k> <inputIndex> <default|none>: the row's k-th scalar-bound input (clipbyvalue's
    // bounds, axpy's alpha) -- an operand a call may leave out, then read from tArg k, else from
    // the row's default. It is an input, not a ScalarParamSpec, so no COVERAGE_BUILD_SCALAR line
    // states it.
    private static final Pattern COVERAGE_BUILD_SCALAR_BOUND_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SCALAR_BOUND (\\S+) (\\d+) (\\d+) (\\S+)$", Pattern.MULTILINE);
    // task #176: IArg/LiteralInt counterparts to COVERAGE_BUILD_SCALAR_ROW above, emitted by
    // formatKernelBuildCoverageReport()'s own updated doc (KernelLaneCoverage.h). The literal-int
    // line's tail is variable-length (shapeRank/valueCount name their own following token counts,
    // since LiteralIntInputSpec carries two independently-sized vectors), so it is captured as one
    // trailing group and tokenized by parseBuildLiteralInts() instead of being matched positionally.
    private static final Pattern COVERAGE_BUILD_IARG_ROW = Pattern.compile(
            "^COVERAGE_BUILD_IARG (\\S+) (\\d+) (\\S+) (-?\\d+) (-?\\d+)$", Pattern.MULTILINE);
    // One line per census cell admitted under a call form other than the row's default
    // (KernelLaneCoverage.cpp's callFormsOf): <engine> <row> <dtype> <form> then <iArgIndex>=<value>...
    private static final Pattern COVERAGE_CALL_FORM_ROW = Pattern.compile(
            "^COVERAGE_CALL_FORM (\\S+) (\\S+) (\\S+) (\\S+)((?: -?\\d+=-?\\d+)*)$", Pattern.MULTILINE);
    // ADR-0194: the same line for a cell of a row's alternative extent set, under the set's census row token
    // "<row>@alt<i>" (KernelLaneCoverage.cpp appendExtentSetCellLines).
    private static final Pattern COVERAGE_EXTENT_CALL_FORM_ROW = Pattern.compile(
            "^COVERAGE_EXTENT_CALL_FORM (\\S+) (\\S+) (\\S+) (\\S+)((?: -?\\d+=-?\\d+)*)$", Pattern.MULTILINE);
    // ADR-0141 (2026-11-27): the DArgs of a call form that passes its own, after its COVERAGE_CALL_FORM /
    // COVERAGE_EXTENT_CALL_FORM line (KernelLaneCoverage.cpp's callFormLine): <engine> <row> <dtype> then one dtype code
    // per DArg. A free-dArg output cell (norm's z, argmax's index type) requests its target through D_ARG(0).
    private static final Pattern COVERAGE_CALL_FORM_DARGS_ROW = Pattern.compile(
            "^COVERAGE_(?:EXTENT_)?CALL_FORM_DARGS (\\S+) (\\S+) (\\S+)((?: \\S+)+)$", Pattern.MULTILINE);
    // ADR-0194: an alternative extent set's operand shapes, <row>@alt<i> <operandIndex> <rank> <dims...>; every other
    // sample argument of the set is its row's own.
    private static final Pattern COVERAGE_EXTENT_SAMPLE_SHAPE_ROW = Pattern.compile(
            "^COVERAGE_EXTENT_SAMPLE_SHAPE (\\S+) (\\d+) (\\d+)((?: -?\\d+)*)$", Pattern.MULTILINE);
    // ADR-0141: a RowGraph alternative's complete declared call beside its COVERAGE_EXTENT_SAMPLE_SHAPE lines, under its
    // census row token "<row>@graph...": its operand count, its tArgs (the native probe slot's own; 0 is none) and its
    // own literal integer operands (COVERAGE_BUILD_LITERAL_INT's grammar), which replace its row's.
    private static final Pattern COVERAGE_EXTENT_SAMPLE_ARITY_ROW = Pattern.compile(
            "^COVERAGE_EXTENT_SAMPLE_ARITY (\\S+) (\\d+)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_EXTENT_SAMPLE_TARGS_ROW = Pattern.compile(
            "^COVERAGE_EXTENT_SAMPLE_TARGS (\\S+) (\\d+)((?: \\S+)*)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_EXTENT_SAMPLE_BARGS_ROW = Pattern.compile(
            "^COVERAGE_EXTENT_SAMPLE_BARGS (\\S+) (\\d+)((?: [01])*)$", Pattern.MULTILINE);
    // ADR-0141: a RowGraph alternative whose declared call passes no iArgs (concat_bp's axis-tensor form), so its
    // row's COVERAGE_BUILD_IARG defaults are not part of the call.
    private static final Pattern COVERAGE_EXTENT_SAMPLE_NO_IARGS_ROW = Pattern.compile(
            "^COVERAGE_EXTENT_SAMPLE_NO_IARGS (\\S+)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_EXTENT_SAMPLE_LITERAL_INT_ROW = Pattern.compile(
            "^COVERAGE_EXTENT_SAMPLE_LITERAL_INT (\\S+) (\\d+) (\\d+) (\\S+) (.*)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_BUILD_LITERAL_INT_ROW = Pattern.compile(
            "^COVERAGE_BUILD_LITERAL_INT (\\S+) (\\d+) (\\d+) (\\S+) (.*)$", Pattern.MULTILINE);
    // The gather/scatter family's row-level addressing convention (KernelSpec.h's IndexMovement),
    // emitted once per row with sourceCoordKind==INDIRECT by formatKernelBuildCoverageReport(). This
    // is the single source of truth for which operand is the index/data/updates/shape slot -- the
    // harness must build the index operand as an integer, in-range tensor from this, never guess it
    // from the op's name (op name "scatter_add" is not readable from the catalog at all; only the
    // row's own IndexMovement fields are).
    private static final Pattern COVERAGE_BUILD_INDEXMOVEMENT_ROW = Pattern.compile(
            "^COVERAGE_BUILD_INDEXMOVEMENT (\\S+) (\\S+) (\\S+) (-?\\d+) (-?\\d+) (-?\\d+) (-?\\d+) (-?\\d+) (-?\\d+)$",
            Pattern.MULTILINE);
    // One operand's broadcast/role convention relative to the row's own index space (KernelSpec.h's
    // KernelOperandAlignment), positional by inputIndex. CHANNEL (a rank-1 vector along the row's
    // channel axis, e.g. biasadd_bp's bias) and REDUCED_AXES (a reduction gradient operand, valid as
    // a one-element tensor regardless of which axes are actually reduced) are the two alignments this
    // harness derives shapes from; the rest fall back to the row's existing generic construction.
    private static final Pattern COVERAGE_BUILD_ALIGNMENT_ROW = Pattern.compile(
            "^COVERAGE_BUILD_ALIGNMENT (\\S+) (\\d+) (\\S+)$", Pattern.MULTILINE);
    // The row's own sample construction arguments (KernelSpec.h's sampleTArgs/sampleBArgs/
    // sampleInputShapes/sampleStringArgs), exactly as the native coverage probe applies them
    // (KernelLaneCoverage.cpp formatKernelBuildCoverageReport): a row that fixes its operand ranks
    // (win_part, convolution, einsum) or reads TArgs without scalar params (the updaters) is built
    // at its declared sample, never at the generic [ROWS, COLS].
    private static final Pattern COVERAGE_BUILD_SAMPLE_TARGS_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SAMPLE_TARGS (\\S+) (\\d+)((?: \\S+)*)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_BUILD_PROBE_TARGS_ROW = Pattern.compile(
            "^COVERAGE_BUILD_PROBE_TARGS (\\S+) (\\d+)((?: \\S+)*)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_BUILD_SAMPLE_BARGS_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SAMPLE_BARGS (\\S+) (\\d+)((?: [01])*)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_BUILD_SAMPLE_SHAPE_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SAMPLE_SHAPE (\\S+) (\\d+) (\\d+)((?: -?\\d+)*)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_BUILD_SAMPLE_STRING_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SAMPLE_STRING (\\S+) (\\d+) (.*)$", Pattern.MULTILINE);
    private static final Pattern COVERAGE_BUILD_SAMPLE_CONSTANT_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SAMPLE_CONSTANT (\\S+) (\\d+)$", Pattern.MULTILINE);
    // <row> <sweptDtype> <operandIndex> <dtype>: the type the native coverage probe gives an
    // operand that does not take the swept dtype (kernelCoverageProbeInputTypes).
    private static final Pattern COVERAGE_BUILD_SAMPLE_DTYPE_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SAMPLE_DTYPE (\\S+) (\\S+) (\\d+) (\\S+)$", Pattern.MULTILINE);
    // <row> <sweptDtype> <operandIndex> <phase> <count> <values...>: the edge values the row declares for
    // that operand (KernelSpec::operandEdges), resolved natively at the operand's storage type; each value
    // is hexfloat, NaN, Infinity or -Infinity.
    private static final Pattern COVERAGE_BUILD_SAMPLE_EDGES_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SAMPLE_EDGES (\\S+) (\\S+) (\\d+) (\\d+) (\\d+)((?: \\S+)*)$", Pattern.MULTILINE);
    // <row> <operand> <of> <period> <phase> <offset> <wholeSlices>: one declared equal part of the row's sample
    // operands (KernelSpec::sampleOperandRelations), applied after every other fill ({@link #relatedOperand}).
    private static final Pattern COVERAGE_BUILD_SAMPLE_RELATION_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SAMPLE_RELATION (\\S+) (\\d+) (\\d+) (\\d+) (\\d+) (\\S+) ([01])$", Pattern.MULTILINE);
    // <row> <operandIndex> <count> <values...>: the runtime sample values the row declares for that operand
    // (KernelSpec::sampleInputValues), in declaration order; each value is hexfloat, NaN, Infinity or -Infinity.
    private static final Pattern COVERAGE_BUILD_SAMPLE_VALUES_ROW = Pattern.compile(
            "^COVERAGE_BUILD_SAMPLE_VALUES (\\S+) (\\d+) (\\d+)((?: \\S+)*)$", Pattern.MULTILINE);
    // <row> <linalgOpKindName>: the LINALG op a LINEAR_SOLVE row states (KernelSpec::linalgOp, LinalgOpKind.h).
    private static final Pattern COVERAGE_BUILD_LINALG_ROW = Pattern.compile(
            "^COVERAGE_BUILD_LINALG (\\S+) (\\S+)$", Pattern.MULTILINE);
    // MATMUL-category rows only (KernelSpec.h's MatmulArgSpec): which operand (if any) is the
    // declared bias -- shaped [1, N] -- versus a second full GEMM operand -- shaped [K, N], e.g.
    // fused_gemm_swiglu's wUp, which the row's own matmulArgs leaves with no bias input at all
    // (biasInput==-1) -- and how many of operand 0's leading dims are its own "row" dims
    // (leftRowDims>0 flattens the rest into K; fused_attention_projection's attention output needs
    // rank >= leftRowDims+1), and whether the row is a backward pair (matmul_bp: operands
    // (x, y, eps), outputs the two gradient GEMMs).
    private static final Pattern COVERAGE_BUILD_MATMUL_ROW = Pattern.compile(
            "^COVERAGE_BUILD_MATMUL (\\S+) (-?\\d+) (-?\\d+) ([01])$", Pattern.MULTILINE);

    public static final class BuildRow {
        public final String row;
        public final String opName;
        public final String identityKind;
        public final String category;
        public final int numInputs;
        public final int scalarCount;
        public final String verdict; // GENERIC | NEEDS_BUILDER
        /** True when the row's dtype cell (kernelCoverageDtypeCell) is the output, not an input. */
        public final boolean cellIsOutput;
        /** The cell's own input/output index -- always 0 when {@link #cellIsOutput}. */
        public final int cellIndex;
        public final String reason;

        BuildRow(String row, String opName, String identityKind, String category, int numInputs,
                 int scalarCount, String verdict, boolean cellIsOutput, int cellIndex, String reason) {
            this.row = row;
            this.opName = opName;
            this.identityKind = identityKind;
            this.category = category;
            this.numInputs = numInputs;
            this.scalarCount = scalarCount;
            this.verdict = verdict;
            this.cellIsOutput = cellIsOutput;
            this.cellIndex = cellIndex;
            this.reason = reason;
        }
    }

    public static final class ScalarRow {
        public final int index;
        public final String name;
        public final double defaultValue;
        /** The tArg ordinal the scalar is read from (COVERAGE_BUILD_SCALAR's fourth field), where the native sample's
         *  slot places its default (buildKernelCoverageProbeSlot). */
        public final int tArgIndex;

        ScalarRow(int index, String name, double defaultValue) {
            this(index, name, index, defaultValue);
        }

        ScalarRow(int index, String name, int tArgIndex, double defaultValue) {
            this.index = index;
            this.name = name;
            this.defaultValue = defaultValue;
            this.tArgIndex = tArgIndex;
        }
    }

    /** One COVERAGE_BUILD_SCALAR_BOUND line: the row's {@code ordinal}-th scalar-bound input, an
     *  operand a call may leave out. It is then read from tArg {@code ordinal}, else from
     *  {@code defaultValue} ({@code null} when the row declares no default). */
    public static final class ScalarBoundRow {
        public final int ordinal;
        public final int inputIndex;
        public final Double defaultValue;

        ScalarBoundRow(int ordinal, int inputIndex, Double defaultValue) {
            this.ordinal = ordinal;
            this.inputIndex = inputIndex;
            this.defaultValue = defaultValue;
        }
    }

    /** IArg-side counterpart to {@link ScalarRow} -- one COVERAGE_BUILD_IARG line, in row order. */
    public static final class IArgRow {
        public final int index;
        public final String name;
        public final int iArgIndex;
        public final long defaultValue;

        IArgRow(int index, String name, int iArgIndex, long defaultValue) {
            this.index = index;
            this.name = name;
            this.iArgIndex = iArgIndex;
            this.defaultValue = defaultValue;
        }
    }

    /** One row's gather/scatter addressing convention -- one COVERAGE_BUILD_INDEXMOVEMENT line.
     *  {@code -1} on any operand field means that operand does not exist for this row (scatter_nd's
     *  {@code dataOperand}, a non-scatter row's {@code updatesOperand}/{@code shapeOperand}). */
    public static final class IndexMovementRow {
        public final String direction; // GATHER | SCATTER
        public final String monoid;
        public final int indexOperand;
        public final int dataOperand;
        public final int shapeOperand;
        public final int updatesOperand;
        public final int axis;
        public final int indexDepth; // > 0: a full-coordinate-tuple (gather_nd/scatter_nd family) index row

        IndexMovementRow(String direction, String monoid, int indexOperand, int dataOperand, int shapeOperand,
                          int updatesOperand, int axis, int indexDepth) {
            this.direction = direction;
            this.monoid = monoid;
            this.indexOperand = indexOperand;
            this.dataOperand = dataOperand;
            this.shapeOperand = shapeOperand;
            this.updatesOperand = updatesOperand;
            this.axis = axis;
            this.indexDepth = indexDepth;
        }
    }

    /** One operand's {@code KernelOperandAlignment} -- one COVERAGE_BUILD_ALIGNMENT line, positional
     *  by {@code inputIndex}. */
    public static final class AlignmentRow {
        public final int inputIndex;
        public final String alignment;

        AlignmentRow(int inputIndex, String alignment) {
            this.inputIndex = inputIndex;
            this.alignment = alignment;
        }
    }

    /** A MATMUL-category row's bias/left-row-dims convention -- one COVERAGE_BUILD_MATMUL line.
     *  {@code biasInput == -1}: no declared bias operand (every operand beyond the first two GEMM
     *  operands is itself a full {@code [K, N]} GEMM operand, e.g. fused_gemm_swiglu's wUp).
     *  {@code leftRowDims == 0}: operand 0 is the plain 2-D {@code [M, K]} convention.
     *  {@code expansion} and {@code rmsNormContractions} are the row's own CONTRACT_ROW
     *  {@code matmul=} and {@code rmsNormContractions=} fields: what the contraction expands to
     *  (GEMM, RMS_NORM_LINEAR, FUSED_GEMM_SWIGLU) and whether an RMS norm feeds it.
     *  {@code backwardPair}: the row's matmulBackwardPair -- operands (x, y, eps), and output 0
     *  is the x gradient GEMM, not a product of operands 0 and 1.
     *  {@code operandLists}: the row's own CONTRACT_ROW {@code operandLists=} field
     *  ({@code MatmulArgSpec::operandLists}) -- operands are {@code [alpha, beta, A_0..A_{p-1},
     *  B_0..B_{p-1}]} (batched_gemm), not the plain two-GEMM-operand convention; {@code
     *  matmulOperandListPairs}'s Java counterpart is {@code (numInputs - 2) / 2} pairs.
     *  {@code composite}: the row's own CONTRACT_ROW {@code composite=} field -- the row is a
     *  RowGraph of row calls, so its outputs are not one product of operands 0 and 1. */
    public static final class MatmulRow {
        public final int biasInput;
        public final int leftRowDims;
        public final String expansion;
        public final int rmsNormContractions;
        public final boolean backwardPair;
        public final boolean operandLists;
        public final boolean composite;

        MatmulRow(int biasInput, int leftRowDims, String expansion, int rmsNormContractions, boolean backwardPair,
                  boolean operandLists, boolean composite) {
            this.biasInput = biasInput;
            this.leftRowDims = leftRowDims;
            this.expansion = expansion;
            this.rmsNormContractions = rmsNormContractions;
            this.backwardPair = backwardPair;
            this.operandLists = operandLists;
            this.composite = composite;
        }
    }

    /**
     * One row's own fixed-content literal integer-vector operand -- one COVERAGE_BUILD_LITERAL_INT
     * line. {@code shape} is empty for a flat 1-D vector of {@code values.length} elements (the
     * common case, e.g. split_v's sizes); otherwise it is the operand's own row-major shape (e.g.
     * pad's/mirror_pad's paddings, shaped (rank, 2)).
     */
    public static final class LiteralIntRow {
        public final int index;
        public final int operandIndex;
        public final DataType dtype;
        public final long[] shape;
        public final long[] values;

        LiteralIntRow(int index, int operandIndex, DataType dtype, long[] shape, long[] values) {
            this.index = index;
            this.operandIndex = operandIndex;
            this.dtype = dtype;
            this.shape = shape;
            this.values = values;
        }
    }

    /** A row's sample construction arguments -- the COVERAGE_BUILD_SAMPLE_* lines. Every field is
     *  empty when the row declares none (the generic sample applies). */
    public static final class SampleArgs {
        public static final SampleArgs NONE = new SampleArgs();
        public double[] tArgs = new double[0];
        /** A RowGraph alternative's complete tArgs (COVERAGE_EXTENT_SAMPLE_TARGS), replacing its row's scalar defaults
         *  and sampleTArgs ({@link #tArgDefaultsFor}); null for every other sample. */
        public double[] callTArgs;
        /** The native probe slot's whole tArg list (COVERAGE_BUILD_PROBE_TARGS): each tArg-read scalar's default at its
         *  tArgIndex, a gap between them 0.0, else the row's sampleTArgs; empty when the probe slot carries none. The
         *  call {@link #tArgDefaultsFor} builds when no {@link #callTArgs} replaces it. */
        public double[] probeTArgs = new double[0];
        /** A RowGraph alternative's operand count (COVERAGE_EXTENT_SAMPLE_ARITY, {@link #numInputsFor}); -1 for every
         *  other sample. */
        public int callNumInputs = -1;
        /** A RowGraph alternative whose declared call passes no iArgs (COVERAGE_EXTENT_SAMPLE_NO_IARGS,
         *  {@link #iArgValuesFor}); false for every other sample. */
        public boolean callWithoutIArgs;
        public boolean[] bArgs = new boolean[0];
        public final Map<Integer, long[]> shapes = new HashMap<>();
        public final List<String> strings = new ArrayList<>();
        /** Operands the live plan holds as graph constants (COVERAGE_BUILD_SAMPLE_CONSTANT). */
        public final Set<Integer> constants = new HashSet<>();
        /** Swept dtype -> operand index -> the type the native coverage probe gives that operand
         *  when it is not the swept dtype (COVERAGE_BUILD_SAMPLE_DTYPE). */
        public final Map<DataType, Map<Integer, DataType>> operandTypes = new HashMap<>();

        /** The type the catalog states for {@code operandIndex} under {@code swept}, or
         *  {@code null} when the operand takes the swept dtype (or is a literal, whose type is
         *  on its own COVERAGE_BUILD_LITERAL_INT line). */
        public DataType statedOperandType(DataType swept, int operandIndex) {
            Map<Integer, DataType> types = operandTypes.get(swept);
            return types == null ? null : types.get(operandIndex);
        }

        /** One operand's declared edges (COVERAGE_BUILD_SAMPLE_EDGES): element i of a sample holds
         *  {@code values[(i + phase + 7 * iteration) % values.length]}. */
        public static final class Edges {
            public final int phase;
            public final double[] values;

            Edges(int phase, double[] values) {
                this.phase = phase;
                this.values = values;
            }
        }

        /** Swept dtype -> operand index -> the edges the row declares there. */
        public final Map<DataType, Map<Integer, Edges>> edges = new HashMap<>();

        /** Operand index -> the runtime values the row declares for it (COVERAGE_BUILD_SAMPLE_VALUES), at the row's own
         *  declared shape for that operand. Carried into {@link #atShapes} for every operand whose shape is unchanged
         *  (e.g. modelopt scale tensors whose domain requires positive finite values across extent alternatives). */
        public final Map<Integer, double[]> values = new HashMap<>();

        /** The LINALG op the row states (COVERAGE_BUILD_LINALG: linalgOpKindName, e.g. INVERSE's {@code matrix_inverse}),
         *  or {@code null} for a row that states none. */
        public String linalgOp;

        /** One declared equal part of the sample's operands (COVERAGE_BUILD_SAMPLE_RELATION,
         *  KernelSpec::sampleOperandRelations): unit u of {@code operand} (an element, or with {@code wholeSlices} a
         *  slice along axis 0) with {@code u % period == phase} takes {@code of}'s value plus {@code offset}. */
        public static final class Relation {
            public final int operand;
            public final int of;
            public final int period;
            public final int phase;
            public final double offset;
            public final boolean wholeSlices;

            Relation(int operand, int of, int period, int phase, double offset, boolean wholeSlices) {
                this.operand = operand;
                this.of = of;
                this.period = period;
                this.phase = phase;
                this.offset = offset;
                this.wholeSlices = wholeSlices;
            }
        }

        /** The row's declared relations, in declared order ({@link #relatedOperand}). */
        public final List<Relation> relations = new ArrayList<>();

        /** This sample at {@code setShapes} (an alternative extent set's operand shapes, ADR-0194), every other
         *  argument kept: a set is its row's call at other extents. */
        public SampleArgs atShapes(Map<Integer, long[]> setShapes) {
            SampleArgs set = new SampleArgs();
            set.tArgs = tArgs;
            set.probeTArgs = probeTArgs;
            set.bArgs = bArgs;
            set.shapes.putAll(setShapes);
            set.strings.addAll(strings);
            set.constants.addAll(constants);
            set.operandTypes.putAll(operandTypes);
            set.edges.putAll(edges);
            for (Map.Entry<Integer, double[]> entry : values.entrySet()) {
                long[] targetShape = setShapes.get(entry.getKey());
                long[] baseShape = shapes.get(entry.getKey());
                if (targetShape != null && baseShape != null && Arrays.equals(targetShape, baseShape)) {
                    set.values.put(entry.getKey(), entry.getValue());
                }
            }
            set.linalgOp = linalgOp;
            set.relations.addAll(relations);
            return set;
        }

        /** The edges the row declares for {@code operandIndex} under {@code swept}, or {@code null}. */
        public Edges edgesFor(DataType swept, int operandIndex) {
            Map<Integer, Edges> operands = edges.get(swept);
            return operands == null ? null : operands.get(operandIndex);
        }
    }

    /**
     * The construction-relevant slice of one {@code (lane, row, dtype)} catalog case: everything
     * {@link #operandFor}/{@link #shapeFor}/{@link #numInputsFor}/{@link #iArgValuesFor}/
     * {@link #tArgDefaultsFor}/{@link #buildEagerOp} need, and nothing lane-admission-specific
     * (verdict/coverage stay on {@code KernelSpecLaneRowParityTest}'s own {@code Case}, which
     * extends this class so every existing {@code c.field} access keeps working unqualified).
     * {@code lane} may be {@code null} (e.g. {@link org.eclipse.deeplearning4j.nd4j.linalg.mixed.DelegationCatalogParityTest},
     * which has no lane concept): the one lane-conditioned branch in {@link #shapeFor} compares
     * against a specific {@link LaneUnderTest} constant, which a {@code null} lane simply never
     * equals.
     */
    public static class CatalogRow {
        public final LaneUnderTest lane;
        public final DataType dtype;
        public final BuildRow build;
        public final List<ScalarRow> scalars;
        public final List<IArgRow> iArgs;
        public final List<LiteralIntRow> literalInts;
        public final IndexMovementRow indexMovement;
        public final List<AlignmentRow> alignments;
        public final MatmulRow matmul;
        public final SampleArgs sample;
        /** The DArgs the cell's call passes ({@link #dArgsForCell}: a free-dArg output cell's D_ARG(0)), added to the op
         *  after every other argument; null for a call that passes none of its own. */
        public DataType[] callDArgs;

        public CatalogRow(LaneUnderTest lane, DataType dtype, BuildRow build, List<ScalarRow> scalars,
                           List<IArgRow> iArgs, List<LiteralIntRow> literalInts, IndexMovementRow indexMovement,
                           List<AlignmentRow> alignments, MatmulRow matmul, SampleArgs sample) {
            this.lane = lane;
            this.dtype = dtype;
            this.build = build;
            this.scalars = scalars;
            this.iArgs = iArgs;
            this.literalInts = literalInts;
            this.indexMovement = indexMovement;
            this.alignments = alignments;
            this.matmul = matmul;
            this.sample = sample;
        }
    }

    /**
     * The {@link DataType} a coverage-report dtype code names, or null for a code outside the
     * vocabulary. The vocabulary is KernelLaneCoverage.cpp's {@code nativeCoverageDtypes()} short
     * codes the report exports a literal or sampled operand's type with: every
     * {@code kernelDTypeBitNames()} entry, the FP8 storage types {@code F8} (E4M3) and
     * {@code F8_E5M2} among them (KDT_F8, KDT_F8_E5M2).
     */
    public static DataType dtypeFromCode(String code) {
        switch (code) {
            case "F32": return DataType.FLOAT;
            case "F16": return DataType.HALF;
            case "BF16": return DataType.BFLOAT16;
            case "F64": return DataType.DOUBLE;
            case "I8": return DataType.INT8;
            case "I16": return DataType.INT16;
            case "I32": return DataType.INT32;
            case "I64": return DataType.INT64;
            case "U8": return DataType.UINT8;
            case "U16": return DataType.UINT16;
            case "U32": return DataType.UINT32;
            case "U64": return DataType.UINT64;
            case "BOOL": return DataType.BOOL;
            case "F8": return DataType.FLOAT8;
            case "F8_E5M2": return DataType.FLOAT8_E5M2;
            default: return null;
        }
    }

    /** {@link #dtypeFromCode}'s vocabulary, in its switch order. */
    public static final List<String> COVERAGE_DTYPE_CODES = Collections.unmodifiableList(Arrays.asList(
            "F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64", "BOOL",
            "F8", "F8_E5M2"));

    /**
     * The swept (base) dtype of a census cell token (ADR-0196): the token is one dtype code
     * ({@code F32}) for a row whose output type is not a call argument, or {@code <BASE>><TARGET>}
     * ({@code F32>I64}) for a keyed row (cast, bitcast, ggml_dequantize), whose cells are keyed by the
     * swept dtype and the output type the call names (KernelLaneCoverage.cpp
     * {@code nativeCoverageCellKey}). Null when the token is neither form, or when either half is
     * outside the vocabulary: such a cell cannot be read.
     */
    public static DataType cellBaseFromCode(String token) {
        int separator = token.indexOf('>');
        if (separator < 0) return cellTypeFromCode(token);
        if (token.indexOf('>', separator + 1) >= 0) return null;
        if (cellTypeFromCode(token.substring(separator + 1)) == null) return null;
        return cellTypeFromCode(token.substring(0, separator));
    }

    /**
     * One half of a census cell token. The census writes every dtype it sweeps, the native-only string types among
     * them (nativeCoverageDtypes; LaneUnderTest#coverageDtypeCode writes UTF8 / UTF16 / UTF32), so a cast into a
     * string is a cell like any other ({@code F32>UTF8}). {@link #dtypeFromCode} stays the kernelDTypeBitNames
     * vocabulary ({@link #COVERAGE_DTYPE_CODES}); this reader is that vocabulary plus the string codes. Null outside
     * both.
     */
    public static DataType cellTypeFromCode(String code) {
        switch (code) {
            case "UTF8": return DataType.UTF8;
            case "UTF16": return DataType.UTF16;
            case "UTF32": return DataType.UTF32;
            default: return dtypeFromCode(code);
        }
    }

    /** The output type a keyed cell token names ({@code I64} of {@code F32>I64}); null for an unkeyed
     *  token. A token {@link #cellBaseFromCode} cannot read throws: the caller has a defect to report. */
    public static DataType cellTargetFromCode(String token) {
        if (cellBaseFromCode(token) == null)
            throw new IllegalArgumentException("census cell token '" + token + "' is neither <DTYPE> nor <BASE>><TARGET>");
        int separator = token.indexOf('>');
        return separator < 0 ? null : cellTypeFromCode(token.substring(separator + 1));
    }

    /** A case label's dtype part: {@code FLOAT}, or {@code FLOAT>LONG} for a keyed cell. Each side is the enum
     *  constant's name ({@code DataType.INT64} is an alias of {@code LONG}), as every case label and selector reads it. */
    public static String cellLabel(DataType base, DataType target) {
        return target == null ? String.valueOf(base) : base + ">" + target;
    }

    static double parseDefault(String text) {
        String t = text.trim();
        String lower = t.toLowerCase();
        if (lower.equals("nan") || lower.equals("-nan")) return Double.NaN;
        if (lower.equals("inf") || lower.equals("infinity") || lower.equals("+inf")) {
            return Double.POSITIVE_INFINITY;
        }
        if (lower.equals("-inf") || lower.equals("-infinity")) return Double.NEGATIVE_INFINITY;
        return Double.parseDouble(t);
    }

    public static Map<String, BuildRow> parseBuildRows(String report) {
        Map<String, BuildRow> map = new LinkedHashMap<>();
        Matcher m = COVERAGE_BUILD_ROW.matcher(report);
        while (m.find()) {
            BuildRow b = new BuildRow(m.group(1), m.group(2), m.group(3), m.group(4),
                    Integer.parseInt(m.group(5)), Integer.parseInt(m.group(6)), m.group(7),
                    "out".equals(m.group(8)), Integer.parseInt(m.group(9)),
                    m.group(10) == null ? "" : m.group(10));
            map.put(b.row, b);
        }
        return map;
    }

    /**
     * True when {@code inputIndex} is this row's own dtype cell (kernelCoverageDtypeCell,
     * NativeTypePolicy.h) -- the one operand the native admission probe sweeps the harness's dtype
     * across. False for every other input, and for every row whose cell is the output instead
     * ({@code c.build.cellIsOutput}).
     */
    public static boolean isDtypeCellOperand(CatalogRow c, int inputIndex) {
        return !c.build.cellIsOutput && c.build.cellIndex == inputIndex;
    }

    /** The COVERAGE_BUILD_SCALAR_BOUND lines per row, in bound order (bound k reads tArg k). */
    public static Map<String, List<ScalarBoundRow>> parseScalarBounds(String report) {
        Map<String, List<ScalarBoundRow>> map = new LinkedHashMap<>();
        Matcher m = COVERAGE_BUILD_SCALAR_BOUND_ROW.matcher(report);
        while (m.find()) {
            Double defaultValue = "none".equals(m.group(4)) ? null : Double.valueOf(parseDefault(m.group(4)));
            map.computeIfAbsent(m.group(1), k -> new ArrayList<>()).add(new ScalarBoundRow(
                    Integer.parseInt(m.group(2)), Integer.parseInt(m.group(3)), defaultValue));
        }
        for (List<ScalarBoundRow> list : map.values()) list.sort((a, b) -> Integer.compare(a.ordinal, b.ordinal));
        return map;
    }

    public static Map<String, List<ScalarRow>> parseBuildScalars(String report) {
        Map<String, List<ScalarRow>> map = new LinkedHashMap<>();
        Matcher m = COVERAGE_BUILD_SCALAR_ROW.matcher(report);
        while (m.find()) {
            String row = m.group(1);
            int index = Integer.parseInt(m.group(2));
            String name = m.group(3);
            double defaultValue = parseDefault(m.group(5));
            map.computeIfAbsent(row, k -> new ArrayList<>())
                    .add(new ScalarRow(index, name, Integer.parseInt(m.group(4)), defaultValue));
        }
        for (List<ScalarRow> list : map.values()) {
            list.sort((a, b) -> Integer.compare(a.index, b.index));
        }
        return map;
    }

    /** IArg-side counterpart to {@link #parseBuildScalars}. */
    public static Map<String, List<IArgRow>> parseBuildIArgs(String report) {
        Map<String, List<IArgRow>> map = new LinkedHashMap<>();
        Matcher m = COVERAGE_BUILD_IARG_ROW.matcher(report);
        while (m.find()) {
            String row = m.group(1);
            int index = Integer.parseInt(m.group(2));
            String name = m.group(3);
            int iArgIndex = Integer.parseInt(m.group(4));
            long defaultValue = Long.parseLong(m.group(5));
            map.computeIfAbsent(row, k -> new ArrayList<>()).add(new IArgRow(index, name, iArgIndex, defaultValue));
        }
        for (List<IArgRow> list : map.values()) {
            list.sort((a, b) -> Integer.compare(a.index, b.index));
        }
        return map;
    }

    /**
     * The call a census cell is about when it is not the row's default call: one
     * {@code COVERAGE_CALL_FORM <engine> <row> <dtype> <form> <iArgIndex>=<value>...} line. A cell is the
     * best verdict over the row's call forms (KernelLaneCoverage.cpp {@code callFormsOf}), so a lane that
     * declines the default form (a whole-array scan, a width-changing bitcast) can be admitted under
     * another (a scan's explicit axis, an equal-width target) that {@code COVERAGE_BUILD_IARG} does not
     * describe. {@code iArgs} is that form's complete IArg list by {@code iArgIndex}.
     */
    public static final class CallForm {
        public final String name;
        public final Map<Integer, Long> iArgs;
        /** The form's own DArgs (COVERAGE_CALL_FORM_DARGS), in DArg order; empty for a form that passes none. */
        public final List<DataType> dArgs = new ArrayList<>();

        CallForm(String name, Map<Integer, Long> iArgs) {
            this.name = name;
            this.iArgs = iArgs;
        }
    }

    /** The key a cell's {@link CallForm} is filed under. */
    public static String callFormKey(String engine, String row, String dtypeCode) {
        return engine + ' ' + row + ' ' + dtypeCode;
    }

    /** The COVERAGE_CALL_FORM lines of {@code report}, by {@link #callFormKey}. A cell with no line is
     *  admitted under the row's default call. */
    public static Map<String, CallForm> parseCallForms(String report) {
        Map<String, CallForm> forms = new HashMap<>();
        // A row's own cells' call forms, then its alternative extent sets' (filed under "<row>@alt<i>", ADR-0194).
        for (Pattern record : Arrays.asList(COVERAGE_CALL_FORM_ROW, COVERAGE_EXTENT_CALL_FORM_ROW)) {
            Matcher m = record.matcher(report);
            while (m.find()) {
                Map<Integer, Long> iArgs = new LinkedHashMap<>();
                for (String pair : m.group(5).trim().split(" ")) {
                    if (pair.isEmpty()) continue;
                    int equals = pair.indexOf('=');
                    iArgs.put(Integer.parseInt(pair.substring(0, equals)), Long.parseLong(pair.substring(equals + 1)));
                }
                String key = callFormKey(m.group(1), m.group(2), m.group(3));
                assertTrue(forms.put(key, new CallForm(m.group(4), iArgs)) == null,
                        "two call form lines for " + key);
            }
        }
        // A form's own DArgs, onto the form its COVERAGE_CALL_FORM line filed under the same key.
        Matcher d = COVERAGE_CALL_FORM_DARGS_ROW.matcher(report);
        while (d.find()) {
            String key = callFormKey(d.group(1), d.group(2), d.group(3));
            CallForm form = forms.get(key);
            assertNotNull(form, "a call form's DArgs without its call form line: " + d.group());
            assertTrue(form.dArgs.isEmpty(), "two DArg lines for " + key);
            for (String code : d.group(4).trim().split(" ")) {
                // A free-dArg output cell's D_ARG(0) is that cell's own target (KernelLaneCoverage.cpp writes it with
                // nativeCoverageDtypeName, the census vocabulary), so it is read like the cell token it belongs to: a
                // string target (argmax F32>UTF8) included.
                DataType type = cellTypeFromCode(code);
                assertNotNull(type, "DArg dtype code '" + code + "' outside the vocabulary: " + d.group());
                form.dArgs.add(type);
            }
        }
        return forms;
    }

    /** The DArgs of the call a census cell is about ({@link CallForm#dArgs}); null when its call passes none of its own,
     *  so {@link CatalogRow#callDArgs} stays unset. */
    public static DataType[] dArgsForCell(Map<String, CallForm> forms, String engine, String row, String dtypeCode) {
        CallForm form = forms.get(callFormKey(engine, row, dtypeCode));
        return form == null || form.dArgs.isEmpty() ? null : form.dArgs.toArray(new DataType[0]);
    }

    /**
     * The IArgs of the call a census cell admitted: {@code rowDefaults} (the row's own
     * COVERAGE_BUILD_IARG defaults) when the cell is admitted under the default call; otherwise the
     * row's declared IArgs carrying the call form's value at every index the form states, plus one entry
     * per stated index the row does not declare (a scan's explicit axis). A case built from
     * {@code rowDefaults} for such a cell runs a call its lane declines.
     */
    public static List<IArgRow> iArgsForCell(Map<String, CallForm> forms, String engine, String row,
                                             String dtypeCode, List<IArgRow> rowDefaults) {
        CallForm form = forms.get(callFormKey(engine, row, dtypeCode));
        if (form == null) return rowDefaults;
        List<IArgRow> iArgs = new ArrayList<>();
        Set<Integer> declared = new HashSet<>();
        for (IArgRow argument : rowDefaults) {
            declared.add(argument.iArgIndex);
            Long value = form.iArgs.get(argument.iArgIndex);
            iArgs.add(value == null ? argument
                    : new IArgRow(argument.index, argument.name, argument.iArgIndex, value));
        }
        int index = rowDefaults.size();
        for (Map.Entry<Integer, Long> stated : form.iArgs.entrySet())
            if (!declared.contains(stated.getKey()))
                iArgs.add(new IArgRow(index++, "callForm:" + form.name, stated.getKey(), stated.getValue()));
        return iArgs;
    }

    /**
     * Parses COVERAGE_BUILD_LITERAL_INT's variable-length tail
     * ({@code <shapeRank> <shape...> <valueCount> <values...>}) by tokenizing group(5) instead of
     * matching it positionally -- see {@link #COVERAGE_BUILD_LITERAL_INT_ROW}'s doc.
     */
    public static Map<String, List<LiteralIntRow>> parseBuildLiteralInts(String report) {
        Map<String, List<LiteralIntRow>> map = new LinkedHashMap<>();
        // A row's own literal operands, then each swept alternative's own, filed under its token: a RowGraph's
        // ("<row>@graph...", ADR-0141) or an extent set's that states its own ("<row>@alt<i>", ADR-0194 6f).
        for (Pattern record : Arrays.asList(COVERAGE_BUILD_LITERAL_INT_ROW, COVERAGE_EXTENT_SAMPLE_LITERAL_INT_ROW)) {
        Matcher m = record.matcher(report);
        while (m.find()) {
            String row = m.group(1);
            int index = Integer.parseInt(m.group(2));
            int operandIndex = Integer.parseInt(m.group(3));
            DataType dtype = dtypeFromCode(m.group(4));
            String[] tail = m.group(5).trim().split("\\s+");
            int pos = 0;
            int shapeRank = Integer.parseInt(tail[pos++]);
            long[] shape = new long[shapeRank];
            for (int i = 0; i < shapeRank; i++) shape[i] = Long.parseLong(tail[pos++]);
            int valueCount = Integer.parseInt(tail[pos++]);
            long[] values = new long[valueCount];
            for (int i = 0; i < valueCount; i++) values[i] = Long.parseLong(tail[pos++]);
            map.computeIfAbsent(row, k -> new ArrayList<>())
                    .add(new LiteralIntRow(index, operandIndex, dtype, shape, values));
        }
        }
        for (List<LiteralIntRow> list : map.values()) {
            list.sort((a, b) -> Integer.compare(a.index, b.index));
        }
        return map;
    }

    /** At most one COVERAGE_BUILD_INDEXMOVEMENT line per row (sourceCoordKind==INDIRECT rows only). */
    public static Map<String, IndexMovementRow> parseIndexMovement(String report) {
        Map<String, IndexMovementRow> map = new HashMap<>();
        Matcher m = COVERAGE_BUILD_INDEXMOVEMENT_ROW.matcher(report);
        while (m.find()) {
            map.put(m.group(1), new IndexMovementRow(m.group(2), m.group(3),
                    Integer.parseInt(m.group(4)), Integer.parseInt(m.group(5)), Integer.parseInt(m.group(6)),
                    Integer.parseInt(m.group(7)), Integer.parseInt(m.group(8)), Integer.parseInt(m.group(9))));
        }
        return map;
    }

    /** One COVERAGE_BUILD_ALIGNMENT line per declared operand, in {@code inputIndex} order. */
    public static Map<String, List<AlignmentRow>> parseAlignments(String report) {
        Map<String, List<AlignmentRow>> map = new LinkedHashMap<>();
        Matcher m = COVERAGE_BUILD_ALIGNMENT_ROW.matcher(report);
        while (m.find()) {
            map.computeIfAbsent(m.group(1), k -> new ArrayList<>())
                    .add(new AlignmentRow(Integer.parseInt(m.group(2)), m.group(3)));
        }
        for (List<AlignmentRow> list : map.values()) {
            list.sort((a, b) -> Integer.compare(a.inputIndex, b.inputIndex));
        }
        return map;
    }

    /** At most one COVERAGE_BUILD_MATMUL line per row (category==MATMUL rows only), joined with the
     *  same row's CONTRACT_ROW inventory line (KernelSpec.cpp's catalog report), which every row has. */
    public static Map<String, MatmulRow> parseMatmulRows(String report) {
        Map<String, MatmulRow> map = new HashMap<>();
        Matcher m = COVERAGE_BUILD_MATMUL_ROW.matcher(report);
        while (m.find()) {
            String row = m.group(1);
            String contract = sharedContractInventoryRow(report, row);
            map.put(row, new MatmulRow(Integer.parseInt(m.group(2)), Integer.parseInt(m.group(3)),
                    contractField(row, contract, "matmul"),
                    Integer.parseInt(contractField(row, contract, "rmsNormContractions")),
                    "1".equals(m.group(4)),
                    "1".equals(contractField(row, contract, "operandLists")),
                    "1".equals(contractField(row, contract, "composite"))));
        }
        return map;
    }

    /** The COVERAGE_BUILD_SAMPLE_* lines, joined per row. */
    public static Map<String, SampleArgs> parseSampleArgs(String report) {
        Map<String, SampleArgs> map = new HashMap<>();
        Matcher m = COVERAGE_BUILD_SAMPLE_TARGS_ROW.matcher(report);
        while (m.find()) {
            String[] values = m.group(3).trim().isEmpty() ? new String[0] : m.group(3).trim().split(" ");
            assertEquals(Integer.parseInt(m.group(2)), values.length, "COVERAGE_BUILD_SAMPLE_TARGS count: " + m.group());
            double[] tArgs = new double[values.length];
            for (int i = 0; i < values.length; i++) tArgs[i] = parseDefault(values[i]);
            map.computeIfAbsent(m.group(1), k -> new SampleArgs()).tArgs = tArgs;
        }
        m = COVERAGE_BUILD_PROBE_TARGS_ROW.matcher(report);
        while (m.find()) {
            String[] values = m.group(3).trim().isEmpty() ? new String[0] : m.group(3).trim().split(" ");
            assertEquals(Integer.parseInt(m.group(2)), values.length, "COVERAGE_BUILD_PROBE_TARGS count: " + m.group());
            double[] tArgs = new double[values.length];
            for (int i = 0; i < values.length; i++) tArgs[i] = parseDefault(values[i]);
            map.computeIfAbsent(m.group(1), k -> new SampleArgs()).probeTArgs = tArgs;
        }
        m = COVERAGE_BUILD_SAMPLE_BARGS_ROW.matcher(report);
        while (m.find()) {
            String[] values = m.group(3).trim().isEmpty() ? new String[0] : m.group(3).trim().split(" ");
            assertEquals(Integer.parseInt(m.group(2)), values.length, "COVERAGE_BUILD_SAMPLE_BARGS count: " + m.group());
            boolean[] bArgs = new boolean[values.length];
            for (int i = 0; i < values.length; i++) bArgs[i] = "1".equals(values[i]);
            map.computeIfAbsent(m.group(1), k -> new SampleArgs()).bArgs = bArgs;
        }
        m = COVERAGE_BUILD_SAMPLE_SHAPE_ROW.matcher(report);
        while (m.find()) {
            String[] dims = m.group(4).trim().isEmpty() ? new String[0] : m.group(4).trim().split(" ");
            assertEquals(Integer.parseInt(m.group(3)), dims.length, "COVERAGE_BUILD_SAMPLE_SHAPE rank: " + m.group());
            long[] shape = new long[dims.length];
            for (int i = 0; i < dims.length; i++) shape[i] = Long.parseLong(dims[i]);
            map.computeIfAbsent(m.group(1), k -> new SampleArgs()).shapes.put(Integer.parseInt(m.group(2)), shape);
        }
        m = COVERAGE_BUILD_SAMPLE_STRING_ROW.matcher(report);
        while (m.find()) {
            List<String> strings = map.computeIfAbsent(m.group(1), k -> new SampleArgs()).strings;
            assertEquals(Integer.parseInt(m.group(2)), strings.size(), "COVERAGE_BUILD_SAMPLE_STRING order: " + m.group());
            strings.add(m.group(3));
        }
        m = COVERAGE_BUILD_SAMPLE_CONSTANT_ROW.matcher(report);
        while (m.find()) map.computeIfAbsent(m.group(1), k -> new SampleArgs()).constants.add(Integer.parseInt(m.group(2)));
        m = COVERAGE_BUILD_SAMPLE_DTYPE_ROW.matcher(report);
        while (m.find()) {
            DataType swept = dtypeFromCode(m.group(2));
            DataType stated = dtypeFromCode(m.group(4));
            assertNotNull(swept, "COVERAGE_BUILD_SAMPLE_DTYPE swept dtype: " + m.group());
            assertNotNull(stated, "COVERAGE_BUILD_SAMPLE_DTYPE operand dtype: " + m.group());
            map.computeIfAbsent(m.group(1), k -> new SampleArgs()).operandTypes
                    .computeIfAbsent(swept, k -> new HashMap<>()).put(Integer.parseInt(m.group(3)), stated);
        }
        m = COVERAGE_BUILD_SAMPLE_EDGES_ROW.matcher(report);
        while (m.find()) {
            DataType swept = dtypeFromCode(m.group(2));
            assertNotNull(swept, "COVERAGE_BUILD_SAMPLE_EDGES swept dtype: " + m.group());
            String[] tokens = m.group(6).trim().isEmpty() ? new String[0] : m.group(6).trim().split(" ");
            assertEquals(Integer.parseInt(m.group(5)), tokens.length, "COVERAGE_BUILD_SAMPLE_EDGES count: " + m.group());
            assertTrue(tokens.length > 0, "COVERAGE_BUILD_SAMPLE_EDGES declares no value: " + m.group());
            double[] values = new double[tokens.length];
            for (int i = 0; i < tokens.length; i++) values[i] = Double.parseDouble(tokens[i]);
            map.computeIfAbsent(m.group(1), k -> new SampleArgs()).edges
                    .computeIfAbsent(swept, k -> new HashMap<>())
                    .put(Integer.parseInt(m.group(3)), new SampleArgs.Edges(Integer.parseInt(m.group(4)), values));
        }
        m = COVERAGE_BUILD_SAMPLE_VALUES_ROW.matcher(report);
        while (m.find()) {
            String[] tokens = m.group(4).trim().isEmpty() ? new String[0] : m.group(4).trim().split(" ");
            assertEquals(Integer.parseInt(m.group(3)), tokens.length, "COVERAGE_BUILD_SAMPLE_VALUES count: " + m.group());
            assertTrue(tokens.length > 0, "COVERAGE_BUILD_SAMPLE_VALUES declares no value: " + m.group());
            double[] declared = new double[tokens.length];
            for (int i = 0; i < tokens.length; i++) declared[i] = Double.parseDouble(tokens[i]);
            map.computeIfAbsent(m.group(1), k -> new SampleArgs()).values.put(Integer.parseInt(m.group(2)), declared);
        }
        m = COVERAGE_BUILD_LINALG_ROW.matcher(report);
        while (m.find()) map.computeIfAbsent(m.group(1), k -> new SampleArgs()).linalgOp = m.group(2);
        // Before the alternative sets below, which keep their row's relations (atShapes).
        m = COVERAGE_BUILD_SAMPLE_RELATION_ROW.matcher(report);
        while (m.find()) {
            map.computeIfAbsent(m.group(1), k -> new SampleArgs()).relations.add(new SampleArgs.Relation(
                    Integer.parseInt(m.group(2)), Integer.parseInt(m.group(3)), Integer.parseInt(m.group(4)),
                    Integer.parseInt(m.group(5)), Double.parseDouble(m.group(6)), "1".equals(m.group(7))));
        }
        // ADR-0194: an alternative extent set's sample is its row's at the set's operand shapes, filed under the set's
        // census row token "<row>@alt<i>".
        Map<String, Map<Integer, long[]>> extentShapes = new LinkedHashMap<>();
        m = COVERAGE_EXTENT_SAMPLE_SHAPE_ROW.matcher(report);
        while (m.find()) {
            String[] dims = m.group(4).trim().isEmpty() ? new String[0] : m.group(4).trim().split(" ");
            assertEquals(Integer.parseInt(m.group(3)), dims.length, "COVERAGE_EXTENT_SAMPLE_SHAPE rank: " + m.group());
            long[] shape = new long[dims.length];
            for (int i = 0; i < dims.length; i++) shape[i] = Long.parseLong(dims[i]);
            extentShapes.computeIfAbsent(m.group(1), k -> new HashMap<>()).put(Integer.parseInt(m.group(2)), shape);
        }
        for (Map.Entry<String, Map<Integer, long[]>> set : extentShapes.entrySet())
            map.put(set.getKey(), map.getOrDefault(baseRowOf(set.getKey()), SampleArgs.NONE).atShapes(set.getValue()));
        // ADR-0141: a RowGraph alternative's operand count and tArgs, onto the sample its shape lines just built.
        m = COVERAGE_EXTENT_SAMPLE_ARITY_ROW.matcher(report);
        while (m.find()) extentSample(map, m.group(1), m.group()).callNumInputs = Integer.parseInt(m.group(2));
        m = COVERAGE_EXTENT_SAMPLE_TARGS_ROW.matcher(report);
        while (m.find()) {
            String[] values = m.group(3).trim().isEmpty() ? new String[0] : m.group(3).trim().split(" ");
            assertEquals(Integer.parseInt(m.group(2)), values.length, "COVERAGE_EXTENT_SAMPLE_TARGS count: " + m.group());
            double[] tArgs = new double[values.length];
            for (int i = 0; i < values.length; i++) tArgs[i] = parseDefault(values[i]);
            extentSample(map, m.group(1), m.group()).callTArgs = tArgs;
        }
        m = COVERAGE_EXTENT_SAMPLE_BARGS_ROW.matcher(report);
        while (m.find()) {
            String[] values = m.group(3).trim().isEmpty() ? new String[0] : m.group(3).trim().split(" ");
            assertEquals(Integer.parseInt(m.group(2)), values.length, "COVERAGE_EXTENT_SAMPLE_BARGS count: " + m.group());
            boolean[] bArgs = new boolean[values.length];
            for (int i = 0; i < values.length; i++) bArgs[i] = "1".equals(values[i]);
            extentSample(map, m.group(1), m.group()).bArgs = bArgs;
        }
        m = COVERAGE_EXTENT_SAMPLE_NO_IARGS_ROW.matcher(report);
        while (m.find()) extentSample(map, m.group(1), m.group()).callWithoutIArgs = true;
        return map;
    }

    /** The sample a swept alternative's COVERAGE_EXTENT_SAMPLE_SHAPE lines built under {@code token}: a call record of
     *  a token with no shape line is malformed, never a sample of its own. */
    private static SampleArgs extentSample(Map<String, SampleArgs> samples, String token, String line) {
        SampleArgs sample = samples.get(token);
        assertNotNull(sample, "a swept alternative's call record without its COVERAGE_EXTENT_SAMPLE_SHAPE lines: " + line);
        return sample;
    }

    /** The index of the '@' opening a swept alternative's selector in a census row token, or -1 for a row's own. The
     *  selector is one of:
     *  <ul>
     *    <li>{@code <row>@alt<i>}, an alternative extent set (ADR-0194);</li>
     *    <li>{@code <row>@form<name>}, a row-derived call form;</li>
     *    <li>{@code <row>@graph...}, one RowGraph of a row that declares several (ADR-0141).</li>
     *  </ul> */
    private static int selectorAt(String rowToken) {
        int at = rowToken.lastIndexOf('@');
        return at > 0 && (rowToken.startsWith("@alt", at) || rowToken.startsWith("@form", at)
                || rowToken.startsWith("@graph", at)) ? at : -1;
    }

    /** The literal integer operands of a census row token's call: a swept alternative's own -- a RowGraph's or an
     *  extent set's (COVERAGE_EXTENT_SAMPLE_LITERAL_INT, filed under its token by {@link #parseBuildLiteralInts}) --
     *  else its row's. */
    public static List<LiteralIntRow> literalIntsOfToken(Map<String, List<LiteralIntRow>> literalInts, String rowToken) {
        List<LiteralIntRow> own = literalInts.get(rowToken);
        return own != null ? own : literalInts.getOrDefault(baseRowOf(rowToken), Collections.emptyList());
    }

    /** The row of a census row token: {@code <row>} of a swept alternative's {@code <row>@<selector>}, else the token
     *  itself. */
    public static String baseRowOf(String rowToken) {
        int at = selectorAt(rowToken);
        return at < 0 ? rowToken : rowToken.substring(0, at);
    }

    /** The swept alternative a census row token names ({@code alt<i>} or {@code form<name>} of
     *  {@code <row>@<selector>}), or null for a row's own sample. */
    public static String extentSetOf(String rowToken) {
        int at = selectorAt(rowToken);
        return at < 0 ? null : rowToken.substring(at + 1);
    }

    /** The sample a census row token's cell is built from: its own (an alternative extent set's, at the set's shapes),
     *  else its row's (a call form keeps its row's sample and changes only the call's iArgs). */
    public static SampleArgs sampleOfToken(Map<String, SampleArgs> samples, String rowToken) {
        SampleArgs own = samples.get(rowToken);
        return own != null ? own : samples.getOrDefault(baseRowOf(rowToken), SampleArgs.NONE);
    }

    /** One {@code CONTRACT_ROW "<row>" <field>=<value>...} line from the shared contract inventory
     *  section (every row has one, regardless of category). */
    public static String sharedContractInventoryRow(String report, String row) {
        Matcher matcher = Pattern.compile("(?m)^CONTRACT_ROW " + Pattern.quote("\"" + row + "\"")
                + " ([^\r\n]*)$").matcher(report);
        assertTrue(matcher.find(), "Missing shared contract inventory for " + row + "\n" + report);
        return matcher.group(1);
    }

    /** One {@code name=value} field of a CONTRACT_ROW line; a missing field fails the run. */
    static String contractField(String row, String contractLine, String field) {
        Matcher m = Pattern.compile("(?:^| )" + Pattern.quote(field) + "=(\\S+)").matcher(contractLine);
        if (!m.find()) {
            throw new IllegalStateException("CONTRACT_ROW \"" + row + "\" has no " + field + "= field: " + contractLine);
        }
        return m.group(1);
    }

    // ── Shared harness-chosen construction geometry ──────────────────────────────

    static final int ROWS = 4;
    static final int COLS = 64;

    /**
     * The dtype of every index operand ({@code IndexMovement.indexOperand}, gather/scatter indices) the
     * harness builds: the native coverage census's own convention ({@code KernelLaneCoverage.cpp}'s
     * {@code kernelCoverageProbeInputTypes}, "INT64 by default ... never the swept dt"), so a case
     * reproduces exactly the cell the census classified -- an INT64 index plans its address arithmetic
     * in INT64 ({@code planKernelExprIndexRead}), an INT32 one in INT32, and a lane may route the two
     * differently.
     */
    static final DataType INDEX_OPERAND_TYPE = DataType.LONG;

    /**
     * The slice a scatter's index row {@code r} names under
     * {@link KernelSpecLaneRowParityTest#armScatterIndexOverride(boolean, int, boolean)}. With the
     * out-of-range override, rows 2 and 3 name no slice of the output and the op skips them (ADR
     * 0128): row 2 holds 2^32 + 1, which is slice 1 once truncated to 32 bits, so a lane that narrows
     * a 64-bit index before range-testing it writes a slice native leaves alone; row 3 holds -1 on
     * even iterations (a lane that counts a negative index back from the end writes the last slice)
     * and {@code ROWS}, one past the last slice, on odd ones. An index operand narrower than 64
     * bits cannot hold 2^32 + 1; its row 2 holds the type's largest signed value, which names no
     * slice either.
     */
    static double scatterIndexRow(int r, int iteration, DataType indexType) {
        if (KernelSpecLaneRowParityTest.scatterIndexOverrideOutOfRange) {
            if (r == 2) {
                return indexType.width() >= 8 ? 4294967297.0 : (double) ((1L << (8 * indexType.width() - 1)) - 1);
            }
            if (r == 3) return iteration % 2 == 0 ? -1 : ROWS;
        }
        return KernelSpecLaneRowParityTest.scatterIndexOverrideDuplicate && r == 1 ? 0 : r % ROWS;
    }

    /**
     * Whether {@code inputIndex} is a scatter row's index operand that the row pins with a literal.
     * The row pins it so the catalog's dtype sweep never lands a floating type on the index
     * operand: the literal states the operand's type. Its content is one index row, which cannot
     * pair with the {@code ROWS} update rows this harness builds and holds neither a repeated nor
     * an out-of-range row, so the harness builds the index rows itself, at the literal's type.
     */
    static boolean pinnedScatterIndex(CatalogRow c, int inputIndex) {
        return c.indexMovement != null && c.indexMovement.indexOperand == inputIndex
                && "scatter".equalsIgnoreCase(c.indexMovement.direction)
                && literalIntRowFor(c, inputIndex) != null;
    }

    /** Fixed contraction depth for every {@code MATMUL}-category row: A is {@code (M,K)}, B is
     *  {@code (K,N)}; chosen by this harness (not read from the row), so reusing {@code
     *  DspOpenVinoMatmulArgumentsTest}'s bound formula with this {@code K} is a direct application
     *  of the same reviewed proof, not a new guess. */
    static final int M = 8, K = 16, N = 6;

    /** Same edge catalog {@code KernelExprLaneDtypeParityTest} sweeps, reused verbatim for the same
     *  reason: exact at every target float dtype's cast boundary (overflow/underflow/NaN/signed
     *  zero), kept in {@code double} so every target dtype's own cast decides the final bits. */
    static final double[] EDGES = {
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, -2.5, 2.0, 3.0,
            88.0, -88.0, 88.5, -88.5, 89.0, -104.0, 710.0, -745.0,
            1e-30, -1e-30, 1.1754944e-38, 1e-40, -1e-42,
            65504.0, -65504.0, 65520.0, 1e6, -1e6, 3e38, -3e38,
            Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN,
            0.1, -0.7, 20.0, -20.0, 7.0, -9.0, 3.1415927, 1.5707964, 6.0, -6.0,
            // -2.0: digamma/lgamma non-positive-integer pole not previously swept (0.0, -1.0, -6.0,
            // -9.0, -20.0 already were). Added for directive A/B/C/D's infinityOrMax/pole fixes.
            -2.0,
            // Shared coefficient boundaries: digamma recurrence/asymptotic, lgamma
            // Cody/Stirling, and reproducible-exp range reduction on both signs.
            4.999, 5.0, 5.001, 11.999, 12.0, 12.001, -11.999, -12.001,
            0.34657359027997265, -0.34657359027997265,
            0.6931471805599453, -0.6931471805599453,
            1.702, -1.702, 3.79297773665, -3.79297773665
    };
    static final double[] EDGE_SCALE = {1.0, 6.0, 30.0, 120.0};

    /** axpy's fed alpha tensor, one value per iteration, every one exact in HALF. Distinct values
     *  prove a lane reads the alpha fed to THIS call, not one bound at compile or capture. */
    static final double[] AXPY_TENSOR_ALPHAS = {1.5, -0.75, 2.0, -0.0, 0.25, -3.0, 0.5, -1.25};

    // ── Inputs ──────────────────────────────────────────────────────────────────

    /**
     * Operand count to actually build, from {@code Math.max(1, c.build.numInputs)} UNLESS the row's
     * own native contract needs one more operand than {@code numInputs} declares (coordinator
     * finding, task #218): {@code fill}'s {@code KernelSpecOpTable.cpp} row declares {@code
     * numInputs=0} -- its only operand is the shape-descriptor literal this harness already
     * supplies via {@link #literalIntRowFor}/{@link #literalIntTensor} at operand 0 -- but {@code
     * fill.cpp}'s {@code DECLARE_SHAPE_FN} throws {@code "Fill: missing value to fill output array
     * with"} unless a fill value is ALSO present, either as a second operand, a T-Arg, an I-Arg, or
     * a B-Arg. Flooring {@code numInputs} to 1 (the generic {@code Math.max(1, ...)} fallback) never
     * supplies that value at all. This harness supplies it as a real second operand (see {@link
     * #operandFor}'s {@code "fill"} case) rather than a T-/I-/B-Arg so every dtype the row claims,
     * BOOL included, round-trips through fill's own dtype-from-operand-1 resolution instead of
     * being silently forced to float (T-Arg) or INT32 (I-Arg).
     */
    public static int numInputsFor(CatalogRow c) {
        // A RowGraph alternative states its own operand count (COVERAGE_EXTENT_SAMPLE_ARITY): an optional real input
        // its row's arity leaves out (norm's axes tensor, fused_qk_norm_rope's position) is part of its call.
        if (c.sample != null && c.sample.callNumInputs >= 0) return c.sample.callNumInputs;
        if ("fill".equals(c.build.opName)) return 2;
        if ("tri".equals(c.build.opName)) return 0;
        // NATIVE_FUSED: the exact input count this row's own FusedBindingProfile declares (see
        // fusedMemberConstructionFromReason), never this row's own (meaningless, always 0)
        // c.build.numInputs -- a NATIVE_FUSED row has no OpDescriptor of its own to read a floor
        // from, only the host op's.
        if ("NATIVE_FUSED".equals(c.build.identityKind)) {
            FusedMemberConstruction fused = fusedMemberConstructionFromReason(c.build.reason);
            if (fused != null) return fused.numInputs;
        }
        int floored = Math.max(1, c.build.numInputs);
        // NEEDS_BUILDER: classifyKernelBuildCoverage (KernelLaneCoverage.cpp) already proved the
        // op's own OpDescriptor needs more operands than this row's numInputs sample declares (its
        // "declares/structurally needs N input(s)" shortfall). That N is a native-computed floor,
        // never a guess here -- building N generic operands via the SAME category-agnostic
        // shapeFor()/operandFor() fallback every other index already uses turns a previously
        // unconditional skip into a real attempt. A TArg/IArg shortfall, LEGACY identity,
        // NATIVE_FUSED identity, or unresolved op carries a different reason shape and is left for
        // the caller's own named assumeTrue skip (see missingBuilderKind).
        if ("NEEDS_BUILDER".equals(c.build.verdict)) {
            int floor = inputFloorFromReason(c.build.reason);
            if (floor > floored) return floor;
        }
        return floored;
    }

    private static final Pattern NEEDS_BUILDER_INPUT_FLOOR_REASON =
            Pattern.compile("structurally needs (\\d+) input");
    private static final Pattern NEEDS_BUILDER_TARG_REASON = Pattern.compile("\\bTArg\\(s\\)");
    private static final Pattern NEEDS_BUILDER_IARG_REASON = Pattern.compile("\\bIArg\\(s\\)");

    /**
     * The exact input-count floor {@code classifyKernelBuildCoverage}'s own shortfall check
     * (KernelLaneCoverage.cpp) already computed and embedded in {@link BuildRow#reason} ("declares/
     * structurally needs N input(s), row only supplies numInputs=M"), or -1 when {@code reason}
     * does not carry this specific shortfall shape (a TArg/IArg shortfall, a LEGACY/NATIVE_FUSED
     * identity, and an unresolved op each carry a different reason string and are intentionally
     * left unmatched here).
     */
    public static int inputFloorFromReason(String reason) {
        if (reason == null) return -1;
        Matcher m = NEEDS_BUILDER_INPUT_FLOOR_REASON.matcher(reason);
        return m.find() ? Integer.parseInt(m.group(1)) : -1;
    }

    private static final Pattern NATIVE_FUSED_REASON = Pattern.compile(
            "NATIVE_FUSED identity .*\\bhost=(\\S+) member=(\\S+) code=(-?\\d+) numInputs=(\\d+)");

    /**
     * The exact (host op, member-code iArg, input count) a {@code NATIVE_FUSED} row's own
     * registered {@code FusedBindingProfile} carries, parsed verbatim out of {@link
     * BuildRow#reason} ({@code classifyKernelBuildCoverage}, KernelLaneCoverage.cpp) -- never a
     * hand-written per-member table. {@code host} is always {@code "fused_elementwise_chain"}
     * today (the one op {@code KernelIdentityKind::NATIVE_FUSED} names, per {@code KernelSpec.h}),
     * but this class never hardcodes that string: it reads whatever native actually exported, so
     * a future NATIVE_FUSED row under a different host op is handled identically with no edit
     * here.
     */
    public static final class FusedMemberConstruction {
        public final String hostOp;
        public final int code;
        public final int numInputs;

        FusedMemberConstruction(String hostOp, int code, int numInputs) {
            this.hostOp = hostOp;
            this.code = code;
            this.numInputs = numInputs;
        }
    }

    /**
     * Parses {@link FusedMemberConstruction} out of a {@code NATIVE_FUSED} row's {@link
     * BuildRow#reason}, or {@code null} when the reason does not carry that shape (not a
     * NATIVE_FUSED identity at all, or a NATIVE_FUSED row whose name has no {@code
     * FusedBindingProfile} bound yet -- {@code classifyKernelBuildCoverage}'s own fallback
     * message for that case, honestly left unparseable rather than fabricated).
     */
    public static FusedMemberConstruction fusedMemberConstructionFromReason(String reason) {
        if (reason == null) return null;
        Matcher m = NATIVE_FUSED_REASON.matcher(reason);
        if (!m.find()) return null;
        return new FusedMemberConstruction(m.group(1), Integer.parseInt(m.group(3)), Integer.parseInt(m.group(4)));
    }

    /**
     * Names the exact missing builder rule for a row {@link #numInputsFor} could not widen into a
     * GENERIC attempt, derived from {@link BuildRow#reason}'s own shortfall shape -- never a per-op
     * guess. Used by the caller's named {@code assumeTrue} skip so the skip reads as a category of
     * missing capability, not a raw echo of the native diagnostic string.
     */
    public static String missingBuilderKind(BuildRow build) {
        String reason = build.reason == null ? "" : build.reason;
        if (inputFloorFromReason(reason) > 0) {
            // numInputsFor already widens this case -- reaching here means something else in the
            // generic recipe (operandFor/buildGenericGraph) still rejected it at runtime, not a
            // missing builder rule at all.
            return "a runtime construction failure after the input-count floor was already widened "
                    + "(see numInputsFor) -- investigate operandFor/buildGenericGraph for this row "
                    + "directly, this is not an unaddressed NEEDS_BUILDER category";
        }
        if (NEEDS_BUILDER_TARG_REASON.matcher(reason).find()) {
            return "a TArg-sample builder: the row's own registered sample TArg values are fewer "
                    + "than the op declares -- the missing values are native registration data this "
                    + "harness cannot invent, add them to the row's KernelSpec registration";
        }
        if (NEEDS_BUILDER_IARG_REASON.matcher(reason).find()) {
            return "an IArg-sample builder: the row's own registered sample IArg values are fewer "
                    + "than the op declares -- the missing values are native registration data this "
                    + "harness cannot invent, add them to the row's KernelSpec registration";
        }
        if (reason.startsWith("LEGACY identity")) {
            return "a legacy (family,opNum) builder -- this row names a LEGACY identity, which "
                    + "KernelSpecLaneRowParityTest#laneRowParity runs through "
                    + "KernelSpecLegacyIdentityParityTest#runLegacyRowCell before this skip; reaching "
                    + "this message means the row's identityKind is not LEGACY while its reason is, "
                    + "which is catalog drift between COVERAGE_BUILD's identity and reason fields";
        }
        if (reason.startsWith("NATIVE_FUSED identity")) {
            if (fusedMemberConstructionFromReason(reason) != null) {
                return "a fused-chain-code builder -- but this row's host op / member-code iArg / "
                        + "input count ARE exported by the native classifier and consumed "
                        + "generically (see fusedMemberConstructionFromReason/effectiveOpNameFor/"
                        + "numInputsFor/iArgValuesFor), the same way the input-count-shortfall "
                        + "case above is; this row's own row name is still never the constructible "
                        + "op name, which is why the native verdict string stays NEEDS_BUILDER";
            }
            return "a fused-chain-code builder: NATIVE_FUSED identities are fused_elementwise_chain "
                    + "member code, never standalone-constructible by their own row name, and this "
                    + "particular row has no FusedBindingProfile bound to it yet so even the "
                    + "generic host/code/numInputs export above has nothing to parse";
        }
        return "an op-resolution investigation: the row's descriptorHash resolved to no registered "
                + "op at all";
    }

    /**
     * The generic numeric sweep from {@link #shapeFor}/{@link #operand}, UNLESS the row itself
     * names a fixed literal-int CONTENT for this exact operand (pad's/mirror_pad's paddings,
     * split_v's sizes) -- a harness must never guess that content from the op's name; it comes
     * from the row's own {@code literalIntInputs} (KernelSpec.h), surfaced here as
     * {@code c.literalInts}. The literal content is fixed by construction (same every
     * iteration), so {@code iteration} is intentionally unused on that path.
     *
     * <p>An operand the native coverage probe types differently from the swept dtype (a gradient
     * that stays floating under a BOOL cell, an index operand, a BOOL condition) is built at the
     * type the catalog states for it ({@link SampleArgs#statedOperandType}): the coverage verdict
     * and the native reference were computed for that call, so the harness makes the same one
     * rather than deriving the operand's type again from the op's name.
     */
    public static INDArray operandFor(CatalogRow c, int inputIndex, int iteration) {
        INDArray built = unrelatedOperandFor(c, inputIndex, iteration);
        if (c.sample.relations.isEmpty()) return built;
        return relatedOperand(c.build == null ? String.valueOf(c) : c.build.row, c.sample, inputIndex, built,
                of -> unrelatedOperandFor(c, of, iteration), of -> "FIRST_ELEMENT".equals(alignmentFor(c, of)));
    }

    /**
     * {@code built}, input {@code inputIndex} of {@code row}'s sample, with every relation {@code sample} declares on
     * it applied as the native sample builder applies them (KernelSpec::sampleOperandRelations, buildNativeSampleCall):
     * each selected unit takes the related operand's value ({@code operandOf}) plus the offset, computed in DOUBLE and
     * cast to {@code built}'s own storage type, whatever it is (BOOL and the integers included). Element k of a unit
     * reads element 0 of an operand {@code readsFirstElement} names, else the same element of an operand as long as
     * {@code built}, else (whole slices) element k of an operand one slice long; any other length is an
     * {@link IllegalStateException} naming the row, never a broadcast or wrap.
     */
    public static INDArray relatedOperand(String row, SampleArgs sample, int inputIndex, INDArray built,
                                          IntFunction<INDArray> operandOf, IntPredicate readsFirstElement) {
        List<SampleArgs.Relation> relations = new ArrayList<>();
        for (SampleArgs.Relation r : sample.relations) if (r.operand == inputIndex) relations.add(r);
        long length = built.length();
        if (relations.isEmpty() || length == 0) return built;
        double[] values = built.castTo(DataType.DOUBLE).dup('c').data().asDouble();
        for (SampleArgs.Relation r : relations) {
            String which = row + ": sample relation " + r.operand + " <- " + r.of;
            double[] source = operandOf.apply(r.of).castTo(DataType.DOUBLE).dup('c').data().asDouble();
            long units = length;
            long unitLength = 1;
            if (r.wholeSlices) {
                if (built.rank() < 1 || built.size(0) <= 0) {
                    throw new IllegalStateException(which + " relates whole slices of an operand with no leading axis");
                }
                units = built.size(0);
                unitLength = length / units;
            }
            boolean firstElement = readsFirstElement.test(r.of);
            boolean sameLength = source.length == length;
            if (firstElement ? source.length < 1 : !sameLength && !(r.wholeSlices && source.length == unitLength)) {
                throw new IllegalStateException(which + ": operand " + r.of + " holds " + source.length
                        + " elements, not the operand's " + length
                        + (r.wholeSlices ? " nor one slice's " + unitLength : "")
                        + ", and is not read at its first element");
            }
            for (long unit = r.phase; unit < units; unit += r.period) {
                for (long k = 0; k < unitLength; k++) {
                    int index = (int) (unit * unitLength + k);
                    int from = firstElement ? 0 : sameLength ? index : (int) k;
                    values[index] = source[from] + r.offset;
                }
            }
        }
        INDArray related = built.rank() == 0 ? Nd4j.scalar(values[0]) : Nd4j.createFromArray(values).reshape(built.shape());
        return related.castTo(built.dataType());
    }

    /** {@link #operandFor} before the row's declared sample relations. */
    private static INDArray unrelatedOperandFor(CatalogRow c, int inputIndex, int iteration) {
        DataType stated = c.sample.statedOperandType(c.dtype, inputIndex);
        SampleArgs.Edges edges = c.sample.edgesFor(c.dtype, inputIndex);
        if (edges != null) return edgeOperand(c, inputIndex, iteration, edges, stated == null ? c.dtype : stated);
        double[] declared = c.sample.values.get(inputIndex);
        if (declared != null) return declaredOperand(c, inputIndex, declared, stated == null ? c.dtype : stated);
        if (stated == null) return sweptOperandFor(c, inputIndex, iteration);
        CatalogRow typed = new CatalogRow(c.lane, stated, c.build, c.scalars, c.iArgs, c.literalInts,
                c.indexMovement, c.alignments, c.matmul, c.sample);
        INDArray built = sweptOperandFor(typed, inputIndex, iteration);
        return built.dataType() == stated ? built : built.castTo(stated);
    }

    /**
     * The operand a row declares edges for (KernelSpec::operandEdges, COVERAGE_BUILD_SAMPLE_EDGES): the
     * declared values cycled from the declared phase, moved 7 per iteration, at the shape the coverage
     * verdict was computed at, so every lane is evaluated across the clamp or pole the row names -- the
     * same values the native reference report's {@code <variant>/edges} cell holds at iteration 0.
     */
    private static INDArray edgeOperand(CatalogRow c, int inputIndex, int iteration, SampleArgs.Edges edges,
            DataType type) {
        long[] sampled = c.sample.shapes.get(inputIndex);
        long[] shape = sampled != null ? sampled : longShape(shapeFor(c, inputIndex));
        double[] values = new double[(int) lengthOf(shape)];
        for (int i = 0; i < values.length; ++i) {
            values[i] = edges.values[(i + edges.phase + iteration * 7) % edges.values.length];
        }
        return Nd4j.createFromArray(values).reshape(shape).castTo(type);
    }

    /**
     * The operand a row declares runtime values for (KernelSpec::sampleInputValues, COVERAGE_BUILD_SAMPLE_VALUES): those
     * values at the row's declared shape for it, in the type the probe gives it -- the content native's coverage probe
     * and reference VALUES cell hold (a value-domain operand: the modelopt linears' positive scales). Fixed content,
     * the same every iteration. A row declares a shape for every value-declaring operand (KernelSpec::validate), so a
     * missing shape or a count that does not fill it is catalog drift, reported by name.
     */
    private static INDArray declaredOperand(CatalogRow c, int inputIndex, double[] declared, DataType type) {
        long[] shape = c.sample.shapes.get(inputIndex);
        assertNotNull(shape, c + ": operand " + inputIndex + " declares sample values but no sample shape");
        assertEquals(lengthOf(shape), declared.length, c + ": operand " + inputIndex + " declares " + declared.length
                + " sample values for a shape of " + lengthOf(shape) + " elements");
        return Nd4j.createFromArray(declared.clone()).reshape(shape).castTo(type);
    }

    /** {@link #operandFor} for an operand that takes {@code c.dtype}. */
    private static INDArray sweptOperandFor(CatalogRow c, int inputIndex, int iteration) {
        LiteralIntRow literal = literalIntRowFor(c, inputIndex);
        if (literal != null && !pinnedScatterIndex(c, inputIndex)) return literalIntTensor(literal);
        // The type of an index operand this harness builds: the pinning literal's, else the census's.
        DataType indexType = literal != null ? literal.dtype : INDEX_OPERAND_TYPE;
        // A row that declares its operand shapes (sampleInputShapes) is built at exactly those, as
        // the native coverage probe builds it. A gather/scatter index operand keeps its in-range
        // integer construction below.
        long[] sampled = c.sample.shapes.get(inputIndex);
        boolean indexOperand = c.indexMovement != null && c.indexMovement.indexOperand == inputIndex;
        // The catalog reports the shape the coverage verdict was computed at for every row but an
        // indirect one, so that shape is the operand's shape. Only the operand's content (values,
        // and dtype where a row's operand is not the sweep's c.dtype) is built here, at that
        // shape: the value rules below apply whichever source the shape came from.
        boolean catalogShape = sampled != null && !indexOperand;
        long[] shape = catalogShape ? sampled : longShape(shapeFor(c, inputIndex));
        int length = (int) lengthOf(shape);
        // Operands a row declares edges for (KernelSpec::operandEdges: the W2 transcendental rows' poles and
        // clamps, LogPoissonLoss's c, mamba2_ssm's A and dt) never reach here: operandFor builds them from
        // COVERAGE_BUILD_SAMPLE_EDGES (edgeOperand), the one source the native reference holds too.
        // select's condition (operand 0) is swept as BOOL, the type a graph normally feeds
        // it, beside values of the sweep's own c.dtype. Native select reads a condition of
        // any type (`cond != 0` in the condition's own type, generic/boolean/select.cpp ->
        // helpers::_whereElementWise) and the row admits every common type there
        // (truthSelectionSignatures, KernelSpecOpTable.cpp); the non-BOOL conditions are the
        // cells of OneDnnHelperParityTest#selectMatchesGeneric and
        // CpuMlirBoolRawBitParityTest#testWhereNonBoolCondition, not of this sweep.
        if ("select".equals(c.build.opName) && inputIndex == 0) {
            return operand(DataType.BOOL, 1, length, inputIndex, iteration).reshape(shape);
        }
        // where_np's row ({"where_np", DATA_MOVEMENT, 0}, KernelSpecOpTable.cpp) leaves
        // inputs at the category default (1), matching its native 1-input coordinate-output
        // mode (where_np.cpp: block.width()==1 branch, condition->rankOf() outputs). Both
        // validateWhereNpInputs (REQUIRE_TRUE(condition->dataType() == BOOL, ...)) and
        // DECLARE_TYPES(where_np)'s setAllowedInputTypes(0, BOOL) require operand 0 to be
        // BOOL unconditionally -- the row carries no per-operand dtype signature (it is a
        // plain categoryRow entry, not a TERNARY selectionSignature builder like select's),
        // so the generic numeric sweep's c.dtype must be overridden here instead, exactly
        // like select's condition above.
        if ("where_np".equals(c.build.opName) && inputIndex == 0) {
            return operand(DataType.BOOL, 1, length, inputIndex, iteration).reshape(shape);
        }
        // polygamma (generic/linalg/polygamma.cpp) REQUIRE_TRUEs every element of n (operand 0) to
        // be >= 0 and every element of x (operand 1) to be > 0 before calling helpers::polyGamma --
        // a genuine mathematical domain restriction of the polygamma function itself (order n < 0,
        // or evaluated at x <= 0, is undefined), not a row/shape-signature gap. The generic numeric
        // sweep (operand() below) deliberately spans negative and near-zero values (EDGES, the
        // (t*2-1) branch) to exercise dtype rounding/overflow boundaries for rows that have no such
        // restriction; for polygamma that sweep trips both REQUIRE_TRUEs on nearly every iteration.
        // Build domain-valid content directly: n sweeps small non-negative integers (polyGamma_'s
        // own order!=(int)order check would otherwise route every fractional order to a NaN
        // passthrough instead of exercising the real polyGammaScalar/diGammaScalar computation), x
        // stays strictly positive and away from zero.
        if ("polygamma".equals(c.build.opName)) {
            double[] values = new double[length];
            for (int i = 0; i < length; i++) {
                values[i] = inputIndex == 0 ? (i + iteration) % 5 : 0.25 + ((i * 7 + iteration * 3) % 41) * 0.25;
            }
            return Nd4j.createFromArray(values).reshape(shape).castTo(c.dtype);
        }
        // axpy's alpha (operand 2) is read as element 0 on every call (generic/blas/axpy.cpp
        // REQUIRE_TRUE(alpha->isScalar())). The generic sweep pins element 0 to one EDGES value for
        // every iteration, so a lane that bound the first call's alpha would still match; a
        // different finite alpha per iteration (AXPY_TENSOR_ALPHAS) makes that visible.
        if ("axpy".equals(c.build.opName) && inputIndex == 2) {
            INDArray alpha = Nd4j.scalar(c.dtype, AXPY_TENSOR_ALPHAS[iteration % AXPY_TENSOR_ALPHAS.length]);
            return shape.length == 0 ? alpha : alpha.reshape(shape);
        }
        if (catalogShape) return sweepOperand(c, 1, length, inputIndex, iteration).reshape(shape);
        // listdiff (generic/parity_ops/listdiff.cpp) REQUIRE_TRUEs both operands to be rank 1
        // (REQUIRE_TRUE(values->rankOf() == 1, ...); REQUIRE_TRUE(keep->rankOf() == 1, ...)); its
        // row ({"listdiff", DATA_MOVEMENT, 2}, KernelSpecOpTable.cpp) carries no per-operand rank
        // signature, so the generic numeric sweep's category default (shapeFor's [ROWS, COLS])
        // produces a 2D operand for both values and keep. Flatten the same generic content to 1D
        // instead of inventing new sweep values -- a harness-only generation gap (listdiff's own
        // rank-1 contract is unconditional, not a KernelSpec-row-declared property), the same kind
        // of fix as where_np's/select's dtype overrides directly above.
        if ("listdiff".equals(c.build.opName)) {
            int[] generic = shapeFor(c, inputIndex);
            return operand(c.dtype, generic[0], generic[1], inputIndex, iteration).reshape(generic[0] * generic[1]);
        }
        // gather's indices (operand 1) must be non-negative and in [0, input.sizeAt(axis))
        // (gatherCountBadIndices_, generic/transforms/gather.cpp); axis defaults to 0, so the
        // bound is ROWS. The generic numeric sweep's values are not range-restricted, so build
        // valid indices directly instead.
        if ("gather".equals(c.build.opName) && inputIndex == 1) {
            double[] values = new double[ROWS * COLS];
            for (int i = 0; i < values.length; i++) values[i] = i % ROWS;
            return Nd4j.createFromArray(values).reshape(ROWS, COLS).castTo(INDEX_OPERAND_TYPE);
        }
        // Harness fix: gather_nd's indices (operand 1) is a per-tuple leading-coordinate
        // address into params (operand 0, shapeFor's generic [ROWS, COLS], rank 2) -- gatherNd.cpp's
        // DECLARE_SHAPE_FN requires indices.sizeAt(-1) ("lastIndDim") to be <= params.rankOf(), and
        // every coordinate in range of the corresponding params dimension (gatherNd.cpp: "the last
        // dimension of indices array must be <= rank of input array"). The generic numeric sweep
        // instead reused shapeFor's own [ROWS, COLS] shape for this operand too, making lastIndDim ==
        // COLS (64) -- far past params' rank 2. Build a real [ROWS, 2] index-tuple tensor instead:
        // each row is a full-rank (data, indices) pair exactly like gather_nd's own categoryRow
        // comment describes ("a full leading-coordinate tuple per row"), with every coordinate
        // trivially in range since ROWS <= COLS.
        if ("gather_nd".equals(c.build.opName) && inputIndex == 1) {
            double[] values = new double[ROWS * 2];
            for (int i = 0; i < ROWS; i++) {
                values[i * 2] = i % ROWS;
                values[i * 2 + 1] = i % COLS;
            }
            return Nd4j.createFromArray(values).reshape(ROWS, 2).castTo(INDEX_OPERAND_TYPE);
        }
        // task #176: scatter_nd (indices=0, updates=1, shape=2) and scatter_nd_update (input=0,
        // indices=1, updates=2) are coupled (indices, updates[, shape]) contracts read directly
        // from scatter_nd.cpp / scatter_nd_update.cpp (both in scope, not read-only). The harness
        // builds the coupling itself rather than reuse the unbounded generic numeric sweep, which
        // would violate both ops' REQUIRE_TRUE index-range/shape-coupling checks; scatter_nd's row
        // pins its index operand with a one-row literal, which states that operand's type only
        // (pinnedScatterIndex). Both ops are set up so a rank-2 [ROWS, 1] indices tensor (one coordinate per row,
        // last dim 1) addressing dim 0 of a [ROWS, COLS] base/shape makes
        // indicesRank - 1 + otherRank - lastIndicesDim == updatesRank (2) resolve to exactly
        // [ROWS, COLS] -- the harness's own generic default -- for the paired updates/base operand,
        // so only the indices (and, for scatter_nd, the shape) operand needs overriding here.
        if ("scatter_nd".equals(c.build.opName) && inputIndex == 0) {
            // indices: [ROWS, depth] (depth defaults to 1, matching the literal [ROWS, COLS]
            // output shape built for operand 2 below; armScatterIndexOverride raises it to 2 for
            // full-coordinate-tuple coverage). Every coordinate stays in-range ([0, ROWS) <=
            // COLS) for both dims. Under the duplicate override, row 1's tuple is forced equal to
            // row 0's, colliding two update rows onto the same destination so the fold order can
            // be checked against native scatterND_'s ascending-row-order contract (scatter.cpp
            // ~294-313), the same contract the single-axis family below is checked against.
            int depth = KernelSpecLaneRowParityTest.scatterIndexOverrideDepth >= 0
                    ? KernelSpecLaneRowParityTest.scatterIndexOverrideDepth : 1;
            double[] values = new double[ROWS * depth];
            for (int r = 0; r < ROWS; r++) {
                double row = scatterIndexRow(r, iteration, indexType);
                for (int d = 0; d < depth; d++) values[r * depth + d] = row;
            }
            return Nd4j.createFromArray(values).reshape(ROWS, depth).castTo(indexType);
        }
        if ("scatter_nd".equals(c.build.opName) && inputIndex == 1
                && KernelSpecLaneRowParityTest.scatterIndexOverrideDepth >= 2) {
            // Full coordinate-tuple depth leaves no free trailing dim: indicesRank-1 +
            // otherRank-lastIndicesDim == updatesRank resolves to (2-1)+(2-2)=1 against the
            // literal [ROWS, COLS] shape operand built for operand 2 below, so updates must be
            // rank-1 [ROWS] (one value per row) instead of the unmodified generic [ROWS, COLS]
            // default that only matches depth==1 (the un-armed fallthrough case).
            return operand(c.dtype, ROWS, 1, inputIndex, iteration).reshape(ROWS);
        }
        if ("scatter_nd".equals(c.build.opName) && inputIndex == 2) {
            // shape: rank-1 literal naming the op's own output shape -- scatter_nd.cpp's
            // DECLARE_SHAPE_FN reads this operand's VALUES (setShapeValueInputs({2})), not just its
            // own shape, so it must carry the literal [ROWS, COLS] content matching the indices
            // (operand 0, in-range against ROWS) and updates (operand 1, the unmodified generic
            // [ROWS, COLS] default) built above/below. Fixed by construction, like pad's/
            // mirror_pad's own literalIntInputs content -- iteration is intentionally unused.
            return Nd4j.createFromArray(new double[] {ROWS, COLS}).castTo(DataType.LONG);
        }
        if ("scatter_nd_update".equals(c.build.opName) && inputIndex == 1) {
            // indices: [ROWS, depth] into the base/updates operands' own unmodified generic
            // [ROWS, COLS] default (operands 0 and 2) at depth==1; see scatter_nd's indices
            // branch above for the identical depth/duplicate-override construction and the
            // depth>=2 updates-operand override immediately below.
            int depth = KernelSpecLaneRowParityTest.scatterIndexOverrideDepth >= 0
                    ? KernelSpecLaneRowParityTest.scatterIndexOverrideDepth : 1;
            double[] values = new double[ROWS * depth];
            for (int r = 0; r < ROWS; r++) {
                double row = scatterIndexRow(r, iteration, indexType);
                for (int d = 0; d < depth; d++) values[r * depth + d] = row;
            }
            return Nd4j.createFromArray(values).reshape(ROWS, depth).castTo(indexType);
        }
        if ("scatter_nd_update".equals(c.build.opName) && inputIndex == 2
                && KernelSpecLaneRowParityTest.scatterIndexOverrideDepth >= 2) {
            // Full coordinate-tuple depth leaves no free trailing dim: updates is rank-1 [ROWS]
            // -- same rationale as scatter_nd's inputIndex==1 override above, with the base/input
            // operand (0, unmodified generic [ROWS, COLS]) playing the role of scatter_nd's
            // literal shape operand.
            return operand(c.dtype, ROWS, 1, inputIndex, iteration).reshape(ROWS);
        }
        // Every other sourceCoordKind==INDIRECT row (scatter_add/sub/mul/div/max/min/upd's single-
        // axis family, scatter_nd_add/scatter_nd_sub's full-coordinate-tuple family; gather/gather_nd/
        // scatter_nd/scatter_nd_update are already covered by their own more specific checks above
        // and never reach here) derives its index operand's dtype/shape/range from the row's own
        // IndexMovement row, never from the op's name -- the whole point of that catalog data (see
        // IndexMovement.h) is that it is already keyed by the row, not re-derivable from a name string.
        // Confirmed root cause (coordinator-supplied log line, scatter_add): the generic numeric sweep
        // below builds every operand at c.dtype/[ROWS, COLS] uniformly, so the index operand arrives
        // as a FLOAT [ROWS, COLS] tensor; scatter_add.cpp's own OpDescriptor requires an integer type
        // there ("Expected data types:[ INT8,UINT8,...]"), and even at an integer dtype the [ROWS,
        // COLS]-shaped sweep is not a legal indices shape at all (scatter_add.cpp's own shape checks
        // require indices to be a rank-1 vector whose length becomes the updates' own row count).
        if (c.indexMovement != null && inputIndex == c.indexMovement.indexOperand) {
            int depth = c.indexMovement.indexDepth;
            if (depth > 0) {
                // Full-coordinate-tuple family (scatter_nd_add/scatter_nd_sub, indexDepth==1 here):
                // one coordinate tuple per row, every coordinate in [0, ROWS) -- identical shape and
                // range to the scatter_nd/scatter_nd_update checks above, derived from the row instead
                // of repeated per op name. Honors the same duplicate-row override as the single-axis
                // branch below (and scatter_nd's indices branch above) so this family's whole-space
                // fold order is checkable the same way, if a future case exercises it.
                double[] values = new double[ROWS * depth];
                for (int r = 0; r < ROWS; r++) {
                    double row = scatterIndexRow(r, iteration, indexType);
                    for (int d = 0; d < depth; d++) values[r * depth + d] = row;
                }
                return Nd4j.createFromArray(values).reshape(ROWS, depth).castTo(indexType);
            }
            // Single-axis family (scatter_add/sub/mul/div/max/min/upd): ScatterHelper's own inRank==
            // updRank-with-indices-a-vector contract (scatter_add.cpp etc.) requires indices to be a
            // rank-1 vector; its length becomes the updates/base operands' own row count, which the
            // unmodified generic [ROWS, COLS] default for those two operands already matches when
            // indices has exactly ROWS elements. Under the duplicate override, row 1's index is
            // forced equal to row 0's so two update rows collide on one destination, letting the
            // HALF/BFLOAT16 ADD/SUB widen-fold-round-once path be checked against native's
            // ascending-row-order contract (scatter.cpp, same citation as scatter_nd's branch above).
            double[] values = new double[ROWS];
            for (int r = 0; r < ROWS; r++) {
                values[r] = scatterIndexRow(r, iteration, indexType);
            }
            return Nd4j.createFromArray(values).castTo(indexType);
        }
        // A SCATTER row with no base operand scatters into the shape its shape operand's VALUES name (IndexMovement
        // shapeOperand with dataOperand -1: gather_bp's inputShapeVec, read by a value-dependent shape function). The
        // index branch above addresses axis 0 with indices in [0, ROWS), and the updates operand keeps shapeFor's
        // default, so the output that scatter fills is exactly the updates operand's shape: gather_bp's gradOut
        // [ROWS, COLS] is then indices [ROWS] + dInput[1:] [COLS], the forward gather's own contract. The generic
        // sweep below would hand it a [ROWS, COLS] operand whose ROWS * COLS values the shape function reads as a
        // rank-256 shape. Derived from the row's IndexMovement, never from the op's name.
        if (c.indexMovement != null && inputIndex == c.indexMovement.shapeOperand && c.indexMovement.dataOperand < 0
                && c.indexMovement.updatesOperand >= 0) {
            int[] scattered = shapeFor(c, c.indexMovement.updatesOperand);
            double[] dims = new double[scattered.length];
            for (int d = 0; d < scattered.length; d++) dims[d] = scattered[d];
            return Nd4j.createFromArray(dims).castTo(isDtypeCellOperand(c, inputIndex) ? c.dtype : indexType);
        }
        // fused_attention_projection's leftRowDims==2 (MatmulArgSpec, KernelSpec.h): operand 0's
        // first 2 dims are its own "row" dims and the rest flatten into K -- fused_llm_ops.cpp's own
        // REQUIRE_TRUE rejects anything under rank 3 ("attention output must have rank >= 3"). The
        // generic MATMUL [M, K] 2-D default below satisfies every OTHER MATMUL row (matmul, xw_plus_b,
        // fused_gemm_swiglu, rms_norm_linear); only a row that declares leftRowDims > 0 needs the
        // leading dims split out, so this adds a leading size-1 axis per extra row-dim without
        // touching shapeFor's shared [M, K]/[K, N] contract any other MATMUL row relies on.
        if ("MATMUL".equals(c.build.category) && inputIndex == 0 && c.matmul != null && c.matmul.leftRowDims > 1) {
            int[] generic = shapeFor(c, inputIndex);
            long[] fullShape = new long[c.matmul.leftRowDims + 1];
            Arrays.fill(fullShape, 1L);
            fullShape[c.matmul.leftRowDims - 1] = generic[0];
            fullShape[c.matmul.leftRowDims] = generic[1];
            return operand(c.dtype, generic[0], generic[1], inputIndex, iteration).reshape(fullShape);
        }
        // REDUCED_AXES (KernelSpec.h's KernelOperandAlignment): a reduction gradient operand
        // (reduce_sum_bp/reduce_mean_bp/reduce_norm1_bp's gradO) that is valid as-is -- "a one-element
        // gradO broadcasts as it is" -- regardless of which axes this row's own (possibly absent)
        // axis iArgs name, unlike the >1-element case, which must reshape to the exact keepDims shape
        // (native reduce_sum_bp: "the broadcast reads gradO in gradI's type ... a one-element gradO
        // broadcasts as it is; a squeezed one is reshaped to the keepDims shape first"). None of
        // reduce_sum_bp/reduce_mean_bp/reduce_norm1_bp's rows declare any axis iArgs (full reduction),
        // so the keepDims-reshape target is the all-ones shape -- length 1 -- and the generic [ROWS,
        // COLS]-shaped sweep below (256 elements) can never reshape into it (confirmed root cause,
        // coordinator-supplied log line: "reshapeShapeInfo: bad length of new shape!"). A one-element
        // tensor sidesteps the reshape branch entirely and is correct for every REDUCED_AXES row
        // regardless of its own axis/keepDims convention, not just these three.
        if ("REDUCED_AXES".equals(alignmentFor(c, inputIndex))) {
            int[] generic = shapeFor(c, 0);
            long[] oneElement = new long[generic.length];
            Arrays.fill(oneElement, 1L);
            return operand(c.dtype, 1, 1, inputIndex, iteration).reshape(oneElement);
        }
        // CHANNEL (KernelSpec.h's KernelOperandAlignment): "a rank-1 input along dimension (bArg0 ?
        // 1 : rank - 1)" -- biasadd_bp's bias (operand 1). A row the catalog reports probe shapes
        // for (every non-indirect row, including biasadd, prelu and fused_bias_dropout_residual)
        // already returned above at those shapes; this is the shape for a row it does not.
        // Confirmed root cause (coordinator-supplied log line,
        // biasadd_bp): the generic [ROWS, COLS] sweep feeds bias a [4, 64] FLOAT tensor;
        // bias_add.cpp's own reduceAlongDimension REQUIRE_TRUE expects it rank-1 length COLS ("wrong
        // target shape! Expected: [4, 64] vs [64]").
        if ("CHANNEL".equals(alignmentFor(c, inputIndex))) {
            return operand(c.dtype, 1, COLS, inputIndex, iteration).reshape(COLS);
        }
        // Any other MATMUL-category operand at index >= 2 that is not the row's own declared bias
        // (MatmulArgSpec.biasInput) is a second full GEMM operand, shaped [K, N] like operand 1 --
        // never the [1, N] bias convention shapeFor's generic MATMUL branch otherwise assumes for
        // every operand past the first two. fused_gemm_swiglu's wUp is exactly this: biasInput == -1
        // (no declared bias at all), so its own numInputs==3 operand 2 is wUp, not a bias. Confirmed
        // root cause (coordinator-supplied log line, fused_gemm_swiglu): the old unconditional [1, N]
        // default fed wUp a [1, 6] tensor; MmulHelper::mmulMxM's own row-count check against xFlat's
        // K==16 columns rejected it ("B array has wrong number of rows!").
        if ("MATMUL".equals(c.build.category) && inputIndex >= 2
                && (c.matmul == null || c.matmul.biasInput != inputIndex)) {
            int[] kn = shapeFor(c, 1);
            return operand(c.dtype, kn[0], kn[1], inputIndex, iteration);
        }
        // Harness fix: fill's only declared operand (0, the shape-descriptor literal
        // above) leaves fill.cpp's CUSTOM_OP_IMPL with no value source at all
        // (REQUIRE_TRUE(w > 1 || t > 0 || i > 0, ...), "Fill: either additional variable should
        // exist, or scalar value should be present") -- numInputsFor() floors this row to 2 operands
        // instead of the row's own declared 0 so operand 1 exists; supply it here as a scalar of
        // c.dtype (BOOL included) so fill's own DECLARE_SHAPE_FN picks the output dtype up from this
        // operand's dtype (block.width() > 1 branch, ArrayOptions::dataType(inputShape->at(1)))
        // instead of a T-Arg (always float) or an I-Arg (always INT32), either of which would
        // silently change the output dtype away from the row under test and has no BOOL equivalent.
        // The target operand is fill's own row-declared dtype cell (layoutDataInput(1),
        // KernelSpecOpTable.cpp) read back through cell=in:1, never a hard-coded inputIndex==1.
        if ("fill".equals(c.build.opName) && isDtypeCellOperand(c, inputIndex)) {
            return Nd4j.scalar(c.dtype, 1.0);
        }
        // softmax_bp's row (categoryRow({"softmax_bp", NORMALIZATION, 3}).normAuthored({0, 2,
        // &softmaxBpProgram}), KernelSpecOpTable.cpp) notes "s=input2; s*(gradO-sum_axis(...))" --
        // s (softmaxedOut, operand 2) is multiplied ELEMENTWISE against gradO (operand 1) at gradO's
        // own full shape, not a per-channel [1, COLS] stat like batchnorm's scale/offset/mean/
        // variance (the case shapeFor's generic "NORMALIZATION category -> operand>0 is [1, COLS]"
        // heuristic actually models). The native CUSTOM_OP_IMPL(softmax_bp, ...) (generic/nn/
        // softmax.cpp) reads all of input/gradO/softmaxedOut at the SAME shape outright (gradI->
        // assign(softmaxedOut); (*gradI) * (*gradO); ...) with no broadcast at all -- the [1, COLS]
        // default instead produced a shape softmax_bp itself has no code path for, failing with
        // "reshapeShapeInfo: bad length of new shape!" deep inside the elementwise multiply/reduce.
        // Override operands 1 and 2 to the op's own full [ROWS, COLS] shape here rather than widen
        // (and weaken) the generic NORMALIZATION heuristic every other per-channel-stat row relies on.
        if ("softmax_bp".equals(c.build.opName) && inputIndex > 0) {
            return operand(c.dtype, ROWS, COLS, inputIndex, iteration);
        }
        int[] generic = shapeFor(c, inputIndex);
        return sweepOperand(c, generic[0], generic[1], inputIndex, iteration);
    }

    /**
     * Categories whose every output element folds many input elements (a reduction, a contraction,
     * a normalization's statistics, attention's softmax, a scan's carried state, a convolution
     * window). One NaN or infinity anywhere in such an operand reaches every output it feeds, so the
     * reference and the lane agree on NaN without proving any arithmetic.
     */
    static boolean aggregatesManyElements(CatalogRow c) {
        String category = c.build.category;
        return "REDUCTION".equals(category) || "MATMUL".equals(category) || "NORMALIZATION".equals(category)
                || "FUSED_ATTENTION".equals(category) || "SCAN".equals(category)
                || "CONVOLUTION".equals(category);
    }

    /**
     * The generic sweep operand for {@link #operandFor}. For a floating-point case of an
     * {@link #aggregatesManyElements} row, odd iterations use {@link #finiteOperand} so the row's
     * arithmetic is proven, while even iterations keep {@link #operand}'s EDGES overlay so NaN and
     * infinity propagation stays proven. Shapes are identical across iterations, so replay of one
     * plan still sees both.
     */
    static INDArray sweepOperand(CatalogRow c, int rows, int cols, int inputIndex, int iteration) {
        if (c.dtype.isFPType() && declaresWholeSliceRelation(c)) {
            return sliceEdgeOperand(c.dtype, rows, cols, inputIndex, iteration);
        }
        if (c.dtype.isFPType() && aggregatesManyElements(c) && iteration % 2 == 1) {
            return finiteOperand(c.dtype, rows, cols, inputIndex, iteration);
        }
        return operand(c.dtype, rows, cols, inputIndex, iteration);
    }

    /**
     * Whether the row declares a {@link SampleArgs.Relation#wholeSlices} relation on any operand: that is a claim
     * that whole slices along axis 0 of one operand equal (or sit a declared offset from) another's. The claim is only
     * honourable when every element of those slices is finite and exactly representable, which {@link #operand}'s
     * sweep does not promise in a narrow type (its {@code pow(10, t*12-6)} branch reaches 1e6, +/-infinity in HALF, and
     * {@code |inf - inf|} is NaN even for an identity relation). Driven by the row's declared metadata alone, never an
     * op name.
     */
    static boolean declaresWholeSliceRelation(CatalogRow c) {
        return declaresWholeSliceRelation(c.sample);
    }

    /** {@link #declaresWholeSliceRelation(CatalogRow)} for a row's {@link SampleArgs} alone. */
    static boolean declaresWholeSliceRelation(SampleArgs sample) {
        for (SampleArgs.Relation r : sample.relations) {
            if (r.wholeSlices) return true;
        }
        return false;
    }

    /**
     * The sample operand a harness builds outside {@link #sweepOperand(CatalogRow, int, int, int, int)} and still
     * owes the row's sample contract (the legacy graph of KernelSpecLegacyIdentityParityTest): a row declaring a
     * whole-slice relation gets {@link #sliceEdgeOperand}, any other row gets {@link #operand} unchanged.
     */
    static INDArray sweepOperand(SampleArgs sample, DataType dtype, int rows, int cols, int inputIndex, int iteration) {
        if (dtype.isFPType() && declaresWholeSliceRelation(sample)) {
            return sliceEdgeOperand(dtype, rows, cols, inputIndex, iteration);
        }
        return operand(dtype, rows, cols, inputIndex, iteration);
    }

    /**
     * {@link #operand}'s EDGES overlay on slice 0 and {@link #finiteOperand}'s exact sweep on every later slice, in
     * every iteration: a whole-slice relation's slices are finite and exactly representable so an identity slice is
     * bit-identical and a small offset stays within an epsilon in FLOAT and HALF alike, while slice 0 still carries the
     * NaN/infinity/signed-zero edges so non-finite handling stays proven. With a single slice ({@code rows == 1}) slice 0
     * is the whole operand, so it stays {@link #operand}.
     */
    static INDArray sliceEdgeOperand(DataType dtype, int rows, int cols, int inputIndex, int iteration) {
        if (rows < 2) return operand(dtype, rows, cols, inputIndex, iteration);
        int n = rows * cols;
        int stride = 37 + 16 * inputIndex;
        double[] values = new double[n];
        for (int i = cols; i < n; i++) {
            int code = (int) Math.floorMod((long) i * stride + 101L * inputIndex + 59L * iteration, 512L);
            int exponent = code / 128 - 2;
            int mantissa = code % 128;
            values[i] = Math.scalb(1.0 + mantissa / 128.0, exponent);
        }
        INDArray slice0 = operand(dtype, 1, cols, inputIndex, iteration);
        for (int j = 0; j < cols; j++) {
            values[j] = slice0.getDouble(j);
        }
        return Nd4j.createFromArray(values).reshape(rows, cols).castTo(dtype);
    }

    /**
     * {@code rows*cols} positive values {@code 2^e * (1 + m/128)}, {@code e} in [-2, 1], {@code m} in
     * [0, 127]: seven mantissa bits, so every value is exact in DOUBLE/FLOAT/HALF/BFLOAT16. Element
     * {@code i} takes code {@code (i*stride + 101*operandIndex + 59*iteration) mod 512} with an odd
     * stride, a permutation of the 512 codes, so the values of an operand with at most 512 elements
     * are pairwise distinct (no ties for an index reduction); larger operands repeat codes. The mean of
     * {@code ln v} over the codes is about +0.04, and the spread (0.25..4) makes variances, norms and
     * entropies non-trivial. Positive on purpose: logarithms and entropies are defined, and signed
     * edge values are {@link #operand}'s job.
     */
    static INDArray finiteOperand(DataType dtype, int rows, int cols, int operandIndex, int iteration) {
        int n = rows * cols;
        int stride = 37 + 16 * operandIndex;
        double[] values = new double[n];
        for (int i = 0; i < n; i++) {
            int code = (int) Math.floorMod((long) i * stride + 101L * operandIndex + 59L * iteration, 512L);
            int exponent = code / 128 - 2;
            int mantissa = code % 128;
            values[i] = Math.scalb(1.0 + mantissa / 128.0, exponent);
        }
        return Nd4j.createFromArray(values).reshape(rows, cols).castTo(dtype);
    }

    static long[] longShape(int[] shape) {
        long[] result = new long[shape.length];
        for (int i = 0; i < shape.length; i++) result[i] = shape[i];
        return result;
    }

    static long lengthOf(long[] shape) {
        long length = 1;
        for (long d : shape) length *= d;
        return length;
    }

    static LiteralIntRow literalIntRowFor(CatalogRow c, int inputIndex) {
        for (LiteralIntRow lit : c.literalInts) {
            if (lit.operandIndex == inputIndex) return lit;
        }
        return null;
    }

    /** The row's own {@code KernelOperandAlignment} name for this operand position, or {@code null}
     *  when the row declared no alignments (most rows -- alignments only exist for a KExpr body with
     *  an index-space input) or this position is past the declared list. */
    static String alignmentFor(CatalogRow c, int inputIndex) {
        for (AlignmentRow a : c.alignments) {
            if (a.inputIndex == inputIndex) return a.alignment;
        }
        return null;
    }

    public static INDArray literalIntTensor(LiteralIntRow lit) {
        // The report carries the operand's resolved shape; an empty one is a rank-0 literal.
        long[] shape = lit.shape;
        if (shape.length == 0) return Nd4j.scalar(lit.dtype, lit.values[0]);
        double[] values = new double[lit.values.length];
        for (int i = 0; i < lit.values.length; i++) values[i] = lit.values[i];
        return Nd4j.createFromArray(values).reshape(shape).castTo(lit.dtype);
    }

    /** See {@link KernelSpecLaneRowParityTest}'s class javadoc "Known limitations" for the
     *  MATMUL/NORMALIZATION broadcast conventions used here. Never consulted for an operand
     *  {@link #literalIntRowFor} claims -- that operand's shape comes from the row's own
     *  {@code LiteralIntInputSpec.shape} instead. */
    static int[] shapeFor(CatalogRow c, int inputIndex) {
        // EMIT is a typed capability, not a promise for arbitrary geometry.
        // Exercise the documented f32-internal PRODUCT magnitude bound here;
        // OpenVinoIntegerBoolReductionParityTest separately proves wraparound
        // at the UINT8 boundary and fail-closed rejection one value beyond it.
        if (c.lane == LaneUnderTest.OPENVINO && "reduce_prod".equals(c.build.opName)) {
            if (c.dtype == DataType.BYTE || c.dtype == DataType.UBYTE) return new int[] {1, 3};
            if (c.dtype == DataType.SHORT || c.dtype == DataType.UINT16) return new int[] {1, 1};
        }
        if ("MATMUL".equals(c.build.category)) {
            if (inputIndex == 0) return new int[] {M, K};
            if (inputIndex == 1) return new int[] {K, N};
            return new int[] {1, N};
        }
        if ("NORMALIZATION".equals(c.build.category) && inputIndex > 0) {
            return new int[] {1, COLS};
        }
        return new int[] {ROWS, COLS};
    }

    /** The pieces a string operand's elements are drawn from: the empty string, ASCII, and 1-, 2-, 3- and 4-byte
     *  UTF-8 code points (U+00E9, U+20AC, U+1D11E -- the last a UTF-16 surrogate pair), alone and mixed, so a UTF16
     *  or UTF32 re-encoding is exercised on every width. */
    static final String[] STRING_SAMPLE_PIECES = {
            "", "a", "dl4j", "é", "€", "𝄞", "a€𝄞é", "x y"
    };

    static boolean isStringDtype(DataType dtype) {
        return dtype == DataType.UTF8 || dtype == DataType.UTF16 || dtype == DataType.UTF32;
    }

    /**
     * A string operand built as strings: native cast REFUSES numeric&lt;-&gt;string by contract (cast.cpp:72-73 execute,
     * :127 shape), so a string cell can never be cast from the numeric sweep. Element {@code i} is a piece chosen by
     * {@code (i, operandIndex, iteration)} plus, on every fourth element, its index (so elements are not all equal);
     * the array is created as UTF8 and re-encoded string-&gt;string for UTF16/UTF32, a cast native admits
     * (cast.cpp:84-102).
     */
    static INDArray stringOperand(DataType dtype, int rows, int cols, int operandIndex, int iteration) {
        int n = rows * cols;
        List<String> strings = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            String piece = STRING_SAMPLE_PIECES[Math.floorMod(i * 7 + operandIndex * 3 + iteration * 5,
                    STRING_SAMPLE_PIECES.length)];
            strings.add(i % 4 == 0 ? piece + i : piece);
        }
        INDArray utf8 = Nd4j.create(strings, (long) rows, (long) cols);
        return dtype == DataType.UTF8 ? utf8 : utf8.castTo(dtype);
    }

    static INDArray operand(DataType dtype, int rows, int cols, int operandIndex, int iteration) {
        if (isStringDtype(dtype)) return stringOperand(dtype, rows, cols, operandIndex, iteration);
        int n = rows * cols;
        double[] values = new double[n];

        if (dtype == DataType.BOOL) {
            for (int i = 0; i < n; i++) values[i] = (i * 7 + iteration * 3 + operandIndex * 5) % 2;
            return Nd4j.createFromArray(values).reshape(rows, cols).castTo(dtype);
        }

        if (isIntegralDtype(dtype)) {
            long[] bounds = integralBounds(dtype);
            long lo = bounds[0], hi = bounds[1];
            for (int i = 0; i < n; i++) {
                int step = (i * (37 + 16 * operandIndex) + iteration * (13 + 16 * operandIndex)) % 1009;
                double t = step / 1009.0;
                values[i] = lo + Math.round(t * (double) (hi - lo));
            }
            long[] intEdges = {0, 1, lo, hi, lo < 0 ? -1 : 0};
            for (int e = 0; e < intEdges.length && e < n; e++) {
                values[(e + operandIndex * 3) % n] = intEdges[e];
            }
            return Nd4j.createFromArray(values).reshape(rows, cols).castTo(dtype);
        }

        // Floating storage (FLOAT/HALF/BFLOAT16/DOUBLE): same sweep formula + EDGES overlay as
        // KernelExprLaneDtypeParityTest#operand, generated in double and cast down so every target
        // dtype's own overflow/underflow/rounding boundary is exercised.
        for (int i = 0; i < n; i++) {
            int step = (i * (37 + 16 * operandIndex) + iteration * (13 + 16 * operandIndex)) % 1009;
            double t = step / 1009.0;
            double v;
            switch (i % 3) {
                case 0:
                    v = (t * 2.0 - 1.0) * EDGE_SCALE[(iteration + operandIndex) % EDGE_SCALE.length];
                    break;
                case 1:
                    v = ((i / 3 + iteration + operandIndex) % 2 == 0 ? 1.0 : -1.0) * Math.pow(10.0, t * 12.0 - 6.0);
                    break;
                default:
                    v = ((i * 7 + iteration * 3 + operandIndex * 5) % 41 - 20) * 0.25;
                    break;
            }
            values[i] = v;
        }
        for (int e = 0; e < EDGES.length && e < n; e++) {
            values[e] = EDGES[(e + operandIndex * 3) % EDGES.length];
        }
        return Nd4j.createFromArray(values).reshape(rows, cols).castTo(dtype);
    }

    static boolean isIntegralDtype(DataType dtype) {
        switch (dtype) {
            case BYTE:
            case UBYTE:
            case SHORT:
            case UINT16:
            case INT:
            case UINT32:
            case LONG:
            case UINT64:
                return true;
            default:
                return false;
        }
    }

    /** INT64/UINT64 are capped to +-2^53 -- see {@link KernelSpecLaneRowParityTest}'s class javadoc
     *  "Known limitations". */
    static long[] integralBounds(DataType dtype) {
        switch (dtype) {
            case BYTE: return new long[] {-128, 127};
            case UBYTE: return new long[] {0, 255};
            case SHORT: return new long[] {-32768, 32767};
            case UINT16: return new long[] {0, 65535};
            case INT: return new long[] {Integer.MIN_VALUE, Integer.MAX_VALUE};
            case UINT32: return new long[] {0, 4294967295L};
            case LONG: return new long[] {-(1L << 53), 1L << 53};
            case UINT64: return new long[] {0, 1L << 53};
            default: return new long[] {0, 0};
        }
    }

    /**
     * Lays {@code c.iArgs} out by {@code iArgIndex} (0..max), the order {@code addIArgument}/
     * {@code addIntegerArguments} must receive them in so the native op's own {@code INT_ARG(i)}
     * reads land on the right value -- never {@code c.iArgs}' own list order, which is only
     * guaranteed sorted by {@code index} (position within the row's own iArgDefaults), not by
     * iArgIndex.
     */
    public static long[] iArgValuesFor(CatalogRow c) {
        // NATIVE_FUSED: the host op (fused_elementwise_chain) reads the member code from its
        // first iArg (llm.h) -- this row's own c.iArgs is always empty (a NATIVE_FUSED row has no
        // KernelSpec iArgDefault registration of its own, only a FusedBindingProfile), so the
        // generic c.iArgs path below would silently supply zero iArgs and build the wrong member.
        if ("NATIVE_FUSED".equals(c.build.identityKind)) {
            FusedMemberConstruction fused = fusedMemberConstructionFromReason(c.build.reason);
            if (fused != null) return new long[] {fused.code};
        }
        // A RowGraph alternative whose declared call passes no iArgs: the row's defaults are not that call's.
        if (c.sample != null && c.sample.callWithoutIArgs) return new long[0];
        if (c.iArgs.isEmpty()) return new long[0];
        int maxIArgIndex = 0;
        for (IArgRow row : c.iArgs) maxIArgIndex = Math.max(maxIArgIndex, row.iArgIndex);
        long[] values = new long[maxIArgIndex + 1];
        for (IArgRow row : c.iArgs) values[row.iArgIndex] = row.defaultValue;
        return values;
    }

    /** The call's tArgs. A RowGraph alternative's, or a form a test constructs, are its own call's
     *  ({@code callTArgs}: COVERAGE_EXTENT_SAMPLE_TARGS, e.g. norm's mode). Every other call is the native probe
     *  slot's ({@code probeTArgs}, COVERAGE_BUILD_PROBE_TARGS): each tArg-read scalar's default at its own tArgIndex,
     *  a gap between them 0.0, else the row's sampleTArgs -- the call buildKernelCoverageProbeSlot builds and every
     *  lane's verdict is computed on. Never the scalars' declared order: CompareAndSet reads compare, eps and mode at
     *  tArgs 0, 2 and 3. */
    public static double[] tArgDefaultsFor(CatalogRow c) {
        if (c.sample.callTArgs != null) return c.sample.callTArgs.clone();
        return c.sample.probeTArgs.clone();
    }

    /** The {@link #operandFor} sample, one entry per {@link #numInputsFor} operand, at the given
     *  iteration. */
    public static INDArray[] sampleInputsFor(CatalogRow c, int iteration) {
        int numInputs = numInputsFor(c);
        INDArray[] inputs = new INDArray[numInputs];
        for (int i = 0; i < numInputs; i++) inputs[i] = operandFor(c, i, iteration);
        return inputs;
    }

    /**
     * The op name an actual construction attempt must use -- {@code c.build.opName} for every
     * ordinary row, but the row's own {@link FusedMemberConstruction#hostOp} for a {@code
     * NATIVE_FUSED} row whose reason exports one: a NATIVE_FUSED row's {@code opName} already
     * falls back to its own non-constructible row name (e.g. {@code
     * "fused_elementwise_chain/MUL_NO_NAN"}, never a registered op), so building by that name
     * directly always fails -- the real registered op is the host {@link
     * FusedMemberConstruction#hostOp} names, never a per-row guess.
     */
    public static String effectiveOpNameFor(CatalogRow c) {
        if ("NATIVE_FUSED".equals(c.build.identityKind)) {
            FusedMemberConstruction fused = fusedMemberConstructionFromReason(c.build.reason);
            if (fused != null) return fused.hostOp;
        }
        return c.build.opName;
    }

    /** Builds the one eager {@code DynamicCustomOp} recipe every {@code GENERIC} row shares: the
     *  given inputs, plus {@link #tArgDefaultsFor}/{@link #iArgValuesFor} and the row's own declared
     *  {@code sampleBArgs}/{@code sampleStringArgs}. Used both by
     *  {@code KernelSpecLaneRowParityTest#referenceLaneOracle} (the backend-free reference-lane
     *  oracle) and by {@code DelegationCatalogParityTest} (the native-vs-vendor-helper eager run). */
    public static DynamicCustomOp buildEagerOp(CatalogRow c, INDArray[] inputs) {
        return buildEagerOp(c, inputs, false);
    }

    /**
     * A fresh {@link OpContext} for {@code op}, built exactly as the executioner builds one before
     * a real eager call: arguments and inputs set, outputs allocated from the op's own shape
     * function, and those outputs bound into the context
     * ({@link DefaultOpExecutioner#initOpContext}). The reference-lane entry points
     * (evaluateOpOnReferenceLane, evaluateOpLeafEnvelopeOnReferenceLane) require
     * already-shaped bound outputs. {@link CustomOp#initializeOutputs} alone adds the outputs to
     * the op only, so a context built from it reaches native with no outputs at all. The caller
     * closes the context.
     */
    public static OpContext eagerContextWithOutputs(CustomOp op) {
        OpContext context = Nd4j.getExecutioner().buildContext();
        op.setupOpContextFromCustomOp(context);
        final boolean shapeOverride = op.initializeOutputs(context);
        DefaultOpExecutioner.initOpContext(op, shapeOverride, context);
        return context;
    }

    /**
     * {@link #buildEagerOp(CatalogRow, INDArray[])} plus the requested-output-dtype drive for a row
     * whose dtype cell IS the output ({@link BuildRow#cellIsOutput}: a generator-style op whose
     * every input is a fixed literal, so no input dtype varies with the sweep). The swept dtype is
     * handed to the op exactly the way its native shape function reads it: a {@code D_ARG(0)}
     * (the default; {@code DynamicCustomOp#addDArgument}), a catalog IArg named {@code dtype}
     * ({@code create}: {@code DataTypeUtils::fromInt(INT_ARG(1))}) or {@code outputDtype}
     * ({@code ggml_dequantize}'s private enum, see {@link #iArgsFor}), or {@code T_ARG(0)} for the
     * ops in {@link #OUTPUT_DTYPE_TARG0_OPS}. The caller then asserts the produced output dtype equals
     * the swept dtype -- an op that admits the dtype in its descriptor but ignores every one of
     * those conventions is a native defect, not something this recipe may paper over.
     * A row whose cell is an input is built exactly as {@link #buildEagerOp(CatalogRow, INDArray[])}
     * builds it.
     */
    public static DynamicCustomOp buildEagerOpAtOutputDtype(CatalogRow c, INDArray[] inputs) {
        return buildEagerOp(c, inputs, true);
    }

    private static DynamicCustomOp buildEagerOp(CatalogRow c, INDArray[] inputs, boolean driveOutputDtype) {
        double[] defaults = tArgsFor(c, driveOutputDtype);
        long[] iArgValues = iArgsFor(c, driveOutputDtype);
        DynamicCustomOp.DynamicCustomOpsBuilder builder =
                DynamicCustomOp.builder(effectiveOpNameFor(c)).addInputs(inputs);
        if (defaults.length > 0) {
            Double[] boxedDefaults = new Double[defaults.length];
            for (int i = 0; i < defaults.length; i++) boxedDefaults[i] = defaults[i];
            builder.addFloatingPointArguments(boxedDefaults);
        }
        if (iArgValues.length > 0) builder.addIntegerArguments(iArgValues);
        if (c.sample.bArgs.length > 0) builder.addBooleanArguments(c.sample.bArgs);
        if (!c.sample.strings.isEmpty()) builder.addStringArguments(c.sample.strings.toArray(new String[0]));
        DynamicCustomOp op = builder.build();
        if (driveOutputDtype && drivesOutputDtype(c)) op.addDArgument(c.dtype);
        if (c.callDArgs != null) op.addDArgument(c.callDArgs);
        return op;
    }

    // ── Output-dtype drive (cellIsOutput rows) ──────────────────────────────────

    /**
     * Ops whose native shape function takes the requested output dtype from {@code T_ARG(0)} as a
     * {@code DataTypeUtils::fromInt} code instead of a {@code D_ARG} ({@code eye.cpp}'s
     * DECLARE_SHAPE_FN: {@code block.getTArguments()->empty() ? FLOAT32 : fromInt(T_ARG(0))}). The
     * catalog exports no scalar param for it ({@code COVERAGE_BUILD_SCALAR}), so the convention
     * can only be named here; the sweep's output-dtype assertion proves it took effect, and a
     * wrong or stale entry fails loudly rather than silently passing.
     */
    private static final Set<String> OUTPUT_DTYPE_TARG0_OPS = new HashSet<>(Arrays.asList("eye"));

    /** True when the swept dtype of this row names an OUTPUT, so the harness must request it. */
    public static boolean drivesOutputDtype(CatalogRow c) {
        return c.build != null && c.build.cellIsOutput;
    }

    /** {@link #tArgDefaultsFor} with {@code T_ARG(0)} set to the swept dtype's native code for the
     *  {@link #OUTPUT_DTYPE_TARG0_OPS} ops when {@code driveOutputDtype} and the row's cell is the
     *  output; otherwise exactly {@link #tArgDefaultsFor}. */
    public static double[] tArgsFor(CatalogRow c, boolean driveOutputDtype) {
        double[] defaults = tArgDefaultsFor(c);
        if (!driveOutputDtype || !drivesOutputDtype(c)
                || !OUTPUT_DTYPE_TARG0_OPS.contains(effectiveOpNameFor(c))) {
            return defaults;
        }
        double[] driven = defaults.length == 0 ? new double[1] : defaults.clone();
        driven[0] = c.dtype.toInt();
        return driven;
    }

    /** {@link #iArgValuesFor} with the row's catalog IArg that carries the output dtype set to the
     *  swept dtype when {@code driveOutputDtype} and the row's cell is the output; otherwise exactly
     *  {@link #iArgValuesFor}. Two catalog IArg conventions exist: one named {@code dtype}
     *  (case-insensitive; {@code create}'s second IArg) holding a {@code DataTypeUtils::fromInt}
     *  code, and {@code ggml_dequantize}'s {@code outputDtype}, the op-private GGML output enum
     *  ({@link #ggmlOutputDtypeCode}, encoded by {@link GGMLDequantize#outputCode}). A cell with no code in the op's convention leaves the IArg at
     *  its default, so the sweep's output-dtype assertion names the op rather than this recipe
     *  inventing a value. */
    public static long[] iArgsFor(CatalogRow c, boolean driveOutputDtype) {
        long[] values = iArgValuesFor(c);
        if (!driveOutputDtype || !drivesOutputDtype(c)) return values;
        for (IArgRow row : c.iArgs) {
            long code;
            if ("dtype".equalsIgnoreCase(row.name)) {
                code = c.dtype.toInt();
            } else if ("outputDtype".equalsIgnoreCase(row.name) && "ggml_dequantize".equals(effectiveOpNameFor(c))) {
                code = ggmlOutputDtypeCode(c.dtype);
                if (code < 0) continue;
            } else {
                continue;
            }
            long[] driven = values.length > row.iArgIndex ? values.clone() : Arrays.copyOf(values, row.iArgIndex + 1);
            driven[row.iArgIndex] = code;
            return driven;
        }
        return values;
    }

    /** {@code ggml_dequantize}'s IArg 1 (llm_ops.cpp DECLARE_SHAPE_FN, decoded by the native
     *  {@code helpers::ggmlOutputDataType}): an op-private enum, not {@code DataTypeUtils::fromInt}. The
     *  value comes from {@link GGMLDequantize#outputCode}, the single Java mirror of the native codec, so
     *  this recipe cannot drift from it (a private copy lacking DOUBLE once left a DOUBLE request at
     *  FLOAT32). {@code -1} for a dtype the codec has no code for. */
    private static long ggmlOutputDtypeCode(DataType dtype) {
        switch (dtype) {
            case FLOAT:
            case HALF:
            case BFLOAT16:
            case DOUBLE:
                return GGMLDequantize.outputCode(dtype);
            default:
                return -1;
        }
    }
}
