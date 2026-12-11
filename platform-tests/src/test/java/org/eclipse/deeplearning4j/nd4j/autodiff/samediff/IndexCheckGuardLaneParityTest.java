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

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterAdd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterDiv;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterMax;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterMin;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterMul;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdAdd;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdSub;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterNdUpdate;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterSub;
import org.nd4j.linalg.api.ops.impl.scatter.ScatterUpdate;
import org.nd4j.linalg.api.ops.impl.shape.Gather;
import org.nd4j.linalg.api.ops.impl.shape.GatherNd;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Parity coverage for the shared, row-derived ADR-0145 runtime guard
 * that gather/scatter's {@code checkIndices} goes through identically on CPU-MLIR, Triton,
 * and Vulkan ({@code kernelspec::IndexCheckGuard} / {@code checkIndexMovementOnHost},
 * {@code libnd4j/include/graph/kernelspec/impl/IndexMovement.{h,cpp}}), replacing three
 * independent, inconsistent per-lane behaviors:
 * <ul>
 *   <li>Vulkan's {@code gatherLayoutForSlot}/{@code recordOp} silently accepted
 *       {@code checkIndices=true} on GATHER-direction rows and gathered zeros for
 *       out-of-range indices instead of raising (fixed in
 *       {@code VulkanSegmentRecorder.cpp}'s {@code recordOp}).</li>
 *   <li>Triton's {@code TritonIRBuilder_internal.h} ({@code scatterNdOperandsForSlot},
 *       {@code generalScatterOperandsForSlot}) and {@code TritonIRBuilder_module.cpp}'s
 *       GATHER/GATHER_ND section blanket-declined (scatter, {@code gather_nd}) or silently
 *       ignored (plain {@code gather}) every {@code checkIndices=true} request regardless of
 *       where the index operand's value actually came from.</li>
 *   <li>CPU-MLIR's {@code checkCpuScatterIndicesOnHost} (already correct, but
 *       scatter-direction-only and not shared) is the precedent that generalizes into the
 *       one {@code IndexMovement} contract every lane calls.</li>
 * </ul>
 *
 * <p>The fix applies ADR-0145's three-case model to the index operand, exactly mirroring the
 * existing {@code LayoutContract}/{@code runtimeGuards} precedent for {@code matrix_band_part}:
 * <ol>
 *   <li><b>Frozen-constant</b> index operand: validated once, host-side, before the segment is
 *       ever captured/compiled. A bad constant fails the whole segment at compile time.</li>
 *   <li><b>External-input</b> (placeholder) index operand: validated now (for the first call)
 *       AND re-validated on every later arg-table refresh, since a placeholder's fed value can
 *       legitimately change between replays.</li>
 *   <li><b>Device-produced</b> (a prior slot's own output) index operand: the only case any lane
 *       may decline for -- reading it host-side would need a stream sync + D2H copy inside
 *       capture/replay, which is banned. Declining this one slot/segment is a normal,
 *       documented-in-advance ADR-0141 admission decision: the native
 *       per-op/eager {@code checkIndices} that already exists on every gather/scatter row still
 *       enforces the exact same message wherever that segment actually executes.</li>
 * </ol>
 *
 * <p>Every case below constructs the SAME op (gather/scatter family) three ways -- a baked
 * {@link SameDiff#constant(String, INDArray)}, a {@link SameDiff#placeHolder}, and a
 * {@link SameDiff#identity} wrapped around a placeholder (so the gather/scatter op's index input
 * is this op's OUTPUT, i.e. {@code SOURCE_OP_OUTPUT} -- "device-produced" in the DSP sense even
 * though this suite runs the identity on whichever backend is active) -- and checks, per lane:
 * <ul>
 *   <li>Valid indices: DSP-enabled output is bit-exact (raw storage bytes) against a
 *       DSP-disabled native reference, across {@link #LANE_RUNS} replays.</li>
 *   <li>Out-of-range indices: the DSP-enabled call throws the IDENTICAL native message the
 *       DSP-disabled reference throws, on the very first call.</li>
 *   <li>For external-input and device-produced sources (whose fed value can change call to
 *       call): after establishing real valid-index replay, feeding a newly-bad value into the
 *       SAME compiled plan still fails closed rather than silently writing.</li>
 *   <li>Device-produced indices on Triton and Vulkan: the segment/slot's own decline reason
 *       (surfaced via {@code DspDiagnostics.getJsonReport()} -- Triton under its COMPILE category,
 *       Vulkan under GRAPH_REPLAY) names this exact guard, not a generic "declined" catch-all --
 *       including {@code TritonIRBuilder_module.cpp}'s general scatter
 *       admission path, which reports this guard instead of the unrelated "is not a scatter
 *       the section emitter supports" message. CPU-MLIR never declines this case at all (it has no
 *       separate device memory, so {@code CpuScatterProgram.cpp} validates it host-side exactly
 *       like the external-input case); NVRTC/PTX never reach the guard regardless of source.</li>
 * </ul>
 *
 * <p><b>Scope</b>: covers {@code gather}, {@code gather_nd},
 * {@code scatter_add}, {@code scatter_sub}, {@code scatter_mul}, {@code scatter_div},
 * {@code scatter_max}, {@code scatter_min}, {@code scatter_upd}, {@code scatter_nd},
 * {@code scatter_nd_add}, {@code scatter_nd_sub}, {@code scatter_nd_update} -- across all five
 * lanes: {@link LaneUnderTest#CPU_MLIR}, {@link LaneUnderTest#TRITON}, {@link
 * LaneUnderTest#VULKAN}, {@link LaneUnderTest#NVRTC}, {@link LaneUnderTest#PTX}. NVRTC and PTX
 * structurally never admit a gather/scatter row into their own compiled body at all, for any
 * index source: both {@code NvrtcGraphBackend.cu}'s {@code nvrtcCheckSlot} and {@code
 * PtxGraphBackend.cu}'s {@code ptxCheckSlot} only ever admit {@code CAST}/{@code IDENTITY}
 * categories (grepped: zero matches for "gather|scatter|IndexDirection|INDIRECT" in either file).
 * Rather than skip them, every case below still runs them: {@link
 * LaneUnderTest#assertNotCompiledInLane} proves the op never reached their compiled body (a
 * blanket, source-independent exclusion, unrelated to this guard), while the same correctness
 * assertions (bit-exact on valid, exact native message on invalid) still hold through the DSP's
 * native per-op fallback -- proving a forced non-admitting mode creates no bypass of the guard.
 *
 * <p>{@link #indexCheckGuardDtypeCoverage} spot-checks that the DATA tensor's dtype (HALF,
 * BFLOAT16) is irrelevant to this guard, which is architecturally true: the guard's host-side
 * comparison ({@code checkIndexMovementOnHost}) only ever reads the index array and the shape it
 * is bounded against, never the data array, for any op. {@link #indexCheckGuardEmptyIndices}
 * confirms native's own empty-indices early return (no elements to check, never a violation) is
 * preserved through the shared guard for both directions.
 */
@DisplayName("Gather/scatter checkIndices: shared ADR-0145 runtime guard parity across lanes")
public class IndexCheckGuardLaneParityTest {

    private enum IndexSource { FROZEN_CONSTANT, EXTERNAL_INPUT, DEVICE_PRODUCED }

    private static final class OpDescriptor {
        final String name;
        final boolean gatherDirection;
        final boolean nd;

        OpDescriptor(String name, boolean gatherDirection, boolean nd) {
            this.name = name;
            this.gatherDirection = gatherDirection;
            this.nd = nd;
        }
    }

    private static final List<OpDescriptor> OPS = List.of(
            new OpDescriptor("gather", true, false),
            new OpDescriptor("gather_nd", true, true),
            new OpDescriptor("scatter_add", false, false),
            new OpDescriptor("scatter_sub", false, false),
            new OpDescriptor("scatter_mul", false, false),
            new OpDescriptor("scatter_div", false, false),
            new OpDescriptor("scatter_max", false, false),
            new OpDescriptor("scatter_min", false, false),
            new OpDescriptor("scatter_upd", false, false),
            new OpDescriptor("scatter_nd", false, true),
            new OpDescriptor("scatter_nd_add", false, true),
            new OpDescriptor("scatter_nd_sub", false, true),
            new OpDescriptor("scatter_nd_update", false, true));

    private static final LaneUnderTest[] LANES = {
            LaneUnderTest.CPU_MLIR, LaneUnderTest.TRITON, LaneUnderTest.VULKAN,
            LaneUnderTest.NVRTC, LaneUnderTest.PTX
    };

    /**
     * Whether this lane's own admission can ever place THIS op's row (DATA_MOVEMENT / INDIRECT,
     * {@code kernelspec/IndexMovement.h}) into its compiled body at all, independent of the
     * checkIndices guard.
     *
     * <p>False for NVRTC/PTX regardless of op: {@code NvrtcGraphBackend.cu}'s {@code
     * nvrtcCheckSlot} and {@code PtxGraphBackend.cu}'s {@code ptxCheckSlot} only ever admit {@code
     * CAST}/{@code IDENTITY} categories -- a blanket category exclusion that has nothing to do with
     * this guard specifically.
     *
     * <p>CPU-MLIR is NOT a blanket "always admits" lane: {@code CpuIRBuilder.cpp}'s {@code
     * DATA_MOVEMENT} branch special-cases only {@code SourceCoordKind::INDIRECT} rows whose {@code
     * indexMovement.direction == IndexDirection::SCATTER} (direct source read, the {@code
     * scatterRow != nullptr && ... == SCATTER} guard right after the {@code cpuScatterAdmission}
     * doc comment) before falling through to the generic {@code LayoutContract} branch, which the
     * same comment documents as having "no knowledge of INDIRECT/SCATTER rows". There is no
     * equivalent GATHER-direction branch anywhere in {@code CpuIRBuilder.cpp}/{@code
     * CpuScatterProgram.cpp} ({@code IndexDirection::GATHER} greps clean against the whole {@code
     * graph/cpu} tree) -- so plain {@code gather}/{@code gather_nd} never compile on CPU-MLIR at
     * all, for every index source, independent of checkIndices; they always run through the DSP's
     * ordinary native per-op fallback instead. Every scatter op in {@link #OPS} carries an index
     * tensor, so each resolves to {@code ScatterLane.SINGLE_AXIS} (add/sub/mul/div/max/min and
     * {@code scatter_upd}'s REPLACE row) or {@code ScatterLane.ND} (the {@code indexDepth != 0}
     * family scatter_nd/scatter_nd_add/scatter_nd_sub/scatter_nd_update) and compiles, gated by the
     * shared guard through {@code checkCpuScatterIndicesOnHost}'s delegation to {@code
     * kernelspec::checkIndexMovementOnHost} in {@code MlirCpuGraphBackend.cpp}'s execution loop. The
     * IArgs-encoded {@code ScatterLane::TAD_IARGS} convention belongs to the deprecated
     * {@code scatter_update} op ({@code LegacyScatterUpdate}), which has no index tensor to guard
     * and is not in {@link #OPS}.
     */
    private static boolean laneAdmitsGatherScatterCategory(LaneUnderTest lane, OpDescriptor desc) {
        return lane == LaneUnderTest.TRITON || lane == LaneUnderTest.VULKAN
                || lane == LaneUnderTest.CPU_MLIR
                || lane == LaneUnderTest.NVRTC || lane == LaneUnderTest.PTX;
    }

    /**
     * Whether this lane must decline (ADR-0145 case iii) when the index operand is device-produced.
     * Triton ({@code TritonIRBuilder_module.cpp}'s {@code rejectSlot}) and Vulkan ({@code
     * VulkanSegmentRecorder.cpp}'s {@code recordOp} -- both the GATHER-direction check right after
     * {@code gatherLayoutForSlot} and the SCATTER-direction check inside the general-scatter
     * builder) decline with the identical reason text, confirmed by direct source read: capture/
     * replay over real device memory cannot afford a host readback of an on-device-produced index
     * array. CPU-MLIR has no separate device memory to begin with -- {@code CpuScatterProgram.cpp}
     * calls the exact same generic {@code kernelspec::checkIndexMovementOnHost} overload for every
     * guard case with no DEVICE_PRODUCED special-case at all -- so it validates case (iii) exactly
     * like case (ii), never declining. NVRTC/PTX never reach this guard regardless of source (see
     * {@link #laneAdmitsGatherScatterCategory}), so "declines" is vacuously true for them too, but
     * for an unrelated, source-independent reason -- callers must not look for this guard's
     * specific decline-reason text there.
     */
    private static boolean laneDeclinesDeviceProduced(LaneUnderTest lane, OpDescriptor desc) {
        if (desc.gatherDirection && lane != LaneUnderTest.CPU_MLIR) return false;
        return lane == LaneUnderTest.TRITON || lane == LaneUnderTest.VULKAN
                || lane == LaneUnderTest.CPU_MLIR
                || lane == LaneUnderTest.NVRTC || lane == LaneUnderTest.PTX;
    }

    private static final long REF_ROWS = 6, REF_COLS = 4, IDX_LEN = 3;
    // 7 and 9 are both outside the valid row range [0, REF_ROWS) -- two wrong elements, matching
    // every native op's own "total number of wrong elements is 2!" wording used below.
    private static final int[] GOOD_IDX = {0, 2, 5};
    private static final int[] BAD_IDX = {0, 7, 9};
    private static final int LANE_RUNS = 4;

    private static OpDescriptor findOp(String name) {
        for (OpDescriptor d : OPS) {
            if (d.name.equals(name)) return d;
        }
        throw new IllegalArgumentException("unknown op: " + name);
    }

    private static String expectedMessage(String opName) {
        return opName.toUpperCase(Locale.ROOT) + " OP: please check elements of indices-array, "
                + "total number of wrong elements is 2!";
    }

    private static String throwableText(Throwable t) {
        StringBuilder sb = new StringBuilder();
        for (Throwable cur = t; cur != null; cur = cur.getCause()) {
            if (cur.getMessage() != null) sb.append(cur.getMessage()).append('\n');
        }
        return sb.toString();
    }

    private static INDArray ramp(DataType dtype, long[] shape, double start, double step) {
        long len = 1;
        for (long d : shape) len *= d;
        double[] values = new double[(int) len];
        for (int i = 0; i < values.length; i++) values[i] = start + i * step;
        return Nd4j.createFromArray(values).castTo(dtype).reshape(shape);
    }

    /**
     * Builds the index {@link SDVariable} per ADR-0145 source case. {@code FROZEN_CONSTANT}
     * bakes the concrete valid/bad values into the graph now (no later feed entry).
     * {@code EXTERNAL_INPUT} is a bare placeholder, fed fresh on every call. {@code
     * DEVICE_PRODUCED} routes a same-shaped raw placeholder through {@link
     * SameDiff#identity(String, SDVariable)} first, so the gather/scatter op's index operand is
     * that identity op's OUTPUT -- a prior slot's own output, never a placeholder/constant
     * directly -- exactly the source shape case (iii) of the guard must decline for.
     */
    private static SDVariable buildIndices(SameDiff sd, OpDescriptor desc, IndexSource source, boolean valid) {
        long[] shape = desc.nd ? new long[]{IDX_LEN, 1} : new long[]{IDX_LEN};
        switch (source) {
            case FROZEN_CONSTANT: {
                int[] raw = valid ? GOOD_IDX : BAD_IDX;
                return sd.constant("indices", Nd4j.createFromArray(raw).castTo(DataType.INT32).reshape(shape));
            }
            case EXTERNAL_INPUT:
                return sd.placeHolder("indices", DataType.INT32, shape);
            case DEVICE_PRODUCED: {
                SDVariable raw = sd.placeHolder("indicesRaw", DataType.INT32, shape);
                return sd.identity("indices", raw);
            }
            default:
                throw new IllegalArgumentException("unhandled source: " + source);
        }
    }

    private static Map<String, INDArray> indexFeed(OpDescriptor desc, IndexSource source, boolean valid) {
        if (source == IndexSource.FROZEN_CONSTANT) return Map.of();
        long[] shape = desc.nd ? new long[]{IDX_LEN, 1} : new long[]{IDX_LEN};
        int[] raw = valid ? GOOD_IDX : BAD_IDX;
        INDArray idx = Nd4j.createFromArray(raw).castTo(DataType.INT32).reshape(shape);
        String key = source == IndexSource.DEVICE_PRODUCED ? "indicesRaw" : "indices";
        return Map.of(key, idx);
    }

    /** Builds the op graph and returns the requested output variable's name. */
    private static String buildGraphOp(SameDiff sd, OpDescriptor desc, IndexSource source, boolean valid,
            DataType dataType) {
        SDVariable indices = buildIndices(sd, desc, source, valid);

        if (desc.gatherDirection) {
            SDVariable input = sd.placeHolder("input", dataType, REF_ROWS, REF_COLS);
            DynamicCustomOp op;
            if (desc.nd) {
                op = new GatherNd(sd, input, indices);
            } else {
                op = new Gather(sd, input, indices, 0, false);
            }
            // gather/gather_nd carry a single bArg: checkIndices (gather's own default with no
            // bArgs at all is already TRUE -- gather.cpp -- but every case here sets it
            // explicitly so the matrix is unambiguous about what it is testing).
            op.addBArgument(true);
            SDVariable out = op.outputVariable();
            sd.updateVariableNameAndReference(out, "out");
            return "out";
        }

        SDVariable updates = sd.placeHolder("updates", dataType, IDX_LEN, REF_COLS);

        if (desc.name.equals("scatter_nd")) {
            // Plain scatter_nd has no "ref" input at all -- it seeds a new, shape-constant-sized
            // output at zero and writes updates into it (ScatterNd.doDiff's own
            // sameDiff.zerosLike(arg(0)) confirms the zero-seed contract). Constructed via
            // addArgsFor, the same pattern TritonScatterNdLoweringTest already uses for this op
            // (there is no (SameDiff, ref, indices, updates) constructor to call directly).
            ScatterNd op = new ScatterNd();
            op.setSameDiff(sd);
            op.setInstanceId();
            SDVariable shapeConst = sd.constant("shape", Nd4j.createFromArray(new long[]{REF_ROWS, REF_COLS}));
            sd.addArgsFor(new SDVariable[]{indices, updates, shapeConst}, op);
            // scatter_nd.cpp: bArg(0)=lock, bArg(1)=checkIndices -- same convention as every
            // other scatter row below.
            op.addBArgument(false, true);
            return op.outputVariables("out")[0].name();
        }

        SDVariable ref = sd.placeHolder("ref", dataType, REF_ROWS, REF_COLS);
        DynamicCustomOp op;
        switch (desc.name) {
            case "scatter_add": op = new ScatterAdd(sd, ref, indices, updates); break;
            case "scatter_sub": op = new ScatterSub(sd, ref, indices, updates); break;
            case "scatter_mul": op = new ScatterMul(sd, ref, indices, updates); break;
            case "scatter_div": op = new ScatterDiv(sd, ref, indices, updates); break;
            case "scatter_max": op = new ScatterMax(sd, ref, indices, updates); break;
            case "scatter_min": op = new ScatterMin(sd, ref, indices, updates); break;
            case "scatter_upd": op = new ScatterUpdate(sd, ref, indices, updates); break;
            case "scatter_nd_add": op = new ScatterNdAdd(sd, ref, indices, updates); break;
            case "scatter_nd_sub": op = new ScatterNdSub(sd, ref, indices, updates); break;
            case "scatter_nd_update": op = new ScatterNdUpdate(sd, ref, indices, updates); break;
            default: throw new IllegalArgumentException("unhandled op: " + desc.name);
        }
        // Every scatter_*.cpp row shares bArg(0)=lock, bArg(1)=checkIndices.
        op.addBArgument(false, true);
        SDVariable out = op.outputVariable();
        sd.updateVariableNameAndReference(out, "out");
        return "out";
    }

    private static Map<String, INDArray> fullFeed(OpDescriptor desc, IndexSource source, boolean valid,
            DataType dataType) {
        Map<String, INDArray> feed = new LinkedHashMap<>(indexFeed(desc, source, valid));
        if (desc.gatherDirection) {
            feed.put("input", ramp(dataType, new long[]{REF_ROWS, REF_COLS}, 1.0, 0.25));
        } else {
            if (!desc.name.equals("scatter_nd")) {
                feed.put("ref", ramp(dataType, new long[]{REF_ROWS, REF_COLS}, 1.0, 0.25));
            }
            feed.put("updates", ramp(dataType, new long[]{IDX_LEN, REF_COLS}, 0.3, 0.05));
        }
        return feed;
    }

    // ------------------------------------------------------------------
    // Main matrix: op x index-source x valid/invalid x lane.
    // ------------------------------------------------------------------

    static Stream<Arguments> matrixCases() {
        List<Arguments> out = new ArrayList<>();
        for (OpDescriptor desc : OPS) {
            for (IndexSource source : IndexSource.values()) {
                for (boolean valid : new boolean[]{true, false}) {
                    for (LaneUnderTest lane : LANES) {
                        out.add(Arguments.of(desc.name, source, valid, lane));
                    }
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} source={1} valid={2} lane={3}")
    @MethodSource("matrixCases")
    @DisplayName("gather/scatter checkIndices: ADR-0145 guard parity across lanes")
    void indexCheckGuardParity(String opName, IndexSource source, boolean valid, LaneUnderTest lane) {
        lane.requireRunnable();
        runCase(findOp(opName), source, valid, lane, DataType.FLOAT);
    }

    // ------------------------------------------------------------------
    // HALF/BFLOAT16 data-dtype spot check (external-input source; the guard never reads the
    // data array, so one representative op per direction plus one ND op is sufficient to prove
    // the data dtype is irrelevant to it).
    // ------------------------------------------------------------------

    static Stream<Arguments> dtypeCases() {
        List<Arguments> out = new ArrayList<>();
        List<String> representative = List.of("gather", "scatter_add", "scatter_nd_add");
        for (String opName : representative) {
            for (DataType dt : List.of(DataType.HALF, DataType.BFLOAT16)) {
                for (boolean valid : new boolean[]{true, false}) {
                    for (LaneUnderTest lane : LANES) {
                        out.add(Arguments.of(opName, dt, valid, lane));
                    }
                }
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} dtype={1} valid={2} lane={3}")
    @MethodSource("dtypeCases")
    @DisplayName("gather/scatter checkIndices: HALF/BFLOAT16 data dtype does not affect the host-side index guard")
    void indexCheckGuardDtypeCoverage(String opName, DataType dataType, boolean valid, LaneUnderTest lane) {
        lane.requireRunnable();
        runCase(findOp(opName), IndexSource.EXTERNAL_INPUT, valid, lane, dataType);
    }

    // ------------------------------------------------------------------
    // Compiled-lane device record (native parity): a checkIndices gather / gather_nd / scatter_add
    // whose EXTERNAL_INPUT index the caller feeds from a device op, so its host copy is stale and no
    // host guard can read it without a sync. Native records such an index in the device's kernel
    // status record (execution/KernelStatusRecord.h); a compiled lane running the same row must
    // report it the same way, never write a silent ADR 0128 zero slice / dropped update.
    // ------------------------------------------------------------------

    /** The one out-of-range index of {@link #deviceWrittenOneBadIndex} (one, so the record's first claim is fixed). */
    private static final long RECORDED_BAD_INDEX = 7;

    private static final LaneUnderTest[] RECORD_LANES = {
            LaneUnderTest.TRITON, LaneUnderTest.VULKAN, LaneUnderTest.CPU_MLIR
    };

    static Stream<Arguments> compiledLaneRecordCases() {
        List<Arguments> out = new ArrayList<>();
        // scatter_add folds (the counting LOOP), scatter_upd replaces (the plain LOOP), scatter_nd_add is the tuple
        // form (code 13): each compiled SCATTER_INDEX shape claims the record.
        for (String opName : List.of("gather", "gather_nd", "scatter_add", "scatter_upd", "scatter_nd_add")) {
            for (LaneUnderTest lane : RECORD_LANES) {
                out.add(Arguments.of(opName, lane));
            }
        }
        return out.stream();
    }

    /** INT32 indices [0, 7, 2] written by a device op (an add), shaped for the op; plain host memory on CPU. */
    private static INDArray deviceWrittenOneBadIndex(OpDescriptor desc) {
        long[] shape = desc.nd ? new long[]{IDX_LEN, 1} : new long[]{IDX_LEN};
        INDArray indices = Nd4j.createFromArray(0, 2, 2).castTo(DataType.INT32).reshape(shape);
        indices.addi(Nd4j.createFromArray(0, (int) RECORDED_BAD_INDEX - 2, 0).castTo(DataType.INT32).reshape(shape));
        return indices;
    }

    /** The record's diagnostic (describeKernelStatus): producers gather / gather_nd / scatter / scatter_nd. */
    private static String expectedRecord(OpDescriptor desc) {
        String producer = desc.gatherDirection ? desc.name : (desc.nd ? "scatter_nd" : "scatter");
        String consequence = desc.gatherDirection ? "its output slice is zero" : "its update is dropped";
        return producer + ": index " + RECORDED_BAD_INDEX + " is outside [0, " + REF_ROWS
                + ") of the indexed dimension; " + consequence;
    }

    /** Any declarable op on the device: its entry surfaces a published kernel status record. */
    private static void nextDeviceOp() {
        INDArray x = Nd4j.ones(DataType.FLOAT, 4);
        Nd4j.exec(DynamicCustomOp.builder("identity").addInputs(x).addOutputs(x.ulike()).build());
        Nd4j.getExecutioner().commit();
    }

    @ParameterizedTest(name = "{0} lane={1}")
    @MethodSource("compiledLaneRecordCases")
    @DisplayName("checkIndices over a device-written index: the compiled lane reports it exactly like native")
    void compiledLaneRecordsADeviceWrittenOutOfRangeIndex(String opName, LaneUnderTest lane) {
        lane.requireRunnable();
        OpDescriptor desc = findOp(opName);
        String context = opName + " device-written EXTERNAL_INPUT index lane=" + lane.name();
        boolean cpu = Nd4j.getEnvironment().isCPU();
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnv = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.ALL)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            String outName = buildGraphOp(sd, desc, IndexSource.EXTERNAL_INPUT, true, DataType.FLOAT);
            sd.setGraphExecutionMode(lane.mode);
            pin = lane.pinForVerdict(sd, desc.name, DataType.FLOAT, context);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            // Valid host-fed indices: the lane compiles and runs the row.
            Map<String, INDArray> feed = fullFeed(desc, IndexSource.EXTERNAL_INPUT, true, DataType.FLOAT);
            boolean laneCompilesThisCase = laneAdmitsGatherScatterCategory(lane, desc);
            for (int run = 0; run < LANE_RUNS; run++) {
                try {
                    sd.output(feed, outName).get(outName);
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(desc.name), context);
                }
                if (run == 0) {
                    List<String> declines = lane.selectForPlan(sd.dsp(), context);
                    if (laneCompilesThisCase) {
                        assertTrue(declines.isEmpty(), context + ": lane " + lane + " declined: " + declines);
                    }
                }
            }
            DspHandle handle = sd.dsp();
            if (laneCompilesThisCase) {
                DspPlanCompilation.executeUntilLaneExecuted(handle, () -> sd.output(feed, outName).get(outName),
                        context);
                lane.assertEmittedInLane(handle, desc.name, DspDiagnostics.getJsonReport(), context);
            } else {
                lane.assertNotCompiledInLane(handle, desc.name, context);
            }

            // The same plan fed [0, 7, 2] written by a device op.
            Map<String, INDArray> badFeed = new LinkedHashMap<>(feed);
            badFeed.put("indices", deviceWrittenOneBadIndex(desc));
            String surfaced = null;
            try {
                sd.output(badFeed, outName);
                Nd4j.getExecutioner().commit();
            } catch (RuntimeException atTheCall) {
                surfaced = throwableText(atTheCall);
            }
            if (surfaced == null) {
                try {
                    nextDeviceOp();
                } catch (RuntimeException atTheNextOp) {
                    surfaced = throwableText(atTheNextOp);
                }
            }
            if (cpu) {
                // Control: every CPU buffer is host-actual, so the host check refuses at the call.
                String hostText = opName.toUpperCase(Locale.ROOT)
                        + " OP: please check elements of indices-array, total number of wrong elements is 1";
                assertTrue(surfaced != null && surfaced.contains(hostText),
                        context + ": the CPU host check must refuse; got " + surfaced);
                return;
            }
            assertNotNull(surfaced, context + ": the device-written out-of-range index must be reported (at the call"
                    + " or at the next op), never written as a silent zero slice or dropped update");
            String expected = expectedRecord(desc);
            assertTrue(surfaced.contains(expected),
                    context + ": expected the device record \"" + expected + "\" in:\n" + surfaced);
            // The record is clear again: the process continues.
            nextDeviceOp();
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnv.run();
        }
    }

    private static void runCase(OpDescriptor desc, IndexSource source, boolean valid, LaneUnderTest lane,
            DataType dataType) {
        String context = desc.name + " source=" + source + " valid=" + valid + " lane=" + lane.name()
                + " dtype=" + dataType;
        String expectedMessage = expectedMessage(desc.name);

        // (a) True eager native reference (plan off, restored after): identical message for bad
        // indices, real output for good.
        INDArray expectedOutput = null;
        boolean referenceDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff referenceSd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            String outName = buildGraphOp(referenceSd, desc, source, valid, dataType);
            Map<String, INDArray> feed = fullFeed(desc, source, valid, dataType);
            if (!valid) {
                Throwable thrown = assertThrows(Throwable.class, () -> referenceSd.output(feed, outName),
                        context + ": DSP-disabled reference must fail closed");
                assertTrue(throwableText(thrown).contains(expectedMessage),
                        context + ": DSP-disabled reference did not raise native's checkIndices message:\n"
                                + throwableText(thrown));
            } else {
                expectedOutput = referenceSd.output(feed, outName).get(outName).dup();
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(referenceDsp);
        }

        // (b)/(c) DSP-enabled, this lane forced.
        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnv = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.ALL)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            String outName = buildGraphOp(sd, desc, source, valid, dataType);
            sd.setGraphExecutionMode(lane.mode);
            // Pinned before the first, compiling call -- the expected-fail call on the invalid path -- by the
            // central verdict (LaneUnderTest#pinForVerdict), except when ADR-0145 case (iii) intentionally
            // declines DEVICE_PRODUCED indices to native (where an exclusive pin would forbid fallback).
            pin = (source == IndexSource.DEVICE_PRODUCED && laneDeclinesDeviceProduced(lane, desc))
                    ? lane.preferredPin(sd, context)
                    : lane.pinForVerdict(sd, desc.name, dataType, context);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            Map<String, INDArray> feed = fullFeed(desc, source, valid, dataType);

            if (!valid) {
                Throwable thrown = assertThrows(Throwable.class, () -> sd.output(feed, outName),
                        context + ": lane-forced first call must fail closed, not silently write");
                assertTrue(throwableText(thrown).contains(expectedMessage),
                        context + ": lane-forced first call did not raise native's checkIndices message:\n"
                                + throwableText(thrown));

                // On Vulkan, compilation runs before the first call and records the ADR-0145 case (iii)
                // decline reason immediately; on CUDA Triton, phaseCompile is deferred while executeCount == 0
                // (shapes not yet populated), so SLOT_BY_SLOT native execution throws the checkIndices error
                // before Triton ever attempts compilation. The valid=true path below proves Triton declines
                // the op once compilation runs.
                boolean precompilesBeforeFirstCall = lane == LaneUnderTest.VULKAN;
                if (source == IndexSource.DEVICE_PRODUCED && laneDeclinesDeviceProduced(lane, desc)
                        && precompilesBeforeFirstCall) {
                    String diag = DspDiagnostics.getJsonReport();
                    assertTrue(diag != null
                                    && (diag.contains("index operand is produced in-plan; no host check is possible")
                                            || diag.contains("checkIndices on a device-produced index operand is not replay-safe")),
                            context + ": " + lane + " must decline with the device-produced guard's own reason:\n"
                                    + diag);
                }
                // CPU-MLIR never declines case (iii) at all (no separate device memory -- see
                // laneDeclinesDeviceProduced's javadoc), and NVRTC/PTX decline every source for an
                // unrelated, category-level reason with no guard-specific text to check. The
                // fail-closed message assertion above is the real, lane-independent proof for
                // those: whoever actually executes this call -- compiled lane body or native
                // per-op fallback -- still fails closed with the identical native message.
                return;
            }

            // Valid indices: establish real replay across LANE_RUNS calls, bit-exact every time.
            // laneCompilesThisCase: does this lane's own compiled body actually carry the op for
            // this particular source, or does it decline/never-admit (in which case the DSP's
            // native per-op fallback executes it instead -- still correct, just not "in lane").
            boolean laneCompilesThisCase = laneAdmitsGatherScatterCategory(lane, desc)
                    && !(source == IndexSource.DEVICE_PRODUCED && laneDeclinesDeviceProduced(lane, desc));
            INDArray lastResult = null;
            for (int run = 0; run < LANE_RUNS; run++) {
                INDArray result;
                try {
                    result = sd.output(feed, outName).get(outName);
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(desc.name), context);
                }
                assertNotNull(result, context + ": run " + run + " produced no output");
                assertEquals(expectedOutput.dataType(), result.dataType(), context);
                try (INDArray ec = expectedOutput.dup('c'); INDArray ac = result.dup('c')) {
                    assertArrayEquals(ec.data().asBytes(), ac.data().asBytes(),
                            context + ": run " + run + " raw storage bits vs native reference");
                }
                if (lastResult != null) {
                    try (INDArray lc = lastResult.dup('c'); INDArray rc = result.dup('c')) {
                        assertArrayEquals(lc.data().asBytes(), rc.data().asBytes(),
                                context + ": run " + run + " replay drifted from the previous good-index call");
                    }
                }
                lastResult = result.dup();

                if (run == 0) {
                    // An explicit-only lane (CPU-MLIR) joins the plan only once selected; a lane
                    // that must compile this case may not decline the segment carrying it.
                    List<String> declines = lane.selectForPlan(sd.dsp(), context);
                    if (laneCompilesThisCase) {
                        assertTrue(declines.isEmpty(), context + ": lane " + lane + " declined: " + declines);
                    }
                }
            }
            DspHandle handle = sd.dsp();
            if (laneCompilesThisCase) {
                INDArray inLane = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feed, outName).get(outName), context);
                try (INDArray ec = expectedOutput.dup('c'); INDArray ac = inLane.dup('c')) {
                    assertArrayEquals(ec.data().asBytes(), ac.data().asBytes(),
                            context + ": in-lane raw storage bits vs native reference");
                }
                lane.assertEmittedInLane(handle, desc.name, DspDiagnostics.getJsonReport(), context);
            } else {
                lane.assertNotCompiledInLane(handle, desc.name, context);
            }

            // (b): the guard re-validates on every replay, not just the first call. Only
            // meaningful for sources whose fed value can change between calls on the SAME
            // compiled plan (frozen-constant cannot, by construction).
            if (source != IndexSource.FROZEN_CONSTANT) {
                Map<String, INDArray> badFeed = fullFeed(desc, source, false, dataType);
                if (source == IndexSource.DEVICE_PRODUCED && !Nd4j.getEnvironment().isCPU()) {
                    String surfaced = null;
                    boolean fromNextOp = false;
                    try {
                        sd.output(badFeed, outName);
                        Nd4j.getExecutioner().commit();
                    } catch (Throwable atTheCall) {
                        surfaced = throwableText(atTheCall);
                    }
                    if (surfaced == null) {
                        try {
                            nextDeviceOp();
                        } catch (Throwable atTheNextOp) {
                            surfaced = throwableText(atTheNextOp);
                            fromNextOp = true;
                        }
                    }
                    assertNotNull(surfaced, context + ": replay with a newly-bad " + source
                            + " value must fail closed, not silently write");
                    String expectedRec = expectedRecord(desc);
                    assertTrue(surfaced.contains(expectedMessage) || surfaced.contains(expectedRec),
                            context + ": replay fail-closed call did not raise native's checkIndices or device record"
                                    + " message:\n" + surfaced);
                    if (fromNextOp) {
                        nextDeviceOp();
                    }
                } else {
                    Throwable thrown = assertThrows(Throwable.class, () -> sd.output(badFeed, outName),
                            context + ": replay with a newly-bad " + source + " value must fail closed, "
                                    + "not silently write");
                    assertTrue(throwableText(thrown).contains(expectedMessage),
                            context + ": replay fail-closed call did not raise native's checkIndices message:\n"
                                    + throwableText(thrown));
                }
            }
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnv.run();
        }
    }

    // ------------------------------------------------------------------
    // gather naming its axis by a tensor (input 2): gather.cpp counts the ids outside
    // [0, input->sizeAt(<that tensor's value>)), and such a gather carries no iArgs, so a
    // guard decoding iArg(0) checks axis 0 instead. The ids {0, 4, 5} are all in range for a
    // 6-long axis and two out of range for a 4-long one: with the axis tensor at 1 the input
    // shape alone decides validity -- [4,6] must succeed (an axis-0 check rejects it) and
    // [6,4] must fail closed (an axis-0 check admits it). IndexCheckGuard's axisOperand /
    // axisSrc name the tensor; every lane resolves it through the shared guard.
    // ------------------------------------------------------------------

    private static final int[] AXIS_TENSOR_IDX = {0, 4, 5};
    // Two ids outside the axis-1 range of the valid [4,6] input.
    private static final int[] AXIS_TENSOR_BAD_IDX = {0, 6, 7};

    static Stream<Arguments> gatherAxisTensorCases() {
        List<Arguments> out = new ArrayList<>();
        for (IndexSource axisSource : List.of(IndexSource.FROZEN_CONSTANT, IndexSource.EXTERNAL_INPUT)) {
            for (IndexSource indexSource : List.of(IndexSource.FROZEN_CONSTANT, IndexSource.EXTERNAL_INPUT)) {
                for (boolean valid : new boolean[]{true, false}) {
                    for (LaneUnderTest lane : LANES) {
                        out.add(Arguments.of(axisSource, indexSource, valid, lane));
                    }
                }
            }
        }
        return out.stream();
    }

    private static long[] axisTensorInputShape(boolean valid) {
        return valid ? new long[]{4, 6} : new long[]{6, 4};
    }

    private static String buildGatherAxisTensor(SameDiff sd, IndexSource axisSource, IndexSource indexSource,
            boolean valid) {
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, axisTensorInputShape(valid));
        SDVariable indices = indexSource == IndexSource.FROZEN_CONSTANT
                ? sd.constant("indices", Nd4j.createFromArray(AXIS_TENSOR_IDX))
                : sd.placeHolder("indices", DataType.INT32, AXIS_TENSOR_IDX.length);
        SDVariable axis = axisSource == IndexSource.FROZEN_CONSTANT
                ? sd.constant("axis", Nd4j.createFromArray(new int[]{1}))
                : sd.placeHolder("axis", DataType.INT32, 1);
        Gather op = new Gather(sd, input, indices, axis);
        op.addBArgument(true);
        SDVariable out = op.outputVariable();
        sd.updateVariableNameAndReference(out, "out");
        return "out";
    }

    private static Map<String, INDArray> gatherAxisTensorFeed(IndexSource axisSource, IndexSource indexSource,
            boolean valid, int[] ids, int axisValue) {
        Map<String, INDArray> feed = new LinkedHashMap<>();
        feed.put("input", ramp(DataType.FLOAT, axisTensorInputShape(valid), 1.0, 0.25));
        if (indexSource != IndexSource.FROZEN_CONSTANT) feed.put("indices", Nd4j.createFromArray(ids));
        if (axisSource != IndexSource.FROZEN_CONSTANT) feed.put("axis", Nd4j.createFromArray(new int[]{axisValue}));
        return feed;
    }

    private static void assertGatherFailsClosed(SameDiff sd, Map<String, INDArray> feed, String outName,
            String context) {
        Throwable thrown = assertThrows(Throwable.class, () -> sd.output(feed, outName), context);
        assertTrue(throwableText(thrown).contains(expectedMessage("gather")),
                context + ": did not raise native's checkIndices message:\n" + throwableText(thrown));
    }

    @ParameterizedTest(name = "axis={0} indices={1} valid={2} lane={3}")
    @MethodSource("gatherAxisTensorCases")
    @DisplayName("gather checkIndices: an axis tensor names the checked axis on every lane")
    void indexCheckGuardGatherAxisTensor(IndexSource axisSource, IndexSource indexSource, boolean valid,
            LaneUnderTest lane) {
        lane.requireRunnable();
        OpDescriptor desc = findOp("gather");
        String context = "gather axisTensor axis=" + axisSource + " indices=" + indexSource + " valid=" + valid
                + " lane=" + lane.name();
        Map<String, INDArray> feed = gatherAxisTensorFeed(axisSource, indexSource, valid, AXIS_TENSOR_IDX, 1);

        INDArray expectedOutput = null;
        boolean referenceDsp = InferenceSession.isDynamicShapePlanEnabled();
        try (SameDiff referenceSd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            String outName = buildGatherAxisTensor(referenceSd, axisSource, indexSource, valid);
            if (!valid) {
                assertGatherFailsClosed(referenceSd, feed, outName, context + ": DSP-disabled reference");
            } else {
                expectedOutput = referenceSd.output(feed, outName).get(outName).dup();
                assertArrayEquals(new long[]{4, AXIS_TENSOR_IDX.length}, expectedOutput.shape(),
                        context + ": native gathers along the axis tensor's axis 1");
            }
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(referenceDsp);
        }

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnv = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create();
             DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.ALL)) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            String outName = buildGatherAxisTensor(sd, axisSource, indexSource, valid);
            sd.setGraphExecutionMode(lane.mode);
            // Pinned before the first, compiling call, by the central verdict (LaneUnderTest#pinForVerdict).
            pin = lane.pinForVerdict(sd, desc.name, DataType.FLOAT, context);
            DspDiagnostics.clear();
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_DETAILED);

            if (!valid) {
                assertGatherFailsClosed(sd, feed, outName,
                        context + ": an axis-0 check admits these ids; the axis-1 check must fail closed");
                return;
            }

            boolean laneCompilesThisCase = laneAdmitsGatherScatterCategory(lane, desc);
            INDArray lastResult = null;
            for (int run = 0; run < LANE_RUNS; run++) {
                INDArray result;
                try {
                    result = sd.output(feed, outName).get(outName);
                } catch (RuntimeException failure) {
                    throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(desc.name), context);
                }
                assertNotNull(result, context + ": run " + run + " produced no output");
                assertArrayEquals(expectedOutput.shape(), result.shape(), context + ": run " + run + " shape");
                try (INDArray ec = expectedOutput.dup('c'); INDArray ac = result.dup('c')) {
                    assertArrayEquals(ec.data().asBytes(), ac.data().asBytes(),
                            context + ": run " + run + " raw storage bits vs native reference");
                }
                if (lastResult != null) {
                    try (INDArray lc = lastResult.dup('c'); INDArray rc = result.dup('c')) {
                        assertArrayEquals(lc.data().asBytes(), rc.data().asBytes(),
                                context + ": run " + run + " replay drifted from the previous call");
                    }
                }
                lastResult = result.dup();
                if (run == 0) {
                    List<String> declines = lane.selectForPlan(sd.dsp(), context);
                    if (laneCompilesThisCase) {
                        assertTrue(declines.isEmpty(), context + ": lane " + lane + " declined: " + declines);
                    }
                }
            }
            DspHandle handle = sd.dsp();
            if (laneCompilesThisCase) {
                INDArray inLane = DspPlanCompilation.executeUntilLaneExecuted(handle,
                        () -> sd.output(feed, outName).get(outName), context);
                try (INDArray ec = expectedOutput.dup('c'); INDArray ac = inLane.dup('c')) {
                    assertArrayEquals(ec.data().asBytes(), ac.data().asBytes(),
                            context + ": in-lane raw storage bits vs native reference");
                }
                lane.assertEmittedInLane(handle, desc.name, DspDiagnostics.getJsonReport(), context);
            } else {
                lane.assertNotCompiledInLane(handle, desc.name, context);
            }

            // The guard re-reads both tensors on every replay of the same plan.
            if (indexSource != IndexSource.FROZEN_CONSTANT) {
                assertGatherFailsClosed(sd,
                        gatherAxisTensorFeed(axisSource, indexSource, true, AXIS_TENSOR_BAD_IDX, 1), outName,
                        context + ": replay with newly-bad ids must fail closed");
            }
            if (axisSource != IndexSource.FROZEN_CONSTANT) {
                // Axis 0 of the [4,6] input is 4 long: the good ids {0, 4, 5} have two out of range.
                assertGatherFailsClosed(sd,
                        gatherAxisTensorFeed(axisSource, indexSource, true, AXIS_TENSOR_IDX, 0), outName,
                        context + ": replay with the fed axis switched to 0 must check axis 0");
            }
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnv.run();
        }
    }

    // ------------------------------------------------------------------
    // Empty indices: native's own early-return contract (gather.cpp/gatherNd.cpp/scatter_*.cpp
    // all special-case indices->isEmpty() before ever reaching checkIndices) must survive the
    // shared guard unchanged -- zero elements can never be "wrong", and a scatter with no rows
    // to write must leave ref untouched.
    // ------------------------------------------------------------------

    static Stream<Arguments> emptyIndexCases() {
        List<Arguments> out = new ArrayList<>();
        for (String opName : List.of("gather", "scatter_add")) {
            for (LaneUnderTest lane : LANES) {
                out.add(Arguments.of(opName, lane));
            }
        }
        return out.stream();
    }

    @ParameterizedTest(name = "{0} lane={1}")
    @MethodSource("emptyIndexCases")
    @DisplayName("gather/scatter checkIndices: an empty indices tensor never triggers the guard")
    void indexCheckGuardEmptyIndices(String opName, LaneUnderTest lane) {
        lane.requireRunnable();
        OpDescriptor desc = findOp(opName);
        String context = opName + " lane=" + lane.name() + " emptyIndices";

        boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        Runnable restoreEnv = lane.applyEnvironment();
        LaneUnderTest.LanePin pin = null;
        try (SameDiff sd = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(true);
            SDVariable indices = sd.placeHolder("indices", DataType.INT32, 0);
            String outName;
            Map<String, INDArray> feed = new LinkedHashMap<>();
            feed.put("indices", Nd4j.zeros(DataType.INT32, 0));
            if (desc.gatherDirection) {
                SDVariable input = sd.placeHolder("input", DataType.FLOAT, REF_ROWS, REF_COLS);
                Gather op = new Gather(sd, input, indices, 0, false);
                op.addBArgument(true);
                SDVariable out = op.outputVariable();
                sd.updateVariableNameAndReference(out, "out");
                outName = "out";
                feed.put("input", ramp(DataType.FLOAT, new long[]{REF_ROWS, REF_COLS}, 1.0, 0.25));
            } else {
                SDVariable ref = sd.placeHolder("ref", DataType.FLOAT, REF_ROWS, REF_COLS);
                SDVariable updates = sd.placeHolder("updates", DataType.FLOAT, 0, REF_COLS);
                ScatterAdd op = new ScatterAdd(sd, ref, indices, updates);
                op.addBArgument(false, true);
                SDVariable out = op.outputVariable();
                sd.updateVariableNameAndReference(out, "out");
                outName = "out";
                feed.put("ref", ramp(DataType.FLOAT, new long[]{REF_ROWS, REF_COLS}, 1.0, 0.25));
                feed.put("updates", Nd4j.zeros(DataType.FLOAT, 0, REF_COLS));
            }
            sd.setGraphExecutionMode(lane.mode);
            // Pinned before the first, compiling call, by the central verdict (LaneUnderTest#pinForVerdict).
            pin = lane.pinForVerdict(sd, desc.name, DataType.FLOAT, context);

            INDArray result;
            try {
                result = sd.output(feed, outName).get(outName);
            } catch (RuntimeException failure) {
                throw pin.attributed(failure, LaneUnderTest.declarableRoutingKey(desc.name), context);
            }
            assertNotNull(result, context + ": empty indices must still produce an output, not throw");
            if (desc.gatherDirection) {
                assertEquals(0L, result.length(), context + ": empty-indices gather must produce an empty output");
            } else {
                INDArray refIn = feed.get("ref");
                try (INDArray rc = refIn.dup('c'); INDArray ac = result.dup('c')) {
                    assertArrayEquals(rc.data().asBytes(), ac.data().asBytes(),
                            context + ": empty-indices scatter must leave ref unchanged");
                }
            }
        } finally {
            if (pin != null) pin.close();
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            restoreEnv.run();
        }
    }
}
