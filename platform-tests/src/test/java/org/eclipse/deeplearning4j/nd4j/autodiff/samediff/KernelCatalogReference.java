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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.shape.Shape;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.eclipse.deeplearning4j.nd4j.autodiff.samediff.KernelCatalogConstruction.*;
import static org.junit.jupiter.api.Assertions.assertFalse;

/**
 * The SameDiff-graph construction recipe and the canonical native reference built on it, MOVED out
 * of {@link KernelSpecLaneRowParityTest} (moved, not copied -- that class now calls through here via
 * a static import, exactly as it does for {@link KernelCatalogConstruction}) so
 * {@link NativeDeclarableDtypeSweepTest} can use the same {@link #nativePrimitiveReferenceOutputs} the lane
 * parity oracle uses, instead of that class's private copy.
 *
 * <p>Every method here takes the lane-free {@link CatalogRow}. {@link CatalogRow#lane} may be
 * {@code null} (the native sweep has no lane concept): the one lane-conditioned step, the identity
 * pad of {@link #buildGenericGraph}, is simply never taken for a {@code null} lane -- the pad is a
 * second member of a compiled lane's own segment and means nothing to a native-only graph.
 *
 * <p><b>What {@link #nativePrimitiveReferenceOutputs} is, and is not.</b> It is the row's op executed
 * through a SameDiff graph with DSP off and platform helpers off: the canonical native kernel body
 * through the graph executor, with the op's output dtypes resolved by its own native shape function
 * ({@link #nativeOutputTypes}). Against an eager {@code Nd4j.exec} of the same op it therefore
 * independently proves the graph path (placeholder typing, output-dtype resolution, executor
 * dispatch, view/alias handling) agrees bit-for-bit with the eager path -- it does NOT supply a
 * second implementation of the op's math. Value independence comes from the dtype ladder in the
 * sweep and from the closed-form oracles in {@link KernelSpecLaneRowParityTest}.
 */
final class KernelCatalogReference {
    private KernelCatalogReference() {}

    /** Seed for the iteration-indexed generator state both the native reference and a compiled run start from. */
    static final long RANDOM_SEED = 12345L;

    /**
     * Native and compiled runs of one iteration draw from the thread's generator (ADR-0126), so a
     * random row compares only when both start from the same state: the native reference
     * advances the generator before the compiled run would otherwise draw.
     */
    static void seedIteration(int iteration) {
        Nd4j.getRandom().setSeed(RANDOM_SEED + iteration);
    }

    /**
     * Canonical native reference: identical primitive math for every lifecycle phase. Every output of the
     * row op, in output order ({@link #outputName}), from the oracle graph ({@link #buildReferenceGraph})
     * with DSP off and helpers off. There is deliberately no single-output form: a caller that read output 0
     * alone would leave every later output of a multi-output row unchecked.
     */
    static INDArray[] nativePrimitiveReferenceOutputs(CatalogRow c, INDArray[] inputs, int iteration) {
        return nativePrimitiveReferenceOutputs(c, inputs, iteration, false);
    }

    /**
     * {@link #nativePrimitiveReferenceOutputs(CatalogRow, INDArray[], int)} with the requested-output-dtype
     * drive of {@link KernelCatalogConstruction#buildEagerOpAtOutputDtype} applied when
     * {@code driveOutputDtype} and the row's dtype cell is its output.
     */
    static INDArray[] nativePrimitiveReferenceOutputs(CatalogRow c, INDArray[] inputs, int iteration,
                                                      boolean driveOutputDtype) {
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        // Canonical native functors are the mathematical authority for KernelSpec
        // rows. oneDNN eltwise backward uses a different approximation to expf.
        Nd4j.getEnvironment().allowHelpers(false);
        try (SameDiff reference = SameDiff.create()) {
            InferenceSession.setDynamicShapePlanEnabled(false);
            SDVariable[] placeholders = buildPlaceholders(reference, c, inputs);
            buildReferenceGraph(reference, c, placeholders, inputs, driveOutputDtype);
            seedIteration(iteration);
            return copies(outputsOf(reference, feedsFor(placeholders, inputs)));
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /**
     * The graph name of the row op's output {@code k}: {@code "out"} for output 0, the one name every
     * single-output caller reads, then {@code "out_<k>"}.
     */
    static String outputName(int k) {
        return k == 0 ? "out" : "out_" + k;
    }

    /**
     * One call of {@code sd} with every graph output requested, in output order ({@link #outputName}).
     * Requesting each one means a lane that elides an unrequested output (ADR-0141) computes it here.
     */
    static INDArray[] outputsOf(SameDiff sd, Map<String, INDArray> feeds) {
        final List<String> names = sd.outputs();
        final Map<String, INDArray> got = sd.output(feeds, names.toArray(new String[0]));
        final INDArray[] values = new INDArray[names.size()];
        for (int k = 0; k < values.length; k++) values[k] = got.get(names.get(k));
        return values;
    }

    /** A detached copy of each array. */
    static INDArray[] copies(INDArray[] arrays) {
        final INDArray[] copies = new INDArray[arrays.length];
        for (int k = 0; k < arrays.length; k++) copies[k] = arrays[k] == null ? null : arrays[k].dup();
        return copies;
    }

    // ── Generic graph construction ──────────────────────────────────────────────

    static SDVariable[] buildPlaceholders(SameDiff sd, CatalogRow c, INDArray[] sample) {
        SDVariable[] placeholders = new SDVariable[sample.length];
        for (int i = 0; i < sample.length; i++) {
            // task #176: a literalIntInput operand (e.g. pad's paddings, split_v's sizes) carries
            // its own fixed INT dtype, independent of c.dtype -- sample[i]'s own dtype (set by
            // operandFor()/literalIntTensor() below) is always right, where c.dtype used to be
            // assumed uniformly right for every operand.
            // A declared value operand the live plan holds as a graph constant
            // (COVERAGE_BUILD_SAMPLE_CONSTANT) is one here too; its content is fixed.
            placeholders[i] = c.sample.constants.contains(i)
                    ? sd.constant("in" + i, sample[i].dup())
                    : sd.placeHolder("in" + i, sample[i].dataType(), sample[i].shape());
        }
        return placeholders;
    }

    static Map<String, INDArray> feedsFor(SDVariable[] placeholders, INDArray[] xs) {
        Map<String, INDArray> feeds = new HashMap<>();
        for (int i = 0; i < placeholders.length; i++)
            if (placeholders[i].isPlaceHolder()) feeds.put(placeholders[i].name(), xs[i]);
        return feeds;
    }

    /** Where the graph a lane runs carries its identity pad. */
    enum Pad {
        /** Input 0 is padded: the row op reads a value its own segment produced. */
        INPUT,
        /** The row op's output is padded instead (see the six-argument overload). */
        OUTPUT,
        /** No pad: the row op alone over the fed operands -- every oracle's graph. */
        NONE
    }

    /** Same identity-pad shape as {@code
     *  KernelExprLaneDtypeParityTest#buildGraph}: pad input 0 with an identity so the row op
     *  reads a value its own segment produced (admission of both members is the central registry's
     *  verdict; no lane-side fusibility floor exists). Numeric storage uses {@code x * 1.0}, BOOL
     *  storage {@code x AND x}. The multiply is native's exact identity, but it is arithmetic: a
     *  device whose float arithmetic flushes subnormals (a declared FloatEnvironment property, e.g.
     *  Vulkan without binary32 DenormPreserve) returns 0 for a subnormal x, so the pad is part of
     *  the graph a lane runs and never of an oracle's ({@link #buildReferenceGraph}). A by-name
     *  {@code DynamicCustomOp} carries no Java dtype rule, so the output dtypes come from the op's
     *  own native shape function evaluated on the case's sample operands. */
    static void buildGenericGraph(SameDiff sd, CatalogRow c, SDVariable[] inputs, INDArray[] sample) {
        buildGenericGraph(sd, c, inputs, sample, false, false);
    }

    /**
     * The oracle's graph: the row op alone over the fed operands, with the same arguments and
     * output dtypes as {@link #buildGenericGraph}. An oracle states the row's answer for exactly
     * the operands fed; a pad evaluated on the reference device would hand the row that device's
     * arithmetic result instead (a flushed subnormal), which the reference-lane oracle, built from
     * the same recipe minus the pad, never does.
     */
    static void buildReferenceGraph(SameDiff sd, CatalogRow c, SDVariable[] inputs, INDArray[] sample,
                                    boolean driveOutputDtype) {
        buildGenericGraph(sd, c, inputs, sample, Pad.NONE, driveOutputDtype);
    }

    /**
     * @param padOutputInstead Coordinator scope addition (ONEDNN_GRAPH relu/hardsigmoid ordered
     *        Maximum/Minimum demotion): pads the row op's own OUTPUT with the identity instead of
     *        input 0 ({@code out = op(in0, ...) * 1.0}, or {@code AND} for BOOL storage) -- same
     *        two-member graph, but the fusible partition starts at the row op
     *        itself instead of at a preceding Multiply, so a lane whose standalone fused form
     *        disagrees with the input-padded run only because of the preceding op's own fusion (not
     *        because the lane itself is wrong) gets a fair, still-unweakened second proof. See
     *        {@link KernelSpecLaneRowParityTest}'s output-padded retry.
     */
    static void buildGenericGraph(SameDiff sd, CatalogRow c, SDVariable[] inputs, INDArray[] sample,
                                  boolean padOutputInstead) {
        buildGenericGraph(sd, c, inputs, sample, padOutputInstead, false);
    }

    /**
     * @param driveOutputDtype request the row's swept dtype as the op's output dtype (see {@link
     *        KernelCatalogConstruction#buildEagerOpAtOutputDtype}); the native shape-function probe
     *        and the graph op carry the identical arguments, so the graph's declared output dtype is
     *        the one the op actually produces.
     */
    static void buildGenericGraph(SameDiff sd, CatalogRow c, SDVariable[] inputs, INDArray[] sample,
                                  boolean padOutputInstead, boolean driveOutputDtype) {
        buildGenericGraph(sd, c, inputs, sample, padOutputInstead ? Pad.OUTPUT : Pad.INPUT, driveOutputDtype);
    }

    private static void buildGenericGraph(SameDiff sd, CatalogRow c, SDVariable[] inputs, INDArray[] sample,
                                          Pad pad, boolean driveOutputDtype) {
        SDVariable[] opInputs = inputs;
        if (pad == Pad.INPUT && inputs.length > 0 && identityPadAdmitted(c, inputs[0].dataType())) {
            opInputs = inputs.clone();
            // task #207: branch on inputs[0]'s own runtime dtype, not c.dtype. select's and
            // where_np's condition operand (operandFor's special cases above, inputIndex==0)
            // is forced to BOOL unconditionally regardless of c.dtype, and buildPlaceholders
            // (above) makes the placeholder's dtype follow sample[0].dataType() exactly --
            // so for those two ops with a non-BOOL c.dtype, inputs[0] is a BOOL SDVariable
            // while c.dtype says otherwise. Keying the identity-pad choice off c.dtype then
            // calls numeric mul(1.0) on a BOOL "in0", which "mul" rejects
            // (IllegalStateException: "... must be an numerical type type; got variable
            // "in0" with non-integer data type BOOL"). The output-padding branch below
            // (padOutputInstead) already gets this right by checking the actual output
            // dtype (outputTypes.get(0)) instead of c.dtype -- mirror that here.
            opInputs[0] = inputs[0].dataType() == DataType.BOOL
                    ? sd.math().and(inputs[0], inputs[0]) : inputs[0].mul(1.0);
        }

        // A row whose scalars seed no TArg passes its own sampleTArgs (the updaters' learning
        // rate/betas/epsilon), as the native coverage probe does.
        double[] defaults = tArgsFor(c, driveOutputDtype);
        long[] iArgValues = iArgsFor(c, driveOutputDtype);
        List<DataType> outputTypes = nativeOutputTypes(c, sample, defaults, iArgValues, driveOutputDtype);
        // effectiveOpNameFor: the real registered op to construct -- a NATIVE_FUSED row's own
        // c.build.opName is its non-constructible row name (e.g. "fused_elementwise_chain/
        // MUL_NO_NAN"), never a registered op; the real op is its FusedBindingProfile's host op.
        DynamicCustomOp op = new DynamicCustomOp(effectiveOpNameFor(c), sd, opInputs, false) {
            @Override
            public List<DataType> calculateOutputDataTypes(List<DataType> inputTypes) {
                return outputTypes;
            }

            // task #176 (Task B cluster 1): split/split_v/unstack/toggle_bits all register
            // their native descriptor with a variable (-1) output count (DECLARE_OP/
            // CUSTOM_OP_IMPL's nOut, e.g. split.cpp's CUSTOM_OP_IMPL(split, 1, -1, ...)) --
            // SameDiff.generateOutputVariableForOp() only resolves that to a concrete count
            // from getNumOutputs() (DifferentialFunction's own default is -1, "unresolved");
            // the descriptor fallback it tries next is the same -1, so leaving this
            // unoverridden throws ND4UnresolvedOutputVariables. outputTypes.size() is already
            // the exact count the op's own native shape function (nativeOutputTypes's probe)
            // reports, so it is always right here, never a guess from opName.
            @Override
            public int getNumOutputs() {
                return outputTypes.size();
            }
        };
        if (defaults.length > 0) op.addTArgument(defaults);
        // task #176: structural IArgs the KernelSpec row itself declares (e.g. reshape's
        // dim0/dim1, strided_slice's begin/end/stride masks) -- addIArgument appends
        // sequentially, so values are laid out by iArgIndex (0..max), not by iArgs' own list
        // order, in case a row's own registration order ever differs from iArgIndex order.
        if (iArgValues.length > 0) op.addIArgument(iArgValues);
        if (c.sample.bArgs.length > 0) op.addBArgument(c.sample.bArgs);
        if (!c.sample.strings.isEmpty()) op.addSArgument(c.sample.strings.toArray(new String[0]));
        if (driveOutputDtype && drivesOutputDtype(c)) op.addDArgument(c.dtype);
        // The cell's own call DArgs (a free-dArg output cell's D_ARG(0)): the lane runs the call the cell is about.
        if (c.callDArgs != null) op.addDArgument(c.callDArgs);
        // A multi-output op (split/split_v/unstack/toggle_bits, moments, top_k, ...) resolves every
        // output in this one outputVariables() call. Each is a graph output under its own name
        // (outputName): output 0 is "out" (the padded value when pad == OUTPUT), output k > 0 is
        // "out_<k>", and sd.outputs() lists them in output order.
        SDVariable[] allOut = op.outputVariables();
        SDVariable rawOut = allOut[0];
        if (pad == Pad.OUTPUT) {
            SDVariable padded = outputTypes.get(0) == DataType.BOOL
                    ? sd.math().and(rawOut, rawOut) : rawOut.mul(1.0);
            padded.rename(outputName(0));
        } else {
            rawOut.rename(outputName(0));
        }
        String[] names = new String[allOut.length];
        names[0] = outputName(0);
        for (int k = 1; k < allOut.length; k++) {
            names[k] = outputName(k);
            allOut[k].rename(names[k]);
        }
        sd.setOutputs(names);
    }

    /**
     * Whether input 0 takes the identity pad. The pad is a second member of the lane's own
     * segment, so it is only built where the registry says the lane emits that member at
     * input 0's storage ({@code mul_scalar}, which {@code inputs[0].mul(1.0)} builds, or
     * {@code boolean_and} for BOOL). A literal operand
     * (eye's shape, lin_space's start) is never padded: its values are part of the slot's
     * identity, and a computed producer would replace them. A row with no lane (the native sweep)
     * has no compiled segment to pad, so it is never padded.
     */
    private static boolean identityPadAdmitted(CatalogRow c, DataType storage) {
        if (c.lane == null) return false;
        if (literalIntRowFor(c, 0) != null) return false;
        String member = storage == DataType.BOOL ? "boolean_and" : "mul_scalar";
        return "CENTRAL_TYPED_ADMISSION".equals(c.lane.coverageVerdict(member, storage));
    }

    static List<DataType> nativeOutputTypes(CatalogRow c, INDArray[] sample, double[] tArgs, long[] iArgs) {
        return nativeOutputTypes(c, sample, tArgs, iArgs, false);
    }

    static List<DataType> nativeOutputTypes(CatalogRow c, INDArray[] sample, double[] tArgs, long[] iArgs,
                                            boolean driveOutputDtype) {
        Double[] boxed = new Double[tArgs.length];
        for (int i = 0; i < tArgs.length; i++) boxed[i] = tArgs[i];
        // effectiveOpNameFor: the probe must build the same real registered op buildGenericGraph
        // will construct below it -- a NATIVE_FUSED row's c.build.opName is its non-constructible
        // row name, never a registered op (see effectiveOpNameFor's javadoc).
        DynamicCustomOp.DynamicCustomOpsBuilder builder = DynamicCustomOp.builder(effectiveOpNameFor(c))
                .addInputs(sample).addFloatingPointArguments(boxed);
        // task #176: a shape fn that derives output shape from an IArg (reshape's dim0/dim1,
        // strided_slice's begin/end/stride masks) needs those IArgs on the probe too, exactly as
        // the real lane-forced graph below will supply them via buildGenericGraph's own
        // op.addIArgument(iArgValues).
        if (iArgs.length > 0) builder.addIntegerArguments(iArgs);
        if (c.sample.bArgs.length > 0) builder.addBooleanArguments(c.sample.bArgs);
        if (!c.sample.strings.isEmpty()) builder.addStringArguments(c.sample.strings);
        DynamicCustomOp probe = builder.build();
        if (driveOutputDtype && drivesOutputDtype(c)) probe.addDArgument(c.dtype);
        if (c.callDArgs != null) probe.addDArgument(c.callDArgs);
        List<DataBuffer> shapes = Nd4j.getExecutioner().calculateOutputShape(probe);
        assertFalse(shapes.isEmpty(), c + ": the native shape function of '" + effectiveOpNameFor(c)
                + "' returned no outputs");
        List<DataType> types = new ArrayList<>(shapes.size());
        for (DataBuffer shape : shapes) types.add(Shape.dataType(shape.asLong()));
        return types;
    }
}
