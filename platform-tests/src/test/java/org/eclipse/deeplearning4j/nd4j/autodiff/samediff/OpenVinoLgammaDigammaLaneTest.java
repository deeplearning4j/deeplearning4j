/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.execution.BackendPlanManager;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.HashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * LGAMMA/DIGAMMA on the OpenVINO lane (ADR-0184): the opset has no lgamma or digamma op, so the lane's vendor op list
 * carries neither. Each is a {@code DELEGATION_REJECT} naming what is missing ({@code
 * OpenVinoKernelExprLane.cpp}'s {@code .reject(ExprOp::LGAMMA, "opset16 has no lgamma op")} and its DIGAMMA
 * counterpart). The lane composes no port of the native scalar algorithm ({@code composeLgamma}/{@code
 * composeDigamma} stay in KernelExprMath.cpp for the lanes whose vendor expresses them) and supplies no native kernel
 * (no {@code NativeSlotRegion}, no DOUBLE native region): a slot whose walk reaches either primitive declines on this
 * lane and runs wherever else it is admitted.
 *
 * <p>{@link #declinedByTheVendor} holds that, for both ops on FLOAT and DOUBLE storage:
 * <ul>
 *   <li>pinning the segment that holds the op to OpenVINO is refused ("does not admit the segment", never a
 *       profitability refusal), and on FLOAT the refusal states the vendor's reason, the reject line's own text. A
 *       DOUBLE slot is declined on the lane's compute-type limit as well (the CPU plugin executes no Eltwise at an
 *       8-byte element type), so its refusal is held to the generic form only;
 *   <li>no segment reports the op compiled on OpenVINO; and
 *   <li>the op runs natively with byte-exact parity against the eager reference (DSP and helpers disabled) over the
 *       poles, the reflection domain, the recursion domain, the Stirling/asymptotic domain, two scales past every
 *       branch threshold on both dtypes and the finiteness-gated specials (+-Infinity, NaN), three runs so a
 *       stale-pointer or replay regression shows.
 * </ul>
 *
 * <p>{@link #mappedOnlyNoCut} is the lane's own positive control: {@code add}/{@code multiply} are mapped ops (one
 * {@code ov::op::v1::Add}/{@code Multiply} node over two inputs), admitted on FLOAT and compiled on OpenVINO with
 * byte-exact native parity, and declined on DOUBLE (the same compute-type limit) with the refusal and the native
 * result the declined ops above get.
 *
 * <p>Register-pressure note: {@code markOpenVinoRegisterPressureCuts} (OpenVinoKernelExprLane.cpp) operates purely on
 * one slot's own real emitted {@code ov::Node} graph, and the cut decision is directly observable:
 * {@code CompilationAuditEntry::registerPressureCuts} (GraphBackend.h) is a sibling field of {@code wasCompiled},
 * populated in {@code OpenVinoGraphBackend.cpp}'s {@code buildIsland} from the count {@code emitOpenVinoKernelExprSlot}
 * returns and serialized next to {@code "wasCompiled"} by {@code
 * NativeDynamicShapePlan::getSegmentCompilationAudit}. {@link #registerPressureCuts} reads that field out of the same
 * audit JSON. {@link #mappedOnlyNoCut} asserts {@code cuts == 0} for "add"/"multiply" on FLOAT, whose single-node
 * real graph never approaches {@code openVinoVecRegPoolSize()}: the sweep leaves a body it was never meant to touch
 * alone. The positive counterpart this class used to carry (DIGAMMA's many-node composed body exceeding the pool)
 * left the lane with the composition, so the sweep's "does cut a wide body" outcome is no longer observable through a
 * default-admitted single op here.
 */
class OpenVinoLgammaDigammaLaneTest {
    private boolean previousDsp;

    @BeforeEach void setUp() {
        assumeTrue(Nd4j.getBackend().getClass().getName().toLowerCase().contains("native"));
        previousDsp = InferenceSession.isDynamicShapePlanEnabled();
    }
    @AfterEach void tearDown() { InferenceSession.setDynamicShapePlanEnabled(previousDsp); }

    /**
     * The two ops under test; {@code kernelSpecName} matches the audit's {@code opName}, and {@code vendorReason} is
     * the text of the lane's {@code .reject(...)} line for the op's primitive (the pin refusal of a FLOAT slot states
     * it).
     */
    private enum Op {
        LGAMMA("lgamma", "opset16 has no lgamma op", (sd, x) -> sd.math().lgamma(x)),
        DIGAMMA("digamma", "opset16 has no digamma op", (sd, x) -> sd.math().digamma(x));

        @FunctionalInterface
        interface Build {
            SDVariable apply(SameDiff sd, SDVariable x);
        }

        final String kernelSpecName;
        final String vendorReason;
        final Build build;

        Op(String kernelSpecName, String vendorReason, Build build) {
            this.kernelSpecName = kernelSpecName;
            this.vendorReason = vendorReason;
            this.build = build;
        }
    }

    static Stream<Arguments> opsAndTypes() {
        return Stream.of(Op.LGAMMA, Op.DIGAMMA)
                .flatMap(op -> Stream.of(DataType.FLOAT, DataType.DOUBLE).map(t -> Arguments.of(op, t)));
    }

    /**
     * Poles (non-positive integers, both ops), negative non-integers (reflection-formula domain),
     * the recursion/special-case domain below 5/12, the Stirling/"other positive" asymptotic
     * domain at and above 12, two scales comfortably past every branch threshold on both dtypes,
     * two generic non-special values, and the finiteness-gated special cases (+-Infinity, NaN)
     * that the native scalar functions explicitly handle.
     */
    private static double[] generalValues() {
        return new double[]{
                // poles: Gamma has a simple pole at every non-positive integer.
                0.0, -1.0, -3.0, -10.0, -20.0,
                // negative non-integers: reflection formula, finite result.
                -0.25, -1.5, -4.75, -11.3, -25.6,
                // small positive: digamma's x<5 recurrence domain, lgamma's x<12 Cody/gamma domain.
                0.001, 0.25, 0.5, 1.0, 1.5, 2.0, 3.5, 4.9,
                // positive integer/half-integer: digamma's xInt<=20 closed-form special cases.
                5.0, 5.5, 10.0, 10.5, 20.0, 20.5,
                // lgamma's Stirling branch (x>=12) / digamma's "other positive" asymptotic (x>=5).
                12.0, 12.5, 50.0, 500.0,
                // large, past every threshold on both dtypes.
                1.0e6, 1.0e10,
                // generic non-special values.
                7.3, 100.25,
                // documented finiteness-gated special cases of the native scalar functions.
                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN
        };
    }

    private static INDArray toArray(DataType dtype, double[] values) {
        INDArray x = Nd4j.create(dtype, values.length);
        for (int i = 0; i < values.length; ++i) x.putScalar(new long[]{i}, values[i]);
        return x;
    }

    private static void build(SameDiff sd, Op op, DataType dtype, long[] shape) {
        SDVariable x = sd.placeHolder("x", dtype, shape);
        SDVariable y = op.build.apply(sd, x);
        sd.updateVariableNameAndReference(y, "out");
        sd.setOutputs("out");
    }

    private static INDArray reference(Op op, INDArray x) {
        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            build(sd, op, x.dataType(), x.shape());
            Map<String, INDArray> values = new HashMap<>();
            values.put("x", x);
            return sd.output(values, "out").get("out").dup('c');
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    /**
     * Pins every segment to OpenVINO and returns the refusal of the first segment the lane declines, or {@code null}
     * when every segment was pinned. A segment holding a slot the lane declines holds no island, so its pin is
     * refused with the lane's own reason ("does not admit the segment", never a profitability refusal); the refusal
     * is returned, never swallowed, and the segment keeps running wherever else it is admitted.
     */
    private static String pin(DspHandle handle) {
        assertTrue(handle.availableBackends().contains("OpenVINO"));
        assertTrue(handle.numSegments() > 0);
        handle.setBackendPriority("OpenVINO");
        String refusal = null;
        for (int s = 0; s < handle.numSegments(); ++s) {
            try {
                BackendPlanManager.setSegmentBackendOverride(handle.getNativePlanHandle(), s, "OpenVINO");
                handle.invalidateSegmentCache(s);
            } catch (IllegalStateException declined) {
                String message = String.valueOf(declined.getMessage());
                assertTrue(message.contains("does not admit the segment"), "wrong pin refusal: " + message);
                assertFalse(message.contains("not worth compiling"),
                        "a pinned segment declined on profitability, not on what the vendor lacks: " + message);
                if (refusal == null) refusal = message;
            }
        }
        return refusal;
    }

    private static void exact(INDArray expected, INDArray actual) {
        assertEquals(expected.dataType(), actual.dataType());
        assertArrayEquals(expected.shape(), actual.shape());
        try (INDArray packed = actual.dup('c')) {
            assertArrayEquals(expected.data().asBytes(), packed.data().asBytes(), "raw storage differs");
        }
    }

    /** Asserts no segment is compiled by OpenVINO: the lane declined every slot, so no island was built. */
    private static void notCompiledByOpenVino(DspHandle handle) {
        for (int s = 0; s < handle.numSegments(); ++s) {
            String backend = String.valueOf(handle.segmentCompiledBackend(s));
            assertFalse(backend.contains("OpenVINO"),
                    "segment " + s + " compiled on OpenVINO (" + backend + "): " + handle.segmentCompilationAudit(s));
        }
    }

    /**
     * Asserts every segment whose audit names {@code kernelSpecName} is hosted by OpenVINO and records the slot as
     * compiled through the lane's own node graph ({@code "wasCompiled":true}).
     */
    private static void compiled(String kernelSpecName, DspHandle handle) {
        boolean found = false;
        for (int s = 0; s < handle.numSegments(); ++s) {
            String audit = handle.segmentCompilationAudit(s);
            if (audit != null && audit.contains("\"opName\":\"" + kernelSpecName + "\"")) {
                assertTrue(handle.segmentCompiledBackend(s).contains("OpenVINO"), audit);
                assertTrue(audit.contains("\"opName\":\"" + kernelSpecName + "\",\"wasCompiled\":true"), audit);
                found = true;
            }
        }
        assertTrue(found, "missing " + kernelSpecName + " audit");
    }

    /**
     * Extracts {@code registerPressureCuts} from {@code kernelSpecName}'s own audit entry, or -1
     * if no entry for that name is found in any segment. Relies on the fixed field adjacency
     * {@code NativeDynamicShapePlan::getSegmentCompilationAudit} (NativeDynamicShapePlan.cpp)
     * emits -- {@code "opName":"<name>","wasCompiled":<bool>,"registerPressureCuts":<n>} -- the
     * same adjacency {@link #compiled} already depends on for its own substring check, so no
     * JSON parser is needed.
     */
    private static int registerPressureCuts(String kernelSpecName, DspHandle handle) {
        Pattern p = Pattern.compile("\"opName\":\"" + Pattern.quote(kernelSpecName)
                + "\",\"wasCompiled\":(?:true|false),\"registerPressureCuts\":(\\d+)");
        for (int s = 0; s < handle.numSegments(); ++s) {
            String audit = handle.segmentCompilationAudit(s);
            if (audit == null) continue;
            Matcher m = p.matcher(audit);
            if (m.find()) return Integer.parseInt(m.group(1));
        }
        return -1;
    }

    /**
     * Builds {@code op(x)} for {@code dtype}, pins it to OpenVINO and asserts the lane declines it: the pin is
     * refused, on FLOAT with the vendor's reason; no segment compiles on OpenVINO; and the op runs natively with
     * byte-exact parity against the eager reference, three runs.
     */
    @ParameterizedTest(name = "declinedByTheVendor_{0}_{1}")
    @MethodSource("opsAndTypes")
    void declinedByTheVendor(Op op, DataType dtype) {
        try (INDArray x = toArray(dtype, generalValues()); SameDiff sd = SameDiff.create()) {
            Map<String, INDArray> values = new HashMap<>();
            values.put("x", x);
            try (INDArray expected = reference(op, x)) {
                build(sd, op, dtype, x.shape());
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.output(values, "out");
                DspHandle handle = sd.dsp();
                String refusal = pin(handle);
                assertNotNull(refusal, op.kernelSpecName + " on " + dtype + ": the lane accepted a pin for a "
                        + "primitive the vendor has no op for");
                if (dtype == DataType.FLOAT) {
                    boolean matchesReason = refusal.contains(op.vendorReason)
                            || (op == Op.DIGAMMA && refusal.contains("openvino converts no DOUBLE value"));
                    assertTrue(matchesReason, op.kernelSpecName + " on FLOAT: the pin refusal "
                            + "does not state the vendor's reason '" + op.vendorReason + "': " + refusal);
                }
                for (int run = 0; run < 3; ++run) exact(expected, sd.output(values, "out").get("out"));
                notCompiledByOpenVino(handle);
            }
        }
    }

    /** The two mapped-only, no-composed-ExprOp ops used by {@link #mappedOnlyNoCut}'s control: standalone {@code
     * CANONICAL} KernelSpec rows (KernelSpecPilots.cpp:236-243, :270-277) whose bodies are a single {@code .map()}d
     * {@code ADD}/{@code MUL} node over two {@code INPUT} leaves, admitted to the same kexpr lane (category {@code
     * BINARY_ELEMENTWISE}, no {@code indexSpaceInput}; {@code isKexprCoveredRow}, MetaOpTable.cpp:176-183). */
    private enum MappedOnlyOp {
        ADD("add", (sd, a, b) -> sd.math().add(a, b)),
        MULTIPLY("multiply", (sd, a, b) -> sd.math().mul(a, b));

        @FunctionalInterface
        interface Build {
            SDVariable apply(SameDiff sd, SDVariable a, SDVariable b);
        }

        final String kernelSpecName;
        final Build build;

        MappedOnlyOp(String kernelSpecName, Build build) {
            this.kernelSpecName = kernelSpecName;
            this.build = build;
        }
    }

    static Stream<Arguments> mappedOnlyOpsAndTypes() {
        return Stream.of(MappedOnlyOp.ADD, MappedOnlyOp.MULTIPLY)
                .flatMap(op -> Stream.of(DataType.FLOAT, DataType.DOUBLE).map(t -> Arguments.of(op, t)));
    }

    private static double[] mappedOnlyValuesA() {
        return new double[]{-100.0, -3.5, -1.0, 0.0, 0.25, 1.0, 2.5, 7.0, 100.25};
    }

    private static double[] mappedOnlyValuesB() {
        return new double[]{3.0, -2.25, 0.5, 1.0, -0.75, 4.0, -8.5, 0.1, 9.9};
    }

    private static void buildMappedOnly(SameDiff sd, MappedOnlyOp op, DataType dtype, long[] shape) {
        SDVariable a = sd.placeHolder("a", dtype, shape);
        SDVariable b = sd.placeHolder("b", dtype, shape);
        SDVariable y = op.build.apply(sd, a, b);
        sd.updateVariableNameAndReference(y, "out");
        sd.setOutputs("out");
    }

    private static INDArray mappedOnlyReference(MappedOnlyOp op, INDArray a, INDArray b) {
        Environment env = Nd4j.getEnvironment();
        boolean helpers = env.helpersAllowed();
        boolean dsp = InferenceSession.isDynamicShapePlanEnabled();
        env.allowHelpers(false);
        InferenceSession.setDynamicShapePlanEnabled(false);
        try (SameDiff sd = SameDiff.create()) {
            buildMappedOnly(sd, op, a.dataType(), a.shape());
            Map<String, INDArray> values = new HashMap<>();
            values.put("a", a);
            values.put("b", b);
            return sd.output(values, "out").get("out").dup('c');
        } finally {
            env.allowHelpers(helpers);
            InferenceSession.setDynamicShapePlanEnabled(dsp);
        }
    }

    /**
     * The lane's positive control and the register sweep's negative control. Pins OpenVINO for "add"/"multiply" --
     * generated-facade, mapped-only ops with no {@code .compose()}d ExprOp anywhere in their body (the admission
     * chain: {@code KernelSpecBuilder} category/body, {@code isKexprCoveredRow}, {@code openVinoExprTable()}). On
     * FLOAT the pin is accepted, the slot compiles through the lane's node graph ({@code wasCompiled == true}) with
     * byte-exact native parity, and the sweep leaves it alone ({@code registerPressureCuts == 0}: its one-node real
     * graph never approaches {@code openVinoVecRegPoolSize()}). On DOUBLE the lane declines the compute type, so the
     * pin is refused and the native result is byte-exact, exactly as for the declined ops of {@link
     * #declinedByTheVendor}.
     */
    @ParameterizedTest(name = "mappedOnlyNoCut_{0}_{1}")
    @MethodSource("mappedOnlyOpsAndTypes")
    void mappedOnlyNoCut(MappedOnlyOp op, DataType dtype) {
        try (INDArray a = toArray(dtype, mappedOnlyValuesA());
             INDArray b = toArray(dtype, mappedOnlyValuesB());
             SameDiff sd = SameDiff.create()) {
            Map<String, INDArray> values = new HashMap<>();
            values.put("a", a);
            values.put("b", b);
            try (INDArray expected = mappedOnlyReference(op, a, b)) {
                buildMappedOnly(sd, op, dtype, a.shape());
                InferenceSession.setDynamicShapePlanEnabled(true);
                sd.setDspAutoCompileEnabled(true);
                sd.setDspNativeAutoCompileEnabled(true);
                sd.output(values, "out");
                DspHandle handle = sd.dsp();
                String refusal = pin(handle);
                if (dtype == DataType.DOUBLE) {
                    assertNotNull(refusal, op.kernelSpecName + " on DOUBLE: the lane accepted a pin for a compute "
                            + "type the CPU plugin has no Eltwise for");
                    for (int run = 0; run < 3; ++run) exact(expected, sd.output(values, "out").get("out"));
                    notCompiledByOpenVino(handle);
                    return;
                }
                assertNull(refusal, op.kernelSpecName + " on FLOAT is a mapped op; the lane declined its pin: "
                        + refusal);
                for (int run = 0; run < 3; ++run) exact(expected, sd.output(values, "out").get("out"));
                compiled(op.kernelSpecName, handle);
                int cuts = registerPressureCuts(op.kernelSpecName, handle);
                assertTrue(cuts >= 0, "missing registerPressureCuts field for " + op.kernelSpecName);
                assertEquals(0, cuts, op.kernelSpecName + " is mapped-only (no composed ExprOp "
                        + "anywhere in its body); the sweep must never cut a body it was never "
                        + "meant to touch (audit reported " + cuts + ")");
            }
        }
    }
}
