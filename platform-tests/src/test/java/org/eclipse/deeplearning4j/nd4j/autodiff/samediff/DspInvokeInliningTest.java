/*
 *  ******************************************************************************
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
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import lombok.extern.slf4j.Slf4j;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.DspPlanAssertions;
import org.nd4j.autodiff.samediff.execution.PlanPhase;
import org.nd4j.autodiff.util.SameDiffUtils;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Invoke;
import org.nd4j.linalg.api.ops.impl.layers.ExternalErrorsFunction;
import org.nd4j.linalg.api.ops.impl.shape.tensorops.TensorArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Collections;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Covers DSP ({@link org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler}) invoke
 * inlining: a {@link Invoke} node in the forward-execution DAG is spliced in place with the
 * invoked sub-function's own (recursively inlined) ops, rather than the compiler bailing on the
 * whole plan whenever an invoke node is present.
 *
 * <p>Every expected value below is computed independently via plain eager {@link INDArray}/scalar
 * arithmetic, never by a second invocation of the same invoke-based graph.</p>
 */
@Slf4j
@Tag(TagNames.FULL_CI)
@DisplayName("DSP invoke inlining")
public class DspInvokeInliningTest {

    private static final int REPLAY_WARMUP_CALLS = 8;

    private SameDiff sd;

    @BeforeEach
    void setUp() {
        Nd4j.getRandom().setSeed(42);
    }

    @AfterEach
    void tearDown() {
        if (sd != null) {
            sd.close();
            sd = null;
        }
    }

    /** Simple invoke: {@code out = invoke(addOne, x) == x + 1}, repeated calls all agree with eager math. */
    @Test
    @DisplayName("Simple invoke compiles under DSP and matches eager math")
    public void testSimpleInvoke() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 6, 6).reshape(2, 3);
        SDVariable x = sd.var("x", xArr);

        sd.defineFunction("addOne", (subSd, inputs, vars) -> {
            SDVariable in = subSd.placeHolder("in", DataType.DOUBLE, 2, 3);
            SDVariable out = in.add("out", 1.0);
            return new SDVariable[]{out};
        });

        SDVariable[] invokeOut = sd.invoke(Invoke.InvokeParams.builder()
                .functionName("addOne")
                .inputs(new SDVariable[]{x})
                .subGraphInputVarNames(new String[]{"in"})
                .subGraphOutputVarNames(new String[]{"out"})
                .build());
        String outName = invokeOut[0].name();

        INDArray expected = xArr.add(1.0);
        Map<String, INDArray> result = sd.output(Collections.emptyMap(), outName);
        assertEquals(expected, result.get(outName));
    }

    /** Nested (non-cyclic) invoke: root invokes level1, level1 invokes level2. */
    @Test
    @DisplayName("Nested invoke (A invokes B) compiles under DSP and matches eager math")
    public void testNestedInvoke() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 6, 6).reshape(2, 3);
        SDVariable x = sd.var("x", xArr);

        sd.defineFunction("level1", (s1, inputs1, vars1) -> {
            s1.defineFunction("level2", (s2, inputs2, vars2) -> {
                SDVariable in2 = s2.placeHolder("in2", DataType.DOUBLE, 2, 3);
                SDVariable out2 = in2.mul("out2", 2.0);
                return new SDVariable[]{out2};
            });

            SDVariable in1 = s1.placeHolder("in1", DataType.DOUBLE, 2, 3);
            SDVariable[] inner = s1.invoke(Invoke.InvokeParams.builder()
                    .functionName("level2")
                    .inputs(new SDVariable[]{in1})
                    .subGraphInputVarNames(new String[]{"in2"})
                    .subGraphOutputVarNames(new String[]{"out2"})
                    .build());
            SDVariable out1 = inner[0].add("out1", 1.0);
            return new SDVariable[]{out1};
        });

        SDVariable[] rootInvoke = sd.invoke(Invoke.InvokeParams.builder()
                .functionName("level1")
                .inputs(new SDVariable[]{x})
                .subGraphInputVarNames(new String[]{"in1"})
                .subGraphOutputVarNames(new String[]{"out1"})
                .build());
        String outName = rootInvoke[0].name();

        INDArray expected = xArr.mul(2.0).add(1.0);
        Map<String, INDArray> result = sd.output(Collections.emptyMap(), outName);
        assertEquals(expected, result.get(outName));
    }

    /**
     * True cycle in the function-name registry: cycleA invokes cycleB, cycleB invokes cycleA
     * back (the SAME {@code sA} instance, closing the loop in {@code expandInvokes}' identity
     * {@code activeStack}). {@code Invoke.doInvoke} calls {@code SameDiff.output(...)}
     * unconditionally with no recursion limit, so this graph cannot terminate on the standard
     * execution path either — compile-only ({@link SameDiff#compileDynamicShapePlan}, which
     * never falls through to execution) must detect and reject it with an
     * {@link IllegalStateException} naming the cycle instead of hanging.
     *
     * <p>{@code SameDiff.invoke(...)} calls {@code Invoke.outputVariables()} eagerly and
     * unguarded at construction time, which resolves {@code subGraphOutputVarNames} against
     * the TARGET function's own variable map immediately — so a cycle cannot be built by
     * having each side's invoke target the OTHER side's own invoke-produced output directly
     * (neither can be constructed first: each needs the other's not-yet-created output to
     * already exist). Instead, each invoke's {@code subGraphOutputVarNames} target is made to
     * exist before that invoke is constructed, while the VALUE chain still genuinely crosses
     * both edges of the cycle: {@code inA} (a real leaf) &rarr; {@code sB}'s invoke-to-cycleA
     * (targeting {@code inA}) produces {@code outB} &rarr; {@code sA}'s invoke-to-cycleB
     * (targeting {@code outB}) produces {@code outA} &rarr; the root's invoke-to-cycleA
     * (targeting {@code outA}). Requesting the root's output therefore walks outA -> (sA's
     * invoke-to-cycleB) -> outB -> (sB's invoke-to-cycleA) -> cycleA again, which is already on
     * {@code expandInvokes}' active stack -- the cycle triggers despite every construction step
     * itself being perfectly acyclic.</p>
     */
    @Test
    @DisplayName("Cyclic invoke chain is rejected with IllegalStateException naming the cycle")
    public void testCyclicInvokeRejected() {
        sd = SameDiff.create();
        SameDiff sA = SameDiff.create();
        SameDiff sB = SameDiff.create();

        SDVariable inA = sA.placeHolder("inA", DataType.DOUBLE, 2, 2);
        SDVariable inB = sB.placeHolder("inB", DataType.DOUBLE, 2, 2);

        sd.putSubFunction("cycleA", sA);
        sA.putSubFunction("cycleB", sB);
        sB.putSubFunction("cycleA", sA);

        // sB invokes cycleA targeting sA's own placeholder "inA" (already exists) -> creates
        // sB's own "outB". This is the cycle edge cycleB -> cycleA, once expanded.
        sB.invoke(Invoke.InvokeParams.builder()
                .functionName("cycleA")
                .inputs(new SDVariable[]{inB})
                .subGraphInputVarNames(new String[]{"inA"})
                .subGraphOutputVarNames(new String[]{"inA"})
                .outputVarNames(new String[]{"outB"})
                .build());

        // sA invokes cycleB targeting sB's "outB" (now exists, from the call above) -> creates
        // sA's own "outA". This is the cycle edge cycleA -> cycleB.
        sA.invoke(Invoke.InvokeParams.builder()
                .functionName("cycleB")
                .inputs(new SDVariable[]{inA})
                .subGraphInputVarNames(new String[]{"inB"})
                .subGraphOutputVarNames(new String[]{"outB"})
                .outputVarNames(new String[]{"outA"})
                .build());

        // The root invokes cycleA targeting sA's "outA" (now exists, from the call above).
        SDVariable rootIn = sd.placeHolder("rootIn", DataType.DOUBLE, 2, 2);
        SDVariable[] rootInvoke = sd.invoke(Invoke.InvokeParams.builder()
                .functionName("cycleA")
                .inputs(new SDVariable[]{rootIn})
                .subGraphInputVarNames(new String[]{"inA"})
                .subGraphOutputVarNames(new String[]{"outA"})
                .outputVarNames(new String[]{"rootOut"})
                .build());
        String outName = rootInvoke[0].name();

        IllegalStateException ex = assertThrows(IllegalStateException.class,
                () -> sd.compileDynamicShapePlan(outName));
        assertTrue(ex.getMessage().contains("cycle detected"), "message was: " + ex.getMessage());
        assertTrue(ex.getMessage().contains("cycleA") && ex.getMessage().contains("cycleB"),
                "message was: " + ex.getMessage());
    }

    /** Invoke whose sub-function's own weight is mutated between calls: resolution must be live. */
    @Test
    @DisplayName("Invoke sub-function variable mutated between calls is resolved live, including after REPLAYING")
    public void testInvokeSubFunctionVariableLiveMutation() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 6, 6).reshape(2, 3);
        SDVariable x = sd.var("x", xArr);

        sd.defineFunction("scaleFn", (subSd, inputs, vars) -> {
            SDVariable in = subSd.placeHolder("in", DataType.DOUBLE, 2, 3);
            SDVariable w = subSd.var("w", Nd4j.valueArrayOf(new long[]{2, 3}, 2.0));
            SDVariable out = in.mul("out", w);
            return new SDVariable[]{out};
        });

        SDVariable[] invokeOut = sd.invoke(Invoke.InvokeParams.builder()
                .functionName("scaleFn")
                .inputs(new SDVariable[]{x})
                .subGraphInputVarNames(new String[]{"in"})
                .subGraphOutputVarNames(new String[]{"out"})
                .build());
        String outName = invokeOut[0].name();

        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            Map<String, INDArray> result = sd.output(Collections.emptyMap(), outName);
            assertEquals(xArr.mul(2.0), result.get(outName), "iteration " + i + " with w=2.0");
        }
        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                "invoke sub-function variable live mutation, before mutation");

        // Mutate the sub-function's own weight after the plan has frozen/is replaying, and
        // confirm the next call observes the new value rather than a stale captured one.
        sd.getFunction("scaleFn").getVariable("w").setArray(Nd4j.valueArrayOf(new long[]{2, 3}, 5.0));
        Map<String, INDArray> resultAfterMutation = sd.output(Collections.emptyMap(), outName);
        assertEquals(xArr.mul(5.0), resultAfterMutation.get(outName),
                "replaying plan must observe the mutated sub-function weight");
    }

    /** Repeated calls on a plain (non-mutated) invoke graph reach the REPLAYING phase. */
    @Test
    @DisplayName("Repeated calls to an invoke-based graph reach REPLAYING")
    public void testInvokeRepeatedCallsReachReplay() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 9, 9).reshape(3, 3);
        SDVariable x = sd.var("x", xArr);

        sd.defineFunction("scaleFn2", (subSd, inputs, vars) -> {
            SDVariable in = subSd.placeHolder("in", DataType.DOUBLE, 3, 3);
            SDVariable out = in.mul("out", 4.0);
            return new SDVariable[]{out};
        });

        SDVariable[] invokeOut = sd.invoke(Invoke.InvokeParams.builder()
                .functionName("scaleFn2")
                .inputs(new SDVariable[]{x})
                .subGraphInputVarNames(new String[]{"in"})
                .subGraphOutputVarNames(new String[]{"out"})
                .build());
        String outName = invokeOut[0].name();

        INDArray expected = xArr.mul(4.0);
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            Map<String, INDArray> result = sd.output(Collections.emptyMap(), outName);
            assertEquals(expected, result.get(outName), "iteration " + i);
        }
        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                "plain invoke graph after " + REPLAY_WARMUP_CALLS + " identical-shape calls");
    }

    /**
     * Invoke placed inside a while-loop body: the inlined nodes must stay inside the loop's
     * frame/block (not get hoisted after it) — otherwise the accumulator would only reflect a
     * single invoke call instead of one call per iteration.
     */
    @Test
    @DisplayName("Invoke inside a while-loop body stays inside the loop and matches eager math")
    public void testInvokeInsideWhileLoop() {
        sd = SameDiff.create();
        sd.defineFunction("incFn", (subSd, inputs, vars) -> {
            SDVariable in = subSd.placeHolder("in", DataType.DOUBLE);
            SDVariable out = in.add("out", 1.0);
            return new SDVariable[]{out};
        });

        SDVariable[] out = sd.whileLoop(new SDVariable[]{sd.constant(3.0), sd.constant(0.0)},
                (s, v) -> v[0].gt(0),
                (s, v) -> {
                    SDVariable[] inc = s.invoke(Invoke.InvokeParams.builder()
                            .functionName("incFn")
                            .inputs(new SDVariable[]{v[1]})
                            .subGraphInputVarNames(new String[]{"in"})
                            .subGraphOutputVarNames(new String[]{"out"})
                            .build());
                    return new SDVariable[]{v[0].sub(1.0), inc[0]};
                });

        // Independent expectation: the loop runs while counter > 0, starting at 3.0, so exactly
        // 3 iterations; the accumulator is invoke(incFn) applied once per iteration, i.e. +1 each
        // time starting from 0.0 => 3.0. If invoke were hoisted out of the loop frame instead of
        // staying inside it, the accumulator would be 1.0 (a single increment), not 3.0.
        assertEquals(3.0, out[1].eval().getDouble(0), 1e-6);
    }

    /**
     * Gradient through invoke: {@code loss = sum(invoke(scaleBy3, x))}, so
     * {@code d(loss)/d(x) == 3} everywhere (independent chain-rule expectation), computed
     * entirely through {@code Invoke.doDiff}'s delegation to the sub-function's own gradient.
     * Repeated calls drive the gradient function's plan to REPLAYING, which also exercises the
     * gradient-of-invoke's own nested invoke (of the sub-function's gradient) under DSP inlining.
     */
    @Test
    @DisplayName("Gradient through invoke matches eager chain rule and reaches REPLAYING")
    public void testGradientThroughInvoke() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 6, 6).reshape(2, 3);
        SDVariable x = sd.var("x", xArr);

        sd.defineFunction("scaleBy3", (subSd, inputs, vars) -> {
            SDVariable in = subSd.placeHolder("in", DataType.DOUBLE, 2, 3);
            SDVariable out = in.mul("out", 3.0);
            return new SDVariable[]{out};
        });

        SDVariable[] invokeOut = sd.invoke(Invoke.InvokeParams.builder()
                .functionName("scaleBy3")
                .inputs(new SDVariable[]{x})
                .subGraphInputVarNames(new String[]{"in"})
                .subGraphOutputVarNames(new String[]{"out"})
                .build());
        SDVariable y = invokeOut[0];
        SDVariable loss = y.sum("loss");

        INDArray expectedGrad = Nd4j.valueArrayOf(xArr.shape(), 3.0);

        Map<String, INDArray> grads = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            grads = sd.calculateGradients(null, Collections.singletonList(x.name()));
            assertEquals(expectedGrad, grads.get(x.name()), "iteration " + i);
        }

        SameDiff gradFn = sd.getFunction("grad");
        assertNotNull(gradFn, "gradient function must have been created");
        DspPlanAssertions.assertPhaseReached(gradFn, PlanPhase.REPLAYING,
                "gradient-through-invoke after " + REPLAY_WARMUP_CALLS + " calls");
    }

    /**
     * Invoke whose sub-function has its own while loop: the loop is structured against the
     * sub-function's own execution DAG (not the parent's) and spliced in as one contiguous
     * block -- see {@code DynamicShapePlanCompiler.expandInvokes}'s use of
     * {@code InferenceSession.loopStructuredOrder} against the sub-function's own DAG, scoped
     * to the sub-function's own names, before any renaming happens. Independent expectation: a
     * counter starting at 3 and decrementing to 0 runs the accumulator exactly 3 times, so
     * {@code out == in + 3}.
     */
    @Test
    @DisplayName("Invoke whose sub-function has its own while loop compiles under DSP and matches eager math")
    public void testInvokeSubFunctionWithWhileLoop() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.scalar(10.0);
        SDVariable x = sd.var("x", xArr);

        sd.defineFunction("loopFn", (subSd, inputs, vars) -> {
            SDVariable in = subSd.placeHolder("in", DataType.DOUBLE);
            SDVariable[] loopOut = subSd.whileLoop(
                    new SDVariable[]{subSd.constant(3.0), in},
                    (s, v) -> v[0].gt(0),
                    (s, v) -> new SDVariable[]{v[0].sub(1.0), v[1].add(1.0)});
            SDVariable out = loopOut[1].add("out", 0.0);
            return new SDVariable[]{out};
        });

        SDVariable[] invokeOut = sd.invoke(Invoke.InvokeParams.builder()
                .functionName("loopFn")
                .inputs(new SDVariable[]{x})
                .subGraphInputVarNames(new String[]{"in"})
                .subGraphOutputVarNames(new String[]{"out"})
                .build());
        String outName = invokeOut[0].name();

        INDArray expected = xArr.add(3.0);
        Map<String, INDArray> result = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            result = sd.output(Collections.emptyMap(), outName);
            assertEquals(expected, result.get(outName), "iteration " + i);
        }
        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                "invoke sub-function with its own while loop");
    }

    /**
     * The invoke from {@link #testInvokeSubFunctionWithWhileLoop} -- whose own sub-function has
     * an internal while loop -- placed inside an OUTER while loop too. This exercises
     * {@code rebaseFrame} chaining the sub-loop's frame under the enclosing loop's frame, and
     * the {@code __invoke$<seq>$} prefix keeping the two loops' {@code FrameInfo} values
     * distinct even though both ultimately root at the same outer-loop frame value ({@code
     * FrameInfo.equals()} is structural, not identity-based, so two unprefixed loops rooted at
     * the same parent would otherwise collide). Independent expectation: the outer loop runs 2
     * iterations (starting counter 2.0); each iteration runs the invoked sub-function's own
     * fixed 3-iteration inner loop once, so the accumulator gains 3 per outer iteration:
     * {@code 0 -> 3 -> 6}.
     */
    @Test
    @DisplayName("Invoke whose sub-function has its own while loop, inside an outer while loop, "
            + "compiles under DSP and matches eager math")
    public void testInvokeWithWhileLoopInsideOuterWhileLoop() {
        sd = SameDiff.create();
        sd.defineFunction("loopFn2", (subSd, inputs, vars) -> {
            SDVariable in = subSd.placeHolder("in", DataType.DOUBLE);
            SDVariable[] loopOut = subSd.whileLoop(
                    new SDVariable[]{subSd.constant(3.0), in},
                    (s, v) -> v[0].gt(0),
                    (s, v) -> new SDVariable[]{v[0].sub(1.0), v[1].add(1.0)});
            SDVariable out = loopOut[1].add("out", 0.0);
            return new SDVariable[]{out};
        });

        SDVariable[] outer = sd.whileLoop(new SDVariable[]{sd.constant(2.0), sd.constant(0.0)},
                (s, v) -> v[0].gt(0),
                (s, v) -> {
                    SDVariable[] inc = s.invoke(Invoke.InvokeParams.builder()
                            .functionName("loopFn2")
                            .inputs(new SDVariable[]{v[1]})
                            .subGraphInputVarNames(new String[]{"in"})
                            .subGraphOutputVarNames(new String[]{"out"})
                            .build());
                    return new SDVariable[]{v[0].sub(1.0), inc[0]};
                });
        String outName = outer[1].name();

        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            Map<String, INDArray> result = sd.output(Collections.emptyMap(), outName);
            assertEquals(6.0, result.get(outName).getDouble(0), 1e-6, "iteration " + i);
        }
        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                "invoke with its own while loop nested inside an outer while loop");
    }

    /**
     * Gradient through {@link #testInvokeSubFunctionWithWhileLoop}: {@code loss =
     * sum(invoke(loopFn3, x))}, where {@code loopFn3}'s own while loop increments its input by
     * 1.0 a fixed 3 times. Every step of that chain (three "+1" ops, each with local gradient 1
     * w.r.t. its only data-dependent input, and a constant "-1" step contributing 0) has unit
     * derivative, so {@code d(loss)/d(x) == 1} everywhere (independent chain-rule expectation),
     * computed through the same {@code Invoke.doDiff} delegation as
     * {@link #testGradientThroughInvoke}, now with the sub-function's own control flow
     * structured and spliced rather than falling back to the standard path.
     */
    @Test
    @DisplayName("Gradient through an invoke whose sub-function has its own while loop matches eager chain rule")
    public void testGradientThroughInvokeWithWhileLoop() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 6, 6).reshape(2, 3);
        SDVariable x = sd.var("x", xArr);

        sd.defineFunction("loopFn3", (subSd, inputs, vars) -> {
            SDVariable in = subSd.placeHolder("in", DataType.DOUBLE, 2, 3);
            SDVariable[] loopOut = subSd.whileLoop(
                    new SDVariable[]{subSd.constant(3.0), in},
                    (s, v) -> v[0].gt(0),
                    (s, v) -> new SDVariable[]{v[0].sub(1.0), v[1].add(1.0)});
            SDVariable out = loopOut[1].add("out", 0.0);
            return new SDVariable[]{out};
        });

        SDVariable[] invokeOut = sd.invoke(Invoke.InvokeParams.builder()
                .functionName("loopFn3")
                .inputs(new SDVariable[]{x})
                .subGraphInputVarNames(new String[]{"in"})
                .subGraphOutputVarNames(new String[]{"out"})
                .build());
        SDVariable y = invokeOut[0];
        SDVariable loss = y.sum("loss");

        INDArray expectedGrad = Nd4j.valueArrayOf(xArr.shape(), 1.0);

        Map<String, INDArray> grads = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            grads = sd.calculateGradients(null, Collections.singletonList(x.name()));
            assertEquals(expectedGrad, grads.get(x.name()), "iteration " + i);
        }

        SameDiff gradFn = sd.getFunction("grad");
        assertNotNull(gradFn, "gradient function must have been created");
        DspPlanAssertions.assertPhaseReached(gradFn, PlanPhase.REPLAYING,
                "gradient through invoke whose sub-function has its own while loop after "
                        + REPLAY_WARMUP_CALLS + " calls");
    }

    /**
     * Invoke whose sub-function writes into, and stacks back out of, its own TensorArray.
     * {@code BaseTensorOp} nodes spliced in by invoke inlining get no special-case treatment any
     * more -- they flow into the same {@code requiresDynamic=true}/native list-slot handling
     * (ADR-0152, {@code NativeSlot::isListOp()}/{@code executeListSlot()}) that a top-level
     * TensorArray op already gets, applied generically by step 4 of {@code compile()} to every
     * node in the final execution order regardless of whether it came from the top-level graph
     * or was spliced in. Independent expectation: {@code vstack(in, in * 2)}.
     */
    @Test
    @DisplayName("Invoke whose sub-function uses a TensorArray compiles under DSP and matches eager math")
    public void testInvokeSubFunctionWithTensorArray() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.create(new double[]{1.0, 2.0, 3.0});
        SDVariable x = sd.var("x", xArr);

        sd.defineFunction("listFn", (subSd, inputs, vars) -> {
            SDVariable in = subSd.placeHolder("in", DataType.DOUBLE, 3);
            TensorArray ta = subSd.tensorArray(DataType.DOUBLE);
            SDVariable afterWrite0 = ta.write(ta.getVar(), 0, in);
            SDVariable afterWrite1 = ta.write(afterWrite0, 1, in.mul(2.0));
            SDVariable stacked = ta.stack(afterWrite1);
            SDVariable out = stacked.add("out", 0.0);
            return new SDVariable[]{out};
        });

        SDVariable[] invokeOut = sd.invoke(Invoke.InvokeParams.builder()
                .functionName("listFn")
                .inputs(new SDVariable[]{x})
                .subGraphInputVarNames(new String[]{"in"})
                .subGraphOutputVarNames(new String[]{"out"})
                .build());
        String outName = invokeOut[0].name();

        INDArray expected = Nd4j.vstack(xArr, xArr.mul(2.0));
        Map<String, INDArray> result = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            result = sd.output(Collections.emptyMap(), outName);
            assertEquals(expected, result.get(outName).dup(), "iteration " + i);
        }
        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.SLOT_BY_SLOT,
                "invoke sub-function using a TensorArray");
    }

    /**
     * Invoke whose sub-function contains an {@link ExternalErrorsFunction} (EEF) node, exercised
     * directly as a forward computation (independent of {@code calculateGradients}/{@code
     * Invoke.doDiff}, which is already covered by {@link #testGradientThroughInvoke} and
     * {@link #testGradientThroughInvokeWithWhileLoop}). {@code ExternalErrorsFunction}'s own
     * {@code <arg>-grad} placeholder is only actually created by its {@code doDiff}, which is
     * invoked here directly to construct it deliberately. The spliced EEF node must be routed
     * through {@code identitySlotForExternalErrors} exactly as a top-level one is: the sub-graph
     * output is wired straight to the externally-supplied "mid-grad" value, so independently the
     * result must equal that supplied value exactly, regardless of {@code in}/{@code mid} --
     * the EEF node never computes anything from its own argument, only from its grad placeholder.
     */
    @Test
    @DisplayName("Invoke whose sub-function contains an ExternalErrorsFunction compiles under DSP and matches eager math")
    public void testInvokeSubFunctionWithExternalErrorsFunction() {
        sd = SameDiff.create();
        INDArray xArr = Nd4j.linspace(1, 4, 4).reshape(2, 2);
        SDVariable x = sd.var("x", xArr);
        INDArray gradSupplyArr = Nd4j.linspace(10, 13, 4).reshape(2, 2);
        SDVariable gradSupply = sd.var("gradSupply", gradSupplyArr);

        sd.defineFunction("eefFn", (subSd, inputs, vars) -> {
            SDVariable in = subSd.placeHolder("in", DataType.DOUBLE, 2, 2);
            SDVariable mid = in.mul("mid", 2.0);
            ExternalErrorsFunction fn = SameDiffUtils.externalErrors(subSd, null, mid);
            fn.doDiff(Collections.emptyList());
            SDVariable dummyOut = fn.outputVariable();
            SDVariable out = dummyOut.add("out", 0.0);
            return new SDVariable[]{out};
        });

        SDVariable[] invokeOut = sd.invoke(Invoke.InvokeParams.builder()
                .functionName("eefFn")
                .inputs(new SDVariable[]{x, gradSupply})
                .subGraphInputVarNames(new String[]{"in", "mid-grad"})
                .subGraphOutputVarNames(new String[]{"out"})
                .build());
        String outName = invokeOut[0].name();

        INDArray expected = gradSupplyArr;
        Map<String, INDArray> result = null;
        for (int i = 0; i < REPLAY_WARMUP_CALLS; i++) {
            result = sd.output(Collections.emptyMap(), outName);
            assertEquals(expected, result.get(outName), "iteration " + i);
        }
        DspPlanAssertions.assertPhaseReached(sd, PlanPhase.REPLAYING,
                "invoke sub-function containing an ExternalErrorsFunction");
    }
}
