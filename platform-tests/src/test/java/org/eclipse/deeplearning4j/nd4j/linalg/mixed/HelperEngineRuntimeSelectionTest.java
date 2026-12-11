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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Proves the per-helper-engine runtime selection mechanism from ADR-0163: for every helper engine
 * {@link Environment#compiledInHelperEngines()} reports as compiled into this native artifact,
 * disabling it through {@link Environment#setDisabledHelperEngines(String)} makes every op in a
 * representative sweep (conv2d, matmul, reduce_mean -- covering oneDNN/ARM/Accelerate/MPS/cuDNN's
 * eager candidate ops per ADR-0155's family-coverage table) execute without that engine ever
 * appearing in {@link HelperEngineTiming}'s per-op {@code HelperEngines} column, i.e. the op ran
 * its own native implementation rather than that engine's helper. Re-enabling restores the prior
 * set. A name that is not one of the compiled-in helper engines must throw, naming the compiled-in
 * set, rather than being silently ignored.
 *
 * <p>This is deliberately engine-mechanism coverage, not vendor-numerics parity -- the existing
 * {@code *DerivedDelegationParityTest} / {@code OneDnnHelperParityTest} classes already prove each
 * vendor's helper computes the right answer. This class proves the NEW runtime switch actually
 * prevents a helper on the targeted engine from running at all, for every engine the switch can
 * name.</p>
 */
@Isolated("Toggles the process-wide helper-engine selection and op timing")
public class HelperEngineRuntimeSelectionTest {

    private String previousDisabled;
    private String previousPriority;
    private boolean previousAllowed;

    @AfterEach
    void restore() {
        Environment env = Nd4j.getEnvironment();
        if (previousDisabled != null) env.setDisabledHelperEngines(previousDisabled);
        if (previousPriority != null) env.setHelperEnginePriority(previousPriority);
        env.allowHelpers(previousAllowed);
    }

    private void snapshot() {
        Environment env = Nd4j.getEnvironment();
        previousDisabled = env.disabledHelperEngines();
        previousPriority = env.helperEnginePriority();
        previousAllowed = env.helpersAllowed();
        env.allowHelpers(true);
    }

    /** canonical CoreConfig engine name -> HelperEngineTiming's samediff::getEngineName spelling. */
    private static String timingSpelling(String canonicalName) {
        switch (canonicalName) {
            case "cpu": return HelperEngineTiming.CPU;
            case "cuda": return HelperEngineTiming.CUDA;
            case "onednn": return HelperEngineTiming.ONEDNN;
            case "arm": return HelperEngineTiming.ARM;
            case "accelerate": return HelperEngineTiming.ACCELERATE;
            case "mps": return HelperEngineTiming.MPS;
            case "mlir": return HelperEngineTiming.MLIR;
            default: throw new IllegalArgumentException("No HelperEngineTiming spelling for '" + canonicalName + "'");
        }
    }

    private static void runRepresentativeOpSweep() {
        // VALID, stride 1, no padding/dilation: oH = oW = (5 - 2) / 1 + 1 = 4.
        INDArray x = Nd4j.rand(DataType.FLOAT, 1, 2, 5, 5);
        INDArray w = Nd4j.rand(DataType.FLOAT, 3, 2, 2, 2);
        INDArray convOut = Nd4j.createUninitialized(DataType.FLOAT, new long[]{1, 3, 4, 4}, 'c');
        Nd4j.exec(DynamicCustomOp.builder("conv2d")
                .addInputs(x, w)
                .addOutputs(convOut)
                .addIntegerArguments(2, 2, 1, 1, 0, 0, 1, 1, 0, 0, 1)
                .build());

        INDArray a = Nd4j.rand(DataType.FLOAT, 8, 8);
        INDArray b = Nd4j.rand(DataType.FLOAT, 8, 8);
        Nd4j.exec(DynamicCustomOp.builder("matmul").addInputs(a, b).addIntegerArguments(0, 0, 0, 0).build());

        INDArray r = Nd4j.rand(DataType.FLOAT, 6, 6);
        INDArray axes = Nd4j.createFromArray(0, 1);
        INDArray reduceOut = Nd4j.createUninitialized(DataType.FLOAT, new long[]{}, 'c');
        Nd4j.exec(DynamicCustomOp.builder("reduce_mean").addInputs(r, axes).addOutputs(reduceOut).build());

        // SPD matrix for cholesky (exercises cuSOLVER ENGINE_CUDA even when HAVE_CUDNN=OFF).
        INDArray spd = Nd4j.eye(4).castTo(DataType.FLOAT).muli(4.0f).addi(1.0f);
        INDArray cholOut = Nd4j.createUninitialized(DataType.FLOAT, new long[]{4, 4}, 'c');
        Nd4j.exec(DynamicCustomOp.builder("cholesky").addInputs(spd).addOutputs(cholOut).build());
    }

    @Test
    void compiledInHelperEnginesIsNonEmptyAndIncludesTheArtifactsOwnEngine() {
        String compiledIn = Nd4j.getEnvironment().compiledInHelperEngines();
        assertNotNull(compiledIn);
        assertFalse(compiledIn.isEmpty(), "compiledInHelperEngines() must report at least this artifact's own engine");
    }

    @Test
    void unknownHelperEngineNameThrowsAndNamesTheCompiledInSet() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        String compiledIn = env.compiledInHelperEngines();
        RuntimeException thrown = assertThrows(RuntimeException.class,
                () -> env.setDisabledHelperEngines("not_a_real_helper_engine_xyz"));
        String message = thrown.getMessage() == null ? "" : thrown.getMessage();
        for (String engine : compiledIn.split(",")) {
            assertTrue(message.contains(engine),
                    "unknown-engine error should name compiled-in engine '" + engine + "': " + message);
        }
    }

    @Test
    void unknownHelperEnginePriorityNameThrows() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        assertThrows(RuntimeException.class, () -> env.setHelperEnginePriority("not_a_real_helper_engine_xyz"));
    }

    @Test
    void disablingEachCompiledInHelperEngineForcesNativeExecutionThenReEnables() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        String compiledIn = env.compiledInHelperEngines();
        assertFalse(compiledIn.isEmpty());

        // Control: with nothing disabled, which compiled-in engines does the sweep actually run a
        // helper on? An engine that never ran here cannot be proven disabled by its absence below,
        // so at least one must, or every assertion in the loop would hold vacuously.
        env.setDisabledHelperEngines("");
        List<HelperEngineTiming.Row> control = HelperEngineTiming.capture("control", HelperEngineRuntimeSelectionTest::runRepresentativeOpSweep);
        Set<String> observed = new LinkedHashSet<>();
        for (String engine : compiledIn.split(",")) {
            String timingName = timingSpelling(engine);
            for (HelperEngineTiming.Row row : control)
                if (row.ranOn(timingName)) observed.add(engine);
        }
        assertFalse(observed.isEmpty(), "the representative sweep ran no helper on any compiled-in engine ("
                + compiledIn + "), so disabling one proves nothing: " + control);

        for (String engine : compiledIn.split(",")) {
            String timingName = timingSpelling(engine);

            env.setDisabledHelperEngines(engine);
            assertEquals(engine, env.disabledHelperEngines(), "disabledHelperEngines() should echo back '" + engine + "'");

            List<HelperEngineTiming.Row> rows = HelperEngineTiming.capture("disable-" + engine, HelperEngineRuntimeSelectionTest::runRepresentativeOpSweep);
            for (HelperEngineTiming.Row row : rows) {
                assertFalse(row.ranOn(timingName),
                        "engine '" + engine + "' (" + timingName + ") must not run " + row.name + " while disabled: " + row);
            }

            // Re-enable before moving to the next engine so engines are tested independently.
            env.setDisabledHelperEngines("");
            assertEquals("", env.disabledHelperEngines(), "re-enabling should clear the disabled set");
        }
    }

    @Test
    void helperEnginePriorityRoundTripsAndClears() {
        snapshot();
        Environment env = Nd4j.getEnvironment();
        String compiledIn = env.compiledInHelperEngines();
        String firstEngine = compiledIn.split(",")[0];

        assertEquals("", env.helperEnginePriority(), "no override should be set initially in this test");
        env.setHelperEnginePriority(firstEngine);
        assertEquals(firstEngine, env.helperEnginePriority());

        env.clearHelperEnginePriority();
        assertEquals("", env.helperEnginePriority(), "clearHelperEnginePriority() should restore the build-time default order");

        // The mechanism must not break ordinary execution regardless of override state.
        runRepresentativeOpSweep();
    }
}
