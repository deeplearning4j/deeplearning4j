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

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeFalse;

/**
 * ADR-0201 Decision 7 item 8: a plan whose execution mode no compiled-in graph backend resolves fails with status 50,
 * and the failure names the category and the compiled-in backends
 * ({@code NativeDynamicShapePlan_segments.cpp describeEmptyGraphBackendChain}).
 *
 * <p>The k13c case: {@code GraphExecutionMode.HEXAGON} (native mode 14) on an artifact without the Hexagon backend.
 * {@code HAVE_HEXAGON_MLIR} is defined only for the nd4j-hexagon artifact, so elsewhere the catalog has no
 * "Hexagon MLIR" row. The failure used to read "(no graph backend is compiled in or resolvable for this execution
 * mode)", which named nothing. It now lists the compiled-in backends and states that none of them resolves mode=14.
 */
class EmptyGraphBackendChainDiagnosticTest {

    private static final String HEXAGON_BACKEND = "Hexagon MLIR";
    /** HexagonBackend's {@code Nd4jBackend#getBackendId()}: the one artifact whose catalog has the Hexagon backend. */
    private static final String HEXAGON_ARTIFACT_ID = "hexagon";
    private static final String NONE_COMPILED_IN = "no graph backend is compiled into this artifact";

    @Test
    void forcedHexagonModeOnAnArtifactWithoutHexagonNamesTheCompiledInBackends() {
        // Keyed on the artifact, not on compiledInGraphBackends(): the nd4j-hexagon binding predates that accessor and
        // reports "" (HexagonEnvironment), so the name list cannot say that Hexagon is compiled in there.
        assumeFalse(HEXAGON_ARTIFACT_ID.equals(Nd4j.getBackend().getBackendId()),
                "nd4j-hexagon compiles the Hexagon backend in, so mode 14 resolves there");
        final String compiledIn = Nd4j.getEnvironment().compiledInGraphBackends();
        final List<String> backends = new ArrayList<>();
        for (String name : compiledIn.split(",")) {
            if (!name.trim().isEmpty()) backends.add(name.trim());
        }
        assumeFalse(backends.contains(HEXAGON_BACKEND),
                "the Hexagon backend is compiled into this artifact (" + compiledIn + "), so mode 14 resolves");

        final boolean previousDsp = InferenceSession.isDynamicShapePlanEnabled();
        InferenceSession.setDynamicShapePlanEnabled(true);
        try (SameDiff sd = SameDiff.create()) {
            final SDVariable x = sd.placeHolder("x", DataType.FLOAT, 8, 4);
            final SDVariable mean = sd.placeHolder("mean", DataType.FLOAT, 4);
            final SDVariable variance = sd.placeHolder("variance", DataType.FLOAT, 4);
            final SDVariable gamma = sd.placeHolder("gamma", DataType.FLOAT, 4);
            final SDVariable beta = sd.placeHolder("beta", DataType.FLOAT, 4);
            sd.nn().batchNorm(x, mean, variance, gamma, beta, 1e-5, 1).rename("out");
            sd.setDspAutoCompileEnabled(true);
            sd.setDspNativeAutoCompileEnabled(true);
            sd.setGraphExecutionMode(GraphExecutionMode.HEXAGON);

            final Map<String, INDArray> feeds = new HashMap<>();
            feeds.put("x", Nd4j.linspace(-2, 2, 32, DataType.FLOAT).reshape(8, 4));
            feeds.put("mean", Nd4j.linspace(-0.5, 0.5, 4, DataType.FLOAT));
            feeds.put("variance", Nd4j.linspace(0.5, 1.5, 4, DataType.FLOAT));
            feeds.put("gamma", Nd4j.linspace(0.5, 1.5, 4, DataType.FLOAT));
            feeds.put("beta", Nd4j.linspace(-0.5, 0.5, 4, DataType.FLOAT));

            Throwable failure = null;
            try {
                sd.output(feeds, "out");
            } catch (AssertionError e) {
                throw e;
            } catch (Throwable t) {
                failure = t;
            }
            assertNotNull(failure, "GraphExecutionMode.HEXAGON on an artifact without the Hexagon backend ("
                    + compiledIn + ") must fail: no compiled-in backend resolves mode 14");
            final String messages = causeChainMessages(failure);
            if (backends.isEmpty()) {
                // The environment reports no compiled-in backend: the native catalog must agree, so the failure names
                // category (a) and lists nothing. An environment that under-reports a non-empty catalog fails here
                // rather than passing the per-backend loop below vacuously.
                assertTrue(messages.contains(NONE_COMPILED_IN),
                        "compiledInGraphBackends() is empty, so the failure must state '" + NONE_COMPILED_IN
                                + "'; otherwise the environment under-reports the catalog: " + messages);
                assertFalse(messages.contains("compiled in: ["),
                        "compiledInGraphBackends() is empty but the native catalog lists backends: " + messages);
            } else {
                assertTrue(messages.contains("resolves mode=14"),
                        "the failure must state that no compiled-in backend resolves mode=14: " + messages);
                assertFalse(messages.contains(NONE_COMPILED_IN),
                        "compiledInGraphBackends() reports " + backends + ", so the failure must not claim none: "
                                + messages);
                for (String backend : backends) {
                    assertTrue(messages.contains(backend),
                            "the failure must list the compiled-in backend '" + backend + "': " + messages);
                }
            }
            assertFalse(messages.contains(HEXAGON_BACKEND),
                    "the Hexagon backend is not compiled in, so the failure must not list it: " + messages);
            assertFalse(messages.contains("compiled in or resolvable"),
                    "the failure must name the category, not the old unspecific text: " + messages);
        } finally {
            InferenceSession.setDynamicShapePlanEnabled(previousDsp);
        }
    }

    private static String causeChainMessages(Throwable failure) {
        final StringBuilder messages = new StringBuilder();
        for (Throwable t = failure; t != null; t = t.getCause()) {
            if (messages.length() > 0) messages.append(" <- ");
            messages.append(t.getClass().getSimpleName()).append(": ").append(t.getMessage());
            if (t.getCause() == t) break;
        }
        return messages.toString();
    }
}
