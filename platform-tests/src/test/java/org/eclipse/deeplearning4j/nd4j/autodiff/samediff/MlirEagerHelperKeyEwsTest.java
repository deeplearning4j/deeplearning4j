/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.FusedLayerNormBp;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * INC-8937b0e9d3c2 (ADR-0194 section 6c/6d): the CPU-MLIR eager helper cache must not key the element-wise-stride
 * word of a shapeInfo. proc-505 showed one thread compiling fused_layer_norm_bp twice (~23 s each) for calls whose
 * keys differed ONLY in the ews word of the outputs (1 vs -1): identical shape, strides, order and extra word. No
 * graph-backend emitter reads that word, so a key carrying it over-discriminates.
 *
 * <p>Where the two words come from. An array Java builds always carries the recomputed word (1 for a dense
 * array): every Java construction goes through the executioner's createShapeInfo. A DSP plan's output slot is
 * allocated from the op's shape function, and fused_layer_norm_bp's (fused_llm_ops.cpp fusedLayerNormOutputShape)
 * builds it through ConstantShapeHelper::createShapeInfo(dtype, order, rank, shape, extra) into
 * ShapeBuilders::createShapeInfo, which writes ews -1. So, as in proc-505: an eager call with Java outputs, then the
 * same op through a DSP plan, whose slot-by-slot warm-up runs the op on the plan's own outputs.</p>
 *
 * <p>Each helper-cache lookup writes one {@code mlir-eager-key ... result=HIT|MISS|COMPILED ... keyHash=}
 * DSP_DIAG(COMPILE) line (mlirUtils.cpp helperKeyLine, raw layout words), read from
 * {@link DspDiagnostics#getJsonReport()}. The precondition is native's own words: some lookup saw output ews 1 and
 * some saw -1, on one thread. The verdict: every lookup shares the eager call's keyHash, exactly one COMPILED, and
 * the DSP outputs equal the eager outputs bit for bit.</p>
 */
class MlirEagerHelperKeyEwsTest {
    private static final String OP = "fused_layer_norm_bp";
    private static final long ROWS = 130;
    private static final long WIDTH = 48;
    private static final double EPSILON = 1e-5;
    private static final int DSP_CALLS = 4;
    /**
     * One lookup line of {@link #OP}: its thread, result, the raw words of the LAST layout (gradBias; layouts are in
     * argument-mapping order, inputs then outputs) and keyHash. JSON-escaped report text: no quote inside a match.
     */
    private static final Pattern KEY_LINE = Pattern.compile("mlir-eager-key tid=([0-9a-f]+) [^\"]*? result="
            + "(HIT|MISS|COMPILED) op=" + OP + " [^\"]*? layouts=\\d+\\[(?:[^\\]\"]*\\] ; )*\\d+\\[([-0-9,]+)\\]\\]"
            + " alias=[^\"]*? keyHash=([0-9a-f]+)");

    private static final class Lookup {
        final String tid;
        final String result;
        final long outputEws;
        final String keyHash;

        Lookup(String tid, String result, long outputEws, String keyHash) {
            this.tid = tid;
            this.result = result;
            this.outputEws = outputEws;
            this.keyHash = keyHash;
        }

        @Override
        public String toString() {
            return "tid=" + tid + " result=" + result + " outputEws=" + outputEws + " keyHash=" + keyHash;
        }
    }

    @Test
    void outputEwsWordDoesNotSplitTheEagerHelperKey() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "the CPU-MLIR eager helper is a CPU-artifact helper");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_MLIR"), "HAVE_MLIR");
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(true);
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE)) {
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            final INDArray x = Nd4j.rand(DataType.FLOAT, ROWS, WIDTH);
            final INDArray gain = Nd4j.rand(DataType.FLOAT, WIDTH);
            final INDArray bias = Nd4j.rand(DataType.FLOAT, WIDTH);
            final INDArray dy = Nd4j.rand(DataType.FLOAT, ROWS, WIDTH);

            // 1. Eager, with outputs Java allocates (the recomputed ews word, 1).
            DspDiagnostics.clear();
            final INDArray eagerDx = Nd4j.create(DataType.FLOAT, ROWS, WIDTH);
            final INDArray eagerDg = Nd4j.create(DataType.FLOAT, WIDTH);
            final INDArray eagerDb = Nd4j.create(DataType.FLOAT, WIDTH);
            Nd4j.exec(new FusedLayerNormBp(x, gain, dy, bias, eagerDx, eagerDg, eagerDb, EPSILON));
            final List<Lookup> eager = lookups();
            assertFalse(eager.isEmpty(), "no mlir-eager-key line for " + OP + ": the CPU-MLIR eager helper did not "
                    + "take the eager call, so this row tests nothing");

            // 2. The same op through a DSP plan: its warm-up runs the op on the plan's shape-function outputs.
            final SameDiff sd = SameDiff.create();
            final SDVariable vx = sd.placeHolder("x", DataType.FLOAT, ROWS, WIDTH);
            final SDVariable vg = sd.placeHolder("gain", DataType.FLOAT, WIDTH);
            final SDVariable vb = sd.placeHolder("bias", DataType.FLOAT, WIDTH);
            final SDVariable vdy = sd.placeHolder("dy", DataType.FLOAT, ROWS, WIDTH);
            final SDVariable[] grads = new FusedLayerNormBp(sd, vx, vg, vdy, vb, EPSILON).outputVariables();
            grads[0].rename("dLdx");
            grads[1].rename("dLdg");
            grads[2].rename("dLdb");
            sd.setOutputs("dLdx", "dLdg", "dLdb");
            final Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("x", x);
            inputs.put("gain", gain);
            inputs.put("bias", bias);
            inputs.put("dy", dy);
            DspDiagnostics.clear();
            Map<String, INDArray> planned = null;
            for (int call = 0; call < DSP_CALLS; call++) planned = sd.output(inputs, "dLdx", "dLdg", "dLdb");
            final List<Lookup> plan = lookups();

            // Precondition, from native's own words: the eager call saw ews 1, the plan's slot saw -1.
            for (Lookup lookup : eager)
                assertEquals(1L, lookup.outputEws, "the eager call's Java-allocated output must carry ews 1: " + eager);
            boolean planSawUnknownEws = false;
            for (Lookup lookup : plan) planSawUnknownEws |= lookup.outputEws == -1L;
            assertTrue(planSawUnknownEws, "precondition: no plan lookup saw the shape function's ews -1 output ("
                    + "ShapeBuilders::createShapeInfo), so this row tests nothing: eager " + eager + ", plan " + plan);
            final Set<String> threads = new HashSet<>();
            for (Lookup lookup : eager) threads.add(lookup.tid);
            for (Lookup lookup : plan) threads.add(lookup.tid);
            assertEquals(1, threads.size(), "every lookup must run on one thread's cache: " + eager + " / " + plan);

            // Verdict: one key, one compile, the same values.
            final String keyHash = eager.get(eager.size() - 1).keyHash;
            int compiles = 0;
            for (Lookup lookup : eager) compiles += "COMPILED".equals(lookup.result) ? 1 : 0;
            for (Lookup lookup : plan) {
                compiles += "COMPILED".equals(lookup.result) ? 1 : 0;
                assertEquals(keyHash, lookup.keyHash, "INC-8937: the ews word split the helper key; eager " + eager
                        + ", plan " + plan);
                assertEquals("HIT", lookup.result, "INC-8937: the plan's call recompiled; eager " + eager + ", plan "
                        + plan);
            }
            assertEquals(1, compiles, "one module serves both layouts: eager " + eager + ", plan " + plan);
            assertArrayEquals(eagerDx.dup().data().asFloat(), planned.get("dLdx").dup().data().asFloat(), 0.0f,
                    "dLdx: the reused kernel must write the same values into the plan's output");
            assertArrayEquals(eagerDg.dup().data().asFloat(), planned.get("dLdg").dup().data().asFloat(), 0.0f,
                    "dLdg: the reused kernel must write the same values into the plan's output");
            assertArrayEquals(eagerDb.dup().data().asFloat(), planned.get("dLdb").dup().data().asFloat(), 0.0f,
                    "dLdb: the reused kernel must write the same values into the plan's output");
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /** The helper-cache lookups of {@link #OP} recorded since the last {@link DspDiagnostics#clear()}. */
    private static List<Lookup> lookups() {
        final List<Lookup> lookups = new ArrayList<>();
        final Matcher line = KEY_LINE.matcher(DspDiagnostics.getJsonReport());
        while (line.find()) {
            final String[] words = line.group(3).split(",");
            // [rank, extents x rank, strides x rank, extra, ews, order]: ews is the second-to-last word.
            lookups.add(new Lookup(line.group(1), line.group(2), Long.parseLong(words[words.length - 2]),
                    line.group(4)));
        }
        return lookups;
    }
}
