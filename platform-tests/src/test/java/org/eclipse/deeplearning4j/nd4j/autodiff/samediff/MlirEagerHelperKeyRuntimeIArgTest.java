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
import org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.custom.Tri;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * ADR-0194 section 6d: the CPU-MLIR eager helper cache keys a call by its emission identity, whose iArgs go through
 * the one runtime-IArg projection (compilationSlotDescriptor / compilationIArgs). An iArg the program reads only as
 * a value (markValueOnlyIArgs, RowDispatchSelect.cpp) leaves identity except for its index-width class: the
 * SHAPE_TABLE carries it and is staged from the LIVE iArgs on every execution (MlirCpuGraphBackend.cpp
 * executeCompiledSegment, RuntimeStateStaging::bind). So eager calls that differ only in such a value share one
 * compiled module, and each still reads its own value.
 *
 * <p>tri is the one registered row whose MAP body reads an iArg as a value: iArg 2, the diagonal k
 * (KernelSpecOpTable.cpp, out[r][c] = c &lt;= r + k). Its output is [ROWS, COLS], above the eager element floor
 * (GraphBackendCostModel::clearsEagerElementFloor, 1024).</p>
 *
 * <p>Each helper-cache lookup writes one {@code mlir-eager-key ... result=HIT|MISS|COMPILED ... keyHash=} line
 * (mlirUtils.cpp helperKeyLine). Precondition: some line names op=tri, so the eager helper took the call. Verdict:
 * every lookup on one thread shares one keyHash, there is exactly one COMPILED, and every call's output is its own
 * k's triangle (nothing served with another call's k).</p>
 */
class MlirEagerHelperKeyRuntimeIArgTest {
    private static final long ROWS = 32;
    private static final long COLS = 40;
    /** Diagonals of one index-width class (all narrow), so the projection maps every one to the same class. */
    private static final long[] DIAGONALS = {0, 3, -2, 7};
    private static final Pattern KEY_LINE = Pattern.compile("mlir-eager-key tid=([0-9a-f]+) [^\"]*? result="
            + "(HIT|MISS|COMPILED) op=tri [^\"]*? keyHash=([0-9a-f]+)");

    private static final class Lookup {
        final String tid;
        final String result;
        final String keyHash;

        Lookup(String tid, String result, String keyHash) {
            this.tid = tid;
            this.result = result;
            this.keyHash = keyHash;
        }

        @Override
        public String toString() {
            return "tid=" + tid + " result=" + result + " keyHash=" + keyHash;
        }
    }

    @Test
    void valueOnlyIArgSharesOneEagerModuleAndBindsItsLiveValue() {
        assumeTrue(!Nd4j.backends().isCudaAvailable(), "the CPU-MLIR eager helper is a CPU-artifact helper");
        assumeTrue(Environment.buildInfoDeclares(Nd4j.getBackend().buildInfo(), "HAVE_MLIR"), "HAVE_MLIR");
        final boolean previousHelpers = Nd4j.getEnvironment().helpersAllowed();
        Nd4j.getEnvironment().allowHelpers(true);
        try (DspDiagnostics.Scope scope = DspDiagnostics.scope(DspDiagnostics.COMPILE)) {
            DspDiagnostics.setLevel(DspDiagnostics.LEVEL_FULL);
            DspDiagnostics.clear();
            final List<INDArray> outputs = new ArrayList<>();
            for (long k : DIAGONALS) {
                final INDArray[] result = Nd4j.exec(new Tri(DataType.FLOAT, ROWS, COLS, k));
                outputs.add(result[0]);
            }
            final List<Lookup> lookups = lookups();

            assertFalse(lookups.isEmpty(), "no mlir-eager-key line for tri: the CPU-MLIR eager helper did not take "
                    + "the call, so no eager-admitted row with a value-only iArg exists and this test proves nothing");
            final Set<String> threads = new HashSet<>();
            for (Lookup lookup : lookups) threads.add(lookup.tid);
            assertEquals(1, threads.size(), "every lookup must run on one thread's cache: " + lookups);

            final String keyHash = lookups.get(0).keyHash;
            int compiles = 0;
            for (Lookup lookup : lookups) {
                assertEquals(keyHash, lookup.keyHash, "a value-only iArg split the eager helper key: " + lookups);
                compiles += "COMPILED".equals(lookup.result) ? 1 : 0;
            }
            assertEquals(1, compiles, "one module serves every diagonal: " + lookups);

            for (int call = 0; call < DIAGONALS.length; call++) {
                final long k = DIAGONALS[call];
                final float[] expected = new float[(int) (ROWS * COLS)];
                for (long r = 0; r < ROWS; r++)
                    for (long c = 0; c < COLS; c++)
                        expected[(int) (r * COLS + c)] = c <= r + k ? 1.0f : 0.0f;
                assertArrayEquals(expected, outputs.get(call).dup().data().asFloat(), 0.0f,
                        "tri(k=" + k + "): the shared module must read this call's own diagonal");
            }
        } finally {
            Nd4j.getEnvironment().allowHelpers(previousHelpers);
        }
    }

    /** The tri helper-cache lookups recorded since the last {@link DspDiagnostics#clear()}. */
    private static List<Lookup> lookups() {
        final List<Lookup> lookups = new ArrayList<>();
        final Matcher line = KEY_LINE.matcher(DspDiagnostics.getJsonReport());
        while (line.find()) lookups.add(new Lookup(line.group(1), line.group(2), line.group(3)));
        return lookups;
    }
}
