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
package org.eclipse.deeplearning4j.nd4j.linalg.custom;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.CustomOp;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Red rows for the in-place scatter coherence defect (INC-931a19d023c4): helpers/cuda/scatter.cu brackets the output
 * as WRITE-only (scatterND :605, scatter :949, synchronizeWritables=false) although every kernel reads it --
 * scatterNDFoldAt :425-426 and scatterApplyAt :820/:823 seed from z, and the CopyPws paths (:455, scatter_upd) write
 * only the targeted rows, so the untouched rows must already be device-current.
 *
 * <p>Reached through the public Java API: an OpContext marked in place has no bound outputs, so DeclarableOp::getZ
 * returns input 0 (DeclarableOp.cpp:369-380) and z aliases ref. Inputs are synced only inside setInputArrays
 * (CudaOpContext.java:149-165, OpaqueNDArray.fromINDArray); exec(op, context) does not re-sync (CudaExecutioner
 * :2575-2656; DeviceAwareOpExecutioner transfers only across devices, OpExecutionDelegator.java:424-425), and
 * execCustomOp2 only ticks after execute (NativeOps_customOp.cu:128-145). So a ref written on the host after the
 * context was built reaches the kernel with a stale device copy.
 *
 * <p>Why this fails on the old code: before every exec the test asserts (precondition) that ref is host-newer
 * (dbLocality == -1, NativeOpsHelpers_DataBuffers.cpp:686-698). The old bracket never pushes it, so the kernel folds
 * into / leaves untouched the PREVIOUS iteration's device values and the expected rows differ. With &amp;output in the
 * read list, prepareSpecialUse syncs it first and every row matches. On the CPU backend the same sequence is a
 * control (one buffer, no device copy) and must pass before and after the fix; the precondition is CUDA-only.
 */
@NativeTag
@Tag(TagNames.SMOKE)
public class ScatterInPlaceContextCoherenceTest extends BaseNd4jTestWithBackends {

    /** ref / updates / output: {ALL_INTS, ALL_FLOATS} (scatter_*.cpp and scatter_nd_*.cpp DECLARE_TYPES). */
    private static final DataType[] DATA_TYPES = {
            DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16, DataType.INT, DataType.UINT32,
            DataType.LONG, DataType.UINT64, DataType.HALF, DataType.BFLOAT16, DataType.FLOAT, DataType.DOUBLE};
    /** indices: {ALL_INTS}; types other than INT32/INT64 are widened on-stream by gatherResolveDeviceIndices. */
    private static final DataType[] INDEX_TYPES = {
            DataType.BYTE, DataType.UBYTE, DataType.SHORT, DataType.UINT16, DataType.INT, DataType.UINT32,
            DataType.LONG, DataType.UINT64};
    /** scatter_* (helpers::scatter, bracket :949) and scatter_nd_* (helpers::scatterND, bracket :605). */
    private static final String[] OPS = {
            "scatter_add", "scatter_sub", "scatter_mul", "scatter_div", "scatter_max", "scatter_min", "scatter_upd",
            "scatter_nd_add", "scatter_nd_sub", "scatter_nd_update"};

    private static final int ROWS = 5;
    private static final int COLS = 3;
    /** Distinct targets: rows 0, 2 and 4 are never written, so a stale device copy shows there too. */
    private static final long[] TARGETS = {3, 1};
    /** More than two host writes per context reuse. */
    private static final int ITERATIONS = 4;

    public static Stream<Arguments> cases() {
        List<Arguments> arguments = new ArrayList<>();
        for (Nd4jBackend backend : BaseNd4jTestWithBackends.BACKENDS)
            for (String op : OPS)
                for (DataType type : DATA_TYPES)
                    for (DataType indexType : INDEX_TYPES)
                        arguments.add(Arguments.of(op + "/" + type + "/idx=" + indexType, backend, op, type, indexType));
        return arguments.stream();
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("cases")
    public void reusedInPlaceContextReadsHostWrittenRef(String name, Nd4jBackend backend, String opName,
                                                       DataType type, DataType indexType) throws Exception {
        final boolean nd = opName.startsWith("scatter_nd");
        INDArray ref = Nd4j.create(type, new long[]{ROWS, COLS}, 'c');
        INDArray indices = nd ? Nd4j.create(indexType, new long[]{TARGETS.length, 1}, 'c')
                : Nd4j.create(indexType, new long[]{TARGETS.length}, 'c');
        for (int i = 0; i < TARGETS.length; i++) {
            if (nd) indices.putScalar(new long[]{i, 0}, TARGETS[i]);
            else indices.putScalar(i, TARGETS[i]);
        }
        INDArray updates = Nd4j.create(type, new long[]{TARGETS.length, COLS}, 'c');
        double[] upd = updateValues();
        writeHost(updates, upd);

        CustomOp op = DynamicCustomOp.builder(opName).addInputs(ref, indices, updates).callInplace(true).build();
        OpExecutioner executioner = Nd4j.getExecutioner();
        try (OpContext context = executioner.buildContext()) {
            context.markInplace(true);
            // The only input sync on the Java path happens here, once; every later host write is unsynced.
            context.setInputArrays(ref, indices, updates);
            for (int it = 0; it < ITERATIONS; it++) {
                double[] refValues = refValues(it);
                writeHost(ref, refValues);
                String context0 = name + " iteration=" + it;
                if (executioner.type() == OpExecutioner.ExecutionerType.CUDA) {
                    // Precondition: without it a pass would not prove the read path (390bde 40b2b659).
                    int locality = Nd4j.getNativeOps().dbLocality(ref.data().opaqueBuffer());
                    if (locality != -1)
                        fail(context0 + ": precondition: ref not host-newer (dbLocality=" + locality + ")");
                }
                Nd4j.exec(op, context);
                assertRows(context0, type, expected(opName, refValues, upd), ref);
            }
        }
    }

    /** Even values in [8, 38]: exact in every DATA_TYPES type, divisible by every update, never below an update. */
    private static double[] refValues(int iteration) {
        double[] v = new double[ROWS * COLS];
        for (int k = 0; k < v.length; k++) v[k] = 8 + 2 * ((k + 5 * iteration) % 16);
        return v;
    }

    /** Updates in {1, 2}: ref / u, ref * u (at most 76) and ref - u are exact in every type, unsigned included. */
    private static double[] updateValues() {
        double[] u = new double[TARGETS.length * COLS];
        for (int k = 0; k < u.length; k++) u[k] = 1 + (k % 2);
        return u;
    }

    private static double[] expected(String opName, double[] ref, double[] upd) {
        double[] out = ref.clone();
        for (int i = 0; i < TARGETS.length; i++) {
            for (int c = 0; c < COLS; c++) {
                int z = (int) TARGETS[i] * COLS + c;
                double u = upd[i * COLS + c];
                switch (opName) {
                    case "scatter_add": case "scatter_nd_add": out[z] = out[z] + u; break;
                    case "scatter_sub": case "scatter_nd_sub": out[z] = out[z] - u; break;
                    case "scatter_mul": out[z] = out[z] * u; break;
                    case "scatter_div": out[z] = out[z] / u; break;
                    case "scatter_max": out[z] = Math.max(out[z], u); break;
                    case "scatter_min": out[z] = Math.min(out[z], u); break;
                    case "scatter_upd": case "scatter_nd_update": out[z] = u; break;
                    default: throw new IllegalArgumentException(opName);
                }
            }
        }
        return out;
    }

    /** Element-by-element host write: leaves the device copy stale on CUDA (checked by the precondition). */
    private static void writeHost(INDArray array, double[] values) {
        long cols = array.size(1);
        for (int k = 0; k < values.length; k++) array.putScalar(new long[]{k / cols, k % cols}, values[k]);
    }

    private static void assertRows(String context, DataType type, double[] expected, INDArray actual) {
        assertEquals(type, actual.dataType(), context + ": dtype");
        double[] got = actual.dup('c').castTo(DataType.DOUBLE).data().asDouble();
        assertEquals(expected.length, got.length, context + ": length");
        StringBuilder report = new StringBuilder();
        int mismatches = 0;
        for (int k = 0; k < expected.length; k++) {
            if (expected[k] != got[k] && mismatches++ < 8)
                report.append("\n  [row ").append(k / COLS).append(", col ").append(k % COLS).append("] expected=")
                        .append(expected[k]).append(" actual=").append(got[k]);
        }
        if (mismatches > 0) fail(context + ": " + mismatches + "/" + expected.length + " elements differ:" + report);
    }
}
