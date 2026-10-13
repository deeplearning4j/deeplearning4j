/*
 *  ******************************************************************************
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

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.internal.InferenceSession;
import org.nd4j.autodiff.samediff.internal.memory.WorkspaceSessionMemMgr;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.ops.transforms.Transforms;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * output() returns copies that belong to the caller. Tearing the session down - the next
 * call, resetSession(), close(), or closing a workspace session manager - releases only
 * session-owned state and must leave every array a caller already holds readable.
 */
@NativeTag
@Tag(TagNames.SAMEDIFF)
public class SameDiffOutputOwnershipTest extends BaseNd4jTestWithBackends {

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testOutputsOutliveSessionTeardown(Nd4jBackend backend) {
        checkOutputsOutliveTeardown(null);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testOutputsOutliveWorkspaceSessionTeardown(Nd4jBackend backend) {
        WorkspaceSessionMemMgr mgr = new WorkspaceSessionMemMgr(1024 * 1024);
        checkOutputsOutliveTeardown(mgr);
    }

    /** With mgr != null, sessions use it and the check also covers closing it. */
    private static void checkOutputsOutliveTeardown(WorkspaceSessionMemMgr mgr) {
        SameDiff sd = SameDiff.create();
        List<INDArray> outputs = new ArrayList<>();
        List<INDArray> expected = new ArrayList<>();
        try {
            SDVariable input = sd.placeHolder("input", DataType.FLOAT, 2, 4);
            INDArray weights = Nd4j.linspace(DataType.FLOAT, -1.0, 0.125, 16).reshape(4, 4);
            SDVariable w = sd.var("w", weights);
            sd.nn.relu("out", sd.mmul("mm", input, w), 0);
            if (mgr != null)
                sd.bindInferenceFactory(graph -> new InferenceSession(graph, mgr));
            // Keep this instance on executeOperations(): without auto-compile there is no plan.
            sd.setDspAutoCompileEnabled(false);

            for (int call = 0; call < 3; call++) {
                runCall(sd, weights, call, outputs, expected);
                assertCallerOutputsIntact(outputs, expected, "output() call " + call);
            }
            InferenceSession session = sd.getSessions().get(Thread.currentThread().getId());
            assertNotNull(session, "Inference created no session for this thread");
            assertNull(session.getDynamicShapePlanExecutor(), "Precondition: the standard path must run, not a DSP plan");
            if (mgr != null)
                assertSame(mgr, session.getMmgr(), "Precondition: the session must use the bound manager");

            sd.resetSession();
            assertCallerOutputsIntact(outputs, expected, "resetSession()");

            // A session recreated after the reset, torn down by close()
            runCall(sd, weights, 3, outputs, expected);
            assertCallerOutputsIntact(outputs, expected, "output() after resetSession()");
            sd.close();
            assertCallerOutputsIntact(outputs, expected, "SameDiff.close()");

            if (mgr != null) {
                mgr.close();
                assertCallerOutputsIntact(outputs, expected, "closing the session memory manager");
            }
        } finally {
            sd.close();
            if (mgr != null)
                mgr.close();
            for (INDArray array : outputs)
                array.close();
            for (INDArray array : expected)
                array.close();
        }
    }

    private static void runCall(SameDiff sd, INDArray weights, int call, List<INDArray> outputs, List<INDArray> expected) {
        INDArray in = Nd4j.linspace(DataType.FLOAT, -1.0 + call, 0.25, 8).reshape(2, 4);
        expected.add(Transforms.relu(in.mmul(weights)));
        INDArray output = sd.output(Collections.singletonMap("input", in), "out").get("out");
        assertNotNull(output, "No output at call " + call);
        assertFalse(output.isAttached(), "Output of call " + call + " is attached to a session workspace");
        outputs.add(output);
    }

    private static void assertCallerOutputsIntact(List<INDArray> outputs, List<INDArray> expected, String after) {
        for (int i = 0; i < outputs.size(); i++) {
            INDArray output = outputs.get(i);
            assertFalse(output.wasClosed(), "The output of call " + i + " was closed by " + after);
            assertEquals(expected.get(i), output, "The output of call " + i + " changed after " + after);
        }
    }
}
