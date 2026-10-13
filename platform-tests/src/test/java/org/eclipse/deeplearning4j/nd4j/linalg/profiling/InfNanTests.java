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

package org.eclipse.deeplearning4j.nd4j.linalg.profiling;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Execution;
import org.junit.jupiter.api.parallel.ExecutionMode;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.api.ops.executioner.OpExecutionerUtil;
import org.nd4j.linalg.exception.ND4JIllegalStateException;
import org.nd4j.linalg.exception.ND4JOpProfilerException;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.linalg.profiler.ProfilerConfig;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

@NativeTag
@Execution(ExecutionMode.SAME_THREAD)
public class InfNanTests extends BaseNd4jTestWithBackends {


    @BeforeEach
    public void setUp() {
        Nd4j.getExecutioner().setProfilingConfig(ProfilerConfig.builder()
                .checkForINF(true)
                .checkForNAN(true)
                .build());
    }

    @AfterEach
    public void cleanUp() {
        Nd4j.getExecutioner().setProfilingConfig(ProfilerConfig.builder().build());
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInf1(Nd4jBackend backend) {
        assertThrows(ND4JIllegalStateException.class,() -> {
            INDArray x = Nd4j.create(100);

            x.putScalar(2, Float.NEGATIVE_INFINITY);

            OpExecutionerUtil.checkForAny(x);
        });

    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInf2(Nd4jBackend backend) {
        assertThrows(ND4JIllegalStateException.class,() -> {
            INDArray x = Nd4j.create(100);

            x.putScalar(2, Float.NEGATIVE_INFINITY);

            OpExecutionerUtil.checkForAny(x);


        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInf3(Nd4jBackend backend) {
        INDArray x = Nd4j.scalar(Double.NEGATIVE_INFINITY);
        assertThrows(ND4JOpProfilerException.class,() -> {
            OpExecutionerUtil.checkForAny(x);

        });


    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testInf4(Nd4jBackend backend) {
        Nd4j.getExecutioner().setProfilingConfig(ProfilerConfig.builder().build());

        INDArray x = Nd4j.create(100);

        OpExecutionerUtil.checkForAny(x);
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNaN1(Nd4jBackend backend) {
        assertThrows(ND4JIllegalStateException.class,() -> {
            INDArray x = Nd4j.create(100);

            x.putScalar(2, Float.NaN);

            OpExecutionerUtil.checkForAny(x);
        });

    }


    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNaN2(Nd4jBackend backend) {
        assertThrows(ND4JIllegalStateException.class,() -> {
            INDArray x = Nd4j.create(100);

            x.putScalar(2, Float.NaN);

            OpExecutionerUtil.checkForAny(x);
        });

    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNaN3(Nd4jBackend backend) {
        INDArray x = Nd4j.scalar(Double.NaN);
        assertThrows(ND4JOpProfilerException.class,() -> {
            OpExecutionerUtil.checkForAny(x);

        });
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testNaN4(Nd4jBackend backend) {

        INDArray x = Nd4j.scalar(Double.NaN);

        assertThrows(ND4JOpProfilerException.class,() -> {
            OpExecutionerUtil.checkForAny(x);

        });
    }

    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testChecksFollowProfilerConfig(Nd4jBackend backend) {
        INDArray x = Nd4j.create(100);
        x.putScalar(2, Float.NaN);
        x.putScalar(3, Float.NEGATIVE_INFINITY);

        Nd4j.getExecutioner().setProfilingConfig(ProfilerConfig.builder().build());
        OpExecutionerUtil.checkForAny(x);

        Nd4j.getExecutioner().setProfilingConfig(ProfilerConfig.builder().checkForINF(true).build());
        OpExecutionerUtil.checkForNaN(x);
        assertThrows(ND4JOpProfilerException.class, () -> OpExecutionerUtil.checkForInf(x));

        Nd4j.getExecutioner().setProfilingConfig(ProfilerConfig.builder().checkForNAN(true).build());
        OpExecutionerUtil.checkForInf(x);
        assertThrows(ND4JOpProfilerException.class, () -> OpExecutionerUtil.checkForNaN(x));
    }

    /**
     * The BLAS wrappers check their output directly rather than through the profiling hooks, so
     * they must consult the config themselves: a NaN product is the caller's business unless NaN
     * checks were asked for.
     */
    @ParameterizedTest
    @MethodSource("org.nd4j.linalg.BaseNd4jTestWithBackends#configs")
    public void testGemmOutputCheckFollowsProfilerConfig(Nd4jBackend backend) {
        // -inf against weights of both signs: c[0][0] = -inf + inf = NaN
        INDArray a = Nd4j.create(new float[][] {{Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY}, {1f, 1f}});
        INDArray b = Nd4j.create(new float[][] {{1f, 1f}, {-1f, 1f}});
        INDArray c = Nd4j.create(DataType.FLOAT, new long[] {2, 2}, 'f');

        Nd4j.getExecutioner().setProfilingConfig(ProfilerConfig.builder().build());
        a.mmuli(b, c);
        assertTrue(Float.isNaN(c.getFloat(0, 0)), c.toString());
        assertEquals(2f, c.getFloat(1, 1), 0f);

        Nd4j.getExecutioner().setProfilingConfig(ProfilerConfig.builder().checkForNAN(true).build());
        assertThrows(ND4JOpProfilerException.class, () -> a.mmuli(b, c));
    }

    @Override
    public char ordering() {
        return 'c';
    }
}
