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

package org.eclipse.deeplearning4j.nd4j.autodiff.opvalidation;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.TestInfo;
import org.nd4j.linalg.BaseNd4jTestWithBackends;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.fail;

public abstract class BaseOpValidation extends BaseNd4jTestWithBackends {

    private DataType initialType = Nd4j.dataType();

    /**
     * The first test (display name + class) after which the device context failed the health
     * probe, together with the probe failure. Null while the context is healthy. Every later
     * test whose own pre-test probe also fails reports this as the origin, so a corrupted
     * context surfaces as a failure attributed to the test that caused it instead of a wall of
     * skips. Platform-tests forks one JVM per test class, so this state is per class.
     */
    private static volatile String corruptingTest = null;
    private static volatile String corruptionCause = null;

    private boolean executionerDebug;
    private boolean executionerVerbose;
    private boolean environmentDebug;
    private boolean environmentVerbose;


    @Override
    public char ordering() {
        return 'c';
    }

    @BeforeEach
    public void beforeClass(TestInfo testInfo) {
        executionerDebug = Nd4j.getExecutioner().isDebug();
        executionerVerbose = Nd4j.getExecutioner().isVerbose();
        environmentDebug = Nd4j.getEnvironment().isDebug();
        environmentVerbose = Nd4j.getEnvironment().isVerbose();

        // Error codes left behind by a previous test's expected failure (e.g. an assertThrows on
        // invalid op arguments) are recoverable - clear them, then prove the device still works.
        String probeFailure = probeDeviceContext();
        if (probeFailure != null) {
            if (corruptingTest != null) {
                fail("Device context is still corrupted before " + describe(testInfo)
                        + ". It was first corrupted by " + corruptingTest + " (" + corruptionCause
                        + "). Probe failure now: " + probeFailure);
            }
            fail("Device context failed the health probe before " + describe(testInfo)
                    + " and no earlier test in this class left it corrupted (backend "
                    + Nd4j.getBackend().getClass().getSimpleName() + "): " + probeFailure);
        }

        Nd4j.setDefaultDataTypes(DataType.DOUBLE, DataType.DOUBLE);
        Nd4j.getRandom().setSeed(123);
    }

    /**
     * Runs after the subclass's own {@code @AfterEach} cleanup. If the device context cannot
     * execute a trivial op after this test, THIS test is the one that corrupted it (typically a
     * sticky CUDA error such as an illegal address) - fail it loudly and record it so every
     * later test points back here.
     */
    @AfterEach
    public void verifyDeviceContextAfterTest(TestInfo testInfo) {
        String probeFailure = probeDeviceContext();
        if (probeFailure != null) {
            if (corruptingTest == null) {
                corruptingTest = describe(testInfo);
                corruptionCause = probeFailure;
            }
            fail(describe(testInfo) + " left the device context corrupted on backend "
                    + Nd4j.getBackend().getClass().getSimpleName()
                    + ": a trivial create+assign failed after the test finished: " + probeFailure);
        }
    }

    /**
     * Tests turn on debug and verbose mode while they run; left on, every later test in the JVM runs
     * and logs in those modes.
     */
    @AfterEach
    public void restoreDiagnosticModes() {
        Nd4j.getExecutioner().enableDebugMode(executionerDebug);
        Nd4j.getExecutioner().enableVerboseMode(executionerVerbose);
        Nd4j.getEnvironment().setDebug(environmentDebug);
        Nd4j.getEnvironment().setVerbose(environmentVerbose);
    }

    /**
     * Clears recoverable native error state, then executes a trivial op and synchronizes so
     * asynchronous device errors surface here.
     *
     * @return null if the context is healthy, otherwise a description of the failure
     */
    private static String probeDeviceContext() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        nativeOps.clearLastError();
        try {
            INDArray test = Nd4j.create(1);
            test.assign(1.0);
            Nd4j.getExecutioner().commit();
            if (nativeOps.lastErrorCode() != 0) {
                return "native error code " + nativeOps.lastErrorCode() + ": " + nativeOps.lastErrorMessage();
            }
            if (test.getDouble(0) != 1.0) {
                return "probe array read back " + test.getDouble(0) + " after assign(1.0)";
            }
            if (test.closeable()) {
                test.close();
            }
            return null;
        } catch (Exception e) {
            int code = nativeOps.lastErrorCode();
            return e.getClass().getSimpleName() + ": " + e.getMessage()
                    + (code != 0 ? " (native error code " + code + ": " + nativeOps.lastErrorMessage() + ")" : "");
        }
    }

    private static String describe(TestInfo testInfo) {
        return testInfo.getTestClass().map(Class::getSimpleName).orElse("?") + "."
                + testInfo.getTestMethod().map(m -> m.getName()).orElse("?")
                + " " + testInfo.getDisplayName();
    }

    /**
     * Forget the recorded corrupting test. Health is re-probed before and after every test
     * regardless, so this only affects the attribution in failure messages.
     */
    public static void resetGpuCorruptedFlag() {
        corruptingTest = null;
        corruptionCause = null;
    }
}
