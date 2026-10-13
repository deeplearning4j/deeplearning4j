/*
 *  ******************************************************************************
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.eclipse.deeplearning4j.nd4j.linalg.api;

import org.eclipse.deeplearning4j.nd4j.backends.RegisteredBackends;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.autodiff.samediff.execution.GraphExecutionMode;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.api.environment.Nd4jEnvironment;
import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.nativeblas.NativeOps;

import java.util.Properties;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Java contracts required by the native TPU replay lifecycle. */
@Tag(TagNames.TPU)
public class TpuReplayHandleTest {

    private static final String TPU_BACKEND_CLASS = "org.nd4j.linalg.jtpu.JTpuBackend";

    @Test
    public void testTpuModeRoundTrip() {
        assertEquals(13, GraphExecutionMode.TPU.getNativeCode());
        assertEquals(GraphExecutionMode.TPU, GraphExecutionMode.fromNativeCode(13));
    }

    @Test
    public void testTpuExecutionerUsesNativeControlPlane() throws Exception {
        Nd4jBackend backend = RegisteredBackends.require(TPU_BACKEND_CLASS,
                "nd4j-tpu is not on the classpath; run from platform-tests with -Ptest-tpu");

        OpExecutioner executioner = backend.createExecutioner();
        assertNotNull(executioner, "JTpuBackend must create a TPU executioner");
        assertEquals(OpExecutioner.ExecutionerType.TPU, executioner.type());
        assertEquals("org.nd4j.linalg.jtpu.ops.TpuExecutioner", executioner.getClass().getName());

        // Host-native control plane: only NativeOpExecutioner (not DefaultOpExecutioner)
        // publishes the native OpenMP thread count; TpuExecutioner then relabels the backend.
        Properties environment = executioner.getEnvironmentInformation();
        assertEquals("TPU", environment.get(Nd4jEnvironment.BACKEND_KEY));
        assertTrue(environment.containsKey(Nd4jEnvironment.OMP_THREADS_KEY),
                "TpuExecutioner must inherit the host-native NativeOpExecutioner control plane");

        try (OpContext context = executioner.buildContext()) {
            assertNotNull(context);
            assertEquals("org.nd4j.linalg.jtpu.ops.TpuOpContext", context.getClass().getName());
        }

        NativeOps binding = backend.createNativeOps();
        assertEquals("org.nd4j.linalg.jtpu.bindings.Nd4jTpu", binding.getClass().getName());
    }
}
