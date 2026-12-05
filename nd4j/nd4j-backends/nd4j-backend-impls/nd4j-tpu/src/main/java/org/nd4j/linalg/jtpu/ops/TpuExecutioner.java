/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.jtpu.ops;

import org.nd4j.linalg.api.ops.OpContext;
import org.nd4j.linalg.cpu.nativecpu.ops.NativeOpExecutioner;
import org.nd4j.nativeblas.NativeOps;

import java.util.Properties;

/**
 * TPU executioner backed by StableHLO/PJRT.
 *
 * <p>Custom ops, legacy numbered ops and SameDiff DSP segments share one native
 * trait/KernelSpec/StableHLO lowering path; this class adds no dispatch of its own.
 * <ul>
 *   <li>A custom op reaches it through execCustomOp2 and DeclarableOp::execute()'s
 *   "#elif defined(SD_TPU)" branch (TpuEagerExecutor::execute, by descriptor hash).</li>
 *   <li>A legacy op (ScalarOp, ReduceOp, BroadcastOp, RandomOp, ...) goes through the
 *   standard legacy exec* JNI entries inherited from {@link NativeOpExecutioner}, as on
 *   every other backend. The TPU native library implements those entries in
 *   legacy/tpu/NativeOps_execution.cpp, which runs the (family, opNum) tuple through
 *   TpuEagerExecutor::executeLegacy and resolves its row with
 *   KernelSpecRegistry::findLegacy. That is the route Vulkan's legacy entries take
 *   to VulkanEagerExecutor.</li>
 * </ul>
 */
public final class TpuExecutioner extends NativeOpExecutioner {

    public TpuExecutioner() {
        super();
    }

    public TpuExecutioner(NativeOps nativeOps, boolean secondary) {
        super(nativeOps, secondary);
    }

    @Override
    public OpContext buildContext() {
        return new TpuOpContext();
    }

    @Override
    public ExecutionerType type() {
        return ExecutionerType.TPU;
    }

    @Override
    public Properties getEnvironmentInformation() {
        Properties properties = super.getEnvironmentInformation();
        properties.setProperty("backend", "TPU");
        properties.setProperty("runtime", "PJRT");
        properties.setProperty("compiled.graph.format", "StableHLO");
        properties.setProperty("bfloat16.support", "true");
        return properties;
    }
}
