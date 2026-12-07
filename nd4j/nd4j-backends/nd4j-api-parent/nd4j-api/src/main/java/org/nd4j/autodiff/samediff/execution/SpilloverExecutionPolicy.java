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

package org.nd4j.autodiff.samediff.execution;

/**
 * Execution policy for DSP stages whose weights reside in CPU spillover memory
 * ({@link DynamicShapePlan#CPU_SPILLOVER_DEVICE_ID}).
 */
public enum SpilloverExecutionPolicy {
    /**
     * Use {@link SpilloverExecutionCostModel} roofline + PCIe transfer estimates to decide
     * per stage and per runtime input shape whether to execute locally on {@code libnd4jcpu}
     * (low arithmetic intensity: decode GEMV, elementwise, sparse experts) or stream CPU
     * weights H2D into a bounded GPU staging buffer overlapped with prior GPU compute
     * (high arithmetic intensity: large-batch prefill dense matmul).
     */
    AUTO,

    /**
     * Always execute CPU spillover stages locally on {@code libnd4jcpu} without streaming
     * weights to GPU.
     */
    COMPUTE_ON_CPU,

    /**
     * Stream CPU spillover stages to GPU whenever the stage's CPU-resident weights fit inside
     * the configured GPU staging budget and an accelerator backend is active.
     */
    STREAM_TO_GPU
}
