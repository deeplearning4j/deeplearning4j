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

package org.nd4j.linalg.jzluda;

import org.nd4j.linalg.jcublas.CudaEnvironment;
import org.nd4j.linalg.jcublas.bindings.Nd4jCuda;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * ZLUDA Environment Configuration
 *
 * <p>ZLUDA translates the CUDA ABI to AMD HIP/ROCm and runs the CUDA libnd4j build through
 * the {@link Nd4jCuda} binding, so every setting is owned by the same native
 * {@code sd::Environment} the CUDA backend uses: this class inherits the full
 * {@link CudaEnvironment} forwarding (device count/current device, limits, Triton, DSP,
 * lifecycle, print and MemoryCounter) instead of keeping Java-side copies that the native
 * runtime never sees. The native runtime is bundled in the platform classifier and is not
 * located through environment variables.</p>
 *
 * <p>The legacy {@code ZLUDA_*} environment variables are still honoured: when set, they are
 * applied to the native Environment once at construction; when unset, the native value
 * (including libnd4j's own environment overrides) stands.</p>
 */
public class ZludaEnvironment extends CudaEnvironment {

    private static final Logger log = LoggerFactory.getLogger(ZludaEnvironment.class);

    private static ZludaEnvironment INSTANCE;

    private final JZludaBackend.ZludaTarget target;

    private ZludaEnvironment() {
        super(Nd4jCuda.Environment.getInstance());
        this.target = JZludaBackend.ZludaTarget.AMD;

        String debugEnv = System.getenv("ZLUDA_DEBUG");
        if (debugEnv != null) {
            setDebug(Boolean.parseBoolean(debugEnv));
        }
        String verboseEnv = System.getenv("ZLUDA_VERBOSE");
        if (verboseEnv != null) {
            setVerbose(Boolean.parseBoolean(verboseEnv));
        }
        String profilingEnv = System.getenv("ZLUDA_PROFILING");
        if (profilingEnv != null) {
            setProfiling(Boolean.parseBoolean(profilingEnv));
        }

        String tadThresholdEnv = System.getenv("ZLUDA_TAD_THRESHOLD");
        if (tadThresholdEnv != null) {
            try {
                setTadThreshold(Integer.parseInt(tadThresholdEnv));
            } catch (NumberFormatException e) {
                log.warn("Invalid ZLUDA_TAD_THRESHOLD value: {}", tadThresholdEnv);
            }
        }

        String elementwiseThresholdEnv = System.getenv("ZLUDA_ELEMENTWISE_THRESHOLD");
        if (elementwiseThresholdEnv != null) {
            try {
                setElementwiseThreshold(Integer.parseInt(elementwiseThresholdEnv));
            } catch (NumberFormatException e) {
                log.warn("Invalid ZLUDA_ELEMENTWISE_THRESHOLD value: {}", elementwiseThresholdEnv);
            }
        }

        String maxThreadsEnv = System.getenv("ZLUDA_MAX_THREADS");
        if (maxThreadsEnv != null) {
            try {
                int threads = Integer.parseInt(maxThreadsEnv);
                setMaxThreads(threads);
                setMaxMasterThreads(threads);
            } catch (NumberFormatException e) {
                log.warn("Invalid ZLUDA_MAX_THREADS value: {}", maxThreadsEnv);
            }
        }

        log.info("ZLUDA Environment initialized with bundled runtime: target={}", target);
    }

    public static synchronized ZludaEnvironment getInstance() {
        if (INSTANCE == null) {
            INSTANCE = new ZludaEnvironment();
        }
        return INSTANCE;
    }

    // ============ ZLUDA-specific methods ============

    /**
     * Get the ZLUDA target backend
     */
    public JZludaBackend.ZludaTarget getTarget() {
        return target;
    }

    /**
     * Check if MIOpen is available (for AMD targets)
     */
    public boolean isMIOpenAvailable() {
        if (target != JZludaBackend.ZludaTarget.AMD) {
            return false;
        }
        // MIOpen and its ROCm user-space closure are carried by the
        // platform classifier and validated when JZludaBackend loads.
        return true;
    }

    @Override
    public String toString() {
        return "ZludaEnvironment{" +
                "target=" + target +
                ", bundledRuntime=true" +
                ", miopen=" + isMIOpenAvailable() +
                '}';
    }
}
