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

package org.nd4j.linalg.levelzero.backend;

import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.api.device.CpuDeviceDescriptor;
import org.nd4j.linalg.api.device.DeviceDescriptor;
import org.nd4j.linalg.api.memory.MemoryManager;
import org.nd4j.linalg.api.ops.executioner.OpExecutioner;
import org.nd4j.linalg.cpu.nativecpu.NDArray;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.api.device.DeviceType;
import org.nd4j.linalg.factory.Nd4jBackend;
import org.nd4j.common.io.ClassPathResource;
import org.nd4j.common.io.Resource;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Collections;
import java.util.List;

/**
 * Level Zero is a CPU-family specialization (-DSD_CPU=ON -DSD_LEVEL_ZERO=ON): it reuses the
 * CPU chip's host control plane (NativeOps ABI, DataBuffer, {@code nd4j-cpu-backend-common}'s
 * {@link NDArray}) and adds the graph/levelzero replay/kernel primitives plus the Triton
 * GPU-emitter pipeline (shared with CUDA) targeting Intel GPUs via the Level Zero driver.
 * Device discovery therefore reports a CPU-shaped descriptor until a Level Zero device
 * enumeration helper exists; the backend id distinguishes it from {@code native} at runtime.
 */
public class LevelZeroBackend extends Nd4jBackend {

    private static final Logger log = LoggerFactory.getLogger(LevelZeroBackend.class);
    private final static String LINALG_PROPS = "/nd4j-levelzero.properties";

    @Override
    public boolean isAvailable() {
        return true;
    }

    @Override
    public boolean canRun() {
        //no reliable way (yet!) to determine if running
        return true;
    }

    @Override
    public boolean allowsOrder() {
        return false;
    }

    @Override
    public int getPriority() {
        return BACKEND_PRIORITY_GPU + 18;
    }

    @Override
    public DeviceType nativeBindingKey() {
        return DeviceType.LEVEL_ZERO_GPU;
    }

    @Override
    public Resource getConfigurationResource() {
        return new ClassPathResource(LINALG_PROPS, LevelZeroBackend.class.getClassLoader());
    }

    @Override
    public Class getNDArrayClass() {
        return NDArray.class;
    }

    @Override
    public Environment getEnvironment() {
        return LevelZeroEnvironment.getInstance();
    }

    @Override
    public String buildInfo() {
        StringBuilder sb = new StringBuilder();
        sb.append("PID: " + ProcessHandle.current().pid() + "\n");
        sb.append(Nd4j.getNativeOps().buildInfo());
        return sb.toString();
    }

    @Override
    public void logBackendInit() {
        String logInitProperty = System.getProperty(ND4JSystemProperties.LOG_INITIALIZATION, "true");
        boolean logInit = Boolean.parseBoolean(logInitProperty);

        if(logInit) {
            try {
                log.info("Backend build information:\n {} IP: {}", buildInfo(),ProcessHandle.current().pid());
            } catch (Throwable t) {
                log.debug("Error logging Level Zero backend ", t);
            }
        }
    }

    // ============ Multi-Backend Support ============

    @Override
    public List<DeviceDescriptor> discoverDevices() {
        CpuDeviceDescriptor levelZeroDevice = CpuDeviceDescriptor.fromSystem(getBackendId());
        return Collections.singletonList(levelZeroDevice);
    }

    @Override
    public OpExecutioner createExecutioner() {
        return Nd4j.getExecutioner();
    }

    @Override
    public MemoryManager createMemoryManager() {
        return Nd4j.getMemoryManager();
    }

    @Override
    public String getBackendId() {
        return "levelzero";
    }

}
