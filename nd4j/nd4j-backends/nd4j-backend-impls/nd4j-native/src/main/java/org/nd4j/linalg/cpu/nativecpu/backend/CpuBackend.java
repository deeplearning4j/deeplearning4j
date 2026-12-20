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

package org.nd4j.linalg.cpu.nativecpu.backend;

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

public class CpuBackend extends Nd4jBackend {

    private static final Logger log = LoggerFactory.getLogger(CpuBackend.class);
    private final static String LINALG_PROPS = "/nd4j-native.properties";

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
        return BACKEND_PRIORITY_CPU;
    }

    @Override
    public DeviceType nativeBindingKey() {
        return DeviceType.CPU;
    }

    /** CPU work has finished when its op returns. */
    @Override
    public boolean nativeReleaseIsOrdered() {
        return true;
    }

    @Override
    public Resource getConfigurationResource() {
        return new ClassPathResource(LINALG_PROPS, CpuBackend.class.getClassLoader());
    }

    @Override
    public Class getNDArrayClass() {
        return NDArray.class;
    }

    @Override
    public Environment getEnvironment() {
        return CpuEnvironment.getInstance();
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
                String info = buildInfo();
                log.info("Backend build information:\n {} IP: {}", info, ProcessHandle.current().pid());
                Environment env = getEnvironment();
                boolean hasOneDnn = info.contains("HAVE_ONEDNN");
                boolean hasArmCompute = info.contains("HAVE_ARMCOMPUTE");
                boolean hasOpenBlas = info.contains("HAVE_OPENBLAS");
                boolean hasMkl = info.contains("HAVE_MKL");
                log.info("CPU runtime summary: helpersAllowed={} maxThreads={} maxMasterThreads={} "
                                + "compiledHelpers=[onednn={}, armcompute={}, openblas={}, mkl={}]",
                        env.helpersAllowed(), env.maxThreads(), env.maxMasterThreads(),
                        hasOneDnn, hasArmCompute, hasOpenBlas, hasMkl);
            } catch (Throwable t) {
                log.debug("Error logging CPU backend ", t);
            }
        }
    }

    // ============ Multi-Backend Support ============

    @Override
    public List<DeviceDescriptor> discoverDevices() {
        CpuDeviceDescriptor cpuDevice = CpuDeviceDescriptor.fromSystem(getBackendId());
        return Collections.singletonList(cpuDevice);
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
        return "native";
    }

}

