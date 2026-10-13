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
package org.eclipse.deeplearning4j.nd4j.backends;

import org.nd4j.common.config.ND4JClassLoading;
import org.nd4j.linalg.factory.Nd4jBackend;

import java.util.ServiceLoader;

import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * Looks up {@link Nd4jBackend} implementations through the same {@link ServiceLoader} discovery
 * Nd4j uses, so backend smoke tests reach a backend through the abstract {@link Nd4jBackend} API
 * without importing backend-module classes (which only some test profiles put on the classpath).
 *
 * <p>Matching is by provider class name before instantiation, so only the requested backend is
 * constructed; other registered backends are never instantiated by a lookup.</p>
 */
public final class RegisteredBackends {

    private RegisteredBackends() {
    }

    /**
     * @param className fully-qualified backend class name as listed in
     *                  {@code META-INF/services/org.nd4j.linalg.factory.Nd4jBackend}
     * @return a new instance of the registered backend, or null when no such provider is registered
     */
    public static Nd4jBackend byClassName(String className) {
        return ND4JClassLoading.loadService(Nd4jBackend.class).stream()
                .filter(provider -> className.equals(provider.type().getName()))
                .findFirst()
                .map(ServiceLoader.Provider::get)
                .orElse(null);
    }

    /**
     * Like {@link #byClassName(String)} but fails the test when the backend is not SPI-registered
     * on the test classpath.
     */
    public static Nd4jBackend require(String className, String missingHint) {
        Nd4jBackend backend = byClassName(className);
        assertNotNull(backend, className + " is not registered in META-INF/services/"
                + Nd4jBackend.class.getName() + " on the test classpath - " + missingHint);
        return backend;
    }
}
