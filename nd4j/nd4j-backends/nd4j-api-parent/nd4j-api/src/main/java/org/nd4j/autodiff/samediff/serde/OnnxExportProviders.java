/*
 *  ******************************************************************************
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

package org.nd4j.autodiff.samediff.serde;

import org.nd4j.common.config.ND4JClassLoading;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.ServiceConfigurationError;
import java.util.ServiceLoader;

/**
 * Resolves the {@link OnnxExportProvider} implementation through {@link ServiceLoader}, using the same class-loading
 * pattern as the other nd4j-api service lookups ({@link ND4JClassLoading#loadService(Class, ClassLoader)}).
 * <p>
 * Discovery order: the nd4j class loader ({@link ND4JClassLoading#getNd4jClassloader()}), then the class loader that
 * defined {@link OnnxExportProvider} when it differs. The provider found for a class loader is cached for that
 * loader. When no provider is registered the lookup fails with an {@link IllegalStateException} that names the
 * artifact to add ({@value #PROVIDER_ARTIFACT}).
 * <p>
 * GraalVM native image: the provider jar ships {@code META-INF/services/org.nd4j.autodiff.samediff.serde.OnnxExportProvider}
 * plus reflect/resource configuration for it, so the build-time ServiceLoader support registers the implementation.
 */
public final class OnnxExportProviders {

    /** Maven coordinates of the artifact that provides the ONNX exporter. */
    public static final String PROVIDER_ARTIFACT = "org.eclipse.deeplearning4j:samediff-import-onnx";

    /** The service registration file an implementation must ship. */
    public static final String SERVICE_FILE = "META-INF/services/" + OnnxExportProvider.class.getName();

    private static final Object LOCK = new Object();
    private static volatile ClassLoader cachedLoader;
    private static volatile OnnxExportProvider cachedProvider;

    private OnnxExportProviders() {
    }

    /**
     * The registered ONNX export provider.
     *
     * @throws IllegalStateException when no provider is registered (samediff-import-onnx is not on the classpath),
     *                               when a registered provider cannot be instantiated, or when several different
     *                               providers are registered
     */
    public static OnnxExportProvider get() {
        ClassLoader nd4jLoader = ND4JClassLoading.getNd4jClassloader();
        OnnxExportProvider provider = cachedProvider;
        if (provider != null && cachedLoader == nd4jLoader) {
            return provider;
        }
        synchronized (LOCK) {
            if (cachedProvider != null && cachedLoader == nd4jLoader) {
                return cachedProvider;
            }
            provider = find(nd4jLoader);
            ClassLoader apiLoader = OnnxExportProvider.class.getClassLoader();
            if (provider == null && apiLoader != nd4jLoader) {
                provider = find(apiLoader);
            }
            if (provider == null) {
                throw missingProvider(describe(nd4jLoader)
                        + (apiLoader != nd4jLoader ? " and " + describe(apiLoader) : ""));
            }
            cachedLoader = nd4jLoader;
            cachedProvider = provider;
            return provider;
        }
    }

    /**
     * The provider registered for exactly {@code classLoader} (no fallback, no caching).
     *
     * @throws IllegalStateException when no provider is visible through {@code classLoader}
     */
    public static OnnxExportProvider get(ClassLoader classLoader) {
        OnnxExportProvider provider = find(classLoader);
        if (provider == null) {
            throw missingProvider(describe(classLoader));
        }
        return provider;
    }

    /** Whether an ONNX export provider is registered for the nd4j class loader. */
    public static boolean isAvailable() {
        try {
            get();
            return true;
        } catch (IllegalStateException e) {
            return false;
        }
    }

    /**
     * The provider visible through {@code classLoader}, or null when none is registered there.
     *
     * @throws IllegalStateException when a registration exists but cannot be loaded, or when different provider
     *                               classes are registered
     */
    static OnnxExportProvider find(ClassLoader classLoader) {
        ServiceLoader<OnnxExportProvider> loader = ND4JClassLoading.loadService(OnnxExportProvider.class, classLoader);
        Map<String, OnnxExportProvider> byClass = new LinkedHashMap<>();
        Iterator<OnnxExportProvider> iterator = loader.iterator();
        try {
            while (iterator.hasNext()) {
                OnnxExportProvider candidate = iterator.next();
                // The same implementation reachable through two jars (e.g. a duplicated dependency) is one provider.
                byClass.putIfAbsent(candidate.getClass().getName(), candidate);
            }
        } catch (ServiceConfigurationError e) {
            throw new IllegalStateException("An ONNX export provider is registered in " + SERVICE_FILE
                    + " but could not be loaded through " + describe(classLoader) + ": " + e.getMessage()
                    + ". Make sure " + PROVIDER_ARTIFACT + " and nd4j-api are the same version.", e);
        }
        if (byClass.isEmpty()) {
            return null;
        }
        if (byClass.size() > 1) {
            throw new IllegalStateException("Several different ONNX export providers are registered in "
                    + SERVICE_FILE + ": " + new ArrayList<>(byClass.keySet())
                    + ". Keep exactly one (the one shipped by " + PROVIDER_ARTIFACT + ") on the classpath.");
        }
        return byClass.values().iterator().next();
    }

    private static IllegalStateException missingProvider(String searched) {
        return new IllegalStateException("ONNX export is implemented by " + PROVIDER_ARTIFACT
                + ", which is not on the classpath: no " + OnnxExportProvider.class.getName()
                + " is registered in " + SERVICE_FILE + " (searched " + searched + "). Add the dependency "
                + PROVIDER_ARTIFACT + " (same version as nd4j-api) to export SameDiff graphs to ONNX.");
    }

    private static String describe(ClassLoader classLoader) {
        return classLoader == null ? "the bootstrap/system class loader" : "class loader " + classLoader;
    }
}
