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

package org.nd4j.ggml.architecture;

import lombok.extern.slf4j.Slf4j;

import java.util.Collections;
import java.util.Locale;
import java.util.Map;
import java.util.ServiceConfigurationError;
import java.util.ServiceLoader;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Registry for {@link MtpPredictorStrategyProvider} implementations, decoupling bundled MTP
 * predictor selection from trunk architecture inheritance.
 *
 * <p>Built-in providers cover standard NextN families (LLaMA/Qwen2/Qwen3/EXAONE/InternLM/ERNIE/
 * Bailing/LongCat/Step with {@link MtpSpec#standard()}, and MiMo/MiMo-V2 with
 * {@link MtpSpec#hiddenFirst()}). External plugins are discovered automatically via
 * {@link ServiceLoader} from
 * {@code META-INF/services/org.nd4j.ggml.architecture.MtpPredictorStrategyProvider} and can also
 * be registered programmatically at runtime.</p>
 */
@Slf4j
public final class MtpStrategyRegistry {

    private static final Map<String, MtpPredictorStrategyProvider> PROVIDERS = new ConcurrentHashMap<>();

    static {
        registerBuiltIns();
        loadServiceProviders();
    }

    private MtpStrategyRegistry() {
    }

    private static void registerBuiltIns() {
        register(providerFor(
                Set.of("mimo", "mimo2", "mimo_v2", "mimov2"),
                (host, cfg) -> new GenericNextNMtpStrategy("MiMo", host, MtpSpec.hiddenFirst())),
                true);
        register(providerFor(
                Set.of("llama", "llama2", "llama3", "codellama", "yi", "deepseek",
                        "qwen", "qwen2", "qwen3", "internlm", "internlm2", "exaone",
                        "ernie", "bailing", "longcat", "step3p5"),
                (host, cfg) -> {
                    String label = cfg != null && cfg.getArchitectureName() != null
                            ? cfg.getArchitectureName() : "GenericNextN";
                    return new GenericNextNMtpStrategy(label, host, MtpSpec.standard());
                }),
                true);
    }

    private static void loadServiceProviders() {
        ServiceLoader<MtpPredictorStrategyProvider> loader =
                ServiceLoader.load(MtpPredictorStrategyProvider.class);
        for (MtpPredictorStrategyProvider provider : loader) {
            try {
                registerByPriority(provider);
            } catch (Exception | ServiceConfigurationError e) {
                log.warn("Failed to register MtpPredictorStrategyProvider via ServiceLoader: {}",
                        e.getMessage(), e);
            }
        }
    }

    private static void registerByPriority(MtpPredictorStrategyProvider provider) {
        if (provider == null || provider.getSupportedArchitectures() == null) {
            return;
        }
        for (String arch : provider.getSupportedArchitectures()) {
            if (arch == null || arch.isBlank()) {
                continue;
            }
            String key = normalize(arch);
            MtpPredictorStrategyProvider existing = PROVIDERS.get(key);
            if (existing == null || provider.priority() >= existing.priority()) {
                PROVIDERS.put(key, provider);
                log.debug("Registered SPI MtpPredictorStrategyProvider {} for '{}' (priority={})",
                        provider.getClass().getName(), key, provider.priority());
            }
        }
    }

    /**
     * Register a strategy provider for all architectures it declares, overwriting existing entries.
     */
    public static void register(MtpPredictorStrategyProvider provider) {
        register(provider, true);
    }

    /**
     * Register a strategy provider for all architectures it declares.
     *
     * @param overwrite when {@code false}, throws {@link IllegalStateException} if any architecture
     *                  name is already registered
     */
    public static void register(MtpPredictorStrategyProvider provider, boolean overwrite) {
        if (provider == null || provider.getSupportedArchitectures() == null) {
            throw new IllegalArgumentException("MtpPredictorStrategyProvider and its supported architectures must not be null");
        }
        if (!overwrite) {
            for (String arch : provider.getSupportedArchitectures()) {
                if (arch != null && PROVIDERS.containsKey(normalize(arch))) {
                    throw new IllegalStateException("MTP strategy already registered for architecture: " + arch);
                }
            }
        }
        for (String arch : provider.getSupportedArchitectures()) {
            if (arch != null && !arch.isBlank()) {
                PROVIDERS.put(normalize(arch), provider);
            }
        }
    }

    /**
     * Register a strategy provider for a single architecture name, replacing any prior registration.
     */
    public static void register(String architectureName, MtpPredictorStrategyProvider provider) {
        if (architectureName == null || architectureName.isBlank() || provider == null) {
            throw new IllegalArgumentException("Architecture name and provider must be non-null");
        }
        PROVIDERS.put(normalize(architectureName), provider);
    }

    /**
     * Remove a registered strategy for {@code architectureName}.
     */
    public static MtpPredictorStrategyProvider unregister(String architectureName) {
        if (architectureName == null) {
            return null;
        }
        return PROVIDERS.remove(normalize(architectureName));
    }

    /**
     * Re-scan {@link ServiceLoader} for newly available {@link MtpPredictorStrategyProvider} plugins.
     */
    public static void reloadPlugins() {
        loadServiceProviders();
    }

    /**
     * Resolve a registered strategy for {@code architectureName}, or {@code null} when none is registered.
     */
    public static MtpPredictorStrategy resolve(String architectureName, MtpBlockHost host, ArchitectureConfig config) {
        if (architectureName == null || architectureName.isBlank() || host == null) {
            return null;
        }
        MtpPredictorStrategyProvider provider = PROVIDERS.get(normalize(architectureName));
        return provider != null ? provider.create(host, config) : null;
    }

    /**
     * Whether a strategy provider is registered for {@code architectureName}.
     */
    public static boolean hasStrategy(String architectureName) {
        return architectureName != null && PROVIDERS.containsKey(normalize(architectureName));
    }

    /**
     * Unmodifiable view of all registered architecture keys.
     */
    public static Set<String> getRegisteredArchitectures() {
        return Collections.unmodifiableSet(PROVIDERS.keySet());
    }

    private static String normalize(String name) {
        return name.toLowerCase(Locale.ROOT);
    }

    @FunctionalInterface
    private interface StrategyFactory {
        MtpPredictorStrategy create(MtpBlockHost host, ArchitectureConfig config);
    }

    private static MtpPredictorStrategyProvider providerFor(Set<String> archs, StrategyFactory factory) {
        return new MtpPredictorStrategyProvider() {
            @Override
            public Set<String> getSupportedArchitectures() {
                return archs;
            }

            @Override
            public MtpPredictorStrategy create(MtpBlockHost host, ArchitectureConfig config) {
                return factory.create(host, config);
            }
        };
    }
}
