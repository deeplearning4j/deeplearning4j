/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.sdx.aot;

import java.io.IOException;

/**
 * Test-only bridge to the package-private {@link SdxGgufModelPreparer} from platform-tests
 * classes outside {@code org.eclipse.deeplearning4j.sdx.aot}. It lives in the same package
 * (test sources share the classpath with the sdx-aot jar), so it calls the preparer directly
 * instead of reflecting into it, and it does not widen the C-ABI module's public surface.
 */
public final class SdxGgufModelPreparerTestBridge {

    private SdxGgufModelPreparerTestBridge() {
    }

    /** Same contract as {@code sdxLlmPrepareGguf}: returns the prepared-model JSON. */
    public static String prepare(String sourceGguf, String tokenizerPath, String targetProfile,
                                 String cacheDirectory, String optionsJson) throws IOException {
        return SdxGgufModelPreparer.prepare(sourceGguf, tokenizerPath, targetProfile,
                cacheDirectory, optionsJson);
    }
}
