/* SPDX-License-Identifier: Apache-2.0 */
package org.eclipse.deeplearning4j.optraits;

import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import static org.junit.jupiter.api.Assertions.*;

/** Source-contract guard; generator compilation and regeneration are separate validation gates. */
@Tag(TagNames.BACKEND_FREE)
class ScalarOpGeneratorSourceContractTest {
    private static Path root() {
        Path directory = Path.of("").toAbsolutePath();
        while (directory != null) {
            if (Files.isDirectory(directory.resolve("codegen/libnd4j-gen"))) return directory;
            directory = directory.getParent();
        }
        throw new AssertionError("Run from the DL4J checkout/platform-tests");
    }

    @Test
    void obsoleteScalarPlatformMacroCannotBecomeAnOpDeclaration() throws IOException {
        Path root = root();
        String boilerplate = Files.readString(root.resolve("libnd4j/include/system/platform_boilerplate.h"));
        String parser = Files.readString(root.resolve("codegen/libnd4j-gen/src/main/java/org/nd4j/descriptor/proposal/impl/Libnd4jArgDescriptorSource.java"));
        String descriptor = Files.readString(root.resolve("codegen/libnd4j-gen/src/main/java/org/nd4j/descriptor/OpDeclarationDescriptor.java"));
        String removed = "PLATFORM_" + "SCALAR_OP_IMPL";
        assertFalse(boilerplate.contains("#define " + removed), "native macro contract changed; review parser support");
        assertFalse(parser.contains(removed), "parser still recognizes an undeclared platform macro");
        assertFalse(descriptor.contains(removed), "descriptor still advertises an undeclared platform macro");
        assertTrue(parser.contains("CONFIGURABLE_OP_IMPL"), "real configurable/scalar op parsing must remain");
        assertTrue(boilerplate.contains("PLATFORM_TRANSFORM_STRICT_IMPL"), "existing typed helper macros must remain");
    }
}
