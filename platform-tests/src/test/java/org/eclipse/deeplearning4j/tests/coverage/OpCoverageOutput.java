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
package org.eclipse.deeplearning4j.tests.coverage;

import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.nativeblas.NativeOps;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.Locale;

/**
 * Where and how platform-tests write op/backend coverage evidence (ADR-0151): the per-artifact
 * census ({@link OpBackendCoverageCensusTest}) and the per-test execution ledger. Both are read by
 * {@code tools/coverage/op_coverage.py}, which owns the schemas named here.
 */
public final class OpCoverageOutput {

    /** Maven property; platform-tests/pom.xml forwards it to the forked JVM as {@link #ENVIRONMENT}. */
    public static final String PROPERTY = ND4JSystemProperties.OP_COVERAGE_DIR;
    public static final String ENVIRONMENT = "ND4J_COVERAGE_DIR";
    public static final String CENSUS_SCHEMA = "dl4j.op-coverage.census";
    public static final String LEDGER_SCHEMA = "dl4j.op-coverage.ledger";
    public static final int SCHEMA_VERSION = 1;

    private static final String DEFAULT_DIRECTORY = "target/op-coverage";
    private static final String BINDING_PREFIX = "Nd4j";

    private OpCoverageOutput() {
    }

    /**
     * The configured coverage directory, or {@code null} when none is configured (execution ledgers
     * are only recorded on request). A configured directory must be absolute: Surefire's working
     * directory is not the caller's.
     */
    public static Path configuredDirectory() {
        String value = System.getenv(ENVIRONMENT);
        if (value == null || value.isEmpty()) {
            value = System.getProperty(PROPERTY);
        }
        if (value == null || value.isEmpty()) {
            return null;
        }
        Path directory = Paths.get(value);
        if (!directory.isAbsolute()) {
            throw new IllegalStateException(PROPERTY + " must be an absolute path, got: " + value);
        }
        return directory;
    }

    /** The configured directory, else {@code target/op-coverage} under the test working directory; created if absent. */
    public static Path censusDirectory() throws IOException {
        Path directory = configuredDirectory();
        if (directory == null) {
            directory = Paths.get(DEFAULT_DIRECTORY).toAbsolutePath();
        }
        Files.createDirectories(directory);
        return directory;
    }

    /** The artifact a native binding belongs to, from its class: {@code Nd4jCuda} is {@code cuda}. */
    public static String artifactName(NativeOps nativeOps) {
        String name = nativeOps.getClass().getSimpleName();
        if (!name.startsWith(BINDING_PREFIX) || name.length() == BINDING_PREFIX.length()) {
            throw new IllegalStateException("Not an ND4J native binding class: " + nativeOps.getClass().getName());
        }
        return name.substring(BINDING_PREFIX.length()).toLowerCase(Locale.ROOT);
    }

    /** Writes through a sibling temporary file and an atomic move, so a reader never sees a partial document. */
    public static void writeAtomically(Path target, byte[] content) throws IOException {
        Path temporary = Files.createTempFile(target.getParent(), target.getFileName().toString(), ".tmp");
        try {
            Files.write(temporary, content);
            Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } finally {
            Files.deleteIfExists(temporary);
        }
    }
}
