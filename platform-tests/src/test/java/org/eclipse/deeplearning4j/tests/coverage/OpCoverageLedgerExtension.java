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

import org.junit.jupiter.api.extension.AfterAllCallback;
import org.junit.jupiter.api.extension.BeforeAllCallback;
import org.junit.jupiter.api.extension.BeforeTestExecutionCallback;
import org.junit.jupiter.api.extension.ExtensionContext;
import org.junit.jupiter.api.extension.TestWatcher;
import org.nd4j.linalg.api.ops.executioner.OpCoverageLedgerBridge;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.shade.jackson.databind.JsonNode;
import org.nd4j.shade.jackson.databind.ObjectMapper;
import org.nd4j.shade.jackson.databind.node.ArrayNode;
import org.nd4j.shade.jackson.databind.node.ObjectNode;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.io.Writer;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Auto-registered JUnit 5 extension that drains the native op-coverage execution ledger
 * (ADR-0151 section 3, {@code NativeOps.opCoverageLedgerDrainJson()}) and appends one
 * {@code dl4j.op-coverage.ledger} record per test to {@code ledger-<artifact>-<pid>.jsonl}
 * under {@link OpCoverageOutput#configuredDirectory()}.
 * <p>
 * Registered via {@code META-INF/services/org.junit.jupiter.api.extension.Extension}, the
 * same way {@link org.eclipse.deeplearning4j.tests.extensions.TestResultRecorderExtension}
 * is. Does nothing when {@link OpCoverageOutput#configuredDirectory()} is {@code null}
 * (recording is opt-in).
 * <p>
 * Lifecycle per test class:
 * <ul>
 *   <li>{@link #beforeAll}: enables native ledger recording (idempotent, JVM-wide).</li>
 *   <li>Before the class's first test body runs, the ledger is drained once and that
 *       residue (static initializers, {@code @BeforeAll}, the first test's
 *       {@code @BeforeEach}) is held back from that first test's own record and instead
 *       written as one {@code "<Class>#[class]"} record at {@link #afterAll}, with status
 *       {@code PASS} only if every test in the class passed, else {@code FAIL}.</li>
 *   <li>Every test gets its own record at test end (from the cells recorded during its own
 *       body) with its real status: {@code PASS}/{@code FAIL}/{@code ABORT}/{@code SKIP}.
 *       Records with no cells are still written -- they still count as ledger tests.</li>
 * </ul>
 * All records funnel through one process-wide appender ({@link #writeRecord}), flushed
 * after every write. An I/O failure while recording is enabled is never swallowed: it is
 * rethrown as an unchecked exception so a broken ledger fails the run loudly instead of
 * silently losing evidence.
 */
public class OpCoverageLedgerExtension implements BeforeAllCallback, BeforeTestExecutionCallback,
        AfterAllCallback, TestWatcher {

    private static final AtomicBoolean NATIVE_LEDGER_ENABLED = new AtomicBoolean(false);
    private static final ConcurrentHashMap<Class<?>, ClassState> CLASS_STATE = new ConcurrentHashMap<>();
    private static final ObjectMapper MAPPER = new ObjectMapper();

    private static volatile Writer appender;
    private static volatile Path appenderPath;

    private static final class ClassState {
        final List<JsonNode> setupCells = new ArrayList<>();
        boolean setupDrained = false;
        boolean allPassed = true;
    }

    // ─── Class lifecycle ────────────────────────

    @Override
    public void beforeAll(ExtensionContext context) {
        if (OpCoverageOutput.configuredDirectory() == null) {
            return;
        }
        if (NATIVE_LEDGER_ENABLED.compareAndSet(false, true)) {
            OpCoverageLedgerBridge.setEnabled(Nd4j.getNativeOps(), true);
        }
        CLASS_STATE.computeIfAbsent(context.getRequiredTestClass(), unused -> new ClassState());
    }

    @Override
    public void afterAll(ExtensionContext context) {
        if (OpCoverageOutput.configuredDirectory() == null) {
            return;
        }
        ClassState state = CLASS_STATE.remove(context.getRequiredTestClass());
        if (state == null || !state.setupDrained) {
            // The class registered no test (e.g. every method was disabled before
            // beforeTestExecution ever ran): nothing to attribute to class setup.
            return;
        }
        writeRecord(context.getRequiredTestClass().getName() + "#[class]",
                state.allPassed ? "PASS" : "FAIL", state.setupCells);
    }

    // ─── Per-test drain at start ──────────────────

    @Override
    public void beforeTestExecution(ExtensionContext context) {
        if (OpCoverageOutput.configuredDirectory() == null) {
            return;
        }
        ClassState state = CLASS_STATE.computeIfAbsent(context.getRequiredTestClass(), unused -> new ClassState());
        String drained = Nd4j.getNativeOps().opCoverageLedgerDrainJson();
        synchronized (state) {
            if (!state.setupDrained) {
                state.setupDrained = true;
                appendCells(drained, state.setupCells);
            }
            // A later test's own @BeforeEach residue (if any) is intentionally left in the
            // native table here: it drains again, and is attributed to, that same test's
            // own end-of-test record below -- only the class's very first drain is special.
        }
    }

    // ─── Per-test result recording ─────────────

    @Override
    public void testSuccessful(ExtensionContext context) {
        recordTest(context, "PASS");
    }

    @Override
    public void testFailed(ExtensionContext context, Throwable cause) {
        markClassFailed(context);
        recordTest(context, "FAIL");
    }

    @Override
    public void testAborted(ExtensionContext context, Throwable cause) {
        markClassFailed(context);
        recordTest(context, "ABORT");
    }

    @Override
    public void testDisabled(ExtensionContext context, Optional<String> reason) {
        // beforeTestExecution never fires for a disabled test, so there is nothing of its
        // own to drain; it is still written, with an empty cells array.
        if (OpCoverageOutput.configuredDirectory() == null) {
            return;
        }
        writeRecord(testLabel(context), "SKIP", new ArrayList<>());
    }

    private void markClassFailed(ExtensionContext context) {
        ClassState state = CLASS_STATE.get(context.getRequiredTestClass());
        if (state != null) {
            synchronized (state) {
                state.allPassed = false;
            }
        }
    }

    private void recordTest(ExtensionContext context, String status) {
        if (OpCoverageOutput.configuredDirectory() == null) {
            return;
        }
        String drained = Nd4j.getNativeOps().opCoverageLedgerDrainJson();
        List<JsonNode> cells = new ArrayList<>();
        appendCells(drained, cells);
        writeRecord(testLabel(context), status, cells);
    }

    private static String testLabel(ExtensionContext context) {
        String className = context.getRequiredTestClass().getName();
        Optional<Method> method = context.getTestMethod();
        String member = method.map(Method::getName).orElseGet(context::getDisplayName);
        return className + "#" + member;
    }

    private static void appendCells(String json, List<JsonNode> target) {
        if (json == null || json.isEmpty()) {
            return;
        }
        try {
            JsonNode array = MAPPER.readTree(json);
            if (array != null && array.isArray()) {
                for (JsonNode cell : array) {
                    target.add(cell);
                }
            }
        } catch (IOException e) {
            throw new UncheckedIOException("OpCoverageLedgerExtension: malformed native ledger drain: " + json, e);
        }
    }

    // ─── Shared appender ──────────────────

    private static synchronized void writeRecord(String test, String status, List<JsonNode> cells) {
        try {
            ObjectNode record = MAPPER.createObjectNode();
            record.put("schema", OpCoverageOutput.LEDGER_SCHEMA);
            record.put("schemaVersion", OpCoverageOutput.SCHEMA_VERSION);
            NativeOps nativeOps = Nd4j.getNativeOps();
            record.put("artifact", OpCoverageOutput.artifactName(nativeOps));
            record.put("test", test);
            record.put("status", status);
            ArrayNode cellsNode = record.putArray("cells");
            for (JsonNode cell : cells) {
                cellsNode.add(cell);
            }

            Writer writer = appender(OpCoverageOutput.artifactName(nativeOps));
            writer.write(MAPPER.writeValueAsString(record));
            writer.write("\n");
            writer.flush();
        } catch (IOException e) {
            throw new UncheckedIOException("OpCoverageLedgerExtension: failed to append ledger record for "
                    + test, e);
        }
    }

    /** Lazily opens one append-mode writer per JVM fork, created only on the first record
     *  (the reporter rejects an empty ledger file). */
    private static Writer appender(String artifact) throws IOException {
        if (appender == null) {
            synchronized (OpCoverageLedgerExtension.class) {
                if (appender == null) {
                    Path directory = OpCoverageOutput.censusDirectory();
                    long pid = ProcessHandle.current().pid();
                    appenderPath = directory.resolve("ledger-" + artifact + "-" + pid + ".jsonl");
                    appender = Files.newBufferedWriter(appenderPath, StandardCharsets.UTF_8,
                            StandardOpenOption.CREATE, StandardOpenOption.APPEND);
                }
            }
        }
        return appender;
    }
}
