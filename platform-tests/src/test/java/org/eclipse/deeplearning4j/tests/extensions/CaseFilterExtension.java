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
package org.eclipse.deeplearning4j.tests.extensions;

import org.junit.jupiter.api.extension.ConditionEvaluationResult;
import org.junit.jupiter.api.extension.ExecutionCondition;
import org.junit.jupiter.api.extension.ExtensionContext;
import org.junit.jupiter.api.extension.TestWatcher;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.channels.FileLock;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.Collections;
import java.util.HashSet;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Selects individual test cases, so a known set of failing cases reruns in minutes instead of
 * re-sweeping every lane x op x dtype case of a parity suite.
 *
 * <p>Surefire's {@code -Dtest=Class#method*} narrows to a method but cannot pick one invocation
 * of a parameterized method. This condition disables every non-selected case before any of its
 * setup runs (non-selected cases report as skipped). A case is one parameterized invocation or
 * one plain {@code @Test} method: a plain method of the same class is filtered like an
 * invocation, so a rerun does not also run every plain test that did not fail (one of them may
 * be a whole-catalog sweep). Under {@code test.cases.fromLog} a parameterized method none of
 * whose invocations the log reports failed is disabled as a whole, so its case source (which may
 * sweep the catalog, or assert cases the filtered run never builds) does not run either. Class
 * and factory containers are never disabled, nor is a parameterized method under
 * {@code test.cases.match} alone (its invocation names exist only after its case source runs),
 * so {@code -Dtest} keeps choosing the classes and methods.
 *
 * <p>System properties (wired through platform-tests/pom.xml systemPropertyVariables; empty or
 * unset = no filtering):
 * <ul>
 *   <li>{@code test.cases.fromLog}: comma-separated tee logs from an earlier run. Only the
 *   invocations that log reports as failed or errored run again, matched on the surefire
 *   header {@code [ERROR] <class>.<method>(<params>)[<index>] -- Time elapsed: ... <<< FAILURE!},
 *   or {@code [ERROR] <class>.<method> -- Time elapsed: ... <<< FAILURE!} for a plain method,
 *   (or {@code <<< ERROR!}) against the invocation's own class, method and 1-based JUnit
 *   invocation index. Indices are stable while the case source is unchanged.</li>
 *   <li>{@code test.cases.match}: a regex searched (find) in the invocation display name,
 *   e.g. {@code ^(NVRTC|TRITON)/dot_product_attention_v2/FLOAT/}.</li>
 * </ul>
 * When both are set, an invocation must satisfy both.
 *
 * <pre>
 * mvn test -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest=AttentionValueDimLaneParityTest \
 *     -Dtest.cases.fromLog=/tmp/attention-full.log
 * mvn test -Dbackend.artifactId=nd4j-cuda-12.9 -Dtest=AttentionValueDimLaneParityTest \
 *     "-Dtest.cases.match=^PTX/onnx_multi_head_attention/"
 * </pre>
 */
public class CaseFilterExtension implements ExecutionCondition, TestWatcher {

    public static final String FROM_LOG_PROPERTY = "test.cases.fromLog";
    public static final String MATCH_PROPERTY = "test.cases.match";
    public static final String SHARD_PROPERTY = "test.cases.shard";
    public static final String RESUME_FILE_PROPERTY = "test.cases.resumeFile";

    private static final Logger log = LoggerFactory.getLogger(CaseFilterExtension.class);
    private static final Pattern FAILURE_HEADER = Pattern.compile(
            "^\\[ERROR\\] ([\\w.$]+)\\.([\\w$]+)(?:\\([^)]*\\)\\[(\\d+)\\])? -- Time elapsed: .*<<< (FAILURE|ERROR)!");
    private static final Pattern INVOCATION_INDEX = Pattern.compile("\\[test-template-invocation:#(\\d+)\\]$");
    private static final Pattern SHARD_SPEC = Pattern.compile("^(\\d+)/(\\d+)$");
    /** The unique-id leaf of a plain {@code @Test} method (not a template, factory or class container). */
    private static final Pattern PLAIN_TEST = Pattern.compile("\\[method:[^\\]]*\\]$");
    /** The unique-id leaf of a parameterized method's container, the parent of its invocations. */
    private static final Pattern TEMPLATE_CONTAINER = Pattern.compile("\\[test-template:[^\\]]*\\]$");
    /** The invocation part of a plain method's key: it has no JUnit invocation index. */
    private static final String PLAIN_INVOCATION = "";
    private static final ExtensionContext.Namespace NAMESPACE = ExtensionContext.Namespace.create(CaseFilterExtension.class);

    private static volatile Set<String> knownFailures;
    private static volatile String loadedResumePath;
    private static volatile Set<String> passedFromResume;

    @Override
    public ConditionEvaluationResult evaluateExecutionCondition(ExtensionContext context) {
        String fromLog = property(FROM_LOG_PROPERTY);
        String match = property(MATCH_PROPERTY);
        String shard = property(SHARD_PROPERTY);
        String resumeFile = property(RESUME_FILE_PROPERTY);
        if (fromLog == null && match == null && shard == null && resumeFile == null) {
            return ConditionEvaluationResult.enabled("no case filter");
        }
        Optional<Method> method = context.getTestMethod();
        if (!method.isPresent()) {
            return ConditionEvaluationResult.enabled("containers are selected by -Dtest");
        }
        String uniqueId = context.getUniqueId();
        Matcher index = INVOCATION_INDEX.matcher(uniqueId);
        String invocation;
        if (index.find()) {
            invocation = index.group(1);
        } else if (PLAIN_TEST.matcher(uniqueId).find()) {
            invocation = PLAIN_INVOCATION;
        } else if (fromLog != null && TEMPLATE_CONTAINER.matcher(uniqueId).find()) {
            String prefix = context.getRequiredTestClass().getName() + "#" + method.get().getName() + "[";
            for (String failure : knownFailures(fromLog)) {
                // an invocation failed, or the case source itself did (surefire logs that without an index)
                if (failure.startsWith(prefix)) {
                    return ConditionEvaluationResult.enabled("it or an invocation of it failed in " + fromLog);
                }
            }
            return ConditionEvaluationResult.disabled("no invocation of " + prefix.substring(0, prefix.length() - 1)
                    + " failed in " + fromLog);
        } else {
            return ConditionEvaluationResult.enabled("containers are selected by -Dtest");
        }
        SelectionTally tally = context.getRoot().getStore(NAMESPACE).getOrComputeIfAbsent(SelectionTally.class,
                key -> new SelectionTally(fromLog, match, shard, resumeFile), SelectionTally.class);
        tally.filtered.incrementAndGet();
        String caseKey = key(context.getRequiredTestClass().getName(), method.get().getName(), invocation);
        if (fromLog != null && !knownFailures(fromLog).contains(caseKey)) {
            return ConditionEvaluationResult.disabled(caseKey + " did not fail in " + fromLog);
        }
        if (match != null && !Pattern.compile(match).matcher(context.getDisplayName()).find()) {
            return ConditionEvaluationResult.disabled(context.getDisplayName() + " does not match " + match);
        }
        if (shard != null && !inShard(caseKey, invocation, shard)) {
            return ConditionEvaluationResult.disabled(caseKey + " is outside shard " + shard);
        }
        if (resumeFile != null && passedCases(resumeFile).contains(caseKey)) {
            return ConditionEvaluationResult.disabled(caseKey + " already passed in " + resumeFile);
        }
        tally.selected.incrementAndGet();
        return ConditionEvaluationResult.enabled("selected by the case filter");
    }

    @Override
    public void testSuccessful(ExtensionContext context) {
        String resumeFile = property(RESUME_FILE_PROPERTY);
        if (resumeFile == null) return;
        Optional<Method> method = context.getTestMethod();
        if (!method.isPresent()) return;
        String uniqueId = context.getUniqueId();
        Matcher index = INVOCATION_INDEX.matcher(uniqueId);
        String invocation;
        if (index.find()) {
            invocation = index.group(1);
        } else if (PLAIN_TEST.matcher(uniqueId).find()) {
            invocation = PLAIN_INVOCATION;
        } else {
            return;
        }
        String caseKey = key(context.getRequiredTestClass().getName(), method.get().getName(), invocation);
        recordPassedCase(resumeFile, caseKey);
    }

    private static final class SelectionTally implements ExtensionContext.Store.CloseableResource {
        private final String fromLog;
        private final String match;
        private final String shard;
        private final String resumeFile;
        private final AtomicInteger filtered = new AtomicInteger();
        private final AtomicInteger selected = new AtomicInteger();

        private SelectionTally(String fromLog, String match, String shard, String resumeFile) {
            this.fromLog = fromLog;
            this.match = match;
            this.shard = shard;
            this.resumeFile = resumeFile;
        }

        @Override
        public void close() {
            if (selected.get() == 0) {
                log.warn("case filter ({}={}, {}={}, {}={}, {}={}) selected NONE of {} case(s) in this JVM: "
                        + "every one is reported as skipped", FROM_LOG_PROPERTY, fromLog, MATCH_PROPERTY, match,
                        SHARD_PROPERTY, shard, RESUME_FILE_PROPERTY, resumeFile, filtered.get());
            } else {
                log.info("case filter ({}={}, {}={}, {}={}, {}={}) selected {} of {} case(s) in this JVM",
                        FROM_LOG_PROPERTY, fromLog, MATCH_PROPERTY, match, SHARD_PROPERTY, shard,
                        RESUME_FILE_PROPERTY, resumeFile, selected.get(), filtered.get());
            }
        }
    }

    /**
     * Whether {@code test.cases.fromLog} names a failed invocation of {@code testClass}. A case
     * source that does expensive work before any invocation exists (a catalog sweep) reads this:
     * a class with no logged failure needs no case at all.
     */
    public static boolean fromLogNamesClass(Class<?> testClass) {
        String fromLog = property(FROM_LOG_PROPERTY);
        if (fromLog == null) return false;
        String prefix = testClass.getName() + "#";
        for (String failure : knownFailures(fromLog)) {
            if (failure.startsWith(prefix)) return true;
        }
        return false;
    }

    /** {@code test.cases.fromLog}, or null when unset. */
    public static String fromLogProperty() {
        return property(FROM_LOG_PROPERTY);
    }

    /** {@code test.cases.match}, or null when unset. */
    public static String matchProperty() {
        return property(MATCH_PROPERTY);
    }

    private static String property(String name) {
        String value = System.getProperty(name);
        return value == null || value.trim().isEmpty() ? null : value.trim();
    }

    private static String key(String className, String methodName, String invocationIndex) {
        return className + "#" + methodName + "[" + invocationIndex + "]";
    }

    private static boolean inShard(String caseKey, String invocation, String spec) {
        Matcher m = SHARD_SPEC.matcher(spec);
        if (!m.matches()) {
            throw new IllegalArgumentException(SHARD_PROPERTY + " must be '<index>/<total>' (0-based), got: " + spec);
        }
        int shardIndex = Integer.parseInt(m.group(1));
        int shardCount = Integer.parseInt(m.group(2));
        if (shardCount < 1 || shardIndex < 0 || shardIndex >= shardCount) {
            throw new IllegalArgumentException(SHARD_PROPERTY + " out of bounds: " + spec);
        }
        int bucket;
        if (!invocation.isEmpty()) {
            bucket = Math.floorMod(Integer.parseInt(invocation) - 1, shardCount);
        } else {
            bucket = Math.floorMod(caseKey.hashCode(), shardCount);
        }
        return bucket == shardIndex;
    }

    private static Set<String> passedCases(String resumeFile) {
        Set<String> cached = passedFromResume;
        if (cached != null && resumeFile.equals(loadedResumePath)) {
            return cached;
        }
        synchronized (CaseFilterExtension.class) {
            if (passedFromResume == null || !resumeFile.equals(loadedResumePath)) {
                Set<String> loaded = ConcurrentHashMap.newKeySet();
                Path path = Paths.get(resumeFile);
                if (Files.isRegularFile(path)) {
                    try (Stream<String> lines = Files.lines(path, StandardCharsets.UTF_8)) {
                        lines.map(String::trim).filter(s -> !s.isEmpty()).forEach(loaded::add);
                    } catch (IOException e) {
                        throw new UncheckedIOException(RESUME_FILE_PROPERTY + ": failed to read " + path, e);
                    }
                    log.info("{}: loaded {} previously passed case(s) from {}", RESUME_FILE_PROPERTY, loaded.size(), path);
                }
                loadedResumePath = resumeFile;
                passedFromResume = loaded;
            }
            return passedFromResume;
        }
    }

    private static void recordPassedCase(String resumeFile, String caseKey) {
        Set<String> passed = passedCases(resumeFile);
        if (!passed.add(caseKey)) {
            return;
        }
        Path path = Paths.get(resumeFile);
        try {
            Path parent = path.getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            byte[] bytes = (caseKey + "\n").getBytes(StandardCharsets.UTF_8);
            try (FileChannel ch = FileChannel.open(path,
                    StandardOpenOption.CREATE, StandardOpenOption.WRITE, StandardOpenOption.APPEND);
                 FileLock ignored = ch.lock()) {
                ByteBuffer buf = ByteBuffer.wrap(bytes);
                while (buf.hasRemaining()) {
                    ch.write(buf);
                }
            }
        } catch (IOException e) {
            log.warn("{}: failed to record passed case {} to {}: {}", RESUME_FILE_PROPERTY, caseKey, path, e.getMessage());
        }
    }

    private static Set<String> knownFailures(String logs) {
        Set<String> failures = knownFailures;
        if (failures != null) {
            return failures;
        }
        synchronized (CaseFilterExtension.class) {
            if (knownFailures == null) {
                Set<String> parsed = new HashSet<>();
                for (String logFile : logs.split(",")) {
                    Path path = Paths.get(logFile.trim());
                    if (!Files.isRegularFile(path)) {
                        throw new IllegalArgumentException(FROM_LOG_PROPERTY + ": " + path + " is not a readable log");
                    }
                    try (Stream<String> lines = Files.lines(path, StandardCharsets.UTF_8)) {
                        lines.forEach(line -> {
                            Matcher header = FAILURE_HEADER.matcher(line);
                            if (header.find()) parsed.add(key(header.group(1), header.group(2),
                                    header.group(3) == null ? PLAIN_INVOCATION : header.group(3)));
                        });
                    } catch (IOException e) {
                        throw new UncheckedIOException(FROM_LOG_PROPERTY + ": failed to read " + path, e);
                    }
                }
                if (parsed.isEmpty()) {
                    throw new IllegalArgumentException(FROM_LOG_PROPERTY + ": no failed or errored invocation headers in "
                            + logs + "; nothing would run");
                }
                log.info("{}: rerunning {} failed/errored invocation(s) from {}", FROM_LOG_PROPERTY, parsed.size(), logs);
                knownFailures = Collections.unmodifiableSet(parsed);
            }
            return knownFailures;
        }
    }
}
