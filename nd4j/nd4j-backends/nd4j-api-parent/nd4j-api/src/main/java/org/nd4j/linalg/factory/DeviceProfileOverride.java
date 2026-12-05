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
package org.nd4j.linalg.factory;

import org.nd4j.common.config.ND4JEnvironmentVars;
import org.nd4j.common.config.ND4JSystemProperties;
import org.nd4j.linalg.factory.config.DeviceProfileEnvironmentConfig;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.ReentrantLock;

/**
 * A device-profile override held for one block of code (ADR 0189): removes capabilities from the device profile every
 * lane sees, so a capable device runs the exact legalizing paths (soft FP64, word-pair INT64, packed 8- / 16-bit
 * storage, FP8 widen / narrow) a device that lacks the feature would run, and restores the previous override on close.
 *
 * <pre>{@code
 * try (DeviceProfileOverride reduced = DeviceProfileOverride.scope("vulkan=-FP64,-INT64")) {
 *     // every admission, plan and pipeline compiled here sees a Vulkan device without FP64 and INT64
 * }
 * // the unrestricted device again; artifacts built before the scope are found again, nothing was cleared
 * }</pre>
 *
 * <p>The value grammar, what the override can and cannot do, and how it is keyed into every cache are documented on
 * {@link DeviceProfileEnvironmentConfig}. In short: {@code engine=item[,item...][;engine=item...]} with items
 * {@code -CAP} (remove a capability), {@code +CAP} (assert the hardware has it) and canonical profile names
 * ({@code vulkan:mali}); it only ever removes, and anything that would add a capability the hardware lacks, or names
 * something unknown, is rejected here with an {@link IllegalArgumentException} that carries the native reason.
 * {@code -CAP} items may be set before a backend registered its devices; {@code +CAP} items and profile names are
 * checked against the registered hardware, so open such a scope after the lane's device exists (the kernel-spec
 * catalog report lists the registered devices).</p>
 *
 * <p><b>Thread-safety.</b> The override is one process-wide value in the native library, not thread-local: admission,
 * compiled plans and pipeline caches are shared, so a graph that runs on any other thread while a scope is open sees
 * the scope's profile. To keep two scopes from interleaving, {@link #scope(String)} takes one JVM-wide fair re-entrant
 * lock that is held until {@link #close()}: a second thread's {@code scope} waits (at most
 * {@value #WAIT_MINUTES} minutes, then fails naming the holder) for the first thread's scope to close, and a scope must
 * be closed by the thread that opened it. Scopes on one thread nest and must close in reverse order of opening. Code
 * that runs graphs while another thread holds a scope has to be serialized with that scope by the caller (tests that
 * use scopes run on one thread: {@code @Execution(ExecutionMode.SAME_THREAD)}).</p>
 *
 * <p><b>Compiled artifacts.</b> A plan or pipeline compiled while a scope is open stays compiled for that profile;
 * closing the scope does not recompile it, and a later compile under the unrestricted profile gets its own artifact (the
 * profile is part of every cache key), so neither can be served for the other.</p>
 */
public final class DeviceProfileOverride implements AutoCloseable {

    private static final Logger log = LoggerFactory.getLogger(DeviceProfileOverride.class);

    /** How long {@link #scope(String)} waits for another thread's open scope before it fails. */
    static final int WAIT_MINUTES = 30;

    private static final ReentrantLock LOCK = new ReentrantLock(true);

    /** The scopes open on the lock-holding thread, innermost last. Only the lock holder reads or writes it. */
    private static final Deque<DeviceProfileOverride> OPEN = new ArrayDeque<>();

    /** The innermost open scope, readable without the lock so a waiting thread can name the holder. */
    private static volatile DeviceProfileOverride innermost;

    private final Environment environment;
    private final String requested;
    private final String previous;
    private final Thread owner;
    private boolean closed;

    private DeviceProfileOverride(Environment environment, String requested, String previous, Thread owner) {
        this.environment = environment;
        this.requested = requested;
        this.previous = previous;
        this.owner = owner;
    }

    /**
     * Replaces the process-wide device-profile override with {@code spec} until the returned scope is closed. An empty
     * {@code spec} removes the override for the duration of the scope (the unrestricted device even when the JVM was
     * started with one).
     *
     * @param spec {@code engine=item[,item...][;engine=item...]}, or empty; never null
     * @return the open scope; close it (try-with-resources) to restore the previous override
     * @throws IllegalArgumentException      when the native side rejects {@code spec} (unknown engine, capability or
     *                                       profile name, malformed item, or an addition the hardware lacks); the
     *                                       previous override stays in force
     * @throws UnsupportedOperationException when the loaded native binding has no device-profile override
     * @throws IllegalStateException         when another thread keeps a scope open past the wait limit
     */
    public static DeviceProfileOverride scope(String spec) {
        if (spec == null) {
            throw new IllegalArgumentException("a device-profile override spec is required; pass \"\" to remove the "
                    + "override for the scope");
        }
        acquire(spec);
        boolean opened = false;
        try {
            Environment environment = Nd4j.getEnvironment();
            String previous = replace(environment, spec);
            DeviceProfileOverride scope = new DeviceProfileOverride(environment, spec, previous,
                    Thread.currentThread());
            OPEN.addLast(scope);
            innermost = scope;
            opened = true;
            return scope;
        } finally {
            if (!opened) {
                LOCK.unlock();
            }
        }
    }

    /**
     * The override in force right now as normalized text (engines sorted, items in capability order, duplicates
     * merged), empty when none. Whoever set it: a scope, the {@code nd4j.environment.deviceProfileOverride} system
     * property, the {@code ND4J_DEVICE_PROFILE_OVERRIDE} environment variable or a direct
     * {@link DeviceProfileEnvironmentConfig#setDeviceProfileOverride(String)}.
     *
     * @throws UnsupportedOperationException when the loaded native binding has no device-profile override
     */
    public static String current() {
        return Nd4j.getEnvironment().deviceProfileOverride();
    }

    /** The spec this scope was opened with, as passed to {@link #scope(String)}. */
    public String requested() {
        return requested;
    }

    /** The override that was in force when this scope opened (normalized; empty when none) and that close restores. */
    public String previous() {
        return previous;
    }

    /** The override in force now as normalized text: this scope's, unless an inner scope or a direct set replaced it. */
    public String effective() {
        return environment.deviceProfileOverride();
    }

    /**
     * Restores the override that was in force when this scope opened and releases the JVM-wide scope lock. Closing a
     * closed scope does nothing.
     *
     * @throws IllegalStateException when called from another thread than the one that opened the scope, or while an
     *                               inner scope opened after this one is still open (the scope stays open), or when
     *                               the previous override cannot be restored (the scope is closed anyway)
     */
    @Override
    public void close() {
        if (closed) {
            return;
        }
        if (Thread.currentThread() != owner) {
            throw new IllegalStateException("device-profile override scope '" + requested + "' was opened on thread '"
                    + owner.getName() + "' and must be closed there, not on '" + Thread.currentThread().getName()
                    + "'");
        }
        if (OPEN.peekLast() != this) {
            throw new IllegalStateException("device-profile override scopes must close in reverse order of opening: '"
                    + requested + "' still has an inner scope open");
        }
        try {
            replace(environment, previous);
        } catch (RuntimeException failure) {
            throw new IllegalStateException("the device-profile override '" + previous + "' that was in force before "
                    + "scope '" + requested + "' could not be restored: " + failure.getMessage(), failure);
        } finally {
            closed = true;
            OPEN.removeLast();
            innermost = OPEN.peekLast();
            LOCK.unlock();
        }
    }

    @Override
    public String toString() {
        return "DeviceProfileOverride[requested=" + requested + ", previous=" + previous + ", closed=" + closed + "]";
    }

    /**
     * Applies {@link ND4JSystemProperties#ENV_DEVICE_PROFILE_OVERRIDE} to the backend's environment, once, when the
     * backend is initialized: a set property replaces whatever the native environment read from
     * {@link ND4JEnvironmentVars#ND4J_DEVICE_PROFILE_OVERRIDE}. A blank or unset property leaves the environment
     * variable's override (or none) untouched. An invalid value is an error, never a silent fall-through to the
     * hardware profile: a parity run that thinks it is restricted must not pass on the unrestricted device.
     *
     * @param environment the initialized backend's environment
     * @throws IllegalStateException when the value is rejected, naming the property and the reason
     */
    static void applySystemProperty(Environment environment) {
        String value = System.getProperty(ND4JSystemProperties.ENV_DEVICE_PROFILE_OVERRIDE);
        if (value == null || value.trim().isEmpty()) {
            return;
        }
        String spec = value.trim();
        try {
            environment.setDeviceProfileOverride(spec);
        } catch (RuntimeException failure) {
            clearNativeError();
            throw new IllegalStateException(ND4JSystemProperties.ENV_DEVICE_PROFILE_OVERRIDE + "=" + spec
                    + " cannot be applied: " + failure.getMessage(), failure);
        }
        log.info("Device-profile override from {}: {}", ND4JSystemProperties.ENV_DEVICE_PROFILE_OVERRIDE,
                environment.deviceProfileOverride());
    }

    private static void acquire(String spec) {
        try {
            if (!LOCK.tryLock(WAIT_MINUTES, TimeUnit.MINUTES)) {
                DeviceProfileOverride holder = innermost;
                throw new IllegalStateException("could not open device-profile override scope '" + spec + "' within "
                        + WAIT_MINUTES + " minutes: " + (holder == null ? "another thread holds the scope lock"
                        : "thread '" + holder.owner.getName() + "' keeps scope '" + holder.requested + "' open"));
            }
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("interrupted while waiting to open device-profile override scope '" + spec
                    + "'", interrupted);
        }
    }

    /** Sets the override and returns the previous one; a native rejection becomes an IllegalArgumentException. */
    private static String replace(Environment environment, String spec) {
        try {
            String previous = environment.setDeviceProfileOverride(spec);
            return previous == null ? "" : previous;
        } catch (UnsupportedOperationException unsupported) {
            throw unsupported;
        } catch (RuntimeException rejected) {
            clearNativeError();
            throw new IllegalArgumentException("device-profile override '" + spec + "' was rejected: "
                    + rejected.getMessage(), rejected);
        }
    }

    /**
     * A native rejection reaches Java as an exception and also leaves the thread's native error context set; no op
     * reads it as its own result, but whoever polls the context next would, so it is cleared where the failure is
     * handled. Never masks the failure being reported.
     */
    private static void clearNativeError() {
        try {
            Nd4j.getNativeOps().clearLastError();
        } catch (RuntimeException ignored) {
            // the exception being reported is the signal; a missing native-ops holder changes nothing about it
        }
    }
}
