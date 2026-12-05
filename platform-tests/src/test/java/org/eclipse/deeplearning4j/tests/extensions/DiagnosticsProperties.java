/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.tests.extensions;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Test-scoped System properties for DSP diagnostics (INC-c5fa1c56be30). A property is set only when it is absent.
 * {@link #close()} clears exactly the properties this instance set and nothing else, so an operator's launch-time
 * -Dnd4j.dsp.diagnostics / .level survives every test class in the JVM.
 *
 * <pre>
 * diagnosticsProperties = DiagnosticsProperties.defaults()
 *         .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS, "ALL")
 *         .ifAbsent(ND4JSystemProperties.DSP_DIAGNOSTICS_LEVEL, "summary");   // in setUp
 * diagnosticsProperties.close();                                              // in tearDown
 * </pre>
 */
public final class DiagnosticsProperties implements AutoCloseable {
    private final Map<String, String> setHere = new LinkedHashMap<>();
    private boolean closed;

    private DiagnosticsProperties() {
    }

    public static DiagnosticsProperties defaults() {
        return new DiagnosticsProperties();
    }

    /** Sets {@code key} to {@code value} only if no value is present, and remembers that this instance set it. */
    public DiagnosticsProperties ifAbsent(String key, String value) {
        if (closed) throw new IllegalStateException("DiagnosticsProperties already closed");
        if (System.getProperty(key) == null) {
            System.setProperty(key, value);
            setHere.put(key, value);
        }
        return this;
    }

    /** Clears only what this instance set, and only while the property still holds this instance's value. */
    @Override
    public void close() {
        if (closed) return;
        closed = true;
        for (Map.Entry<String, String> e : setHere.entrySet()) {
            if (e.getValue().equals(System.getProperty(e.getKey()))) System.clearProperty(e.getKey());
        }
        setHere.clear();
    }
}
