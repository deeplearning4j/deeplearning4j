/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * ADR-0116 phase-0 drift gate: every builtin KernelSpec name and alias must resolve in the shared
 * native OpCategoryTable with the spec's category. The check runs natively
 * (KernelSpecConsistency.cpp) on whichever backend is loaded; every backend links the same
 * kernelspec sources and the header-only OpCategoryTable, so a failure on any backend means the
 * catalog drifted. ADR-0123 I1 also checks the report's real registry indexes, preserved descriptor
 * aliases and default metadata without adding a Java mutation or lookup export.
 */
@Tag(TagNames.FULL_CI)
@Tag("dsp")
public class KernelSpecCatalogConsistencyTest {
    // First line of formatKernelSpecCatalogReport (KernelSpecConsistency.cpp).
    private static final Pattern SPECS_CHECKED = Pattern.compile("(\\d+) spec\\(s\\) checked");
    private static final Pattern INDEXES = Pattern.compile(
            "^indexes hash=(\\d+) legacy=(\\d+) fused=(\\d+) descriptorAliases=(\\d+)"
                    + " hashEntries=(\\d+) lookupFailures=(\\d+)$", Pattern.MULTILINE);
    private static final Pattern SPEC_ROW = Pattern.compile(
            "^spec name=\"([^\"]+)\" hash=(-?\\d+) category=([A-Z_]+) legacy=(-?\\d+):(-?\\d+)"
                    + " scalars=(\\[[^\\r\\n]*\\]) acc=([^ ]+) nameResolved=([01])"
                    + " hashResolved=([01]|n/a) legacyResolved=([01]|n/a) aliasesResolved=([01])$",
            Pattern.MULTILINE);
    private static final Pattern DESCRIPTOR_ALIAS = Pattern.compile(
            "^descriptorAlias hash=(-?\\d+) target=\"([^\"]+)\" resolved=([01])$", Pattern.MULTILINE);
    private static final Pattern SCALAR = Pattern.compile(
            "\\{\"name\":\"([^\"]+)\",\"tArgIndex\":(\\d+),\"default\":([^,]+),\"required\":(true|false)\\}");
    private static final Pattern EXPR_OP = Pattern.compile(
            "^exprOp ordinal=(\\d+) name=\"([^\"]+)\" arity=(-?\\d+) boolean=([01])$", Pattern.MULTILINE);

    @Test
    public void kernelSpecsMatchOpCategoryTable() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        int issues = nativeOps.kernelSpecCatalogIssueCount();
        String report = nativeOps.kernelSpecCatalogReport();
        assertEquals(0, issues, report);

        // Zero issues over zero specs would mean builtin registration dropped everything
        // (full builds carry every canonical op the builtin specs name).
        Matcher checked = SPECS_CHECKED.matcher(report);
        assertTrue(checked.find(), report);
        assertTrue(Integer.parseInt(checked.group(1)) > 0, report);
    }

    @Test
    public void registryIndexes() {
        NativeOps nativeOps = Nd4j.getNativeOps();
        assertEquals(0, nativeOps.kernelSpecCatalogIssueCount());
        String report = nativeOps.kernelSpecCatalogReport();
        assertEquals(report, nativeOps.kernelSpecCatalogReport(), "Catalog reports must be deterministic");
        assertEquals("KernelSpec catalog cross-check: 0 issue(s), 17 spec(s) checked",
                report.substring(0, report.indexOf('\n')), report);

        Matcher indexes = INDEXES.matcher(report);
        assertTrue(indexes.find(), report);
        assertEquals(17, Integer.parseInt(indexes.group(1)), report);
        assertEquals(0, Integer.parseInt(indexes.group(2)), report);
        assertEquals(0, Integer.parseInt(indexes.group(3)), report);
        assertEquals(3, Integer.parseInt(indexes.group(4)), report);
        assertEquals(20, Integer.parseInt(indexes.group(5)), report);
        assertEquals(0, Integer.parseInt(indexes.group(6)), report);
        assertFalse(indexes.find(), report);

        Set<String> expectedNames = new HashSet<>(Arrays.asList(
                "add", "subtract", "multiply", "divide", "maximum", "minimum", "Pow", "tanh",
                "sigmoid", "relu", "swish_mul", "elu", "clipbyvalue", "hardsigmoid",
                "reduce_sum", "reduce_mean", "reduce_max"));
        Set<String> reductionNames = new HashSet<>(Arrays.asList("reduce_sum", "reduce_mean", "reduce_max"));
        Set<Long> canonicalHashes = new HashSet<>();
        Map<String, String> scalarRows = new HashMap<>();
        Matcher specs = SPEC_ROW.matcher(report);
        String previousName = "";
        int specRows = 0;
        int reductions = 0;
        while (specs.find()) {
            String name = specs.group(1);
            assertTrue(expectedNames.remove(name), "Unexpected or repeated spec: " + name + '\n' + report);
            assertTrue(previousName.compareTo(name) < 0, "Spec rows must be name-ordered: " + report);
            previousName = name;
            long hash = Long.parseLong(specs.group(2));
            assertTrue(hash != 0 && canonicalHashes.add(hash), report);
            assertEquals("0", specs.group(4), report);
            assertEquals("-1", specs.group(5), report);
            assertEquals("1", specs.group(8), report);
            assertEquals("1", specs.group(9), report);
            assertEquals("n/a", specs.group(10), report);
            assertEquals("1", specs.group(11), report);
            if (reductionNames.contains(name)) {
                assertEquals("REDUCTION", specs.group(3), report);
                assertEquals("IMPLICIT", specs.group(7), report);
                ++reductions;
            } else {
                assertEquals("n/a", specs.group(7), report);
            }
            scalarRows.put(name, specs.group(6));
            ++specRows;
        }
        assertTrue(expectedNames.isEmpty(), report);
        assertEquals(17, specRows, report);
        assertEquals(17, canonicalHashes.size(), report);
        assertEquals(3, reductions, report);

        // These native resolved flags compare the actual hash lookup with the
        // registry-owned primary object; no Java registry mutation/export is needed.
        // LegacyOpTypeCodes.h TRANSFORM_STRICT = 2; the canonical native
        // TRANSFORM_STRICT_OPS numbers are Tanh=29, Sigmoid=26, HardSigmoid=36.
        Map<Long, String> expectedAliases = new HashMap<>();
        expectedAliases.put(legacyDescriptorHash(2, 29), "tanh");
        expectedAliases.put(legacyDescriptorHash(2, 26), "sigmoid");
        expectedAliases.put(legacyDescriptorHash(2, 36), "hardsigmoid");
        Set<Long> aliasHashes = new HashSet<>();
        Matcher aliases = DESCRIPTOR_ALIAS.matcher(report);
        int aliasRows = 0;
        while (aliases.find()) {
            long hash = Long.parseLong(aliases.group(1));
            assertTrue(hash != 0 && !canonicalHashes.contains(hash) && aliasHashes.add(hash), report);
            assertEquals(expectedAliases.remove(hash), aliases.group(2), report);
            assertEquals("1", aliases.group(3), report);
            ++aliasRows;
        }
        assertEquals(3, aliasRows, report);
        assertTrue(expectedAliases.isEmpty(), report);

        Map<String, String> expectedScalars = new HashMap<>();
        expectedScalars.put("relu:threshold", "0:0.0");
        expectedScalars.put("elu:alpha", "0:1.0");
        expectedScalars.put("clipbyvalue:clipValueMin", "0:-1.0");
        expectedScalars.put("clipbyvalue:clipValueMax", "1:1.0");
        int scalarCount = 0;
        for (Map.Entry<String, String> entry : scalarRows.entrySet()) {
            Matcher scalar = SCALAR.matcher(entry.getValue());
            StringBuilder reconstructed = new StringBuilder("[");
            int scalarsInRow = 0;
            while (scalar.find()) {
                if (scalarsInRow++ != 0) reconstructed.append(',');
                reconstructed.append(scalar.group());
                String key = entry.getKey() + ':' + scalar.group(1);
                assertEquals(scalar.group(2) + ':' + Double.toString(Double.parseDouble(scalar.group(3))),
                        expectedScalars.remove(key), "Missing, repeated or changed scalar: " + key + '\n' + report);
                assertEquals("false", scalar.group(4), report);
                ++scalarCount;
            }
            assertEquals(entry.getValue(), reconstructed.append(']').toString(), report);
        }
        assertEquals(4, scalarCount, report);
        assertTrue(expectedScalars.isEmpty(), report);
    }

    @Test
    public void expressionPrimitiveMetadataPreservesOrdinals() {
        String report = Nd4j.getNativeOps().kernelSpecCatalogReport();
        // Independently specified published ordinals 0..34, then only I2's 13 additions.
        String[] expectedNames = {
                "input", "scalar", "const", "neg", "abs", "exp", "log", "sqrt", "tanh",
                "sin", "cos", "erf", "floor", "ceil", "round", "not", "add", "sub", "mul",
                "div", "pow", "min", "max", "lt", "le", "gt", "ge", "eq", "ne", "and", "or",
                "select", "storage_round", "expm1", "log1p", "erfc", "atan2", "fmod", "rint",
                "asin", "acos", "atan", "sinh", "cosh", "asinh", "acosh", "atanh", "trunc"
        };
        Matcher primitives = EXPR_OP.matcher(report);
        int ordinal = 0;
        while (primitives.find()) {
            assertTrue(ordinal < expectedNames.length, "Unexpected expression primitive row:\n" + report);
            assertEquals(ordinal, Integer.parseInt(primitives.group(1)), report);
            assertEquals(expectedNames[ordinal], primitives.group(2), report);
            int expectedArity = ordinal <= 2 ? 0 : ordinal == 31 ? 3
                    : ((ordinal >= 16 && ordinal <= 30) || ordinal == 36 || ordinal == 37) ? 2 : 1;
            boolean expectedBoolean = ordinal == 15 || (ordinal >= 23 && ordinal <= 30);
            assertEquals(expectedArity, Integer.parseInt(primitives.group(3)), report);
            assertEquals(expectedBoolean ? "1" : "0", primitives.group(4), report);
            ++ordinal;
        }
        assertEquals(expectedNames.length, ordinal, "Missing expression primitive metadata:\n" + report);
    }

    // Independent wire-identity reference for legacyOpIdentityHash, not a registry mutator.
    private static long legacyDescriptorHash(int family, int opNum) {
        long hash = 0xcbf29ce484222325L;
        hash = (hash ^ Integer.toUnsignedLong(family)) * 0x100000001b3L;
        return (hash ^ Integer.toUnsignedLong(opNum)) * 0x100000001b3L;
    }
}
