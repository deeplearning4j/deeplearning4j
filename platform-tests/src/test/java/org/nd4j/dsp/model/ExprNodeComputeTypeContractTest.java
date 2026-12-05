/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.nd4j.common.tests.tags.TagNames;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source-boundary regression for the ExprGraph node compute scope. A node's scope is a
 * {@code DataType computeType} (UNKNOWN inherits); its width, signedness and integral/float kind
 * come from the element table. The width-coded {@code computeBits} node field, the lanes'
 * {@code doubleCompute} / {@code walkFloatBits} scope shadows and the supply-precision marker are
 * gone, so no source under libnd4j/include/graph states them again. The behavioural gate is
 * KernelSpecLaneRowParityTest#laneRowParity*.
 */
@Tag("source-lint")
@Tag(TagNames.BACKEND_FREE)
@Isolated
class ExprNodeComputeTypeContractTest {

    private static final Path INCLUDE = Path.of("..", "libnd4j", "include");

    private static String source(String relative) throws Exception {
        return Files.readString(INCLUDE.resolve(relative));
    }

    private static List<Path> graphSources() throws Exception {
        try (Stream<Path> files = Files.walk(INCLUDE.resolve("graph"))) {
            return files.filter(Files::isRegularFile)
                    .filter(p -> {
                        String name = p.getFileName().toString();
                        return name.endsWith(".h") || name.endsWith(".cpp") || name.endsWith(".cu");
                    })
                    .collect(Collectors.toList());
        }
    }

    @ParameterizedTest(name = "{0}")
    @ValueSource(strings = {"computeBits", "doubleCompute", "walkFloatBits", "walkComputeBits",
            "admissionSuppliesPrecision", "exprWalkFloatBits"})
    void retiredEncodingIsGone(String identifier) throws Exception {
        Pattern word = Pattern.compile("\\b" + identifier + "\\b");
        List<String> hits = new ArrayList<>();
        for (Path path : graphSources()) {
            if (word.matcher(Files.readString(path)).find()) hits.add(INCLUDE.relativize(path).toString());
        }
        assertEquals(List.of(), hits, identifier + " is still named by");
    }

    @Test
    void nodeScopeIsADataType() throws Exception {
        String header = source("graph/kernelspec/KernelExpr.h");
        assertTrue(header.contains("DataType computeType = DataType::UNKNOWN;"),
                "ExprNode carries its compute scope as a DataType");
        assertTrue(header.contains("void setNodePolicy(Expr node, DataType computeType, bool noContraction = false);"),
                "setNodePolicy takes the scope DataType");
        assertFalse(header.contains("uint8_t computeBits"), "the width-coded scope field is gone");
    }

    @Test
    void graphKeyHashesTheScopeType() throws Exception {
        String key = source("graph/kernelspec/impl/RowDispatch.cpp");
        assertTrue(key.contains("static_cast<int>(node.computeType)"),
                "the vendor-call graph key hashes the node's compute scope");
    }
}
