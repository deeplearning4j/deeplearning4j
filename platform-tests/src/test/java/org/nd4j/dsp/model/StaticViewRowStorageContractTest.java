/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.stream.Stream;
import org.junit.jupiter.api.Tag;
import org.nd4j.common.tests.tags.TagNames;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Source-boundary regressions for the element types of the static-view rows ({@code VIEW/RESHAPE/1},
 * {@code VIEW/PERMUTE/1}, {@code VIEW/BROADCAST/1}): the shared row builder holds no list of types,
 * and each vendor lane passes it a predicate over its vendor storage table. The behavior of the rows
 * is {@code StaticViewRowStorageParityTest}'s.
 */
@Tag("source-lint")
@Tag(TagNames.BACKEND_FREE)
@Isolated
class StaticViewRowStorageContractTest {

    private static String source(String... segments) throws Exception {
        Path path = Path.of("..", "libnd4j", "include", "graph");
        for (String segment : segments) path = path.resolve(segment);
        return Files.readString(path);
    }

    @Test
    void sharedRowBuilderHoldsNoListOfTypes() throws Exception {
        String impl = source("kernelspec", "impl", "StaticViewRegion.cpp");
        int start = impl.indexOf("ProgramApiMapping staticViewRegionMapping(");
        int end = impl.indexOf("DecodedStaticView decodeStaticViewCall(");
        assertTrue(start >= 0 && end > start);
        String body = impl.substring(start, end);
        assertTrue(body.contains("bool (*storageMapped)(DataType)"));
        assertTrue(body.contains("if (storageMapped == nullptr)"));
        assertTrue(body.contains("kind < kElementKindCount"));
        assertTrue(body.contains("if (storageMapped(type)) view.computeTypes.push_back(type);"));
        assertTrue(body.contains("view.storageTypes = view.computeTypes;"));
        assertFalse(body.contains("DataType::"));
        String header = source("kernelspec", "StaticViewRegion.h");
        assertTrue(header.contains("bool (*storageMapped)(DataType));"));
    }

    static Stream<Arguments> laneRows() {
        return Stream.of(
                // Reshape takes every mapped type; Transpose and Broadcast reach CPU plugin nodes that hold
                // their data port in a oneDNN memory, which spells no 8-byte element.
                Arguments.of("OpenVinoKernelExprLane.cpp", new String[] {
                        "StaticView{\"RESHAPE\", \"Reshape\", &kernelspec::openVinoStorageMapped}",
                        "StaticView{\"PERMUTE\", \"Transpose\", &kernelspec::openVinoMemoryStorageMapped}",
                        "StaticView{\"BROADCAST\", \"Broadcast\", &kernelspec::openVinoMemoryStorageMapped}",
                        "staticViewRegionMapping(\"openvino.static_view\", view.semantic, view.entry,"}),
                Arguments.of("OneDnnGraphKernelExprLane.cpp", new String[] {
                        "\"onednn.static_view\", entry.first, entry.second, &kernelspec::oneDnnGraphStorageMapped)"}));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("laneRows")
    void laneRowsTakeTheirTypesFromTheVendorStorageTable(String file, String[] required) throws Exception {
        String lane = source("cpu", file);
        for (String fragment : required) assertTrue(lane.contains(fragment), file + " lacks " + fragment);
        assertFalse(lane.contains("[](DataType type)"), file + " keeps a type predicate lambda of its own");
    }

    static Stream<Arguments> namedPredicates() {
        return Stream.of(
                Arguments.of("OpenVinoElements.cpp", new String[] {
                        "bool openVinoStorageMapped(DataType type) { return openVinoStorageElements().mapped(type); }",
                        "return openVinoStorageMapped(type) && elementTypeInfo(type).storageBits <= 32;"}),
                Arguments.of("OneDnnElements.cpp", new String[] {
                        "bool oneDnnGraphStorageMapped(DataType type) {",
                        "return oneDnnGraphStorage(type, unused);"}));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("namedPredicates")
    void vendorTablesStateTheirNamedPredicates(String file, String[] required) throws Exception {
        String elements = source("kernelspec", "impl", file);
        for (String fragment : required) assertTrue(elements.contains(fragment), file + " lacks " + fragment);
    }
}
