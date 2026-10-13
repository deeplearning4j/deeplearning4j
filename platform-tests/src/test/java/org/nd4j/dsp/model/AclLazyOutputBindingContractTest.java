/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Source contracts for ACL's boundary with the metadata-only shape prepass.
 * Real ACL execution is validated by the Tensor G3 model-load device test.
 */
@Tag("source-lint")
class AclLazyOutputBindingContractTest {
    private String source() throws Exception {
        return Files.readString(Path.of("..").resolve(
                "libnd4j/include/graph/cpu/AclGraphBackend.cpp"));
    }

    @Test
    void onlyProducedOutputsCanMaterializeMissingPayload() throws Exception {
        String source = source();
        String binding = source.substring(source.indexOf("auto bindTensor ="),
                source.indexOf("std::unordered_set<int> stagedProducedSlots;"));
        int missingPayload = binding.indexOf("if (!hadPayload)");
        int inputRejection = binding.indexOf("if (!producedHere) return false;");
        int allocation = binding.indexOf("array->dataBuffer()->allocatePrimary();");
        int importMemory = binding.indexOf("import_memory(array->buffer())");
        assertTrue(missingPayload >= 0 && inputRejection > missingPayload);
        assertTrue(allocation > inputRejection && importMemory > allocation);
        assertTrue(source.contains(
                "bindTensor(arr, tensor, compiled->producedSlots.count(slotIdx) != 0, staged)"));
        assertTrue(source.contains("bindTensor(arr, tensor, false, staged)"));
        assertFalse(binding.contains("new NDArray"), "Materialization must preserve array identity");
    }

    @Test
    void newlyAllocatedPaddedOutputIsNotReadBeforeAclWritesIt() throws Exception {
        String source = source();
        String binding = source.substring(source.indexOf("auto bindTensor ="),
                source.indexOf("std::unordered_set<int> stagedProducedSlots;"));
        int payloadSnapshot = binding.indexOf("const bool hadPayload =");
        int allocation = binding.indexOf("allocatePrimary()");
        int copyGuard = binding.indexOf("if (hadPayload)");
        assertTrue(payloadSnapshot >= 0 && payloadSnapshot < allocation);
        assertTrue(copyGuard > allocation && copyGuard < binding.indexOf("copyToTensor"));
        assertTrue(copyGuard < binding.indexOf("std::memcpy"));
        assertTrue(source.indexOf("entry.function->run();") < source.indexOf("copyFromTensor"));
        assertTrue(source.contains("arr->tickWriteHost();"));
    }

    @Test
    void metadataOnlyInPlaceAliasIsPublishedBeforeFreeze() throws Exception {
        String prepass = Files.readString(Path.of("..").resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp"));
        int shapePass = prepass.indexOf("Status NativeDynamicShapePlan::phaseShapeInferenceOnly(");
        assertTrue(shapePass >= 0);
        String alias = prepass.substring(prepass.indexOf("const bool stableOwnedSource =", shapePass),
                prepass.indexOf("// Reuse existing array if shape already matches", shapePass));
        assertTrue(alias.contains("aliasBuffer != nullptr && aliasBuffer->isValid()"));
        assertTrue(alias.contains("writeOutputSlot(slotIdx, alias, \"shape-prepass-in-place-alias\")"));
        assertFalse(alias.contains("(!metadataOnlyOutputs || aliasHasPayload)"));
        assertFalse(alias.contains("SHAPE_PRE_PASS_IN_PLACE_DEFERRED"));
        assertFalse(alias.contains("allocatePrimary"), "Publishing an alias must not eagerly allocate payload");
        assertTrue(alias.contains("!slots_[producerStep].aliasesInput()"));
        assertTrue(alias.contains("!slots_[producerStep].frozenConstantSlot()"));
    }

    @Test
    void allocationRemainsSegmentLocalAndShapePassStaysLazy() throws Exception {
        String source = source();
        int execution = source.indexOf("Status AclGraphBackend::executeSegment(");
        assertTrue(source.indexOf("allocatePrimary()") > execution);
        assertFalse(source.substring(0, execution).contains("allocatePrimary()"));
        String prepass = Files.readString(Path.of("..").resolve(
                "libnd4j/include/graph/impl/NativeDynamicShapePlan.cpp"));
        assertTrue(prepass.contains("!metadataOnlyOutputs || boundedIntegralControl"));
        assertTrue(prepass.contains("new NDArray(nullptr,"));
    }
}
