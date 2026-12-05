/*
 * Copyright (c) Eclipse Deeplearning4j
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.dsp.model;

import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.nd4j.common.tests.tags.TagNames;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Source contracts for ACL's boundary with the metadata-only shape prepass.
 * Real ACL execution is validated by the Tensor G3 model-load device test.
 */
@Tag("source-lint")
@Tag(TagNames.BACKEND_FREE)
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
        assertTrue(copyGuard > allocation && copyGuard < binding.indexOf("copyAclTensorBytes(*array, *tensor, false)"));
        int execution = source.indexOf("Status AclGraphBackend::executeSegment(");
        int run = source.indexOf(".function->run();", execution);
        assertTrue(run > execution && run < source.indexOf("copyAclTensorBytes(*arr, *tensor, true)"));
        assertTrue(source.contains("arr->tickWriteHost();"));
    }

    @Test
    void stagingUsesBothLayoutsWithoutDoubleApplyingTheViewBase() throws Exception {
        String source = source();
        String transfer = source.substring(source.indexOf("void copyAclTensorBytes("),
                source.indexOf("// isMatmulName"));
        assertTrue(transfer.contains("array.buffer()"));
        assertTrue(transfer.contains("array.stridesOf()[d]"));
        assertTrue(transfer.contains("info->strides_in_bytes()[array.rankOf() - 1 - d]"));
        assertTrue(transfer.contains("info->offset_first_element_in_bytes()"));
        assertFalse(transfer.contains("array.offset()"));
        assertFalse(transfer.contains("output.ordering() != 'c'"));
        assertTrue(transfer.contains("bool tensorDense = !info->has_padding();"));
        assertTrue(transfer.contains("if (isDenseCOrderOperand(&array) && tensorDense) {"));
        assertTrue(transfer.contains("std::memmove("));
        assertTrue(transfer.contains("if (overlaps) snapshot.resize("));
        assertTrue(transfer.indexOf("if (overlaps) std::memcpy(snapshot.data()") <
                transfer.indexOf("snapshot.data() + static_cast<size_t>(linear) * width, width)"));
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
        // A host-memory backend (ACL) never awaits a device payload: it
        // publishes the alias in this metadata-only pass. Only a device-memory
        // backend defers, after the publication branch.
        assertTrue(alias.contains("compatible && sd::graph::dspHasDeviceMemory() &&"));
        assertTrue(alias.contains("if (stableOwnedSource && compatible && !awaitingDevicePayload &&"));
        assertTrue(alias.contains("if (stableOwnedSource && awaitingDevicePayload && aliasBuffer->isValid()) {"));
        assertTrue(alias.indexOf("writeOutputSlot(slotIdx, alias, \"shape-prepass-in-place-alias\")") <
                alias.indexOf("SHAPE_PRE_PASS_IN_PLACE_DEFERRED"));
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
