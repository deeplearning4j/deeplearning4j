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

/**
 * ADR-0184: the ACL eager helpers (platform/armcompute) are the same model as the graph lane -- a vendor op list
 * (AclLaneMetadata.h) the central dispatch admits against and the lane translates onto. The eager entry point binds
 * the Context once into one central dispatch, admits that dispatch on the registered lane BEFORE any vendor function
 * is built (the pre-call vendor-domain admission), and then only translates it: no native region is run, no
 * supplier is recorded as emitted evidence and no fix-up follows the vendor call.
 */
@Tag(TagNames.BACKEND_FREE)
class AclEagerRoutingContractTest {
    private static String source(String relative) throws Exception {
        Path root = Path.of("").toAbsolutePath();
        while (root != null && !Files.isDirectory(root.resolve("libnd4j"))) root = root.getParent();
        if (root == null) throw new IllegalStateException("libnd4j source root not found");
        return Files.readString(root.resolve(relative));
    }

    private static String helper() throws Exception {
        return source("libnd4j/include/ops/declarable/platform/armcompute/armcomputeUtils.cpp");
    }

    /** The body of {@code runArmKernelExpr}, up to the ACL storage table that follows it (no other eager helper remains). */
    private static String run(String source) {
        int start = source.indexOf("Status runArmKernelExpr(");
        int end = source.indexOf("Arm_DataType getArmType(");
        assertTrue(start >= 0 && end > start, "runArmKernelExpr precedes getArmType in armcomputeUtils.cpp");
        return source.substring(start, end);
    }

    @Test
    void eagerAdmissionAndEmissionShareTheActualCentralBoundDispatch() throws Exception {
        String source = helper();
        assertFalse(source.contains("aclKernelExprLowers("));
        assertFalse(source.contains("aclSuppliedOp("));
        assertFalse(source.contains("admitKernelExpr("));
        assertFalse(source.contains("metaOpRow("));
        assertTrue(source.contains("kernelspec::dispatchSlot(kernelspec::describeBoundSlot("));
        assertTrue(source.contains("kernelspec::admitOnRegisteredLane(kernelspec::kEngineAcl, dispatch)"));
        assertTrue(source.contains("device, slot, inputs.data(), static_cast<int>(inputs.size()), outputs.data(), static_cast<int>(outputs.size())"));
        assertTrue(source.contains("const auto& dispatch = invocation.dispatch;"));
        assertTrue(source.contains("emitAclKernelExprSlot(dispatch, context, inputs, outputs, reason)"));
        String usable = source.substring(source.indexOf("bool armKernelExprUsable("), source.indexOf("Status runArmKernelExpr("));
        assertFalse(usable.contains("DataType::FLOAT32"));
        assertFalse(usable.contains("ordering()"));
        assertFalse(usable.contains("function->run()"));
        assertFalse(usable.contains("BFLOAT16"));
    }

    @Test
    void allOutputsAndArgumentsRemainInvocationOwned() throws Exception {
        String source = helper();
        // The Context -> NativeSlot binding is the ONE central eager binder (kernelspec/EagerDispatch.h); this
        // file only counts the invocation's outputs and hands them to it.
        assertTrue(source.contains("kernelspec::bindEagerContextSlot(slot, block, opHash, numOutputs);"));
        assertTrue(source.contains("slot.ident.op = op;"));
        assertTrue(source.contains("block.outputWidth()"));
        assertTrue(source.contains("block.getVariableSpace()->hasVariable(block.nodeId(), numOutputs)"));
        assertTrue(source.contains("for (size_t o = 0; o < invocation.outputs.size(); ++o)"));
        assertTrue(source.contains("result.size() != outputs.size()"));
        assertFalse(source.contains("result.size() != 1"));
        // Host-buffer coherence goes through the framework's one prepare/register pair, never a direct tick.
        assertFalse(source.contains("tickWriteHost"));
        String binder = source("libnd4j/include/graph/dispatch/impl/EagerDispatch.cpp");
        assertTrue(binder.contains("slot.wiring.numOutputs = numOutputs;"));
        assertTrue(binder.contains("for (int k = 0; k < numOutputs; ++k) slot.wiring.outputSlotIndices[k] = k;"));
        assertTrue(binder.contains("slot.args.sArgs = ownedArguments(block.getSArguments(), slot.args.numSArgs);"));
        assertTrue(binder.contains("slot.runtimeRandomGenerator = &block.randomGenerator();"));
    }

    @Test
    void allocationAndTransfersHonorConfiguredVendorLayoutAndAllResultViews() throws Exception {
        String run = run(helper());
        int configure = run.indexOf("emitAclKernelExprSlot(");
        int prepare = run.indexOf("NDArray::preparePrimaryUse(invocation.outputs, invocation.inputs);");
        int allocate = run.indexOf("inputs[i].tensor->allocator()->allocate();");
        int upload = run.indexOf("graph::copyAclTensorBytes(*invocation.inputs[i], *inputs[i].tensor, false)");
        int execute = run.indexOf("function.function->run()");
        int download = run.indexOf("graph::copyAclTensorBytes(*invocation.outputs[o], *result[o], true)");
        int register = run.indexOf("NDArray::registerPrimaryUse(invocation.outputs, invocation.inputs);");
        assertTrue(configure >= 0 && prepare > configure && allocate > prepare && upload > allocate);
        assertTrue(execute > upload && download > execute && register > download);
        assertFalse(run.contains("getArmTensorInfo(*array)"));
        assertFalse(run.contains("copyFromTensor("));
        assertFalse(run.contains("copyToTensor("));
    }

    @Test
    void supplierIsNotEmittedEvidenceAndRuntimeValuesComeFromTheCurrentContext() throws Exception {
        String source = helper();
        String run = run(source);
        // The dispatch is described from THIS call's Context in ArmBoundExpr::bind (an eager call has no replay and
        // no cache), so its slot arguments are the current Context's values.
        assertTrue(run.contains("const auto& liveIArgs = dispatch.slot.iArgs;"));
        assertTrue(run.contains("runtimeStateBindingRejection(dispatch, liveIArgs, liveTArgs)"));
        assertTrue(run.contains("kernelspec::runtimeStateMemberNeedsGenerator(dispatch) ? &block.randomGenerator() : nullptr, liveIArgs"));
        // Every eager artifact is real emitted evidence of the vendor functions that ran; the generator state is
        // published by the staging commit only after the vendor run and copy-back succeeded.
        assertTrue(run.contains("\"acl-eager/\" + std::to_string(nextArtifact.fetch_add(1))"));
        int compiled = run.indexOf("kernelspec::CentralLaneEvidenceStage::COMPILED, artifact");
        int execute = run.indexOf("function.function->run()");
        int register = run.indexOf("NDArray::registerPrimaryUse(invocation.outputs, invocation.inputs);");
        int commit = run.indexOf("staging.commit();");
        int executed = run.indexOf("kernelspec::CentralLaneEvidenceStage::EXECUTED, artifact");
        assertTrue(compiled >= 0 && execute > compiled && register > execute && commit > register && executed > commit);
        assertFalse(run.contains("CACHE_REUSED"));
        assertFalse(run.contains("advanceRuntimeState("));
        // ADR-0184: the lane supplies no native region, so the eager path has no native-handled outcome at all.
        assertFalse(source.contains("nativeHandled"));
        assertFalse(source.contains("emitAclNativeRegion("));
    }
}
