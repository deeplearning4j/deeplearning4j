/*
 * ******************************************************************************
 * *
 * * This program and the accompanying materials are made available under the
 * * terms of the Apache License, Version 2.0 which is available at
 * * https://www.apache.org/licenses/LICENSE-2.0.
 * *
 * * SPDX-License-Identifier: Apache-2.0
 * *****************************************************************************
 */
package org.nd4j.linalg.vulkan;

import lombok.extern.slf4j.Slf4j;
import org.nd4j.linalg.api.memory.Deallocator;
import org.nd4j.nativeblas.OpaqueDataBuffer;

/**
 * Bridges {@link VulkanDataBuffer#deallocator()} (the explicit-close path
 * driven by {@code BaseDataBuffer.close()}/{@code release()}) to the native
 * {@link OpaqueDataBuffer#closeBuffer()} facade that every other backend
 * already routes explicit closes through (see
 * {@code org.nd4j.linalg.cpu.nativecpu.buffer.CpuDeallocator} and
 * {@code org.nd4j.jita.allocator.impl.CudaDeallocator}).
 *
 * <p>Before this class existed, {@link VulkanDataBuffer#deallocator()} simply
 * returned its (always-null, never assigned) {@code deallocator} field with
 * no lazy construction. {@code BaseDataBuffer.release()} guards the actual
 * free behind {@code dealloc != null}, so every explicit {@code close()} call
 * on a Vulkan-backed {@link org.nd4j.linalg.api.ndarray.INDArray}/{@link
 * org.nd4j.linalg.api.buffer.DataBuffer} silently no-opped: {@code released}
 * flipped to {@code true} and the phantom-reference bookkeeping entry was
 * dropped, but the underlying native buffer was never freed (no dbClose, no
 * deferred-release accounting) -- a standing leak on every explicit close,
 * masked because the GC/phantom-reference path (registered directly against
 * the native {@link OpaqueDataBuffer} in
 * {@code OpaqueDataBuffer.registerWithDeallocatorService()}, independent of
 * this field) still freed memory when an array merely became unreachable
 * without an explicit {@code close()}.</p>
 */
@Slf4j
public class VulkanDeallocator implements Deallocator {
    private final transient OpaqueDataBuffer opaqueDataBuffer;
    private volatile boolean isConstant;

    public VulkanDeallocator(VulkanDataBuffer buffer) {
        this.opaqueDataBuffer = buffer.opaqueBuffer();
        this.isConstant = buffer.isConstant();
    }

    @Override
    public void deallocate() {
        if (isConstant) {
            if (log.isTraceEnabled()) {
                log.trace("Skipping deallocation of constant buffer");
            }
            return;
        }

        if (opaqueDataBuffer == null || opaqueDataBuffer.isNull()) {
            if (log.isTraceEnabled()) {
                log.trace("Skipping deallocation of already-freed buffer");
            }
            return;
        }

        // Coordinate with the OpaqueDataBuffer-side deallocator path exactly as
        // CpuDeallocator does: closeBuffer() owns the tryMarkForDeallocation()
        // CAS, the frozen-DSP-plan-aware dbClose() dispatch, and the
        // explicitlyClosed guard, so a racing GC-driven phantom-reference
        // cleanup can never double-close the same native InteropDataBuffer.
        opaqueDataBuffer.closeBuffer();
    }

    @Override
    public boolean isConstant() {
        return isConstant;
    }

    @Override
    public void setConstant(boolean constant) {
        this.isConstant = constant;
    }
}
