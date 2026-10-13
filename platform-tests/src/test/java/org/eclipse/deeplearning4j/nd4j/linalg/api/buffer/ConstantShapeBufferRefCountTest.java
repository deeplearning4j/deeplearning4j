/* ******************************************************************************
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 * See the NOTICE file distributed with this work for additional
 * information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/
package org.eclipse.deeplearning4j.nd4j.linalg.api.buffer;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.Isolated;
import org.nd4j.common.tests.tags.NativeTag;
import org.nd4j.linalg.api.buffer.DataBuffer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.framework.constant.ConstantCacheSubsystem;
import org.nd4j.nativeblas.OpaqueConstantShapeBuffer;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Every custom op's default shape function - the {@code calculateOutputShape()} that OP_IMPL
 * generates (see {@code op_boilerplate.h}'s {@code OP_IMPL} macro), used here via
 * {@code matrix_inverse} - resolves its output shape through
 * {@code ConstantShapeHelper::createShapeInfo(dataType, order, rank, shape, extraProperties)}.
 * That overload used to discard the {@code ConstantShapeBuffer*} reference that
 * {@code bufferForShapeInfo()} / {@code DirectShapeTrie::getOrCreate()} takes on <b>every</b> call,
 * not just the first time a given shape is seen. So every single shape-function invocation for an
 * already-cached shape permanently inflated that shape's buffer refcount by one, with no
 * corresponding release. Left unbounded, this both risks overflowing the refcount's {@code int} on
 * a hot shape (~2^31 calls) and defeats {@code ConstantShapeHelper::clearCache()}: a buffer whose
 * refcount never reaches zero is never actually destroyed even after the trie drops its own entry
 * for it.
 *
 * <p>{@code OpExecutioner#calculateOutputShape(CustomOp)} is used as the probe here because, unlike
 * executing the op, it never allocates a real output {@code INDArray}: see
 * {@code DefaultOpExecutioner#getShapeFromPointer}, which copies the native shape values into a
 * fresh Java-owned {@code long[]}/{@code DataBuffer} and explicitly does <b>not</b> wrap
 * ConstantShapeHelper's cached pointer (to avoid a double-free of the permanently cached shape). It
 * therefore takes no native reference of its own, which makes it a clean, single-variable way to
 * isolate {@code createShapeInfo}'s per-call refcount behavior.
 *
 * <p>Before the fix: the buffer's refcount grows by exactly one per {@code calculateOutputShape}
 * call for the same shape. After the fix ({@code ConstantShapeHelper::pinAndExtractPrimary}, which
 * pins the buffer with {@code setNeverDelete(true)} before releasing the reference taken for this
 * call) it does not grow at all.
 *
 * <p><b>Warm-up note:</b> passing {@code x} as an op <i>input</i> (via {@code OpContext#setInputArray})
 * routes through {@code OpaqueNDArray.fromINDArray()} -&gt; {@code INDArray#getOrCreateOpaqueNDArray()},
 * which lazily builds a native {@code sd::NDArray} wrapper for {@code x} and caches it on {@code x} for
 * the rest of its life (see {@code createOpaqueNDArray()} in {@code NativeOpsHelpers_Arrays.cpp}). That
 * wrapper's constructor (the {@code NDArray(DataBuffer*, LongType*, LaunchContext*, offset)} overload in
 * {@code NDArray.hXX}) takes an ordinary, permanent reference to {@code x}'s {@code ConstantShapeBuffer}
 * via plain {@code ConstantShapeHelper::bufferForShapeInfo()} - correct NDArray ownership, not the
 * pin-and-release path under test - and holds it for as long as the cached wrapper lives. Because the
 * wrapper is created once and reused, this shows up as a one-time +1 on whichever call first uses
 * {@code x} as an op input, not as per-call growth. The warm-up call below exercises that path before
 * the baseline is read so the measured before/after delta isolates only
 * {@code ConstantShapeHelper::createShapeInfo}'s per-call behavior, which is what this test checks.
 */
@NativeTag
@Isolated("Reads process-wide native shape-cache refcounts")
public class ConstantShapeBufferRefCountTest {

    private static final int SHAPE_FUNCTION_CALLS = 50;

    @Test
    public void repeatedShapeFunctionCallsDoNotGrowRefCount() {
        requireCpuOrCuda();

        // A size unlikely to already be cached/held by other tests sharing this process, so the
        // before/after delta reflects only what this test does.
        INDArray x = Nd4j.createFromArray(diagonallyDominant(7));

        // Warm up: the first time `x` is used as an op input, a native OpaqueNDArray wrapper is
        // lazily built and cached on `x` (see the class javadoc above). That wrapper permanently
        // pins one extra reference to x's ConstantShapeBuffer, independent of and unrelated to the
        // per-call pin-and-release behavior this test exists to check. Absorb that one-time cost
        // here, before the baseline is read, instead of letting it masquerade as growth from the
        // loop below.
        Nd4j.getExecutioner().calculateOutputShape(
                DynamicCustomOp.builder("matrix_inverse").addInputs(x).build());

        long[] shapeInfo = x.shapeInfoJava();

        ConstantCacheSubsystem cache = ConstantCacheSubsystem.getInstance();
        OpaqueConstantShapeBuffer handle = cache.getOrCreateShapeBufferHandle(shapeInfo);
        int before = cache.getShapeBufferRefCount(handle);
        assertTrue(before >= 0, "native refcount query must succeed (handle must be valid)");

        for (int i = 0; i < SHAPE_FUNCTION_CALLS; i++) {
            List<DataBuffer> shapes = Nd4j.getExecutioner().calculateOutputShape(
                    DynamicCustomOp.builder("matrix_inverse").addInputs(x).build());
            assertEquals(1, shapes.size(), "matrix_inverse has exactly one output");
        }

        int after = cache.getShapeBufferRefCount(handle);
        assertEquals(before, after, String.format(
                "ConstantShapeBuffer refcount grew by %d over %d calculateOutputShape calls for the "
                        + "same shape (before=%d, after=%d); ConstantShapeHelper::createShapeInfo is "
                        + "leaking a reference per call instead of pinning-and-releasing it",
                after - before, SHAPE_FUNCTION_CALLS, before, after));
    }

    private static float[][] diagonallyDominant(int size) {
        float[][] m = new float[size][size];
        for (int r = 0; r < size; r++) {
            for (int c = 0; c < size; c++) {
                m[r][c] = (r == c) ? size + 1f : 1f;
            }
        }
        return m;
    }

    private static boolean isBackend(String name) {
        return name.equalsIgnoreCase(Nd4j.getExecutioner().getEnvironmentInformation().getProperty("backend"));
    }

    /**
     * matrix_inverse is excluded from the Vulkan build entirely (no numeric kernel), so its
     * calculateOutputShape() - the very thing under test - is never registered there either.
     */
    private static void requireCpuOrCuda() {
        assumeTrue(isBackend("CUDA") || isBackend("CPU"), "CPU or CUDA backend");
    }
}
