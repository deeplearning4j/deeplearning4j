/*
 *  ******************************************************************************
 *  *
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
 *  *  SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */
package org.eclipse.deeplearning4j.nd4j.autodiff.samediff;

import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.shape.LongShapeDescriptor;
import org.nd4j.linalg.api.shape.options.ArrayOptionsHelper;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.INDArrayIndex;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;

/**
 * The memory layouts {@link KernelSpecLaneRowParityTest} presents a case's caller-fed operands in.
 *
 * <p>The values never change, only where they are stored: every operand of a laid-out case holds the
 * logical values {@code operandFor} built, so native's result is the same logical answer and every
 * lane owes the same fold as for dense C operands (the kernelspec fold model is shape-only and walks
 * the logical C index: {@code nativeCpuReduceOrder}, {@code nativeReduceOrder}). A lane or native
 * kernel that reads storage instead of the operand's own strides reads a different element, or the
 * sentinel a skipped cell holds.
 */
final class KernelCatalogLayout {
    private KernelCatalogLayout() {}

    /** How a case's caller-fed operands are stored. */
    enum InputLayout {
        /** As {@code operandFor} builds them: dense, C order. */
        C_DENSE,
        /**
         * Dense F order (ascending strides, no view flag), for every operand with at least two axes of
         * extent greater than one; an operand with fewer is already the same layout in both orders.
         */
        F_DENSE,
        /**
         * The innermost axis of extent greater than one at element stride 2, over a C allocation twice
         * as long along that axis whose skipped cells hold {@link #sentinelFor}; described with no view
         * or padded flag, so only the strides say it is not dense. Every operand of rank 1 or more.
         */
        STRIDED
    }

    /** One iteration's operands in a layout, and the dense allocation each is stored in. */
    static final class LaidOut {
        /**
         * The operands as {@code operandFor} built them: dense, C order, the same logical values as
         * {@link #operands}. Every oracle reads these, so a laid-out case is held to the dense answer,
         * never to native over the same layout.
         */
        final INDArray[] built;
        /** The operands fed to the case, in the layout. */
        final INDArray[] operands;
        /**
         * The whole allocation each operand is stored in (the operand itself when it is dense): a call
         * that writes a skipped cell changes it even though the operand's logical values do not.
         */
        final INDArray[] storage;
        /** Whether some operand is stored differently than {@code operandFor} built it. */
        final boolean changed;

        private LaidOut(INDArray[] built, INDArray[] operands, INDArray[] storage, boolean changed) {
            this.built = built;
            this.operands = operands;
            this.storage = storage;
            this.changed = changed;
        }
    }

    /**
     * {@code built} stored in {@code layout}. An operand whose index is {@code fixed} (a literal-int
     * operand, or a graph constant: its values are part of the slot's identity, not a fed operand), a
     * null, empty or rank-0 operand, and a non-numeric one stay as built.
     */
    static LaidOut layOut(InputLayout layout, INDArray[] built, boolean[] fixed) {
        final INDArray[] operands = built.clone();
        final INDArray[] storage = built.clone();
        boolean changed = false;
        if (layout == InputLayout.C_DENSE) return new LaidOut(built.clone(), operands, storage, false);
        for (int i = 0; i < built.length; i++) {
            final INDArray x = built[i];
            if (fixed[i] || x == null || x.isEmpty() || x.rank() == 0 || !isNumeric(x.dataType())) continue;
            switch (layout) {
                case F_DENSE: {
                    if (axesLongerThanOne(x) < 2) break;
                    final INDArray f = x.dup('f');
                    operands[i] = f;
                    storage[i] = f;
                    changed = true;
                    break;
                }
                case STRIDED: {
                    final int axis = innermostAxisLongerThanOne(x);
                    if (axis < 0) break;
                    final long[] shape = x.shape();
                    final long[] allocationShape = shape.clone();
                    allocationShape[axis] *= 2;
                    final INDArray allocation = Nd4j.valueArrayOf(allocationShape, sentinelFor(x.dataType()), x.dataType());
                    final INDArrayIndex[] every = new INDArrayIndex[shape.length];
                    for (int k = 0; k < shape.length; k++)
                        every[k] = k == axis ? NDArrayIndex.interval(0, 2, allocationShape[axis]) : NDArrayIndex.all();
                    // Filled through the framework's own (flagged) view, then described again with the
                    // flag cleared: the case operand carries strides alone.
                    final INDArray flagged = allocation.get(every);
                    flagged.assign(x);
                    final LongShapeDescriptor descriptor = LongShapeDescriptor.builder()
                            .shape(shape)
                            .stride(flagged.stride())
                            .offset(flagged.offset())
                            .order('c')
                            .extras(ArrayOptionsHelper.setOptionBit(0L, x.dataType()))
                            .build();
                    operands[i] = Nd4j.create(allocation.data(), descriptor);
                    storage[i] = allocation;
                    changed = true;
                    break;
                }
                default:
                    throw new IllegalStateException("unhandled layout " + layout);
            }
        }
        return new LaidOut(built.clone(), operands, storage, changed);
    }

    /** The shapes of {@code operands}, for a skip message. */
    static String shapesOf(INDArray[] operands) {
        final StringBuilder shapes = new StringBuilder();
        for (INDArray x : operands) {
            if (shapes.length() > 0) shapes.append(", ");
            shapes.append(x == null ? "null" : Arrays.toString(x.shape()));
        }
        return shapes.toString();
    }

    /**
     * What a skipped cell holds: NaN where the dtype has one, true for BOOL, else 97. A correct
     * kernel never reads it.
     */
    static double sentinelFor(DataType type) {
        if (type.isFPType()) return Double.NaN;
        return type == DataType.BOOL ? 1.0 : 97.0;
    }

    private static boolean isNumeric(DataType type) {
        return type.isNumerical() || type == DataType.BOOL;
    }

    private static int axesLongerThanOne(INDArray x) {
        int count = 0;
        for (long extent : x.shape()) if (extent > 1) count++;
        return count;
    }

    private static int innermostAxisLongerThanOne(INDArray x) {
        final long[] shape = x.shape();
        for (int k = shape.length - 1; k >= 0; k--) if (shape[k] > 1) return k;
        return -1;
    }
}
