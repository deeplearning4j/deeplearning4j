/*
 * SPDX-License-Identifier: Apache-2.0
 */
package org.nd4j.linalg.api.ops.impl.layers.convolution;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;

/** Shape-driven adjoint of nearest-neighbor sum pooling. */
final class UpsamplingBpMath {
    private UpsamplingBpMath() {
    }

    static SDVariable expand(SameDiff sd, SDVariable upstream, SDVariable input,
                             SDVariable gradient, int rank) {
        SDVariable[] sourceShape = new SDVariable[2 * rank];
        SDVariable[] expandedShape = new SDVariable[2 * rank];
        for (int axis = 0; axis < rank; axis++) {
            SDVariable size = sd.sizeAt(input, axis);
            sourceShape[2 * axis] = size;
            sourceShape[2 * axis + 1] = sd.onesLike(size);
            expandedShape[2 * axis] = size;
            expandedShape[2 * axis + 1] = sd.sizeAt(gradient, axis).div(size);
        }
        SDVariable repeated = upstream.reshape(sd.stack(0, sourceShape))
                .mul(sd.onesLike(gradient).reshape(sd.stack(0, expandedShape)));
        return repeated.reshape(sd.shape(gradient));
    }
}
