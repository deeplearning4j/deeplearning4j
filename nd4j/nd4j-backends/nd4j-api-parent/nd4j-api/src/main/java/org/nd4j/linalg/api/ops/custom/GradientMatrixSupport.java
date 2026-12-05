/*
 * SPDX-License-Identifier: Apache-2.0
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 */
package org.nd4j.linalg.api.ops.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;

/** Shape-polymorphic matrix projections and window permutations used by VJPs. */
final class GradientMatrixSupport {
    private GradientMatrixSupport() { }

    static SDVariable vector(SameDiff sd, SDVariable... scalars) {
        SDVariable[] entries = new SDVariable[scalars.length];
        for (int i = 0; i < scalars.length; i++) {
            entries[i] = scalars[i].castTo(DataType.INT64).reshape(1);
        }
        return sd.concat(0, entries);
    }

    static SDVariable transpose(SameDiff sd, SDVariable x) {
        SDVariable rank = sd.rank(x).castTo(DataType.INT64);
        SDVariable prefix = sd.range(sd.constant(0L), rank.sub(2), sd.constant(1L), DataType.INT64);
        return sd.permute(x, sd.concat(0, prefix, vector(sd, rank.sub(1), rank.sub(2))));
    }

    static SDVariable band(SameDiff sd, SDVariable x, SDVariable lower, SDVariable upper) {
        SDVariable rows = sd.range(sd.constant(0L), sd.sizeAt(x, -2), sd.constant(1L), DataType.INT64);
        SDVariable cols = sd.range(sd.constant(0L), sd.sizeAt(x, -1), sd.constant(1L), DataType.INT64);
        SDVariable offset = sd.expandDims(rows, 1).sub(sd.expandDims(cols, 0));
        SDVariable lowerMask = sd.booleanOr(lower.lt(0), offset.lte(lower));
        SDVariable upperMask = sd.booleanOr(upper.lt(0), offset.neg().lte(upper));
        return x.mul(lowerMask.castTo(x.dataType())).mul(upperMask.castTo(x.dataType()));
    }

    static SDVariable identity(SameDiff sd, SDVariable x) {
        return sd.math().eye(sd.sizeAt(x, -1)).castTo(x.dataType()).add(sd.zerosLike(x));
    }

    static SDVariable partition(SameDiff sd, SDVariable x, long window) {
        SDVariable n = sd.sizeAt(x, 0);
        SDVariable h = sd.sizeAt(x, 1).div(window);
        SDVariable w = sd.sizeAt(x, 2).div(window);
        SDVariable c = sd.sizeAt(x, 3);
        SDVariable side = sd.constant(window);
        SDVariable split = sd.reshape(x, vector(sd, n, h, side, w, side, c));
        return sd.reshape(sd.permute(split, 0, 1, 3, 2, 4, 5),
                vector(sd, n.mul(h).mul(w), side, side, c));
    }

    static SDVariable unpartition(SameDiff sd, SDVariable eps, SDVariable original, long window) {
        SDVariable n = sd.sizeAt(original, 0);
        SDVariable h = sd.sizeAt(original, 1).div(window);
        SDVariable w = sd.sizeAt(original, 2).div(window);
        SDVariable c = sd.sizeAt(original, 3);
        SDVariable side = sd.constant(window);
        SDVariable split = sd.reshape(eps, vector(sd, n, h, w, side, side, c));
        return sd.reshape(sd.permute(split, 0, 1, 3, 2, 4, 5), sd.shape(original));
    }
}
