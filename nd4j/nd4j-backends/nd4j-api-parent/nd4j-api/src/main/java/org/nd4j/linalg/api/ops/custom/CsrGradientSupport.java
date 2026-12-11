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

/** Symbolic CSR edge-to-row map; row pointers and columns are discrete metadata. */
final class CsrGradientSupport {
    private CsrGradientSupport() { }

    static SDVariable sources(SameDiff sd, SDVariable rows, SDVariable columns, long count) {
        SDVariable row = sd.range(0, count, 1, DataType.INT64);
        SDVariable rows64 = rows.castTo(DataType.INT64).reshape(-1);
        SDVariable begin = sd.gather(rows64, row, 0).reshape(-1, 1);
        SDVariable end = sd.gather(rows64, row.add(1), 0).reshape(-1, 1);
        SDVariable edge = sd.range(sd.constant(0L), columns.length(), sd.constant(1L), DataType.INT64).reshape(1, -1);
        SDVariable member = edge.gte(begin).castTo(DataType.INT64).mul(edge.lt(end).castTo(DataType.INT64));
        return member.mul(row.reshape(-1, 1)).sum(0);
    }
}
