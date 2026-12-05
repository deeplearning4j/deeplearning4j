/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.api.ops.impl.sparse;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Forward-only CSR SpMV with a user-selected algebraic semiring.
 * Graph algorithms are not differentiable; {@link #doDiff} is intentionally absent.
 *
 * <p>C++ op name: {@code csr_spmv_semiring}
 * <ul>
 *   <li>Inputs:  values[nnz], colIdx[nnz INT32], rowPtr[rows+1 INT32], x[cols]</li>
 *   <li>IArgs:   rows, cols, semiring (integer code from {@link Semiring#code()})</li>
 *   <li>Output:  y[rows]</li>
 * </ul>
 *
 * <p>For each row i, the output is computed as:
 * <pre>
 *   y[i] = REDUCE_{k in row i}( add(acc, mul(values[k], x[colIdx[k]])) )
 * </pre>
 * where {@code mul} and {@code add} are determined by the chosen {@link Semiring}.
 *
 * @see Semiring
 * @see CsrSpmv
 */
public class CsrSpmvSemiring extends DynamicCustomOp {

    /** Number of rows in the sparse matrix. */
    private long rows;
    /** Number of columns in the sparse matrix. */
    private long cols;
    /** The algebraic semiring used for the multiply-reduce. */
    private Semiring semiring;

    /** No-arg constructor required for op-registry reflection. */
    public CsrSpmvSemiring() {}

    /**
     * Eager (INDArray) constructor.
     *
     * @param values   1D [nnz] non-zero values (floating dtype)
     * @param colIdx   1D [nnz] INT32 column indices
     * @param rowPtr   1D [rows+1] INT32 row pointers
     * @param x        1D dense vector of length {@code cols}
     * @param rows     number of rows in the logical dense matrix
     * @param cols     number of columns in the logical dense matrix
     * @param semiring the algebraic semiring to use for the multiply-reduce
     */
    public CsrSpmvSemiring(INDArray values, INDArray colIdx, INDArray rowPtr, INDArray x,
                            long rows, long cols, Semiring semiring) {
        super(new INDArray[]{values, colIdx, rowPtr, x}, null);
        this.rows = rows;
        this.cols = cols;
        this.semiring = semiring;
        addIArgument(rows, cols, semiring.code());
    }

    /**
     * SameDiff (symbolic) constructor.
     *
     * @param sd       the SameDiff graph
     * @param values   SDVariable [nnz] non-zero values
     * @param colIdx   SDVariable [nnz] INT32 column indices
     * @param rowPtr   SDVariable [rows+1] INT32 row pointers
     * @param x        SDVariable dense vector of length {@code cols}
     * @param rows     number of rows
     * @param cols     number of columns
     * @param semiring the algebraic semiring to use for the multiply-reduce
     */
    public CsrSpmvSemiring(SameDiff sd, SDVariable values, SDVariable colIdx, SDVariable rowPtr,
                            SDVariable x, long rows, long cols, Semiring semiring) {
        super(sd, new SDVariable[]{values, colIdx, rowPtr, x});
        this.rows = rows;
        this.cols = cols;
        this.semiring = semiring;
        addIArgument(rows, cols, semiring.code());
    }

    @Override
    public String opName() { return "csr_spmv_semiring"; }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        // Output dtype matches values (input[0]) dtype
        return Collections.singletonList(dataTypes.get(0));
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grads) {
        // y[i] = REDUCE_{k in row i}(add(acc, mul(values[k], x[colIdx[k]]))). PLUS_TIMES is standard
        // CSR SpMV (y=A@x): dValues[k]=dY[row(k)]*x[colIdx[k]], dX[j]=sum_{k:colIdx[k]==j}
        // values[k]*dY[row(k)]. OR_AND is a boolean semiring (BFS frontier): no real-valued gradient,
        // zeros. MIN_PLUS/MAX_PLUS/MIN_TIMES are tropical: differentiable a.e. via argmin/argmax
        // routing to the selected k per row, exactly like reduce_max_bp/reduce_min_bp (ties split
        // equally across every k achieving the row's min/max). Runtime row ends map each
        // nonzero position to its row, including empty rows.
        SDVariable valuesVar = arg(0);
        SDVariable colIdxVar = arg(1);
        SDVariable rowPtrVar = arg(2);
        SDVariable xVar = arg(3);
        SDVariable dY = grads.get(0);

        if (semiring == Semiring.OR_AND) {
            return Arrays.asList(sameDiff.zerosLike(valuesVar), sameDiff.zerosLike(colIdxVar),
                    sameDiff.zerosLike(rowPtrVar), sameDiff.zerosLike(xVar));
        }

        SDVariable positions = sameDiff.range(sameDiff.constant(Nd4j.scalar(0L)),
                sameDiff.sizeAt(valuesVar, 0), sameDiff.constant(Nd4j.scalar(1L)), rowPtrVar.dataType()).reshape(-1, 1);
        SDVariable rowEnds = sameDiff.gather(rowPtrVar,
                sameDiff.range(1, rows + 1, 1, rowPtrVar.dataType()), 0).reshape(1, -1);
        SDVariable rowIndices = positions.gte(rowEnds).castTo(DataType.INT64).sum(1);
        SDVariable dYGathered = sameDiff.gather(dY, rowIndices, 0);
        SDVariable xGathered = sameDiff.gather(xVar, colIdxVar, 0);

        if (semiring == Semiring.PLUS_TIMES) {
            SDVariable dValues = dYGathered.mul(xGathered);
            SDVariable contrib = valuesVar.mul(dYGathered);
            SDVariable dX = sameDiff.scatterAdd(sameDiff.zerosLike(xVar), colIdxVar, contrib);
            return Arrays.asList(dValues, sameDiff.zerosLike(colIdxVar), sameDiff.zerosLike(rowPtrVar), dX);
        }

        // Tropical: term[k] = mul(values[k], x[colIdx[k]]); y[i] = add-reduce (min/max) of term
        // over k in row i, found via an unsorted segment reduction keyed by rowIndices.
        SDVariable term = (semiring == Semiring.MIN_TIMES) ? valuesVar.mul(xGathered) : valuesVar.add(xGathered);
        SDVariable reduced = (semiring == Semiring.MAX_PLUS)
                ? sameDiff.unsortedSegmentMax(term, rowIndices, (int) rows)
                : sameDiff.unsortedSegmentMin(term, rowIndices, (int) rows); // [rows]
        SDVariable reducedExpanded = sameDiff.gather(reduced, rowIndices, 0); // [nnz]
        SDVariable isSelected = sameDiff.eq(term, reducedExpanded).castTo(term.dataType()); // [nnz]
        SDVariable tieCount = sameDiff.unsortedSegmentSum(isSelected, rowIndices, (int) rows); // [rows]
        SDVariable tieCountExpanded = sameDiff.gather(tieCount, rowIndices, 0); // [nnz]
        SDVariable weight = isSelected.div(tieCountExpanded); // [nnz]
        SDVariable routedGrad = weight.mul(dYGathered); // [nnz]

        SDVariable dValues;
        SDVariable dX;
        if (semiring == Semiring.MIN_TIMES) {
            dValues = routedGrad.mul(xGathered);
            SDVariable contrib = routedGrad.mul(valuesVar);
            dX = sameDiff.scatterAdd(sameDiff.zerosLike(xVar), colIdxVar, contrib);
        } else {
            dValues = routedGrad;
            dX = sameDiff.scatterAdd(sameDiff.zerosLike(xVar), colIdxVar, routedGrad);
        }
        return Arrays.asList(dValues, sameDiff.zerosLike(colIdxVar), sameDiff.zerosLike(rowPtrVar), dX);
    }
}
