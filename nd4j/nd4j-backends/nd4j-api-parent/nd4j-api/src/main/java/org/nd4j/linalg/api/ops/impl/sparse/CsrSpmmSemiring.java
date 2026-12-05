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
 * Forward-only CSR SpMM with a user-selected algebraic semiring.
 * Graph algorithms are not differentiable; {@link #doDiff} is intentionally absent.
 *
 * <p>C++ op name: {@code csr_spmm_semiring}
 * <ul>
 *   <li>Inputs:  values[nnz], colIdx[nnz INT32], rowPtr[rows+1 INT32], B[cols, n]</li>
 *   <li>IArgs:   rows, cols, semiring (integer code from {@link Semiring#code()})</li>
 *   <li>Output:  C[rows, n]</li>
 * </ul>
 *
 * <p>For each row i and output column j, the result is:
 * <pre>
 *   C[i, j] = REDUCE_{k in row i}( add(acc, mul(values[k], B[colIdx[k], j])) )
 * </pre>
 * where {@code mul} and {@code add} are determined by the chosen {@link Semiring}.
 *
 * @see Semiring
 * @see CsrSpmm
 */
public class CsrSpmmSemiring extends DynamicCustomOp {

    /** Number of rows in the sparse matrix. */
    private long rows;
    /** Number of columns in the sparse matrix. */
    private long cols;
    /** The algebraic semiring used for the multiply-reduce. */
    private Semiring semiring;

    /** No-arg constructor required for op-registry reflection. */
    public CsrSpmmSemiring() {}

    /**
     * Eager (INDArray) constructor.
     *
     * @param values   1D [nnz] non-zero values (floating dtype)
     * @param colIdx   1D [nnz] INT32 column indices
     * @param rowPtr   1D [rows+1] INT32 row pointers
     * @param B        2D dense matrix [cols, n]
     * @param rows     number of rows in the logical dense matrix A
     * @param cols     number of columns in the logical dense matrix A
     * @param semiring the algebraic semiring to use for the multiply-reduce
     */
    public CsrSpmmSemiring(INDArray values, INDArray colIdx, INDArray rowPtr, INDArray B,
                            long rows, long cols, Semiring semiring) {
        super(new INDArray[]{values, colIdx, rowPtr, B}, null);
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
     * @param B        SDVariable 2D dense matrix [cols, n]
     * @param rows     number of rows
     * @param cols     number of columns
     * @param semiring the algebraic semiring to use for the multiply-reduce
     */
    public CsrSpmmSemiring(SameDiff sd, SDVariable values, SDVariable colIdx, SDVariable rowPtr,
                            SDVariable B, long rows, long cols, Semiring semiring) {
        super(sd, new SDVariable[]{values, colIdx, rowPtr, B});
        this.rows = rows;
        this.cols = cols;
        this.semiring = semiring;
        addIArgument(rows, cols, semiring.code());
    }

    @Override
    public String opName() { return "csr_spmm_semiring"; }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        // Output dtype matches values (input[0]) dtype
        return Collections.singletonList(dataTypes.get(0));
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grads) {
        // C[i,j] = REDUCE_{k in row i}(add(acc, mul(values[k], B[colIdx[k],j]))).
        // PLUS_TIMES is standard CSR SpMM (C=A@B): dValues[k]=dot(dY[row(k),:],B[colIdx[k],:]),
        // dB[colIdx[k],:]+=values[k]*dY[row(k),:]. OR_AND is a boolean semiring (BFS frontier): no
        // real-valued gradient, zeros. MIN_PLUS/MAX_PLUS/MIN_TIMES are tropical: differentiable a.e.
        // via argmin/argmax routing to the selected k per (row,column), exactly like
        // reduce_max_bp/reduce_min_bp (ties split equally across every k achieving the row's
        // min/max). Runtime row ends map each nonzero position to its row, including empty rows.
        SDVariable valuesVar = arg(0);
        SDVariable colIdxVar = arg(1);
        SDVariable rowPtrVar = arg(2);
        SDVariable bVar = arg(3);
        SDVariable dY = grads.get(0);

        if (semiring == Semiring.OR_AND) {
            return Arrays.asList(sameDiff.zerosLike(valuesVar), sameDiff.zerosLike(colIdxVar),
                    sameDiff.zerosLike(rowPtrVar), sameDiff.zerosLike(bVar));
        }

        SDVariable positions = sameDiff.range(sameDiff.constant(Nd4j.scalar(0L)),
                sameDiff.sizeAt(valuesVar, 0), sameDiff.constant(Nd4j.scalar(1L)), rowPtrVar.dataType()).reshape(-1, 1);
        SDVariable rowEnds = sameDiff.gather(rowPtrVar,
                sameDiff.range(1, rows + 1, 1, rowPtrVar.dataType()), 0).reshape(1, -1);
        SDVariable rowIndices = positions.gte(rowEnds).castTo(DataType.INT64).sum(1);
        SDVariable dYGathered = sameDiff.gather(dY, rowIndices, 0); // [nnz, n]
        SDVariable bGathered = sameDiff.gather(bVar, colIdxVar, 0); // [nnz, n]

        if (semiring == Semiring.PLUS_TIMES) {
            SDVariable dValues = sameDiff.sum(dYGathered.mul(bGathered), false, 1); // [nnz]
            SDVariable contrib = dYGathered.mul(valuesVar.reshape(-1, 1)); // [nnz, n]
            SDVariable dB = sameDiff.scatterAdd(sameDiff.zerosLike(bVar), colIdxVar, contrib);
            return Arrays.asList(dValues, sameDiff.zerosLike(colIdxVar), sameDiff.zerosLike(rowPtrVar), dB);
        }

        // Tropical: term[k,j] = mul(values[k], B[colIdx[k],j]); C[i,j] = add-reduce (min/max) of
        // term over k in row i, found here via a per-column unsorted segment reduction keyed by
        // rowIndices (TF-style unsortedSegmentMin/Max broadcasts data's trailing columns).
        SDVariable term = (semiring == Semiring.MIN_TIMES)
                ? valuesVar.reshape(-1, 1).mul(bGathered)
                : valuesVar.reshape(-1, 1).add(bGathered);
        SDVariable reduced = (semiring == Semiring.MAX_PLUS)
                ? sameDiff.unsortedSegmentMax(term, rowIndices, (int) rows)
                : sameDiff.unsortedSegmentMin(term, rowIndices, (int) rows); // [rows, n]
        SDVariable reducedExpanded = sameDiff.gather(reduced, rowIndices, 0); // [nnz, n]
        SDVariable isSelected = sameDiff.eq(term, reducedExpanded).castTo(term.dataType()); // [nnz, n]
        SDVariable tieCount = sameDiff.unsortedSegmentSum(isSelected, rowIndices, (int) rows); // [rows, n]
        SDVariable tieCountExpanded = sameDiff.gather(tieCount, rowIndices, 0); // [nnz, n]
        SDVariable weight = isSelected.div(tieCountExpanded); // [nnz, n]
        SDVariable routedGrad = weight.mul(dYGathered); // [nnz, n]

        SDVariable dValues;
        SDVariable dB;
        if (semiring == Semiring.MIN_TIMES) {
            dValues = sameDiff.sum(routedGrad.mul(bGathered), false, 1);
            SDVariable contrib = routedGrad.mul(valuesVar.reshape(-1, 1));
            dB = sameDiff.scatterAdd(sameDiff.zerosLike(bVar), colIdxVar, contrib);
        } else {
            dValues = sameDiff.sum(routedGrad, false, 1);
            dB = sameDiff.scatterAdd(sameDiff.zerosLike(bVar), colIdxVar, routedGrad);
        }
        return Arrays.asList(dValues, sameDiff.zerosLike(colIdxVar), sameDiff.zerosLike(rowPtrVar), dB);
    }
}
