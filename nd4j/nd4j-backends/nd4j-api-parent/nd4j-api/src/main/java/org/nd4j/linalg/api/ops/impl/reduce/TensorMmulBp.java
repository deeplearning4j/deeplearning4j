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
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

package org.nd4j.linalg.api.ops.impl.reduce;

import lombok.EqualsAndHashCode;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.bp.MulBpOp;
import org.nd4j.linalg.factory.Nd4j;
import java.util.Arrays;
import java.util.List;

@EqualsAndHashCode
public class TensorMmulBp  extends DynamicCustomOp {

    public TensorMmulBp(){}

    public TensorMmulBp(SameDiff samediff, SDVariable x, SDVariable y,SDVariable c, SDVariable gradAtOutput, int[][] axes) {
        this(samediff, x, y, c,gradAtOutput, axes[0], axes[1]);
    }

    /** With the forward op's transposes: x, y and the output each reversed in their axes before or after the product. */
    public TensorMmulBp(SameDiff samediff, SDVariable x, SDVariable y, SDVariable c, SDVariable gradAtOutput, int[][] axes,
                        MMulTranspose transposes) {
        this(samediff, x, y, c, gradAtOutput, axes[0], axes[1]);
        addBArgument(transposes.isTransposeA(), transposes.isTransposeB(), transposes.isTransposeResult());
    }

    public TensorMmulBp(SameDiff samediff, SDVariable x, SDVariable y,SDVariable c, SDVariable gradAtOutput, int[] axesX, int[] axesY ) {
        super(null, samediff, new SDVariable[]{x,y, c,gradAtOutput});
        addIArgument(axesX.length);
        addIArgument(axesX);
        addIArgument(axesY.length);
        addIArgument(axesY);
    }

    public TensorMmulBp(INDArray x, INDArray y, INDArray gradAtOutput, int[][] axes) {
        this(x, y, gradAtOutput, axes[0], axes[1]);
    }

    public TensorMmulBp(INDArray x, INDArray y, INDArray gradAtOutput, int[] axesX, int[] axesY) {
        super(null,new INDArray[]{x, y,null, gradAtOutput},null);
        addIArgument(axesX.length);
        addIArgument(axesX);
        addIArgument(axesY.length);
        addIArgument(axesY);
    }

    public TensorMmulBp(INDArray x, INDArray y, INDArray gradAtOutput, INDArray dldx, INDArray dldy, int[][] axes ) {
        this(x, y, gradAtOutput, dldx, dldy, axes[0], axes[1] );
    }

    public TensorMmulBp(INDArray x, INDArray y, INDArray gradAtOutput, INDArray dldx, INDArray dldy, int[] axesX, int[] axesY ) {
            super(null, new INDArray[]{x, y, gradAtOutput}, new INDArray[]{dldx, dldy});
            addIArgument(axesX.length);
            addIArgument(axesX);
            addIArgument(axesY.length);
            addIArgument(axesY);
    }

    @Override
    public String opName() {
        return "tensormmul_bp";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> i_v1) {
        SDVariable a = arg(0);
        SDVariable b = arg(1);
        SDVariable c = arg(2);
        SDVariable dC = arg(3);
        SDVariable uA = i_v1.get(0);
        SDVariable uB = i_v1.get(1);

        int numAxesA = getIArgument(0).intValue();
        long[] axesARaw = new long[numAxesA];
        for (int i = 0; i < numAxesA; i++) axesARaw[i] = getIArgument(1 + i);
        int numAxesB = getIArgument(1 + numAxesA).intValue();
        long[] axesBRaw = new long[numAxesB];
        for (int i = 0; i < numAxesB; i++) axesBRaw[i] = getIArgument(2 + numAxesA + i);

        boolean transposeA = numBArguments() > 0 && getBArgument(0);
        boolean transposeB = numBArguments() > 1 && getBArgument(1);
        boolean transposeResult = numBArguments() > 2 && getBArgument(2);

        // axesA/axesB are this op's own config (always resolvable via getIArgument, never a shape
        // read) and stay static Java longs. Everything that depends on a/b/c/dC's rank - which is
        // unconditionally unresolvable in Java when those are ARRAY-typed (upstream-op outputs) -
        // is built as a dynamic graph value instead: sd.rank(..) for the rank itself, listDiff
        // against a dynamic range for the free-axis complement, and permute(SDVariable)/
        // reshape(SDVariable) driven by those dynamic index vectors for the actual tensordot
        // reshape/matmul/reshape-back. No array below is ever sized by a tensor's rank.
        SDVariable rankA = sameDiff.rank(a);
        SDVariable rankB = sameDiff.rank(b);
        SDVariable axesAVar = normalizedAxes(axesARaw, rankA);
        SDVariable axesBVar = normalizedAxes(axesBRaw, rankB);

        // transposeA/transposeB/transposeResult reverse all axes of a/b/dC before axesAVar/
        // axesBVar are applied (tmmulTransposedView in tensormmul.cpp), so axesAVar/axesBVar and
        // the free-axis complements below are relative to these (possibly reversed) effective
        // views. Reversing a rank-0/1 index vector is already a no-op, so (unlike the previous
        // static version) no separate rank>1 guard is needed here.
        SDVariable reverseA = reverseRange(rankA);
        SDVariable reverseB = reverseRange(rankB);
        SDVariable aEff = transposeA ? a.permute(reverseA) : a;
        SDVariable bEff = transposeB ? b.permute(reverseB) : b;
        SDVariable uAEff = transposeA ? uA.permute(reverseA) : uA;
        SDVariable uBEff = transposeB ? uB.permute(reverseB) : uB;

        // matmul_bp's convention: a scalar upstream gradient broadcasts uniformly to every
        // element of the forward output (as if a sum() sat between tensormmul and the loss);
        // tensormmul_bp fills dC to c's shape before using it. dC.mul(onesLike(c)) performs
        // exactly that fill when dC is a scalar and is a harmless identity multiply when dC
        // already has c's shape, so both cases are handled without a Java-side length check.
        SDVariable dcRaw = dC.mul(sameDiff.onesLike(c));
        SDVariable dcRank = sameDiff.rank(dcRaw);
        SDVariable reverseDc = reverseRange(dcRank);
        SDVariable dcEff = transposeResult ? dcRaw.permute(reverseDc) : dcRaw;

        SDVariable freeA = freeAxes(aEff, axesAVar);
        SDVariable freeB = freeAxes(bEff, axesBVar);

        // dcEff's own layout is (freeA-of-aEff, freeB-of-bEff): its shape is exactly the
        // concatenation of aEff's free-axis sizes and bEff's free-axis sizes, in that order, so
        // only the flatten-to-matrix reshape below is needed for it - no permute of its own.
        SDVariable rows = sameDiff.prod(sameDiff.gather(sameDiff.shape(aEff), freeA, 0));
        SDVariable cols = sameDiff.prod(sameDiff.gather(sameDiff.shape(bEff), freeB, 0));
        SDVariable contracted = sameDiff.prod(sameDiff.gather(sameDiff.shape(aEff), axesAVar, 0));

        SDVariable aOrder = sameDiff.concat(0, freeA, axesAVar);
        SDVariable bOrder = sameDiff.concat(0, axesBVar, freeB);
        SDVariable aMatShape = sameDiff.stack(0, rows, contracted);
        SDVariable bMatShape = sameDiff.stack(0, contracted, cols);
        SDVariable dcMatShape = sameDiff.stack(0, rows, cols);

        SDVariable aMat = aEff.permute(aOrder).reshape(aMatShape);
        SDVariable bMat = bEff.permute(bOrder).reshape(bMatShape);
        SDVariable dcMat = dcEff.reshape(dcMatShape);
        SDVariable uAMat = uAEff.permute(aOrder).reshape(aMatShape);
        SDVariable uBMat = uBEff.permute(bOrder).reshape(bMatShape);

        // TensorMmulBp's own forward is dAeff = dcMat @ bMat^T, dBeff = aMat^T @ dcMat - the
        // standard matmul backward formula applied to the forward tensordot expressed as the
        // single matmul aMat @ bMat = dcMat. doDiff needs the gradient of that same formula given
        // upstream (uAMat, uBMat); applying the standard matmul-backward rule to each of the two
        // matmuls above, and summing their two contributions to d(dcMat), gives the closed form
        // below. dAeff never depends on a's values (only on b and dcMat) and dBeff never depends
        // on b's values (only on a and dcMat), so d(aMat) and d(bMat) each come from a single
        // branch.
        SDVariable dAMat = sameDiff.mmul(dcMat, uBMat, false, true, false);
        SDVariable dBMat = sameDiff.mmul(uAMat, dcMat, true, false, false);
        SDVariable dDcMat = sameDiff.mmul(uAMat, bMat, false, false, false)
                .add(sameDiff.mmul(aMat, uBMat, false, false, false));

        SDVariable dAEff = dAMat.reshape(sameDiff.gather(sameDiff.shape(aEff), aOrder, 0))
                .permute(invertPermutation(aOrder));
        SDVariable dBEff = dBMat.reshape(sameDiff.gather(sameDiff.shape(bEff), bOrder, 0))
                .permute(invertPermutation(bOrder));
        SDVariable dDcEff = dDcMat.reshape(sameDiff.concat(0,
                sameDiff.gather(sameDiff.shape(aEff), freeA, 0),
                sameDiff.gather(sameDiff.shape(bEff), freeB, 0)));

        SDVariable dA = transposeA ? dAEff.permute(reverseA) : dAEff;
        SDVariable dB = transposeB ? dBEff.permute(reverseB) : dBEff;
        SDVariable dDcRaw = transposeResult ? dDcEff.permute(reverseDc) : dDcEff;

        // "c" (arg(2), the forward tensordot's own output) is never read by tensormmul_bp, so it
        // carries no gradient. Undo the scalar broadcast applied to dcRaw above through the
        // existing broadcast-aware multiply gradient (reduceToShape(dDcRaw, dC's shape)) instead
        // of a Java-side length check.
        SDVariable dCInput = sameDiff.zerosLike(c);
        SDVariable dDc = new MulBpOp(sameDiff, dC, sameDiff.onesLike(c), dDcRaw).outputs().get(0);

        return Arrays.asList(dA, dB, dCInput, dDc);
    }

    /** 0,1,...,n-1 as a dynamic INT64 vector, where n is itself a dynamic scalar SDVariable. */
    private SDVariable dynamicRange(SDVariable n) {
        return sameDiff.range(sameDiff.constant(0L), n, sameDiff.constant(1L), DataType.INT64);
    }

    /** rank-1,rank-2,...,0 as a dynamic INT64 vector, where rank is itself a dynamic scalar SDVariable. */
    private SDVariable reverseRange(SDVariable rank) {
        return rank.sub(sameDiff.constant(1L)).sub(dynamicRange(rank));
    }

    /** axesRaw (op config, possibly containing negative indices) normalized to [0,rank) as a dynamic INT64 vector. */
    private SDVariable normalizedAxes(long[] axesRaw, SDVariable rank) {
        SDVariable axesConst = sameDiff.constant(Nd4j.createFromArray(axesRaw));
        SDVariable negMask = axesConst.lt(0.0).castTo(DataType.INT64);
        return axesConst.add(negMask.mul(rank));
    }

    /** The ascending-order complement of axes (normalized, non-negative) within [0, rank(x)), as a dynamic INT64 vector. */
    private SDVariable freeAxes(SDVariable x, SDVariable axes) {
        return sameDiff.math().listDiff(dynamicRange(sameDiff.rank(x)), axes)[0];
    }

    /** The inverse of permutation vector perm: the vector v such that v[perm[k]] = k for every k. */
    private SDVariable invertPermutation(SDVariable perm) {
        SDVariable identity = dynamicRange(sameDiff.sizeAt(perm, 0));
        return sameDiff.scatterUpdate(sameDiff.zerosLike(perm), perm, identity);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        Preconditions.checkState(dataTypes != null && dataTypes.size() == 4, "Expected exactly 3 inputs to tensormmul_bp op, got %s", dataTypes);
        Preconditions.checkState(dataTypes.get(0).isFPType() && dataTypes.get(1).isFPType() && dataTypes.get(0).isFPType(), "Inputs to tensormmul_bp op must both be a floating" +
                "point type: got %s", dataTypes);
        return dataTypes.subList(0, 2);
    }

}
