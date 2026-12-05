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
package org.nd4j.linalg.api.ops.impl.reduce.custom;

import org.nd4j.autodiff.samediff.SDIndex;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.common.util.ArrayUtil;
import org.nd4j.linalg.api.blas.params.MMulTranspose;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;
import org.nd4j.linalg.api.ops.impl.reduce.MmulBp;
import org.nd4j.linalg.api.ops.impl.transforms.pairwise.arithmetic.MulOp;
import org.nd4j.linalg.factory.Nd4j;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class BatchMmulBp extends DynamicCustomOp {
    protected int transposeA;
    protected int transposeB;

    protected int batchSize;

    public BatchMmulBp(SameDiff sameDiff, SDVariable[] matricesA, SDVariable[] matricesB,SDVariable[] eps, boolean transposeA, boolean transposeB) {
        this(sameDiff, ArrayUtil.concat(SDVariable.class,matricesA, matricesB,eps), transposeA, transposeB);
    }

    /**
     * The A matrices, then the B matrices, then the output gradients, for the plain product: alpha 1 and
     * beta 0 as constants.
     */
    public BatchMmulBp(SameDiff sameDiff,
                       SDVariable[] matrices,
                       boolean transposeA,
                       boolean transposeB) {
        this(sameDiff,
                sameDiff.constant(Nd4j.scalar(matrices[0].dataType(), 1.0)),
                sameDiff.constant(Nd4j.scalar(matrices[0].dataType(), 0.0)),
                Arrays.copyOfRange(matrices, 0, matrices.length / 3),
                Arrays.copyOfRange(matrices, matrices.length / 3, 2 * matrices.length / 3),
                Arrays.copyOfRange(matrices, 2 * matrices.length / 3, matrices.length),
                transposeA, transposeB);
    }



    public BatchMmulBp(SameDiff sd,
                       SDVariable alphas,
                       SDVariable betas,
                       SDVariable[] inputsA,
                       SDVariable[] inputsB,
                       SDVariable[] eps,
                       boolean transposeA,
                       boolean transposeB) {
        super(sd, ArrayUtil.concat(SDVariable.class,
                new SDVariable[]{alphas,betas},
                inputsA,inputsB,eps
        ));

        this.transposeA = transposeA ? 1 : 0;
        this.transposeB = transposeB ? 1 : 0;
        this.batchSize = inputsA.length;
        addArgs();
    }

    public BatchMmulBp(INDArray alphas,
                       INDArray betas,
                       INDArray[] inputsA,
                       INDArray[] inputsB,
                       INDArray[] eps,
                       boolean transposeA,
                       boolean transposeB) {
        super(ArrayUtil.concat(
                INDArray.class,
                new INDArray[]{alphas,betas},
                inputsA,inputsB,eps
        ),null);
        this.batchSize = inputsA.length;

        this.transposeA = transposeA ? 1 : 0;
        this.transposeB = transposeB ? 1 : 0;

        addArgs();
    }



    @Override
    public void configureWithSameDiff(SameDiff sameDiff) {
        super.configureWithSameDiff(sameDiff);
        SDVariable[] matrices = args();
        // BP inputs: alpha, beta, batchSize*A, batchSize*B, batchSize*dLdC
        // So (matrices.length - 2) must be divisible by 3
        Preconditions.checkState((matrices.length - 2) % 3 == 0, "The number of provided matrices (minus alpha/beta) needs" +
                " to be divisible by three, got %s total args.", matrices.length);
        this.batchSize = (matrices.length - 2) / 3;
        addArgs();
    }

    @Override
    public int getNumOutputs() {
        return 2 * batchSize + 2;
    }

    @Override
    public void configureFromArguments() {
        // batched_gemm_bp (batched_gemm.cpp:212-224) reads only INT_ARG(0)/INT_ARG(1)
        // (transA/transB) and derives batchSize itself from block.width(); the 3rd iArg
        // below exists only so Java-side configuration round-trips through serialization
        // without recomputing it.
        if(iArguments.size() >= 2) {
            this.transposeA = iArguments.get(0).intValue();
            this.transposeB = iArguments.get(1).intValue();
        }
        if(iArguments.size() >= 3) {
            this.batchSize = iArguments.get(2).intValue();
        }
    }

    public void addArgs() {
        if(iArguments.isEmpty())
            addIArgument(transposeA, transposeB, batchSize);
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> dataTypes) {
        List<DataType> out = new ArrayList<>();
        //alphas, betas, list of as, list of bs
        for(int i = 0; i < (batchSize * 2) + 2; i++) {  //-2 for the alpha and beta params
            Preconditions.checkState(dataTypes.get(i).isFPType(), "Inputs to batch mmul op must all be a floating point type: got %s", dataTypes);
            out.add(dataTypes.get(i));

        }

        return out;
    }

    public BatchMmulBp() {
    }

    @Override
    public String opName() {
        return "batched_gemm_bp";
    }

    /**
     * batched_gemm_bp's outputs (batched_gemm.cpp:212-311), per batch k independently: dLdA_k=alpha*gA_k,
     * dLdB_k=alpha*gB_k where [gA_k,gB_k]=matmul_bp(A_k,B_k,eps_k) (the alpha=1 formula, reused here via
     * MmulBp directly - "the MmulBp recursion"); dLdAlpha=sum_k(eps_k . (A_k op B_k)); dLdBeta=0 always
     * (beta scales the output's prior content, which is no input of this op).
     * Given upstream (uAlpha, uBeta[unused - dLdBeta is a constant, carries no gradient], uA_k, uB_k):
     * each A_k/B_k/eps_k gets two contributions - (1) MmulBp.doDiff(alpha*uA_k, alpha*uB_k), the
     * second-order formula through the alpha*matmul_bp(...) relation (alpha held fixed), and (2) the
     * alpha term's own gradient uAlphaK*gA_k (resp. gB_k, resp. A_k@B_k) from differentiating
     * dLdAlpha=sum(eps_k*(A_k@B_k)) directly. alpha's own gradient is sum_k(uA_k.gA_k + uB_k.gB_k)
     * (dLdAlpha doesn't depend on alpha, so uAlpha contributes nothing to grad(alpha)); beta's is 0.
     */
    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable alpha = arg(0);
        SDVariable beta = arg(1);
        MMulTranspose mt = new MMulTranspose(transposeA != 0, transposeB != 0, false);

        // alpha is either one global scalar (every batch shares it) or one value per batch
        // element (batched_gemm.cpp:230 requires alpha->lengthOf() <= 1 or == batchSize); the
        // upstream gradient grad.get(0) has that same shape. Multiplying it by a batchSize-length
        // ones vector (built from batchSize, a plain int -- never from a static shape read)
        // broadcasts a scalar grad.get(0) to batchSize copies of itself, or leaves an
        // already-batchSize-length grad.get(0) unchanged: one dynamic-shape-safe expression for
        // both cases, so indexing it per k below needs no branch on alpha's (possibly
        // unavailable) static shape.
        SDVariable onesBatch = sameDiff.constant(Nd4j.ones(alpha.dataType(), batchSize));
        SDVariable alphaFlat = sameDiff.reshape(alpha, -1);
        SDVariable alphaPerBatch = alphaFlat.mul(onesBatch);
        SDVariable gradAlphaPerBatch = sameDiff.reshape(grad.get(0), -1).mul(onesBatch);

        SDVariable[] alphaTerms = new SDVariable[batchSize];
        SDVariable[] gradA = new SDVariable[batchSize];
        SDVariable[] gradB = new SDVariable[batchSize];
        SDVariable[] gradEps = new SDVariable[batchSize];

        for (int k = 0; k < batchSize; k++) {
            SDVariable aK = arg(2 + k);
            SDVariable bK = arg(2 + batchSize + k);
            SDVariable epsK = arg(2 + 2 * batchSize + k);
            SDVariable uAK = grad.get(2 + k);
            SDVariable uBK = grad.get(2 + batchSize + k);
            SDVariable uAlphaK = gradAlphaPerBatch.get(SDIndex.point(k));
            SDVariable alphaK = alphaPerBatch.get(SDIndex.point(k));

            MmulBp fwdK = new MmulBp(sameDiff, aK, bK, epsK, mt);
            SDVariable[] unscaled = fwdK.outputVariables();

            List<SDVariable> viaRecursion = fwdK.doDiff(Arrays.asList(uAK.mul(alphaK), uBK.mul(alphaK)));

            SDVariable pK = aK.mmul(null, bK, mt);

            gradA[k] = viaRecursion.get(0).add(unscaled[0].mul(uAlphaK));
            gradB[k] = viaRecursion.get(1).add(unscaled[1].mul(uAlphaK));
            gradEps[k] = viaRecursion.get(2).add(pK.mul(uAlphaK));

            alphaTerms[k] = uAK.mul(unscaled[0]).sum().add(uBK.mul(unscaled[1]).sum());
        }

        // alphaStack is always exactly batchSize elements (one alphaTerms[k] per batch); alpha's
        // own shape is either that same batchSize-length vector (per-batch alpha) or a 1-element
        // scalar/[1] (shared alpha) -- batched_gemm.cpp:230's own precondition. Reducing
        // alphaStack down to alpha's actual shape is exactly the broadcast-gradient problem
        // multiply_bp already solves natively for every shape branch (MulBpOp: "gradX =
        // reduceToShape(y*eps, x)"), so it is reused here -- via the same forward-op-then-doDiff
        // pattern as MmulBp above -- instead of branching in Java on alpha's static shape (which
        // breaks for dynamically-shaped alpha and silently assumes batchSize vs. 1 are the only
        // possibilities). alpha .* onesBatch broadcasts exactly like alpha did when gradAlphaPerBatch
        // was built above; its gradient w.r.t. alpha, given upstream alphaStack, is correct whether
        // alpha was per-batch (identity) or scalar (summed and reshaped back), with no branch.
        SDVariable alphaStack = sameDiff.stack(0, alphaTerms);
        MulOp alphaBroadcastFwd = new MulOp(sameDiff, alphaFlat, onesBatch);
        SDVariable gradAlpha = alphaBroadcastFwd.doDiff(Collections.singletonList(alphaStack)).get(0)
                .reshape(alpha.shape());

        List<SDVariable> out = new ArrayList<>();
        out.add(gradAlpha);
        out.add(sameDiff.zerosLike(beta));
        out.addAll(Arrays.asList(gradA));
        out.addAll(Arrays.asList(gradB));
        out.addAll(Arrays.asList(gradEps));
        return out;
    }
}
