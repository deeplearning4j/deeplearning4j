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

package org.nd4j.autodiff.samediff.lastkv;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.VariableType;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Qr;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Svd;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * White-box subspace-aware checkpoint merging utilities for multi-domain LastKV specialists.
 *
 * <p>Implements batched 3D randomized-SVD nullspace-protected orthogonal grafting (projecting a
 * secondary specialist's task delta onto the orthogonal complement of a primary specialist's
 * top-{@code k} right singular subspace) alongside Polyak bus-EMA averaging for shared LastKV
 * adapters, gates, norms, and linear-attention layers.</p>
 */
public final class LastKVModelMerger {

    private static final List<String> BUS_TAGS = Arrays.asList(
            "blend_params", "adapter.", "gate.", "norm", "linear_attn", "blend_gates.");

    private LastKVModelMerger() {
    }

    /**
     * Compute top-{@code k} right singular vectors {@code V_k} of shape {@code [B, N, k_eff]}
     * for batched {@code [B, M, N]} tensors via randomized range finder (QR + power iterations + SVD).
     */
    public static INDArray batchedTopRightSingularVectors(
            INDArray matrixBatch, int k, int oversample, int niter, long seed) {
        Preconditions.checkArgument(matrixBatch.rank() == 3,
                "Expected rank-3 [B, M, N] matrixBatch, got rank %s", matrixBatch.rank());
        long batch = matrixBatch.size(0);
        long m = matrixBatch.size(1);
        long n = matrixBatch.size(2);
        int q = (int) Math.min(Math.min((long) k + oversample, m), n);
        int kEff = Math.min(k, q);
        DataType origDt = matrixBatch.dataType();
        if (kEff <= 0) {
            return Nd4j.zeros(origDt, batch, n, 0);
        }

        INDArray aAll = matrixBatch.castTo(DataType.FLOAT);
        INDArray out = Nd4j.zeros(DataType.FLOAT, batch, n, kEff);
        INDArray omegaAll = LastKVOps.randnFloat(seed, batch, m, q);

        for (int b = 0; b < batch; b++) {
            INDArray a = aAll.slice(b, 0).dup('c'); // [M, N]
            double norm = a.norm2Number().doubleValue();
            if (norm <= 1e-10) {
                continue;
            }
            INDArray aT = a.transpose().dup('c'); // [N, M]
            INDArray omega = omegaAll.slice(b, 0).dup('c'); // [M, q]
            INDArray y = aT.mmul(omega); // [N, q]
            INDArray qMat = reducedQrQ(y); // [N, q]
            for (int it = 0; it < niter; it++) {
                INDArray z = a.mmul(qMat); // [M, q]
                INDArray qz = reducedQrQ(z); // [M, q]
                y = aT.mmul(qz); // [N, q]
                qMat = reducedQrQ(y); // [N, q]
            }
            INDArray bMat = a.mmul(qMat); // [M, q]
            // Svd outputs [S, U, V] where bMat = U * diag(S) * V^T, so V has shape [q, q]
            INDArray[] svdOuts = Nd4j.exec(new Svd(bMat, false, true, 16));
            INDArray vSmall = svdOuts[2]; // [q, min(M,q)] with columns = right singular vectors
            INDArray vTop = vSmall.get(NDArrayIndex.all(), NDArrayIndex.interval(0, kEff)).dup('c'); // [q, kEff]
            INDArray vk = qMat.mmul(vTop); // [N, kEff]
            out.slice(b, 0).assign(vk);
        }

        return origDt == DataType.FLOAT ? out : out.castTo(origDt);
    }

    public static INDArray batchedTopRightSingularVectors(INDArray matrixBatch, int k) {
        return batchedTopRightSingularVectors(matrixBatch, k, 4, 2, 42L);
    }

    /**
     * Merge two specialist weights onto {@code baseWeight} via nullspace-protected orthogonal grafting.
     *
     * <p>Projects {@code delta_secondary = secondary - base} onto the orthogonal complement of
     * {@code delta_primary = primary - base}'s top-{@code rankK} right singular input subspace so
     * grafted capabilities do not destructively interfere with primary-domain behavior.</p>
     */
    public static INDArray nullspaceOrthogonalGraft(
            INDArray baseWeight,
            INDArray primaryWeight,
            INDArray secondaryWeight,
            int rankK,
            double primaryScale,
            double secondaryScale) {
        Preconditions.checkNotNull(baseWeight, "baseWeight must not be null");
        Preconditions.checkNotNull(primaryWeight, "primaryWeight must not be null");
        Preconditions.checkNotNull(secondaryWeight, "secondaryWeight must not be null");

        DataType origDt = baseWeight.dataType();
        long[] origShape = baseWeight.shape();
        INDArray baseF = baseWeight.castTo(DataType.FLOAT);
        INDArray dPri = primaryWeight.castTo(DataType.FLOAT).sub(baseF);
        INDArray dSec = secondaryWeight.castTo(DataType.FLOAT).sub(baseF);

        if (dPri.rank() != 2 && dPri.rank() != 3) {
            INDArray merged = baseF.add(dPri.mul(primaryScale)).add(dSec.mul(secondaryScale));
            return origDt == DataType.FLOAT ? merged : merged.castTo(origDt);
        }

        INDArray dPri3d = dPri.rank() == 2 ? Nd4j.expandDims(dPri, 0) : dPri;
        INDArray dSec3d = dSec.rank() == 2 ? Nd4j.expandDims(dSec, 0) : dSec;

        INDArray vk = batchedTopRightSingularVectors(dPri3d, rankK);
        INDArray dSecOrth;
        if (vk.size(2) > 0) {
            INDArray proj = Nd4j.matmul(Nd4j.matmul(dSec3d, vk), vk.permute(0, 2, 1).dup('c'));
            dSecOrth = dSec3d.sub(proj);
        } else {
            dSecOrth = dSec3d;
        }

        INDArray merged = baseF.reshape(dPri3d.shape())
                .add(dPri3d.mul(primaryScale))
                .add(dSecOrth.mul(secondaryScale))
                .reshape(origShape);
        return origDt == DataType.FLOAT ? merged : merged.castTo(origDt);
    }

    public static INDArray nullspaceOrthogonalGraft(
            INDArray baseWeight, INDArray primaryWeight, INDArray secondaryWeight, int rankK) {
        return nullspaceOrthogonalGraft(baseWeight, primaryWeight, secondaryWeight, rankK, 1.0, 1.0);
    }

    /**
     * Merge two LastKV specialist state maps with nullspace orthogonal grafting on 2D/3D matrices
     * and Polyak bus-EMA averaging on shared adapters, gates, norms, and 1D parameters.
     */
    public static Map<String, INDArray> mergeLastKvStateDicts(
            Map<String, INDArray> baseSd,
            Map<String, INDArray> primarySd,
            Map<String, INDArray> secondarySd,
            int rankK,
            double primaryScale,
            double secondaryScale,
            double busEmaWeight) {
        Preconditions.checkNotNull(baseSd, "baseSd must not be null");
        Preconditions.checkNotNull(primarySd, "primarySd must not be null");
        Preconditions.checkNotNull(secondarySd, "secondarySd must not be null");

        Map<String, INDArray> out = new LinkedHashMap<>();
        for (Map.Entry<String, INDArray> entry : baseSd.entrySet()) {
            String key = entry.getKey();
            INDArray wBase = entry.getValue();
            INDArray wPri = primarySd.getOrDefault(key, wBase);
            INDArray wSec = secondarySd.getOrDefault(key, wBase);

            if (isBusKey(key) || wBase.rank() < 2) {
                INDArray w = wPri.castTo(DataType.FLOAT).mul(busEmaWeight)
                        .add(wSec.castTo(DataType.FLOAT).mul(1.0 - busEmaWeight));
                out.put(key, w.dataType() == wBase.dataType() ? w : w.castTo(wBase.dataType()));
            } else {
                out.put(key, nullspaceOrthogonalGraft(
                        wBase, wPri, wSec, rankK, primaryScale, secondaryScale));
            }
        }
        return out;
    }

    public static Map<String, INDArray> mergeLastKvStateDicts(
            Map<String, INDArray> baseSd,
            Map<String, INDArray> primarySd,
            Map<String, INDArray> secondarySd) {
        return mergeLastKvStateDicts(baseSd, primarySd, secondarySd, 16, 1.0, 1.0, 0.75);
    }

    /**
     * Convenience helper that merges trainable {@link VariableType#VARIABLE} arrays across three
     * {@link SameDiff} models into {@code targetModel} in-place.
     */
    public static int mergeSameDiffModels(
            SameDiff baseModel,
            SameDiff primaryModel,
            SameDiff secondaryModel,
            SameDiff targetModel,
            int rankK,
            double primaryScale,
            double secondaryScale,
            double busEmaWeight) {
        Map<String, INDArray> baseMap = extractVariables(baseModel);
        Map<String, INDArray> priMap = extractVariables(primaryModel);
        Map<String, INDArray> secMap = extractVariables(secondaryModel);
        Map<String, INDArray> merged = mergeLastKvStateDicts(
                baseMap, priMap, secMap, rankK, primaryScale, secondaryScale, busEmaWeight);

        int updated = 0;
        for (Map.Entry<String, INDArray> e : merged.entrySet()) {
            SDVariable v = targetModel.getVariable(e.getKey());
            if (v != null && v.getArr() != null) {
                INDArray dst = v.getArr();
                INDArray src = e.getValue();
                dst.assign(src.dataType() == dst.dataType() ? src : src.castTo(dst.dataType()));
                dst.syncToDevice();
                updated++;
            }
        }
        return updated;
    }

    private static Map<String, INDArray> extractVariables(SameDiff sd) {
        Map<String, INDArray> map = new LinkedHashMap<>();
        for (SDVariable v : sd.variables()) {
            if (v.getVariableType() == VariableType.VARIABLE && v.getArr() != null) {
                map.put(v.name(), v.getArr());
            }
        }
        return map;
    }

    private static boolean isBusKey(String key) {
        for (String tag : BUS_TAGS) {
            if (key.contains(tag)) {
                return true;
            }
        }
        return false;
    }

    private static INDArray reducedQrQ(INDArray a) {
        INDArray[] qrOuts = Nd4j.exec(new Qr(a, false));
        return qrOuts[0];
    }
}
