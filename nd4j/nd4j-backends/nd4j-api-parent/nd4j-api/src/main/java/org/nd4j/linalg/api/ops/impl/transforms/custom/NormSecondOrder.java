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

package org.nd4j.linalg.api.ops.impl.transforms.custom;

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ops.impl.broadcast.BiasAddGrad;
import org.nd4j.linalg.api.ops.impl.broadcast.BroadcastMulOp;

/**
 * Shared second-order adjoint math for the layer-norm/standardize family
 * ({@link LayerNormBp}, {@link FusedLayerNormBp}, {@link StandardizeBp}): the
 * standardize-nonlinearity adjoint {@link #coreBp} and its full direct
 * second-order term {@link #directSecondOrder}, plus channel-axis broadcast/
 * reduce helpers that work for any rank without a Java-side shape read (a bp
 * op's inputs are ARRAY-typed SameDiff variables in a real model, and
 * {@code SDVariable.getShape()} returns null for those).
 */
final class NormSecondOrder {

    private NormSecondOrder() {
    }

    /**
     * Adjoint of {@code s=(x-mean(x))/sigma} (the standardize nonlinearity):
     * {@code coreBp(s,sigma,h,dims) = (1/sigma)*(h-mean(h)-s*mean(s*h))}.
     */
    static SDVariable coreBp(SDVariable s, SDVariable sigma, SDVariable h, long[] dims) {
        SDVariable meanH = h.mean(true, dims);
        SDVariable c = s.mul(h).mean(true, dims);
        return h.sub(meanH).sub(s.mul(c)).div(sigma);
    }

    /**
     * Full second-order "direct" term shared by {@link StandardizeBp} (as its
     * whole dL/dx) and {@link LayerNormBp}/{@link FusedLayerNormBp} (as the
     * via-direct component of dL/dx, before adding the via-gain term): given
     * the forward nonlinearity's {@code s}/{@code sigma}, its own second input
     * {@code h}, and the upstream gradient {@code dZ} for this op's dL/dh
     * output.
     */
    static SDVariable directSecondOrder(SDVariable s, SDVariable sigma, SDVariable h, SDVariable dZ, long[] dims) {
        SDVariable k = coreBp(s, sigma, h, dims);
        SDVariable cCoeff = s.mul(h).mean(true, dims);
        SDVariable qCoeff = dZ.mul(s).mean(true, dims);
        SDVariable rCoeff = dZ.mul(k).mean(true, dims);
        SDVariable meanDZ = dZ.mean(true, dims);

        SDVariable term1 = s.div(sigma).mul(qCoeff.mul(cCoeff).div(sigma).sub(rCoeff));
        SDVariable term2 = qCoeff.div(sigma).mul(k);
        SDVariable term3 = cCoeff.div(sigma.mul(sigma)).mul(dZ.sub(meanDZ));
        return term1.sub(term2).sub(term3);
    }

    /**
     * Broadcast-multiplies an x-shaped value by a channel-shaped (size
     * {@code C}) vector along the channel axis ({@code channelsFirst} ? axis 1
     * : the last axis), for any rank, without a Java-side shape read -- mirrors
     * the native {@code applyBroadcast(Multiply, {dimC}, ...)} call layer_norm.cpp
     * itself uses for the identical gain/bias broadcast.
     */
    static SDVariable multiplyAlongChannel(SameDiff sd, SDVariable xShaped, SDVariable channelVec, boolean channelsFirst) {
        long dimC = channelsFirst ? 1 : -1;
        return new BroadcastMulOp(sd, xShaped, channelVec, new long[]{dimC}).outputVariable();
    }

    /**
     * Sums an x-shaped value over every axis except the channel axis, producing
     * a channel-shaped (size {@code C}) result, for any rank, without a
     * Java-side shape read. {@code xShaped} and {@code channelShapedRef} are
     * only used for their shape/dtype (matching {@code biasadd_bp}'s own
     * contract, confirmed by its doDiff: dL/d(input)=0, dL/d(bias)=0); the
     * numeric result depends only on {@code v}.
     */
    static SDVariable sumAllButChannel(SameDiff sd, SDVariable xShaped, SDVariable channelShapedRef, SDVariable v, boolean channelsFirst) {
        return new BiasAddGrad(sd, xShaped, channelShapedRef, v, channelsFirst).outputs().get(1);
    }
}
