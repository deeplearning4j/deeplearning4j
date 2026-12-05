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

package org.nd4j.linalg.api.ops.impl.transforms.strict;

import org.apache.commons.math3.util.FastMath;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.NoOpNameFoundException;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.BaseTransformStrictOp;

import java.util.Collections;
import java.util.List;

public class Stabilize extends BaseTransformStrictOp {
    // SD_MAX_CUTFOFF (system/common.h:198) is a float literal; widen the same float.
    private static final double STABILIZE_CUTOFF = 3.79297773665f;

    double realMin = 1.1755e-38f;
    double cutOff = FastMath.log(realMin);
    double k;

    public Stabilize(SameDiff sameDiff, SDVariable i_v, boolean inPlace, double realMin, double cutOff, double k) {
        super(sameDiff, i_v, inPlace);
        this.realMin = realMin;
        this.cutOff = cutOff;
        this.k = k;
        // The native op reads k as its one extra argument.
        this.extraArgs = new Object[]{k};
    }

    public Stabilize() {}

    public Stabilize(INDArray x, INDArray z, double k) {
        super(x, z);
        this.k = k;
        this.extraArgs = new Object[]{k};
    }

    public Stabilize(INDArray x, double k) {
        super(x);
        this.k = k;
        this.extraArgs = new Object[]{k};
    }

    @Override
    public int opNum() {
        return 19;
    }

    @Override
    public String opName() {
        return "stabilize";
    }

    @Override
    public String onnxName() {
        throw new NoOpNameFoundException("No onnx op opName found for " +  opName());
    }

    @Override
    public String tensorflowName() {
        throw new NoOpNameFoundException("No tensorflow op opName found for " +  opName());
    }


    @Override
    public List<SDVariable> doDiff(List<SDVariable> f1) {
        // Native transform::Stabilize (ops/ops.h:544-550, opNum 19 in loops/legacy_ops.h:75):
        // d1*k within [SD_MIN_CUTFOFF, SD_MAX_CUTFOFF] = [-3.79297773665, 3.79297773665]
        // (system/common.h:197-198) returns d1 unchanged (the identity, derivative 1),
        // and outside that band it returns the clamped constant cutoff/k (derivative 0).
        // The band is tested on d1*k, so a negative k flips which side of x is clamped.
        // The exact VJP is therefore g * insideMask, built from differentiable ops so the
        // second order is the same masked identity.
        SDVariable x = arg();
        SDVariable g = sameDiff.setupFunction(f1.get(0));
        SDVariable kx = x.mul(k);
        SDVariable inside = kx.lte(STABILIZE_CUTOFF).castTo(g.dataType())
                .mul(kx.gte(-STABILIZE_CUTOFF).castTo(g.dataType()));
        return Collections.singletonList(g.mul(inside));
    }
}
