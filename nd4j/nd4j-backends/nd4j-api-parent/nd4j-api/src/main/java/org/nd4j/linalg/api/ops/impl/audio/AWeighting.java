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

package org.nd4j.linalg.api.ops.impl.audio;

import lombok.NoArgsConstructor;
import lombok.NonNull;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Collections;
import java.util.List;

@NoArgsConstructor
public class AWeighting extends DynamicCustomOp {

    public AWeighting(@NonNull SameDiff sameDiff, @NonNull SDVariable frequencies) {
        super(sameDiff, new SDVariable[]{frequencies});
    }

    public AWeighting(@NonNull INDArray frequencies) {
        super(new INDArray[]{frequencies}, null);
    }

    @Override
    public String opName() {
        return "a_weighting";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        // a_weighting (libnd4j/include/ops/declarable/helpers/cpu/audio.cpp, aWeighting_) computes, per
        // frequency f: ra(f) = 12194^2*f^4 / [(f^2+20.6^2)*sqrt((f^2+107.7^2)*(f^2+737.9^2))*(f^2+12194^2)],
        // aWeight(f) = 20*log10(ra(f)) + 2. Writing ln(ra) = const + 4*ln(f) - ln(f^2+20.6^2)
        // - 0.5*ln(f^2+107.7^2) - 0.5*ln(f^2+737.9^2) - ln(f^2+12194^2) and differentiating elementwise
        // (20/ln10)*d(ln ra)/df gives the closed form below; the elementwise fallback branch (ra<=1e-30,
        // only ever hit at f=0) is not reproduced since it is reached nowhere for f>0.
        SDVariable f = arg(0);
        SDVariable f2 = f.mul(f);
        double k = 20.0 / Math.log(10.0);
        SDVariable term1 = f.rdiv(4.0);
        SDVariable term2 = f.mul(2.0).div(f2.add(20.6 * 20.6));
        SDVariable term3 = f.div(f2.add(107.7 * 107.7));
        SDVariable term4 = f.div(f2.add(737.9 * 737.9));
        SDVariable term5 = f.mul(2.0).div(f2.add(12194.0 * 12194.0));
        SDVariable dAWeight_df = term1.sub(term2).sub(term3).sub(term4).sub(term5).mul(k);
        return Collections.singletonList(grad.get(0).mul(dAWeight_df));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        Preconditions.checkState(inputDataTypes != null && inputDataTypes.size() >= 1,
                "Expected at least 1 input datatype for %s, got %s", getClass(), inputDataTypes);
        return Collections.singletonList(inputDataTypes.get(0));
    }
}
