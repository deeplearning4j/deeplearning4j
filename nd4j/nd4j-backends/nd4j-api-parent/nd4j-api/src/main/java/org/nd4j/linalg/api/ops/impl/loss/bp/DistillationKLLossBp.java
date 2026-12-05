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

package org.nd4j.linalg.api.ops.impl.loss.bp;

import lombok.NoArgsConstructor;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.DynamicCustomOp;

import java.util.Arrays;
import java.util.List;

/**
 * Backward pass for Knowledge Distillation KL Divergence Loss.
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class DistillationKLLossBp extends DynamicCustomOp {

    private double temperature = 4.0;
    private double alpha = 0.5;

    public DistillationKLLossBp(SameDiff sameDiff, SDVariable studentLogits, SDVariable teacherLogits,
                                  double temperature, double alpha) {
        super(null, sameDiff, new SDVariable[]{studentLogits, teacherLogits}, false);
        this.temperature = temperature;
        this.alpha = alpha;
        addTArgument(temperature, alpha);
    }

    public DistillationKLLossBp(SameDiff sameDiff, SDVariable studentLogits, SDVariable teacherLogits,
                                  SDVariable hardLabels, double temperature, double alpha) {
        super(null, sameDiff, new SDVariable[]{studentLogits, teacherLogits, hardLabels}, false);
        this.temperature = temperature;
        this.alpha = alpha;
        addTArgument(temperature, alpha);
    }

    @Override
    public String opName() {
        return "distillation_kl_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable studentLogits = arg(0);
        SDVariable teacherLogits = arg(1);
        SDVariable uStudent = grad.get(0);
        SDVariable uTeacher = grad.get(1);

        // rows = numElements(studentLogits) / numClasses, i.e. the product of every leading
        // (batch/sequence) dimension - computed as graph values rather than via
        // studentLogits.getShape() (which is null for a VariableType.ARRAY input, e.g. when this
        // op's input is the output of an upstream layer rather than a leaf with a statically-known
        // shape) or sizeAt() of each leading dim (rank is handled generically via total-element-count
        // divided by the last dim, matching the native op's own rank-2/rank-3 support).
        SDVariable numClasses = sameDiff.sizeAt(studentLogits, -1).castTo(DataType.DOUBLE);
        SDVariable rows = sameDiff.onesLike(studentLogits).sum().div(numClasses);

        // The op's own outputs (native DistillationKlTemplates.h):
        //   dS_c = (alpha*T*(ps_c - pt_c) + ceGrad_c) / rows,  ceGrad = (1-alpha)(hardSm_c - onehot)
        //   dT_c = alpha*T*pt_c*(lpt_c - lps_c - rowKl) / rows
        // with ps = softmax(s/T), pt = softmax(t/T), lps = log ps, lpt = log pt,
        // rowKl = sum_c pt*(lpt - lps), hardSm = softmax(s) (only when alpha < 1 and labels exist).
        // This doDiff is the JVP of that pair w.r.t. (s, t) along the upstream seeds (uStudent,
        // uTeacher): softmax JVPs, log-softmax JVPs and the rowKl JVP below all keepDims over the
        // class axis so every expression broadcasts back to the logits' shape. The one-hot kink and
        // the label truncation are measure-zero, so their derivative is treated as 0 a.e. (the same
        // convention the relu family's backward uses).
        SDVariable invT = sameDiff.constant(1.0 / temperature);
        SDVariable zs = studentLogits.mul(invT);
        SDVariable zt = teacherLogits.mul(invT);
        SDVariable ps = sameDiff.nn().softmax(zs, -1);
        SDVariable pt = sameDiff.nn().softmax(zt, -1);
        SDVariable lps = sameDiff.math().log(ps);
        SDVariable lpt = sameDiff.math().log(pt);
        SDVariable diff = lpt.sub(lps);
        SDVariable rowKl = pt.mul(diff).sum(true, -1);

        // softmax JVP at logits z with perturbation v: p (v - rowSum(p*v)).
        // log-softmax JVP: v - rowSum(p*v), broadcast over the class axis.
        SDVariable vStudent = uStudent.mul(invT);
        SDVariable vTeacher = uTeacher.mul(invT);
        SDVariable jpsS = jvpSoftmax(vStudent, ps);
        SDVariable jptT = jvpSoftmax(vTeacher, pt);
        SDVariable dlptT = vTeacher.sub(pt.mul(vTeacher).sum(true, -1));

        // d(rowKl)/dt . uT = sum_c (jpt_c*diff_c + pt_c*dlpt_c).
        SDVariable dRowKlDt = jptT.mul(diff).add(pt.mul(dlptT)).sum(true, -1);

        // d(dS)/ds . uS = alpha*T*(jpsS - 0)/rows + (1-alpha)*jvpSoftmax(uStudent, hardSm)/rows;
        // d(dS)/dt . uT = alpha*T*(0 - jptT)/rows.
        SDVariable outStudent = jpsS.sub(jptT).mul(alpha * temperature).div(rows);
        if (args().length == 3 && alpha < 1.0) {
            SDVariable hardSm = sameDiff.nn().softmax(studentLogits, -1);
            outStudent = outStudent.add(jvpSoftmax(uStudent, hardSm).mul(rows.rdiv(1.0 - alpha)));
        }

        // outTeacher = d(loss)/dt, loss = sum(uStudent*dS) + sum(uTeacher*dT):
        // dS depends on t only through its own "-pt_c" term (ps and the hard-label softmax(s) term
        // do not depend on t at all), contracted with dS's own cotangent uStudent:
        //   d(dS)/dt . uStudent = -alpha * jvpSoftmax(uStudent, pt);
        // dT depends on t through pt, lpt and rowKl, contracted with dT's own cotangent uTeacher:
        //   d(dT)/dt . uTeacher = alpha*T/rows * (jptT . (diff - rowKl) + pt . (dlptT - dRowKlDt)).
        SDVariable outTeacher = jptT.mul(diff.sub(rowKl)).add(pt.mul(dlptT.sub(dRowKlDt))).mul(alpha * temperature)
                .sub(jvpSoftmax(uStudent, pt).mul(alpha))
                .div(rows);

        if (args().length == 3) {
            return Arrays.asList(outStudent, outTeacher, sameDiff.zerosLike(arg(2)));
        }
        return Arrays.asList(outStudent, outTeacher);
    }

    private SDVariable jvpSoftmax(SDVariable v, SDVariable p){
        return p.mul(v.sub(v.mul(p).sum(true, -1)));
    }

    @Override
    public List<DataType> calculateOutputDataTypes(List<DataType> inputDataTypes) {
        return Arrays.asList(inputDataTypes.get(0), inputDataTypes.get(1));
    }

    @Override
    public int getNumOutputs() {
        return 2;
    }
}
