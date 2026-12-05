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
 * Backward pass for Attention Distillation Loss.
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class AttentionDistillationLossBp extends DynamicCustomOp {

    public AttentionDistillationLossBp(SameDiff sameDiff, SDVariable studentAttn, SDVariable teacherAttn) {
        super(null, sameDiff, new SDVariable[]{studentAttn, teacherAttn}, false);
    }

    @Override
    public String opName() {
        return "attention_distillation_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable studentAttn = arg(0);
        SDVariable teacherAttn = arg(1);
        SDVariable uStudent = grad.get(0);
        SDVariable uTeacher = grad.get(1);

        // batch/sHeads/seqLen/tHeads/ratio/scale were static shape reads; studentAttn/teacherAttn
        // are routinely ARRAY-typed (unresolved) in a real model, so every extent here is now a
        // graph value from sizeAt. The old sHeads==tHeads special case forced a Java-level branch
        // on these shape-derived longs, but it is mathematically redundant: at ratio=1 the general
        // formula below reduces to the exact same result (a reshape that only inserts a singleton
        // axis, a mean over that singleton axis, and a div-by-1 are all no-ops) - verified by hand
        // - so removing the special case removes the need for the branch entirely, not just the
        // shape read.
        SDVariable batch = sameDiff.sizeAt(studentAttn, 0);
        SDVariable sHeads = sameDiff.sizeAt(studentAttn, 1);
        SDVariable seqLen = sameDiff.sizeAt(studentAttn, 2);
        SDVariable tHeads = sameDiff.sizeAt(teacherAttn, 1);
        SDVariable ratio = tHeads.div(sHeads);
        SDVariable scale = sameDiff.constant(2.0).div(batch.mul(sHeads).mul(seqLen).mul(seqLen).castTo(DataType.DOUBLE));

        SDVariable teacherGrouped = teacherAttn.reshape(sameDiff.stack(0, batch, sHeads, ratio, seqLen, seqLen));

        SDVariable uTeacherGrouped = uTeacher.reshape(sameDiff.stack(0, batch, sHeads, ratio, seqLen, seqLen));
        SDVariable uTeacherMean = uTeacherGrouped.mean(false, 2);

        SDVariable v = uStudent.sub(uTeacherMean).mul(scale);
        SDVariable outStudent = v;
        SDVariable vExpanded = sameDiff.expandDims(v, 2);
        SDVariable spread = vExpanded.mul(sameDiff.onesLike(teacherGrouped)).div(ratio.castTo(DataType.DOUBLE)).neg();
        SDVariable outTeacher = spread.reshape(sameDiff.stack(0, batch, tHeads, seqLen, seqLen));

        return Arrays.asList(outStudent, outTeacher);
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
