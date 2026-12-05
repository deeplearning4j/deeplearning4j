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
 * Backward pass for Feature Distillation Loss.
 *
 * Adam Gibson
 */
@NoArgsConstructor
public class FeatureDistillationLossBp extends DynamicCustomOp {

    public FeatureDistillationLossBp(SameDiff sameDiff, SDVariable studentFeatures, SDVariable teacherFeatures) {
        super(null, sameDiff, new SDVariable[]{studentFeatures, teacherFeatures}, false);
    }

    public FeatureDistillationLossBp(SameDiff sameDiff, SDVariable studentFeatures, SDVariable teacherFeatures,
                                       SDVariable projectionWeight) {
        super(null, sameDiff, new SDVariable[]{studentFeatures, teacherFeatures, projectionWeight}, false);
    }

    @Override
    public String opName() {
        return "feature_distillation_loss_grad";
    }

    @Override
    public List<SDVariable> doDiff(List<SDVariable> grad) {
        SDVariable student = arg(0);
        SDVariable teacher = arg(1);
        SDVariable uStudent = grad.get(0);
        SDVariable uTeacher = grad.get(1);

        // scale = 2/numElements(x), where x is whichever of student/teacher the gradient shape
        // matches in this branch - computed as a graph value (total element count via a full
        // reduction, rank-agnostic) rather than student/teacher.getShape()[0]*[1], which is null for
        // a VariableType.ARRAY input (e.g. when this op's input is an upstream layer's output rather
        // than a leaf with a statically-known shape). The native op's own contract is rank-2
        // [batch, features] (feature_distillation_loss.cpp:28-29), so numElements==shape[0]*shape[1]
        // exactly as before; this is simply a shape-safe way to compute the same product.
        if (args().length < 3) {
            SDVariable scale = sameDiff.onesLike(student).sum().rdiv(2.0);
            SDVariable v = uStudent.sub(uTeacher).mul(scale);
            return Arrays.asList(v, v.neg());
        }

        SDVariable projection = arg(2);
        SDVariable scale = sameDiff.onesLike(teacher).sum().rdiv(2.0);
        SDVariable effStudent = student.mmul(projection);
        SDVariable diff = effStudent.sub(teacher);
        SDVariable kPrime = uStudent.mmul(projection).sub(uTeacher);

        SDVariable outStudent = kPrime.mmul(sameDiff.transpose(projection)).mul(scale);
        SDVariable outProjection = sameDiff.transpose(student).mmul(kPrime)
                .add(sameDiff.transpose(uStudent).mmul(diff)).mul(scale);
        SDVariable outTeacher = kPrime.mul(scale).neg();

        return Arrays.asList(outStudent, outTeacher, outProjection);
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
