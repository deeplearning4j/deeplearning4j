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

package org.nd4j.linalg.api.ops.impl.shape.tensorops;

import onnx.Onnx;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.imports.descriptors.properties.PropertyMapping;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.tensorflow.framework.AttrValue;
import org.tensorflow.framework.GraphDef;
import org.tensorflow.framework.NodeDef;

import java.util.Collections;
import java.util.List;
import java.util.Map;

public class TensorArraySize extends BaseTensorOp {

   public TensorArraySize(SameDiff sd, SDVariable in) {
      super(sd,new SDVariable[]{in});
   }


   public TensorArraySize(String name, SameDiff sameDiff, SDVariable[] args) {
      super(name, sameDiff, args);
   }

   public TensorArraySize(SameDiff sameDiff, SDVariable[] args) {
      super(sameDiff, args);
   }

   public TensorArraySize() {
   }

   @Override
   public String[] tensorflowNames() {
      return new String[]{"TensorArraySize", "TensorArraySizeV2", "TensorArraySizeV3"};
   }


   @Override
   public String opName() {
      return "size_list";
   }

   @Override
   public void initFromTensorFlow(NodeDef nodeDef, SameDiff initWith, Map<String, AttrValue> attributesForNode, GraphDef graph) {
      super.initFromTensorFlow(nodeDef, initWith, attributesForNode, graph);
   }

   @Override
   public Map<String, Map<String, PropertyMapping>> mappingsForFunction() {
      return super.mappingsForFunction();
   }

   @Override
   public void initFromOnnx(Onnx.NodeProto node, SameDiff initWith, Map<String, Onnx.AttributeProto> attributesForNode, Onnx.GraphProto graph) {
   }

   @Override
   public List<DataType> calculateOutputDataTypes(List<DataType> inputDataType) {
      //Size is always int32
      return Collections.singletonList(DataType.INT);
   }

   /**
    * size_list's output is an integer count, which has no float gradient - mirrors the
    * zerosLike convention other ops use for non-differentiable outputs/arguments (e.g.
    * {@code Gather#doDiff}'s {@code indicesGrad}). This zero contribution carries no
    * gradient-list information: {@link BaseTensorOp#diff} already keeps whatever real
    * list-handle gradient another consumer (e.g. TensorArrayRead) contributed for the
    * same list variable, in preference to this zero placeholder, regardless of
    * processing order.
    */
   @Override
   public List<SDVariable> doDiff(List<SDVariable> f1) {
      return Collections.singletonList(sameDiff.zerosLike(arg(0)));
   }
}
