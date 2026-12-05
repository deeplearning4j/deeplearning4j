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

import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.common.base.Preconditions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.Op;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class TensorArrayWrite extends BaseTensorOp {

   public TensorArrayWrite(String name, SameDiff sameDiff, SDVariable[] args){
      super(name, sameDiff, args);
   }
   public TensorArrayWrite(SameDiff sameDiff, SDVariable[] args){
      super(null, sameDiff, args);
   }

   public TensorArrayWrite(){}
   @Override
   public String[] tensorflowNames() {
      return new String[]{"TensorArrayWrite", "TensorArrayWriteV2", "TensorArrayWriteV3"};
   }

   @Override
   public String opName() {
      // The canonical native registration is LIST_OP_IMPL(write_list, ...)
      // (ops/declarable/generic/list/write_list.cpp); "tensorarraywritev3" is only a
      // DECLARE_SYN alias there. Returning the canonical name here lets the DSP
      // compiler's op-descriptor/trait lookup (keyed by this op's canonical name) find
      // write_list directly instead of depending on synonym resolution. TF import is
      // unaffected: it matches via tensorflowNames(), a separate lookup path.
      return "write_list";
   }

   @Override
   public Op.Type opType() {
      return Op.Type.CUSTOM;
   }

   @Override
   public List<DataType> calculateOutputDataTypes(List<DataType> inputDataType){
      //Dummy float variable
      return Collections.singletonList(DataType.FLOAT);
   }

   /**
    * write_list's gradient: the exact inverse of TensorArrayRead - the gradient for the
    * written value is recovered by reading the shared gradient list (see
    * {@link BaseTensorOp#gradTensorArray}) back at the SAME index. The list argument's
    * own gradient is a pass-through of the current gradFlow (writing at one index does
    * not affect the gradient contributions already accumulated at any other index). The
    * index and flow arguments are non-differentiable (zerosLike).
    */
   @Override
   public List<SDVariable> doDiff(List<SDVariable> f1) {
      SDVariable listVar = arg(0);
      SDVariable idxVar = arg(1);
      SDVariable valueVar = arg(2);
      SDVariable flowVar = arg(3);
      BaseTensorOp root = BaseTensorOp.resolveListRoot(sameDiff, listVar);
      Preconditions.checkState(root != null, "TensorArrayWrite gradient: could not resolve list root for %s", listVar.name());
      SDVariable gradFlowIn = root.gradFlow(valueVar.dataType());
      SDVariable gradValue = new TensorArrayRead(sameDiff,
              new SDVariable[]{gradFlowIn, idxVar}).outputVariable();
      List<SDVariable> grads = new ArrayList<>(4);
      grads.add(gradFlowIn);
      grads.add(sameDiff.zerosLike(idxVar));
      grads.add(gradValue);
      grads.add(sameDiff.zerosLike(flowVar));
      return grads;
   }
}
