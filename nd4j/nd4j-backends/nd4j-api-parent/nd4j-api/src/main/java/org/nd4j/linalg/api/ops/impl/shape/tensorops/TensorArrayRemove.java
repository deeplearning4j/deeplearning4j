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

public class TensorArrayRemove extends BaseTensorOp {

   public TensorArrayRemove(String name, SameDiff sameDiff, SDVariable[] args){
      super(name, sameDiff, args);
   }
   public TensorArrayRemove(SameDiff sameDiff, SDVariable[] args){
      super(null, sameDiff, args);
   }

   public TensorArrayRemove(SameDiff sameDiff,SDVariable remove,int idx) {
      this(sameDiff,remove, sameDiff.constant(idx));
   }


   public TensorArrayRemove(SameDiff sameDiff,SDVariable remove,SDVariable idx) {
      super(null,sameDiff,new SDVariable[]{remove,idx});
   }

   public TensorArrayRemove(){}


   @Override
   public String opName() {
      return "delete_list";
   }

   @Override
   public Op.Type opType() {
      return Op.Type.CUSTOM;
   }

   @Override
   public List<DataType> calculateOutputDataTypes(List<DataType> inputDataType) {
      //Dummy float variable
      return Collections.singletonList(DataType.FLOAT);
   }

   /**
    * delete_list removes an element and shifts every later index down by one (see
    * InferenceSession#getOutputsHelperTensorArrayOps's {@code List.remove(int)} on the
    * TensorArrayRemove branch): forward element j of the post-removal list is pre-removal
    * element j for j &lt; idx, and pre-removal element j+1 for j &gt;= idx. Its gradient is
    * the exact inverse remap, built from existing TensorArray ops (size_list, gather_list,
    * scatter_list) plus ordinary elementwise ops:
    * <ul>
    *   <li>the shift target for every post-removal position j is j + (j &gt;= idx ? 1 : 0),
    *       computed once as a single index vector ({@code shiftedIdx});</li>
    *   <li>the whole accumulated post-removal gradient list ({@code f1.get(0)}, indexed
    *       0..n_post-1) is gathered as one dense tensor and scattered back in a single
    *       call at {@code shiftedIdx} - landing at every pre-removal position except
    *       idx itself;</li>
    *   <li>the removed position idx fed nothing downstream, so it gets an explicit zero
    *       row (later whole-list reconstructions such as "gather all"/concat require every
    *       position 0..n_pre-1 to be present, so this can't be left unset). Its shape and
    *       dtype come from {@link BaseTensorOp#zeroElementTemplate}, which reads the
    *       forward write/scatter/split's own value argument(s) at position idx - not the
    *       (possibly empty, when the removed element was the list's only one) accumulated
    *       gradient list, and not the mutable runtime list storage the shift-scatter above
    *       also writes into.</li>
    * </ul>
    * The index argument is non-differentiable (zerosLike).
    */
   @Override
   public List<SDVariable> doDiff(List<SDVariable> f1) {
      SDVariable gradPost = f1.get(0);
      SDVariable idxVar = arg(1);
      DataType idxDtype = idxVar.dataType();
      SDVariable listVar = arg(0);
      BaseTensorOp root = BaseTensorOp.resolveListRoot(sameDiff, listVar);
      Preconditions.checkState(root != null, "TensorArrayRemove gradient: could not resolve list root for %s", listVar.name());

      SDVariable nPost = new TensorArraySize(sameDiff, gradPost).outputVariable().castTo(idxDtype);
      SDVariable allPostIdx = sameDiff.range(sameDiff.constant(0).castTo(idxDtype), nPost,
              sameDiff.constant(1).castTo(idxDtype), idxDtype);
      SDVariable shiftedIdx = allPostIdx.add(allPostIdx.gte(idxVar).castTo(idxDtype));

      SDVariable gradPostStacked = new TensorArrayGather(sameDiff, new SDVariable[]{gradPost, allPostIdx}).outputVariable();
      SDVariable afterShift = new TensorArrayScatter(sameDiff,
              new SDVariable[]{gradPost, shiftedIdx, gradPostStacked}).outputVariable();

      SDVariable zeroElement = BaseTensorOp.zeroElementTemplate(sameDiff, listVar, idxVar);
      Preconditions.checkState(zeroElement != null, "TensorArrayRemove gradient: could not derive a zero-element template for %s", listVar.name());
      SDVariable zeroRow = sameDiff.expandDims(zeroElement, 0);
      SDVariable idxVec = sameDiff.expandDims(idxVar, 0);
      SDVariable gradPre = new TensorArrayScatter(sameDiff,
              new SDVariable[]{afterShift, idxVec, zeroRow}).outputVariable();
      root.setGradFlow(gradPre);

      List<SDVariable> grads = new ArrayList<>(2);
      grads.add(gradPre);
      grads.add(sameDiff.zerosLike(idxVar));
      return grads;
   }
}
