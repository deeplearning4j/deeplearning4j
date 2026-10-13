/*
 *  ******************************************************************************
 *  *
 *  *
 *  * This program and the accompanying materials are made available under the
 *  * terms of the Apache License, Version 2.0 which is available at
 *  * https://www.apache.org/licenses/LICENSE-2.0.
 *  *
 *  * See the NOTICE file distributed with this work for additional
 *  * information regarding copyright ownership.
 *  * Unless required by applicable law or agreed to in writing, software
 *  * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 *  * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 *  * License for the specific language governing permissions and limitations
 *  * under the License.
 *  *
 *  * SPDX-License-Identifier: Apache-2.0
 *  *****************************************************************************
 */

//
// @author Paul Dubs
// @author Adam Gibson
//

#ifndef LIBND4J_ATTENTIONHELPER_CPP
#define LIBND4J_ATTENTIONHELPER_CPP
#include <helpers/AttentionHelper.h>
#include <ops/declarable/CustomOperations.h>
#if NOT_EXCLUDED(OP_multi_head_dot_product_attention)

namespace sd {

// The multi-head projections used by multi_head_dot_product_attention. The attention itself (masks,
// causal exclusion, dropout, scores) is FlashAttentionHelper's: forward / forwardMasked / backward.
NDArray AttentionHelper::multiHeadProject(NDArray *input, NDArray *projectionMatrix,
                                          LaunchContext *context) {
  auto miniBatchSize = input->sizeAt(0);
  auto seqLength = input->sizeAt(2);
  auto numHeads = projectionMatrix->sizeAt(0);
  auto projectedSize = projectionMatrix->sizeAt(1);

  std::vector<sd::LongType> epsPermVec = {1, 0,2};
  auto inputPerm = input->permute(epsPermVec, false, false);  //[batch, nIn, timeSteps] -> [nIn, batch, timeSteps]
  auto inputPermDup = inputPerm->dup('c');  // force contiguous before reshape
  std::vector<sd::LongType> inputPermShape = {input->sizeAt(1), (miniBatchSize * seqLength)};
  auto inputPrep = inputPermDup->reshape('c', inputPermShape);  //[nIn, batch*timeSteps]
  std::vector<sd::LongType> projectionMatrixShape = {numHeads * projectionMatrix->sizeAt(1), projectionMatrix->sizeAt(2)};
  auto projectionPrep = projectionMatrix->reshape(
      'c',
      projectionMatrixShape);  //[nHeads, hS, nIn] -> [nHeads*hS, nIn]

  std::vector<LongType> projectedShape = {numHeads * projectionMatrix->sizeAt(1), (miniBatchSize * seqLength)};
  NDArray projected('c',projectedShape, input->dataType(),
                    context);  //[nHeads*hS, batch*timeSteps]
  ops::matmul mmul;
  mmul.execute({projectionPrep, inputPrep}, {&projected});

  delete inputPerm;
  delete inputPermDup;
  delete inputPrep;
  delete projectionPrep;

  projected.reshapei({numHeads, projectedSize, miniBatchSize, seqLength});
  projected.permutei({2, 0, 1, 3}, false, false);  //[minibatch, numHeads, projectedSize, seqLength]

  return projected;
}


void AttentionHelper::multiHeadProjectBp(NDArray *input, NDArray *projectionMatrix,
                                         NDArray *eps,
                                         NDArray *dLdInput, NDArray *dLdProjectionMatrix, LaunchContext *context) {
  auto miniBatchSize = input->sizeAt(0);
  auto seqLength = input->sizeAt(2);
  auto numHeads = projectionMatrix->sizeAt(0);
  auto projectedSize = projectionMatrix->sizeAt(1);

  std::vector<sd::LongType> epsPermVec = {1, 2, 0, 3};
  auto epsPerm = eps->permute(epsPermVec, false, false);
  auto epsPermDup = epsPerm->dup('c');  // force contiguous before reshape
  std::vector<sd::LongType> epsReshapeVec = {numHeads * projectedSize, miniBatchSize * seqLength};
  auto epsReshaped = epsPermDup->reshape('c', epsReshapeVec);

  std::vector<sd::LongType> inputPermVec = {1, 0, 2};
  auto inputPerm = input->permute(inputPermVec, false, false);
  auto inputPermDup = inputPerm->dup('c');  // force contiguous before reshape
  std::vector<sd::LongType> inputPermShape = {input->sizeAt(1), miniBatchSize * seqLength};
  auto inputPrep = inputPermDup->reshape('c',inputPermShape,false);
  std::vector<sd::LongType> projectionMatrixShape = {numHeads * projectionMatrix->sizeAt(1), projectionMatrix->sizeAt(2)};
  auto projectionPrep =
      projectionMatrix->reshape('c', projectionMatrixShape);

  ops::matmul_bp mmulBp;
  NDArray dLdProjectionPrep(projectionPrep->shapeInfo(), false, context);
  NDArray dLdInputPrep(inputPrep->shapeInfo(), false, context);
  mmulBp.execute({projectionPrep, inputPrep, epsReshaped}, std::vector<NDArray *>{&dLdProjectionPrep, &dLdInputPrep},
                 {}, {}, {});

  dLdProjectionPrep.reshapei({numHeads, projectionMatrix->sizeAt(1), projectionMatrix->sizeAt(2)});
  dLdProjectionMatrix->assign(&dLdProjectionPrep);

  dLdInputPrep.reshapei({input->sizeAt(1), miniBatchSize, seqLength});
  dLdInputPrep.permutei({1, 0, 2}, false, false);
  dLdInput->assign(&dLdInputPrep);

  delete epsPerm;
  delete epsPermDup;
  delete epsReshaped;
  delete inputPerm;
  delete inputPermDup;
  delete inputPrep;
  delete projectionPrep;

}
}  // namespace sd
#endif

#endif
