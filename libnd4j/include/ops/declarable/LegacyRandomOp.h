/* ******************************************************************************
 *
 *
 * This program and the accompanying materials are made available under the
 * terms of the Apache License, Version 2.0 which is available at
 * https://www.apache.org/licenses/LICENSE-2.0.
 *
 *  See the NOTICE file distributed with this work for additional
 *  information regarding copyright ownership.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations
 * under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

//
// Created by raver119 on 16.10.2017.
//

#ifndef LIBND4J_LEGACYRANDOMOP_H
#define LIBND4J_LEGACYRANDOMOP_H

#include <helpers/helper_random.h>
#include <ops/declarable/LegacyOp.h>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN
/**
 *   This class provides wrapper for Random operations (i.e. linspace or Uniform)
 */
class SD_LIB_EXPORT LegacyRandomOp : public LegacyOp {
 protected:
  Status validateAndExecute(sd::graph::Context& block) override;

  // An output whose storage the native draw loops do not sample in (BOOL, INT*, UINT*, FP8): the
  // draw runs in the floating compute type of kernelspec::randomFamilyComputeType and is converted
  // to the output's storage exactly once (see the definition for the store rule).
  Status validateAndExecuteStored_(sd::graph::Context& block, NDArray* z);

 public:
  LegacyRandomOp();
  LegacyRandomOp(int opNum);
  ~LegacyRandomOp() = default;

  // Draws into `z`, whose dtype is T (a floating type the native loops instantiate): the block's
  // own output for a floating output, the floating compute-type draw buffer for any other storage.
  template <typename T>
  Status validateAndExecute_(sd::graph::Context& block, NDArray* z);

  ResultSet execute(RandomGenerator& rng, std::initializer_list<NDArray*> inputs, std::initializer_list<double> tArgs,
                    std::initializer_list<int> iArgs, bool isInplace = false);
  ResultSet execute(RandomGenerator& rng, std::vector<NDArray*>& inputs, std::vector<double>& tArgs,
                    std::vector<int>& iArgs, bool isInplace = false);

  Status execute(Context* block) override;

  Status validateDataTypes(sd::graph::Context& block) override;
  ShapeList* calculateOutputShape(ShapeList* inputShape, Context& block) override;
  LegacyOp* clone() override;
};
SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd

#endif  // LIBND4J_LEGACYTRANSFORMOP_H
