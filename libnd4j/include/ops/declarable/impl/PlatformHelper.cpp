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
// @author raver119@gmail.com
//
#include "../PlatformHelper.h"

#include <graph/Variable.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/DenseOutputShape.h>
#include <ops/declarable/DataTypeAdmission.h>
#include <ops/declarable/OpRegistrator.h>

#include <vector>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN
namespace {
sd::NDArray* allocatePromotedInplaceHelperOutput(sd::NDArray* x, sd::DataType resolvedType,
                                                 sd::LaunchContext* context) {
  auto* xShape = x->shapeInfo();
  auto* newShape = sd::ConstantShapeHelper::getInstance().createShapeInfo(
      resolvedType, shape::order(xShape), shape::rank(xShape), shape::shapeOf(xShape), shape::extra(xShape));
  return new sd::NDArray(sd::denseOutputShapeInfo(newShape), true, context, false);
}

sd::DataType resolveFastpathHelperOutputDataType(sd::ops::OpDescriptor& descriptor, int index, sd::NDArray* x,
                                                 sd::graph::Context& ctx) {
  const sd::DataType resolved = sd::ops::pickOutputDataType(descriptor, index, x->dataType());
  if (resolved == x->dataType() || !descriptor.hasValueInputs()) return resolved;
  std::vector<sd::DataType> inputTypes;
  for (auto* input : ctx.fastpath_in())
    inputTypes.push_back(input == nullptr ? sd::DataType::UNKNOWN : input->dataType());
  return sd::ops::pickOutputDataType(descriptor, index, x->dataType(), inputTypes, *ctx.getBArguments());
}
}  // namespace
PlatformHelper::PlatformHelper(const char* name, samediff::Engine engine) {
  // we just store name/hash of target operation
  _name = std::string(name);
  _hash = HashHelper::getInstance().getLongHash(_name);
  _engine = engine;
  // Default: no version requirements
  _helperLibraryName = "";
  _minVersion = {0, 0, 0};
  _maxVersion = {99, 99, 99};
  _requiredCapabilities = HelperCapability::NONE;
}

PlatformHelper::PlatformHelper(const char* name, samediff::Engine engine, const std::string& helperLibrary,
                               const HelperVersion& minVersion, const HelperVersion& maxVersion,
                               HelperCapability requiredCapabilities) {
  // we just store name/hash of target operation
  _name = std::string(name);
  _hash = HashHelper::getInstance().getLongHash(_name);
  _engine = engine;
  // Store version requirements
  _helperLibraryName = helperLibrary;
  _minVersion = minVersion;
  _maxVersion = maxVersion;
  _requiredCapabilities = requiredCapabilities;
}

NDArray* PlatformHelper::getNullifiedZ(graph::Context& block, int inputId) {
  auto result = getZ(block, inputId);
  if (result != nullptr && !block.isInplace()) result->nullify();

  return result;
}

NDArray* PlatformHelper::getZ(graph::Context& ctx, int inputId) {
  NDArray* z = nullptr;
  auto* op = OpRegistrator::getInstance().getOperation(_hash);
  auto* descriptor = op != nullptr ? op->getOpDescriptor() : nullptr;

  if (ctx.isFastPath()) {
    if (ctx.fastpath_out().size() <= static_cast<size_t>(inputId)) {
      if (ctx.isInplace()) {
        auto* x = ctx.fastpath_in()[inputId];
        if (descriptor != nullptr && x != nullptr) {
          const DataType resolved = resolveFastpathHelperOutputDataType(*descriptor, inputId, x, ctx);
          if (resolved != x->dataType()) {
            z = allocatePromotedInplaceHelperOutput(x, resolved, ctx.launchContext());
            ctx.setOutputArray(inputId, z, true);
          } else {
            z = x;
          }
        } else {
          z = x;
        }
      } else
        THROW_EXCEPTION("fastpath_out: unresolved output array");
    } else {
      z = ctx.fastpath_out()[inputId];
      if (ctx.isInplace() && z != nullptr && descriptor != nullptr) {
        auto* x = ctx.fastpath_in().size() > static_cast<size_t>(inputId) ? ctx.fastpath_in()[inputId] : z;
        if (x != nullptr) {
          const DataType resolved = resolveFastpathHelperOutputDataType(*descriptor, inputId, x, ctx);
          if (resolved != z->dataType()) {
            auto* freshZ = allocatePromotedInplaceHelperOutput(x, resolved, ctx.launchContext());
            ctx.setOutputArray(inputId, freshZ, true);
            z = freshZ;
          }
        }
      }
    }
  } else {
    std::pair<int, int> pair(ctx.nodeId(), inputId);

    if (ctx.isInplace()) {
      z = ctx.variable(inputId)->getNDArray();
      bool promoted = false;
      if (descriptor != nullptr && z != nullptr) {
        const DataType resolved = sd::ops::pickOutputDataType(*descriptor, inputId, z->dataType());
        if (resolved != z->dataType()) {
          z = allocatePromotedInplaceHelperOutput(z, resolved, ctx.launchContext());
          promoted = true;
        }
      }

      // hypothetically it's possible to have no variable. chances are low, but who knows. let's just create it for now
      if (!ctx.getVariableSpace()->hasVariable(pair)) {
        auto var = new graph::Variable();
        ctx.getVariableSpace()->putVariable(pair, var);
      }

      // now we're saving input array as output array (or, when promoted, the fresh array above)
      auto var = ctx.getVariableSpace()->getVariable(pair);
      var->markRemovable(promoted);
      var->setNDArray(z);
    } else if (!ctx.isInplace()) {
      auto var = ctx.variable(pair);
      if (var->getNDArray() != nullptr && var->getNDArray()->nonNull()) {
        z = var->getNDArray();
      } else {
        sd_debug("Can't get Z variable for node_%i!\n", ctx.nodeId());
      }
    } else {
      THROW_EXCEPTION("Failed execution after attempting to get result outside of fast_path. This should not happen.\n");
    }
  }

  return z;
}

samediff::Engine PlatformHelper::engine() { return _engine; }

std::string PlatformHelper::name() { return _name; }

LongType PlatformHelper::hash() { return _hash; }
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd
