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

#include <array/DataTypeUtils.h>
#include <graph/kernelspec/KernelDTypeBits.h>
#include <graph/kernelspec/KernelSpec.h>
#include <graph/kernelspec/KernelSpecSideLoader.h>
#include <graph/kernelspec/RowGraph.h>
#include <helpers/ConstantShapeHelper.h>
#include <helpers/ShapeBuilders.h>
#include <helpers/ShapeUtils.h>
#include <ops/declarable/OpRegistrator.h>
#include <ops/declarable/SideLoadedDeclarableOp.h>

#include <algorithm>
#include <set>
#include <string>
#include <vector>

namespace sd {
namespace ops {
SD_BACKEND_OPS_INLINE_NAMESPACE_BEGIN

namespace {

std::vector<DataType> dataTypesFromMask(uint32_t mask) {
  std::vector<DataType> out;
  for (int bit = 0; bit < 32; ++bit) {
    const uint32_t single = (1u << bit);
    if ((mask & single) == 0) continue;
    const DataType dt = kernelspec::kernelDTypeBitToDataType(single);
    if (dt != DataType::UNKNOWN) out.push_back(dt);
  }
  return out;
}

LongType* cloneShapeWithType(const LongType* srcShape, DataType dtype) {
  if (srcShape == nullptr) return ConstantShapeHelper::getInstance().scalarShapeInfo(dtype);
  const int rank = shape::rank(srcShape);
  if (rank == 0) return ConstantShapeHelper::getInstance().scalarShapeInfo(dtype);
  std::vector<LongType> dims(shape::shapeOf(srcShape), shape::shapeOf(srcShape) + rank);
  return ConstantShapeHelper::getInstance().createShapeInfo(dtype, 'c', dims);
}

SideLoadedShapeRule effectiveShapeRule(const SideLoadedOpConfig& cfg, const kernelspec::KernelSpec* row) {
  if (cfg.shapeRule != SideLoadedShapeRule::AUTO) return cfg.shapeRule;
  if (row != nullptr && row->composite != nullptr) return SideLoadedShapeRule::ROW_GRAPH_PROPAGATE;
  if (row != nullptr && !row->lastAxisHalves.empty()) return SideLoadedShapeRule::LAST_AXIS_HALVES;
  if (row != nullptr && row->lossReductionAuthored.present()) return SideLoadedShapeRule::LOSS_REDUCTION;
  if (cfg.category == kernelspec::KernelCategory::MATMUL &&
      (row == nullptr || row->composite == nullptr)) {
    return SideLoadedShapeRule::MATMUL;
  }
  if (cfg.category == kernelspec::KernelCategory::REDUCTION) return SideLoadedShapeRule::REDUCE;
  if (row != nullptr && !row->outputs.empty() && row->outputs.size() > 1) {
    return SideLoadedShapeRule::MULTI_OUTPUT_LIKE_INPUTS;
  }
  if (cfg.numInputs > 1 &&
      (cfg.category == kernelspec::KernelCategory::BINARY_ELEMENTWISE ||
       cfg.category == kernelspec::KernelCategory::TERNARY_ELEMENTWISE ||
       cfg.category == kernelspec::KernelCategory::COMPARISON ||
       cfg.category == kernelspec::KernelCategory::LOGICAL)) {
    return SideLoadedShapeRule::BROADCAST_INPUTS;
  }
  return SideLoadedShapeRule::SAME_AS_INPUT0;
}

}  // namespace

SideLoadedDeclarableOp::SideLoadedDeclarableOp(SideLoadedOpConfig config)
    : DeclarableOp(config.numInputs, config.numOutputs, config.name.c_str(), config.allowsInplace, config.minTArgs,
                   config.minIArgs),
      config_(std::move(config)) {}

void SideLoadedDeclarableOp::registerTypes() {
  if (_descriptor == nullptr) return;
  if (config_.traits != 0) _descriptor->addTraits(config_.traits);

  std::vector<DataType> ins = config_.allowedInputTypes;
  if (ins.empty()) ins = dataTypesFromMask(config_.dtypeMask);
  if (ins.empty()) ins.push_back(DataType::FLOAT32);

  std::vector<DataType> outs = config_.allowedOutputTypes;
  if (outs.empty()) {
    if (config_.fixedOutputType != DataType::UNKNOWN) {
      outs.push_back(config_.fixedOutputType);
    } else if (config_.category == kernelspec::KernelCategory::COMPARISON ||
               config_.category == kernelspec::KernelCategory::LOGICAL) {
      outs.push_back(DataType::BOOL);
    } else {
      outs = ins;
    }
  }

  for (int i = 0; i < config_.numInputs; ++i) {
    _descriptor->setAllowedInputTypes(i, ins);
  }
  for (int o = 0; o < config_.numOutputs; ++o) {
    _descriptor->setAllowedOutputTypes(o, outs);
  }
  if (config_.sameMode) _descriptor->setSameMode(true);
  _descriptor->allowOverride(true);
}

DataType SideLoadedDeclarableOp::resolveOutputDataType(ShapeList* inputShape, graph::Context& block,
                                                       int outputIndex) const {
  if (block.numD() > static_cast<size_t>(outputIndex)) {
    const DataType dArg = block.getDArguments()->at(static_cast<size_t>(outputIndex));
    if (dArg != DataType::UNKNOWN) return dArg;
  }
  if (config_.fixedOutputType != DataType::UNKNOWN) return config_.fixedOutputType;
  if (config_.category == kernelspec::KernelCategory::COMPARISON ||
      config_.category == kernelspec::KernelCategory::LOGICAL) {
    return DataType::BOOL;
  }
  if (inputShape != nullptr && inputShape->size() > 0 && inputShape->at(0) != nullptr) {
    const DataType in0 = ArrayOptions::dataType(inputShape->at(0));
    if (in0 != DataType::UNKNOWN) return in0;
  }
  return DataType::FLOAT32;
}

ShapeList* SideLoadedDeclarableOp::calculateReduceOutputShape(ShapeList* inputShape, graph::Context& block) {
  if (inputShape == nullptr || inputShape->size() == 0 || inputShape->at(0) == nullptr) {
    return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(DataType::FLOAT32));
  }
  const LongType* in0 = inputShape->at(0);
  const DataType outType = resolveOutputDataType(inputShape, block, 0);
  const kernelspec::KernelSpec* row = kernelspec::KernelSpecRegistry::getInstance().find(this->getOpHash());

  std::vector<LongType> axes;
  bool keepDims = false;
  if (block.numB() > 0) keepDims = block.getBArguments()->at(0);
  else if (block.numT() > 0 && row != nullptr &&
           (row->reduceArgs.keepDims == kernelspec::ReduceKeepDimsArg::BARG_THEN_TARG ||
            row->reduceArgs.keepDims == kernelspec::ReduceKeepDimsArg::TARG)) {
    keepDims = block.getTArguments()->at(0) != 0.0;
  }

  const bool axesFromInput =
      (row == nullptr || row->reduceArgs.axes == kernelspec::ReduceAxesArg::INPUT_THEN_IARGS ||
       (row->reduceArgs.axes == kernelspec::ReduceAxesArg::IARGS_THEN_INPUT && block.numI() == 0));
  if (axesFromInput && block.width() > 1 && block.array(1) != nullptr && !block.array(1)->isEmpty()) {
    NDArray* axArr = block.array(1);
    axArr->syncToHost();
    for (LongType i = 0; i < axArr->lengthOf(); ++i) {
      axes.push_back(axArr->e<LongType>(i));
    }
  } else if (block.numI() > 0) {
    for (size_t i = 0; i < block.numI(); ++i) axes.push_back(block.getIArguments()->at(i));
  }

  if (axes.empty()) {
    if (row != nullptr && row->reduceArgs.emptyAxesIsIdentity) {
      return SHAPELIST(cloneShapeWithType(in0, outType));
    }
    if (keepDims) {
      std::vector<LongType> ones(static_cast<size_t>(shape::rank(in0)), 1);
      return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', ones));
    }
    return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(outType));
  }

  auto* reduced =
      ShapeUtils::evalReduceShapeInfo('c', &axes, const_cast<LongType*>(in0), outType, keepDims, false, block.workspace());
  return SHAPELIST(reduced);
}

ShapeList* SideLoadedDeclarableOp::calculateRowGraphOutputShape(ShapeList* inputShape, graph::Context& block) {
  const kernelspec::KernelSpec* row = kernelspec::KernelSpecRegistry::getInstance().find(this->getOpHash());
  if (row == nullptr || row->composite == nullptr || inputShape == nullptr) {
    return SHAPELIST(cloneShapeWithType(inputShape != nullptr && inputShape->size() > 0 ? inputShape->at(0) : nullptr,
                                        resolveOutputDataType(inputShape, block, 0)));
  }

  // Pick the first composite graph matching the incoming rank.
  const kernelspec::RowGraph* graph = row->composite;
  if (inputShape->size() > 0 && inputShape->at(0) != nullptr) {
    const int in0Rank = shape::rank(inputShape->at(0));
    auto rankMatches = [&](const kernelspec::RowGraph* g) -> bool {
      if (g == nullptr) return false;
      if (g->rank < 0) return true;
      if (!g->inputRanks.empty()) {
        for (size_t i = 0; i < g->inputRanks.size() && static_cast<int>(i) < inputShape->size(); ++i) {
          if (g->inputRanks[i] >= 0 && shape::rank(inputShape->at(static_cast<int>(i))) != g->inputRanks[i]) {
            return false;
          }
        }
        return true;
      }
      return in0Rank == g->rank;
    };
    if (!rankMatches(graph)) {
      for (const kernelspec::RowGraph* alt : row->compositeAlternatives) {
        if (rankMatches(alt)) {
          graph = alt;
          break;
        }
      }
    }
  }

  const size_t nNodes = graph->nodes.size();
  std::vector<std::vector<const LongType*>> nodeShapes(nNodes);
  std::vector<const LongType*> realOutShapes(static_cast<size_t>(std::max(1, graph->realOutputs)), nullptr);
  std::vector<ShapeList*> ownedLists;

  auto cleanup = [&]() {
    for (ShapeList* sl : ownedLists) delete sl;
  };

  auto shapeOfValue = [&](const kernelspec::RowValue& val) -> const LongType* {
    int idx = val.index;
    if (val.guardArgIndex >= 0) {
      bool cond = true;
      if (val.guardSource == kernelspec::RowValue::GuardSource::BARG) {
        if (static_cast<size_t>(val.guardArgIndex) < block.numB()) {
          cond = block.getBArguments()->at(static_cast<size_t>(val.guardArgIndex));
        }
      } else if (val.guardSource == kernelspec::RowValue::GuardSource::IARG) {
        if (static_cast<size_t>(val.guardArgIndex) < block.numI()) {
          cond = block.getIArguments()->at(static_cast<size_t>(val.guardArgIndex)) != 0;
        }
      }
      if (val.guardNegate) cond = !cond;
      idx = cond ? val.index : val.guardAltIndex;
    }
    if (val.kind == kernelspec::RowValue::Kind::INPUT) {
      if (idx >= 0 && idx < inputShape->size()) return inputShape->at(idx);
      return nullptr;
    }
    if (val.kind == kernelspec::RowValue::Kind::NODE) {
      if (idx >= 0 && static_cast<size_t>(idx) < nodeShapes.size()) {
        const size_t resIdx = static_cast<size_t>(std::max(0, val.result));
        if (resIdx < nodeShapes[static_cast<size_t>(idx)].size()) {
          return nodeShapes[static_cast<size_t>(idx)][resIdx];
        }
      }
      return nullptr;
    }
    return nullptr;
  };

  auto resolveIntBindings = [&](const std::vector<kernelspec::ArgBinding>& bindings, std::vector<LongType>& out) {
    for (const auto& b : bindings) {
      switch (b.kind) {
        case kernelspec::ArgBinding::Kind::LITERAL:
          out.push_back(b.literalInt);
          break;
        case kernelspec::ArgBinding::Kind::PARENT_IARG: {
          LongType v = b.defaultInt;
          if (b.parentIndex >= 0 && static_cast<size_t>(b.parentIndex) < block.numI()) {
            v = block.getIArguments()->at(static_cast<size_t>(b.parentIndex));
          }
          if (b.boolToInt) {
            bool bv = (v != 0);
            if (b.negate) bv = !bv;
            v = bv ? 1 : 0;
          }
          out.push_back(v);
          break;
        }
        case kernelspec::ArgBinding::Kind::PARENT_BARG: {
          bool bv = b.defaultBool;
          if (b.parentIndex >= 0 && static_cast<size_t>(b.parentIndex) < block.numB()) {
            bv = block.getBArguments()->at(static_cast<size_t>(b.parentIndex));
          }
          if (b.negate) bv = !bv;
          out.push_back(bv ? 1 : 0);
          break;
        }
        case kernelspec::ArgBinding::Kind::SHAPE: {
          const LongType* sh = nullptr;
          if (b.shapeValueInput >= 0 && b.shapeValueInput < inputShape->size()) {
            sh = inputShape->at(b.shapeValueInput);
          } else if (b.shapeValueNode >= 0 && static_cast<size_t>(b.shapeValueNode) < nodeShapes.size() &&
                     !nodeShapes[static_cast<size_t>(b.shapeValueNode)].empty()) {
            sh = nodeShapes[static_cast<size_t>(b.shapeValueNode)][0];
          }
          if (sh == nullptr) {
            out.push_back(1);
            break;
          }
          const int r = shape::rank(sh);
          if (b.allDims) {
            for (int a = 0; a < r; ++a) out.push_back(shape::sizeAt(sh, a));
          } else if (b.leadingProduct) {
            LongType prod = 1;
            for (int a = 0; a < std::max(0, r - 1); ++a) prod *= shape::sizeAt(sh, a);
            out.push_back(prod);
          } else if (b.trailingDim) {
            out.push_back(r > 0 ? shape::sizeAt(sh, r - 1) : 1);
          } else {
            LongType prod = 1;
            for (int a = b.loAxis; a < b.hiAxis && a < r; ++a) prod *= shape::sizeAt(sh, a);
            out.push_back(prod);
          }
          break;
        }
        case kernelspec::ArgBinding::Kind::DTYPE: {
          DataType dt = DataType::FLOAT32;
          if (!b.typeInputs.empty() && b.typeInputs[0] >= 0 && b.typeInputs[0] < inputShape->size() &&
              inputShape->at(b.typeInputs[0]) != nullptr) {
            dt = ArrayOptions::dataType(inputShape->at(b.typeInputs[0]));
          }
          out.push_back(static_cast<LongType>(dt));
          break;
        }
        default:
          out.push_back(b.literalInt);
          break;
      }
    }
  };

  for (size_t ni = 0; ni < nNodes; ++ni) {
    const auto& node = graph->nodes[ni];
    if (node.nodeKind != kernelspec::RowGraphNode::Kind::CALL) continue;
    DeclarableOp* subOp = OpRegistrator::getInstance().getOperation(node.rowName.c_str());
    ShapeList subInputs;
    for (const auto& opVal : node.operands) {
      const LongType* sh = shapeOfValue(opVal);
      if (sh == nullptr) {
        cleanup();
        THROW_EXCEPTION(("SideLoadedDeclarableOp '" + config_.name + "': unresolved operand shape in RowGraph node " +
                         std::to_string(ni))
                            .c_str());
      }
      subInputs.push_back(const_cast<LongType*>(sh));
    }

    if (subOp == nullptr) {
      // Legacy / non-declarable KernelSpec row (e.g. mul_scalar, add_scalar, sub_scalar, div_scalar):
      // derive output shape directly from the row's KernelSpec category and operand shapes.
      const kernelspec::KernelSpec* subRow = kernelspec::KernelSpecRegistry::getInstance().find(node.rowName);
      if (subRow == nullptr) {
        cleanup();
        THROW_EXCEPTION(("SideLoadedDeclarableOp '" + config_.name + "': RowGraph node '" + node.rowName +
                         "' is neither a registered DeclarableOp nor a registered KernelSpec row")
                            .c_str());
      }
      if (subInputs.size() == 0) {
        cleanup();
        THROW_EXCEPTION(("SideLoadedDeclarableOp '" + config_.name + "': RowGraph node '" + node.rowName +
                         "' has no operands")
                            .c_str());
      }
      const DataType subOutType = (subRow->category == kernelspec::KernelCategory::COMPARISON ||
                                   subRow->category == kernelspec::KernelCategory::LOGICAL)
                                      ? DataType::BOOL
                                      : ArrayOptions::dataType(subInputs.at(0));
      const LongType* cur = subInputs.at(0);
      if (kernelspec::isPerElementCategory(subRow->category) && subInputs.size() > 1) {
        for (int si = 1; si < subInputs.size(); ++si) {
          LongType* bcast = nullptr;
          if (!ShapeUtils::evalBroadcastShapeInfo(const_cast<LongType*>(cur),
                                                  const_cast<LongType*>(subInputs.at(si)), true, bcast,
                                                  block.workspace())) {
            cleanup();
            THROW_EXCEPTION(("SideLoadedDeclarableOp '" + config_.name + "': RowGraph node '" + node.rowName +
                             "' operands are not broadcast-compatible")
                                .c_str());
          }
          cur = bcast;
        }
      }
      nodeShapes[ni].push_back(cloneShapeWithType(cur, subOutType));
    } else {
      graph::Context subCtx(1);
      std::vector<LongType> subIArgs;
      resolveIntBindings(node.iArgs, subIArgs);
      for (LongType iv : subIArgs) subCtx.getIArguments()->push_back(iv);
      for (const auto& tb : node.tArgs) {
        double tv = tb.literalDouble;
        if (tb.kind == kernelspec::ArgBinding::Kind::PARENT_TARG) {
          tv = tb.defaultDouble;
          if (tb.parentIndex >= 0 && static_cast<size_t>(tb.parentIndex) < block.numT()) {
            tv = block.getTArguments()->at(static_cast<size_t>(tb.parentIndex));
          }
        }
        subCtx.getTArguments()->push_back(tv);
      }
      for (const auto& bb : node.bArgs) {
        bool bv = bb.literalBool;
        if (bb.kind == kernelspec::ArgBinding::Kind::PARENT_BARG) {
          bv = bb.defaultBool;
          if (bb.parentIndex >= 0 && static_cast<size_t>(bb.parentIndex) < block.numB()) {
            bv = block.getBArguments()->at(static_cast<size_t>(bb.parentIndex));
          }
          if (bb.negate) bv = !bv;
        }
        subCtx.getBArguments()->push_back(bv);
      }

      ShapeList* subOuts = subOp->calculateOutputShape(&subInputs, subCtx);
      ownedLists.push_back(subOuts);
      if (subOuts != nullptr) {
        for (int oi = 0; oi < subOuts->size(); ++oi) {
          nodeShapes[ni].push_back(subOuts->at(oi));
        }
      }
    }

    if (node.result.kind == kernelspec::RowValue::Kind::OUTPUT && node.result.index >= 0 &&
        static_cast<size_t>(node.result.index) < realOutShapes.size() && !nodeShapes[ni].empty()) {
      realOutShapes[static_cast<size_t>(node.result.index)] = nodeShapes[ni][0];
    }
    for (size_t m = 0; m < node.moreResults.size(); ++m) {
      const auto& mr = node.moreResults[m];
      if (mr.kind == kernelspec::RowValue::Kind::OUTPUT && mr.index >= 0 &&
          static_cast<size_t>(mr.index) < realOutShapes.size() && (m + 1) < nodeShapes[ni].size()) {
        realOutShapes[static_cast<size_t>(mr.index)] = nodeShapes[ni][m + 1];
      }
    }
  }

  auto* resultList = SHAPELIST();
  for (size_t o = 0; o < realOutShapes.size(); ++o) {
    const LongType* sh = realOutShapes[o];
    if (sh == nullptr && !nodeShapes.empty() && !nodeShapes.back().empty()) sh = nodeShapes.back()[0];
    const DataType outType =
        sh != nullptr ? ArrayOptions::dataType(sh) : resolveOutputDataType(inputShape, block, static_cast<int>(o));
    resultList->push_back(cloneShapeWithType(sh, outType));
  }
  cleanup();
  return resultList;
}

ShapeList* SideLoadedDeclarableOp::calculateOutputShape(ShapeList* inputShape, graph::Context& block) {
  const kernelspec::KernelSpec* row = kernelspec::KernelSpecRegistry::getInstance().find(this->getOpHash());
  const SideLoadedShapeRule rule = effectiveShapeRule(config_, row);

  switch (rule) {
    case SideLoadedShapeRule::ROW_GRAPH_PROPAGATE:
      return calculateRowGraphOutputShape(inputShape, block);
    case SideLoadedShapeRule::REDUCE:
      return calculateReduceOutputShape(inputShape, block);
    case SideLoadedShapeRule::LAST_AXIS_HALVES: {
      if (inputShape == nullptr || inputShape->size() == 0 || inputShape->at(0) == nullptr) {
        return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(resolveOutputDataType(inputShape, block, 0)));
      }
      const LongType* in0 = inputShape->at(0);
      const int rank = shape::rank(in0);
      std::vector<LongType> dims(shape::shapeOf(in0), shape::shapeOf(in0) + rank);
      if (rank > 0) dims.back() = dims.back() / 2;
      const DataType outType = resolveOutputDataType(inputShape, block, 0);
      return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', dims));
    }
    case SideLoadedShapeRule::LAST_AXIS_SCALE: {
      if (inputShape == nullptr || inputShape->size() == 0 || inputShape->at(0) == nullptr) {
        return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(resolveOutputDataType(inputShape, block, 0)));
      }
      const LongType* in0 = inputShape->at(0);
      const int rank = shape::rank(in0);
      std::vector<LongType> dims(shape::shapeOf(in0), shape::shapeOf(in0) + rank);
      if (rank > 0) {
        const LongType den = std::max<LongType>(1, config_.lastAxisScaleDen);
        dims.back() = (dims.back() * config_.lastAxisScaleNum) / den + config_.lastAxisOffset;
      }
      const DataType outType = resolveOutputDataType(inputShape, block, 0);
      return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', dims));
    }
    case SideLoadedShapeRule::MATMUL: {
      const DataType outType = resolveOutputDataType(inputShape, block, 0);
      if (inputShape == nullptr || inputShape->size() < 2 || inputShape->at(0) == nullptr || inputShape->at(1) == nullptr) {
        return SHAPELIST(cloneShapeWithType(inputShape != nullptr && inputShape->size() > 0 ? inputShape->at(0) : nullptr, outType));
      }
      const LongType* a = inputShape->at(0);
      const LongType* b = inputShape->at(1);
      const int ra = shape::rank(a);
      const int rb = shape::rank(b);
      if (ra < 2 || rb < 2) {
        return SHAPELIST(cloneShapeWithType(a, outType));
      }
      const bool transA = block.numI() > 0 && block.getIArguments()->at(0) != 0;
      const bool transB = block.numI() > 1 && block.getIArguments()->at(1) != 0;
      const LongType m = transA ? shape::sizeAt(a, ra - 1) : shape::sizeAt(a, ra - 2);
      const LongType n = transB ? shape::sizeAt(b, rb - 2) : shape::sizeAt(b, rb - 1);
      const int batchRank = std::max(ra - 2, rb - 2);
      std::vector<LongType> dims(static_cast<size_t>(batchRank + 2), 1);
      for (int i = 0; i < batchRank; ++i) {
        const int ai = (ra - 2) - batchRank + i;
        const int bi = (rb - 2) - batchRank + i;
        const LongType da = ai >= 0 ? shape::sizeAt(a, ai) : 1;
        const LongType db = bi >= 0 ? shape::sizeAt(b, bi) : 1;
        dims[static_cast<size_t>(i)] = std::max(da, db);
      }
      dims[static_cast<size_t>(batchRank)] = m;
      dims[static_cast<size_t>(batchRank + 1)] = n;
      return SHAPELIST(ConstantShapeHelper::getInstance().createShapeInfo(outType, 'c', dims));
    }
    case SideLoadedShapeRule::LOSS_REDUCTION: {
      const DataType outType = resolveOutputDataType(inputShape, block, 0);
      const int mode = block.numI() > 0 ? static_cast<int>(block.getIArguments()->at(0)) : 2;
      if (mode == 0 && inputShape != nullptr && inputShape->size() > 0 && inputShape->at(0) != nullptr) {
        return SHAPELIST(cloneShapeWithType(inputShape->at(0), outType));
      }
      return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(outType));
    }
    case SideLoadedShapeRule::MULTI_OUTPUT_LIKE_INPUTS: {
      auto* list = SHAPELIST();
      const int nOut = std::max(1, config_.numOutputs);
      for (int o = 0; o < nOut; ++o) {
        int likeIdx = 0;
        if (static_cast<size_t>(o) < config_.outputLikeInputs.size()) {
          likeIdx = config_.outputLikeInputs[static_cast<size_t>(o)];
        } else if (row != nullptr && static_cast<size_t>(o) < row->outputs.size()) {
          likeIdx = row->outputs[static_cast<size_t>(o)].likeInput;
        }
        const LongType* src = (inputShape != nullptr && likeIdx >= 0 && likeIdx < inputShape->size())
                                  ? inputShape->at(likeIdx)
                                  : (inputShape != nullptr && inputShape->size() > 0 ? inputShape->at(0) : nullptr);
        list->push_back(cloneShapeWithType(src, resolveOutputDataType(inputShape, block, o)));
      }
      return list;
    }
    case SideLoadedShapeRule::BROADCAST_INPUTS: {
      if (inputShape == nullptr || inputShape->size() == 0 || inputShape->at(0) == nullptr) {
        return SHAPELIST(ConstantShapeHelper::getInstance().scalarShapeInfo(resolveOutputDataType(inputShape, block, 0)));
      }
      const DataType outType = resolveOutputDataType(inputShape, block, 0);
      const LongType* cur = inputShape->at(0);
      for (int i = 1; i < inputShape->size(); ++i) {
        const LongType* next = inputShape->at(i);
        if (next == nullptr) continue;
        LongType* bcast = nullptr;
        if (!ShapeUtils::evalBroadcastShapeInfo(const_cast<LongType*>(cur), const_cast<LongType*>(next), true, bcast,
                                                block.workspace())) {
          THROW_EXCEPTION(("SideLoadedDeclarableOp '" + config_.name + "': input shapes are not broadcast-compatible")
                              .c_str());
        }
        cur = bcast;
      }
      return SHAPELIST(cloneShapeWithType(cur, outType));
    }
    case SideLoadedShapeRule::SAME_AS_INPUT0:
    case SideLoadedShapeRule::AUTO:
    default: {
      const LongType* in0 = (inputShape != nullptr && inputShape->size() > 0) ? inputShape->at(0) : nullptr;
      const DataType outType = resolveOutputDataType(inputShape, block, 0);
      return SHAPELIST(cloneShapeWithType(in0, outType));
    }
  }
}

sd::Status SideLoadedDeclarableOp::validateAndExecute(graph::Context& block) {
  return kernelspec::executeSideLoadedOpEager(this->getOpHash(), block);
}

SD_BACKEND_OPS_INLINE_NAMESPACE_END
}  // namespace ops
}  // namespace sd
