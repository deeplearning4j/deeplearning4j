#include <graph/kernelspec/PagedKvAppendContract.h>

#include <limits>

namespace sd {
namespace kernelspec {
namespace {

bool validShape(const std::vector<LongType>& shape, size_t rank) {
  if (shape.size() != rank) return false;
  for (LongType extent : shape)
    if (extent < 0) return false;
  return true;
}

bool sameShape(const std::vector<LongType>& left, const std::vector<LongType>& right) {
  return left == right;
}

bool checkedElements(const std::vector<LongType>& shape, LongType& result) {
  result = 1;
  for (LongType extent : shape) {
    if (extent != 0 && result > std::numeric_limits<LongType>::max() / extent) return false;
    result *= extent;
  }
  return true;
}

}  // namespace

PagedKvAppendProgram admitPagedKvAppend(const PagedKvAppendFacts& facts) {
  PagedKvAppendProgram program;
  if (facts.inputShapes.size() != 6 || facts.inputTypes.size() != 6) {
    program.reason = "paged_kv_append requires six input shapes and types";
    return program;
  }
  const auto& keyPool = facts.inputShapes[0];
  const auto& valuePool = facts.inputShapes[1];
  const auto& newKeys = facts.inputShapes[2];
  const auto& newValues = facts.inputShapes[3];
  const auto& pageTables = facts.inputShapes[4];
  const auto& contextLens = facts.inputShapes[5];
  if (!validShape(keyPool, 4) || !validShape(valuePool, 4) || !validShape(newKeys, 4) ||
      !validShape(newValues, 4) || !validShape(pageTables, 2) || !validShape(contextLens, 1) ||
      !validShape(facts.outputShape, 4)) {
    program.reason = "paged_kv_append requires rank-4 pools/entries, rank-2 page tables and rank-1 context lengths";
    return program;
  }
  if (!DataTypeUtils::isR(facts.inputTypes[0]) || !DataTypeUtils::isR(facts.inputTypes[1]) ||
      !DataTypeUtils::isR(facts.inputTypes[2]) || !DataTypeUtils::isR(facts.inputTypes[3])) {
    program.reason = "paged_kv_append requires independently typed floating pools and entries";
    return program;
  }
  if (facts.inputTypes[4] != DataType::INT32 || facts.inputTypes[5] != DataType::INT32) {
    program.reason = "paged_kv_append page tables and context lengths must be INT32";
    return program;
  }
  if (facts.outputType != facts.inputTypes[0] || !sameShape(facts.outputShape, keyPool)) {
    program.reason = "paged_kv_append output must retain key-pool shape and storage type";
    return program;
  }
  if (!sameShape(valuePool, keyPool)) {
    program.reason = "paged_kv_append key and value pools must have equal shapes";
    return program;
  }
  if (!sameShape(newValues, newKeys)) {
    program.reason = "paged_kv_append new key and value entries must have equal shapes";
    return program;
  }
  if (facts.blockSize <= 0 || facts.blockSize > std::numeric_limits<int>::max() ||
      keyPool[1] != facts.blockSize) {
    program.reason = "paged_kv_append blockSize must fit the native positive int and equal the pools' block extent";
    return program;
  }
  if (keyPool[2] != newKeys[2] || keyPool[3] != newKeys[3] || keyPool[0] < 0 ||
      pageTables[0] != newKeys[0] || contextLens[0] != newKeys[0] || pageTables[1] < 0) {
    program.reason = "paged_kv_append batch/head/dimension extents must match pool and metadata shapes";
    return program;
  }

  program.batch = newKeys[0];
  program.newSteps = newKeys[1];
  program.heads = newKeys[2];
  program.headDim = newKeys[3];
  program.numBlocks = keyPool[0];
  program.maxBlocksPerSequence = pageTables[1];
  program.blockSize = facts.blockSize;
  if (!checkedElements(newKeys, program.elements)) {
    program.reason = "paged_kv_append entry element count exceeds the supported index range";
    return program;
  }
  if (!checkedElements(keyPool, program.poolElements)) {
    program.reason = "paged_kv_append key-pool element count exceeds the supported index range";
    return program;
  }
  program.keyPoolType = facts.inputTypes[0];
  program.valuePoolType = facts.inputTypes[1];
  program.newKeysType = facts.inputTypes[2];
  program.newValuesType = facts.inputTypes[3];
  program.computeType = (facts.inputTypes[0] == DataType::DOUBLE || facts.inputTypes[1] == DataType::DOUBLE ||
                         facts.inputTypes[2] == DataType::DOUBLE || facts.inputTypes[3] == DataType::DOUBLE)
                            ? DataType::DOUBLE
                            : DataType::FLOAT32;
  return program;
}

}  // namespace kernelspec
}  // namespace sd
