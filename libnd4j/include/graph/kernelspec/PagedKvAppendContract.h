/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_KERNELSPEC_PAGEDKVAPPENDCONTRACT_H
#define LIBND4J_KERNELSPEC_PAGEDKVAPPENDCONTRACT_H

#include <array/DataTypeUtils.h>
#include <system/common.h>

#include <string>
#include <vector>

namespace sd {
namespace kernelspec {

// Shape/type-only facts for the native paged_kv_append ABI. The page table and
// context lengths remain runtime inputs: their values are never captured here.
// Native CPU parallelizes batches and CUDA parallelizes source elements; both
// directly store mapped values without a duplicate-destination fold. Conflicting
// physical destinations therefore retain native's unspecified/racy result;
// this contract does not require globally unique physical page ids or invent a
// central winner order.
struct PagedKvAppendFacts {
  std::vector<std::vector<LongType>> inputShapes;
  std::vector<DataType> inputTypes;
  std::vector<LongType> outputShape;
  DataType outputType = DataType::UNKNOWN;
  LongType blockSize = 0;
};

struct PagedKvAppendProgram {
  LongType batch = 0;
  LongType newSteps = 0;
  LongType heads = 0;
  LongType headDim = 0;
  LongType numBlocks = 0;
  LongType maxBlocksPerSequence = 0;
  LongType blockSize = 0;
  LongType elements = 0;
  // Elements of the key pool (the value pool has the same shape): output 0
  // carries all of them before any entry is scattered.
  LongType poolElements = 0;
  DataType keyPoolType = DataType::UNKNOWN;
  DataType valuePoolType = DataType::UNKNOWN;
  DataType newKeysType = DataType::UNKNOWN;
  DataType newValuesType = DataType::UNKNOWN;
  // Arithmetic is index-only; this is the lane's common floating binding for
  // loading/storing independently typed data operands.
  DataType computeType = DataType::UNKNOWN;
  std::string reason;

  bool ok() const { return reason.empty(); }
};

PagedKvAppendProgram admitPagedKvAppend(const PagedKvAppendFacts& facts);

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_PAGEDKVAPPENDCONTRACT_H
