/* ******************************************************************************
 * SPDX-License-Identifier: Apache-2.0
 ******************************************************************************/

#include <graph/kernelspec/KernelDTypeBits.h>
#include <graph/kernelspec/KernelSpec.h>

namespace sd {
namespace kernelspec {

const std::vector<std::pair<uint32_t, std::string>>& kernelDTypeBitNames() {
  static const std::vector<std::pair<uint32_t, std::string>> table = {
      {static_cast<uint32_t>(KDT_F32), "F32"},
      {static_cast<uint32_t>(KDT_F16), "F16"},
      {static_cast<uint32_t>(KDT_BF16), "BF16"},
      {static_cast<uint32_t>(KDT_F64), "F64"},
      {static_cast<uint32_t>(KDT_I32), "I32"},
      {static_cast<uint32_t>(KDT_I64), "I64"},
      {static_cast<uint32_t>(KDT_I8), "I8"},
      {static_cast<uint32_t>(KDT_BOOL), "BOOL"},
      {static_cast<uint32_t>(KDT_I16), "I16"},
      {static_cast<uint32_t>(KDT_U8), "U8"},
      {static_cast<uint32_t>(KDT_U16), "U16"},
      {static_cast<uint32_t>(KDT_U32), "U32"},
      {static_cast<uint32_t>(KDT_U64), "U64"},
      {static_cast<uint32_t>(KDT_F8), "F8"},
      {static_cast<uint32_t>(KDT_F8_E5M2), "F8_E5M2"},
  };
  // Enumerate the mask's full width, not just today's named bits. If a new
  // declared bit lacks a DataType binding it must appear as an explicit
  // unknown-dtype DECLINE rather than vanish from both matrix and manifest.
  static const std::vector<std::pair<uint32_t, std::string>> allBits = [&]() {
    auto bits = table;
    uint32_t named = 0;
    for (const auto& bit : table) named |= bit.first;
    for (unsigned int shift = 0; shift < 32; ++shift) {
      const uint32_t bit = uint32_t{1} << shift;
      if ((named & bit) == 0) bits.emplace_back(bit, "BIT_" + std::to_string(shift));
    }
    return bits;
  }();
  return allBits;
}

DataType kernelDTypeBitToDataType(uint32_t bit) {
  switch (static_cast<KernelDTypeMask>(bit)) {
    case KDT_F32:
      return DataType::FLOAT32;
    case KDT_F16:
      return DataType::HALF;
    case KDT_BF16:
      return DataType::BFLOAT16;
    case KDT_F64:
      return DataType::DOUBLE;
    case KDT_I32:
      return DataType::INT32;
    case KDT_I64:
      return DataType::INT64;
    case KDT_I8:
      return DataType::INT8;
    case KDT_BOOL:
      return DataType::BOOL;
    case KDT_I16:
      return DataType::INT16;
    case KDT_U8:
      return DataType::UINT8;
    case KDT_U16:
      return DataType::UINT16;
    case KDT_U32:
      return DataType::UINT32;
    case KDT_U64:
      return DataType::UINT64;
    case KDT_F8:
      return DataType::FLOAT8;
    case KDT_F8_E5M2:
      return DataType::FLOAT8_E5M2;
    default:
      return DataType::UNKNOWN;
  }
}

}  // namespace kernelspec
}  // namespace sd
