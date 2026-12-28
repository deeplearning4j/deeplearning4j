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

// The exact text form of kernelspec values. Tokens are separated by one space:
// - integers in decimal;
// - doubles as their 64-bit patterns in hex (exact);
// - strings as 's' + hex bytes (safe inside an MLIR string attribute and on a .meta line).
//
// This is the one codec for every value that crosses a text boundary:
// - the Vulkan carrier descriptor, whose pre-lowering MLIR is the SPIR-V artifact key, so this encoding is part of
//   the lowering ABI;
// - the emission-oracle tape's queries and answers (RuntimeOracles.h).

#ifndef LIBND4J_KERNELSPEC_VALUE_TEXT_H
#define LIBND4J_KERNELSPEC_VALUE_TEXT_H

#include <array/DataType.h>
#include <graph/kernelspec/SlotDescriptor.h>
#include <system/common.h>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace kernelspec {

class SD_LIB_EXPORT ValueTextWriter {
 public:
  void integer(long long value);
  void real(double value);
  void text(const std::string& value);
  void flag(bool value) {
    _out.push_back(value ? '1' : '0');
    _out.push_back(' ');
  }
  void types(const std::vector<DataType>& values);
  void operand(const SlotOperand& operand);
  void operands(const std::vector<SlotOperand>& operands);
  void flags(const graph::SlotFlags& flags);
  void fusedChain(const graph::FusedChain& chain);
  void device(const DeviceProfile& device);
  // Every field of the descriptor, in the one order ValueTextReader::slot reads. A caller-resolved row is named by
  // its row name.
  void slot(const SlotDescriptor& slot);
  // The tokens written so far, without the trailing separator.
  std::string str() const;

 private:
  std::string _out;
};

class SD_LIB_EXPORT ValueTextReader {
 public:
  explicit ValueTextReader(std::string text) : _text(std::move(text)) {}

  bool failed() const { return !_why.empty(); }
  const std::string& why() const { return _why; }
  bool atEnd() const { return _at >= _text.size(); }
  // Records the first failure only; every later read returns a default.
  void fail(const std::string& why) {
    if (_why.empty()) _why = why;
  }

  std::string token();
  long long integer();
  // A non-negative element count no larger than the text (so a corrupted count cannot allocate).
  size_t count();
  double real();
  std::string text();
  bool flag() { return integer() != 0; }
  std::vector<DataType> types();
  SlotOperand operand();
  std::vector<SlotOperand> operands();
  graph::SlotFlags flags();
  graph::FusedChain fusedChain();
  DeviceProfile device();
  // A descriptor ValueTextWriter::slot wrote. Fails when it names a resolved row that is neither transient nor
  // registered, or holds an invalid input-view pair.
  SlotDescriptor slot();

 private:
  static int hexDigit(char c);

  std::string _text;
  size_t _at = 0;
  std::string _why;
};

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_VALUE_TEXT_H
