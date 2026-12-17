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

#include <config.h>
#include <graph/kernelspec/OpenVinoElements.h>

#if HAVE_OPENVINO

namespace sd {
namespace kernelspec {

const VendorElementMap<ov::element::Type>& openVinoStorageElements() {
  using K = ElementKind;
  static const VendorElementMap<ov::element::Type> map(
      ov::element::dynamic,
      {{K::BOOL, ov::element::boolean}, {K::F16, ov::element::f16},  {K::BF16, ov::element::bf16},
       {K::F32, ov::element::f32},      {K::F64, ov::element::f64},
       {K::S8, ov::element::i8},        {K::S16, ov::element::i16}, {K::S32, ov::element::i32},
       {K::S64, ov::element::i64},      {K::U8, ov::element::u8},   {K::U16, ov::element::u16},
       {K::U32, ov::element::u32},      {K::U64, ov::element::u64}});
  return map;
}

bool openVinoStorageMapped(DataType type) { return openVinoStorageElements().mapped(type); }

bool openVinoMemoryStorageMapped(DataType type) {
  return openVinoStorageMapped(type) && elementTypeInfo(type).storageBits <= 32;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_OPENVINO
