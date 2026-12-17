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
#include <graph/kernelspec/MlxElements.h>

#if HAVE_MLX

namespace sd {
namespace kernelspec {

const VendorElementMap<mlx::core::Dtype>& mlxStorageElements() {
  using K = ElementKind;
  namespace mx = mlx::core;
  static const VendorElementMap<mx::Dtype> map(
      mx::float32,
      {{K::BOOL, mx::bool_},  {K::F16, mx::float16}, {K::BF16, mx::bfloat16}, {K::F32, mx::float32},
       {K::F64, mx::float64}, {K::S8, mx::int8},     {K::S16, mx::int16},    {K::S32, mx::int32},
       {K::S64, mx::int64},   {K::U8, mx::uint8},    {K::U16, mx::uint16},   {K::U32, mx::uint32},
       {K::U64, mx::uint64}});
  return map;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_MLX
