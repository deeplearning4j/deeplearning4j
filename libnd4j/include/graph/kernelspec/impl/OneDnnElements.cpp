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
#include <graph/kernelspec/OneDnnElements.h>

#include <graph/kernelspec/ElementTypeTable.h>

namespace sd {
namespace kernelspec {

const std::vector<DataType>& oneDnnGraphStorageTypes() {
  using K = ElementKind;
  static const std::vector<DataType> types = {
      dataTypeOf(K::BOOL), dataTypeOf(K::F8E4M3FN), dataTypeOf(K::F8E5M2), dataTypeOf(K::F16), dataTypeOf(K::BF16),
      dataTypeOf(K::F32),  dataTypeOf(K::S8),       dataTypeOf(K::S32),    dataTypeOf(K::U8)};
  return types;
}

}  // namespace kernelspec
}  // namespace sd

#if HAVE_ONEDNN

#include <oneapi/dnnl/dnnl.h>

#include <algorithm>
#include <string>

#include <system/common.h>

namespace sd {
namespace kernelspec {

namespace {

// The Graph API's storage set is stated once, as oneDnnGraphStorageTypes(); the vendor table must map
// exactly those types plus the f64 the Graph API does not spell.
void verifyGraphStorageTypes(const VendorElementMap<dnnl_data_type_t>& map) {
  const std::vector<DataType>& graphTypes = oneDnnGraphStorageTypes();
  for (int kind = 1; kind < kElementKindCount; ++kind) {
    const DataType type = dataTypeOf(static_cast<ElementKind>(kind));
    dnnl_data_type_t element = dnnl_data_type_undef;
    const bool inGraphApi = map.find(type, element) && element != dnnl_f64;
    if (inGraphApi != (std::find(graphTypes.begin(), graphTypes.end(), type) != graphTypes.end()))
      THROW_EXCEPTION(
          (std::string("oneDNN storage table and oneDnnGraphStorageTypes() disagree on ") + elementTypeInfo(type).name)
              .c_str());
  }
}

}  // namespace

const VendorElementMap<dnnl_data_type_t>& oneDnnStorageElements() {
  using K = ElementKind;
  static const VendorElementMap<dnnl_data_type_t> map(dnnl_data_type_undef,
                                                      {{K::BOOL, dnnl_boolean},
                                                       {K::F8E4M3FN, dnnl_f8_e4m3},
                                                       {K::F8E5M2, dnnl_f8_e5m2},
                                                       {K::F16, dnnl_f16},
                                                       {K::BF16, dnnl_bf16},
                                                       {K::F32, dnnl_f32},
                                                       {K::F64, dnnl_f64},
                                                       {K::S8, dnnl_s8},
                                                       {K::S32, dnnl_s32},
                                                       {K::U8, dnnl_u8}});
  static const bool verified = (verifyGraphStorageTypes(map), true);
  (void)verified;
  return map;
}

bool oneDnnStorageMapped(DataType type) { return oneDnnStorageElements().mapped(type); }

bool oneDnnMemoryStorage(DataType type, dnnl_data_type_t& out) {
  if (!oneDnnStorageElements().find(type, out)) return false;
  // dnnl::memory::data_type has no boolean enumerator: the primitive API
  // cannot describe BOOL storage, so it is unmapped there.
  return out != dnnl_boolean;
}

bool oneDnnMemoryStorageMapped(DataType type) {
  dnnl_data_type_t unused = dnnl_data_type_undef;
  return oneDnnMemoryStorage(type, unused);
}

bool oneDnnGraphStorage(DataType type, dnnl_data_type_t& out) {
  if (!oneDnnStorageElements().find(type, out)) return false;
  // dnnl::graph::logical_tensor::data_type has no f64 enumerator.
  return out != dnnl_f64;
}

bool oneDnnGraphStorageMapped(DataType type) {
  dnnl_data_type_t unused = dnnl_data_type_undef;
  return oneDnnGraphStorage(type, unused);
}

const char* oneDnnTypeCheckName(OneDnnTypeCheck check) {
  return check == OneDnnTypeCheck::TRAINING ? "TRAINING" : "DATA_TYPE";
}

bool oneDnnIsaIncludes(dnnl_cpu_isa_t isa, dnnl_cpu_isa_t level) {
  const unsigned have = static_cast<unsigned>(isa);
  const unsigned need = static_cast<unsigned>(level);
  return (have & need) == need;
}

bool oneDnnIsaComputesAt(DataType type, OneDnnTypeCheck check, dnnl_cpu_isa_t isa) {
  // has_data_type_support (src/cpu/platform.cpp:109-133).
  bool data = false;
  // has_training_support (src/cpu/platform.cpp:147-170).
  bool training = false;
  switch (type) {
    case DataType::FLOAT32:
      return true;
    case DataType::BFLOAT16:
      data = oneDnnIsaIncludes(isa, dnnl_cpu_isa_avx512_core) || oneDnnIsaIncludes(isa, dnnl_cpu_isa_avx2_vnni_2);
      training = oneDnnIsaIncludes(isa, dnnl_cpu_isa_avx512_core);
      break;
    case DataType::HALF:
      data = oneDnnIsaIncludes(isa, dnnl_cpu_isa_avx512_core_fp16) || oneDnnIsaIncludes(isa, dnnl_cpu_isa_avx2_vnni_2);
      training = oneDnnIsaIncludes(isa, dnnl_cpu_isa_avx512_core_fp16);
      break;
    default:
      return false;
  }
  // oneDNN Graph's conjunction (graph/backend/dnnl/platform.cpp:42-55): a non-inference op needs both.
  return check == OneDnnTypeCheck::TRAINING ? data && training : data;
}

dnnl_cpu_isa_t oneDnnEffectiveCpuIsa() { return dnnl_get_effective_cpu_isa(); }

bool oneDnnIsaComputes(DataType type, OneDnnTypeCheck check) {
  return oneDnnIsaComputesAt(type, check, oneDnnEffectiveCpuIsa());
}

std::vector<DataType> oneDnnIsaHalfTypes(std::vector<DataType> base, OneDnnTypeCheck check,
                                         std::initializer_list<DataType> candidates) {
  for (const DataType half : candidates)
    if (oneDnnIsaComputes(half, check)) base.push_back(half);
  return base;
}

const std::vector<std::pair<const char*, dnnl_cpu_isa_t>>& oneDnnCpuIsaLevels() {
  static const std::vector<std::pair<const char*, dnnl_cpu_isa_t>> levels = {
      {"sse41", dnnl_cpu_isa_sse41},
      {"avx", dnnl_cpu_isa_avx},
      {"avx2", dnnl_cpu_isa_avx2},
      {"avx2_vnni", dnnl_cpu_isa_avx2_vnni},
      {"avx2_vnni_2", dnnl_cpu_isa_avx2_vnni_2},
      {"avx512_core", dnnl_cpu_isa_avx512_core},
      {"avx512_core_vnni", dnnl_cpu_isa_avx512_core_vnni},
      {"avx512_core_bf16", dnnl_cpu_isa_avx512_core_bf16},
      {"avx512_core_fp16", dnnl_cpu_isa_avx512_core_fp16},
      {"avx512_core_amx", dnnl_cpu_isa_avx512_core_amx},
      {"avx512_core_amx_fp16", dnnl_cpu_isa_avx512_core_amx_fp16}};
  return levels;
}

const char* oneDnnCpuIsaName(dnnl_cpu_isa_t isa) {
  for (const auto& level : oneDnnCpuIsaLevels())
    if (level.second == isa) return level.first;
  return "unnamed";
}

bool openVinoCpuIsaComputesAt(DataType type, dnnl_cpu_isa_t isa) {
  switch (type) {
    case DataType::FLOAT32:
      return true;
    case DataType::BFLOAT16:
      // hasBF16HardwareSupport (OpenVINO 2026.0.0 intel_cpu/src/utils/precision_support.cpp:27-34).
      return oneDnnIsaIncludes(isa, dnnl_cpu_isa_avx512_core) || oneDnnIsaIncludes(isa, dnnl_cpu_isa_avx2_vnni_2);
    case DataType::HALF:
      // hasFP16HardwareSupport (precision_support.cpp:16-25).
      return oneDnnIsaIncludes(isa, dnnl_cpu_isa_avx512_core_fp16) ||
             oneDnnIsaIncludes(isa, dnnl_cpu_isa_avx2_vnni_2);
    default:
      return false;
  }
}

bool openVinoCpuIsaComputes(DataType type) { return openVinoCpuIsaComputesAt(type, oneDnnEffectiveCpuIsa()); }

bool oneDnnInt8ProductExact() {
  // dnnl_cpu_isa_t orders the AVX-512 levels above AVX512_CORE_VNNI, each of
  // which includes it; the two AVX2 VNNI levels sit below AVX512_CORE (which
  // has no VNNI) and are named.
  const dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
  return isa == dnnl_cpu_isa_avx2_vnni || isa == dnnl_cpu_isa_avx2_vnni_2 || isa >= dnnl_cpu_isa_avx512_core_vnni;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_ONEDNN
