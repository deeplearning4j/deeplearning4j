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

#ifndef LIBND4J_KERNELSPEC_ONEDNNELEMENTS_H
#define LIBND4J_KERNELSPEC_ONEDNNELEMENTS_H

#include <config.h>

#include <array/DataType.h>

#include <vector>

namespace sd {
namespace kernelspec {

// Every sd storage type oneDNN's GRAPH API (dnnl::graph::logical_tensor::data_type) holds, in
// ElementKind order: oneDnnStorageElements() (below) minus the f64 the Graph API does not spell.
// Declared SDK-free so the one device-profile fact it states is read by the registered oneDNN Graph
// device (OneDnnGraphBackend.cpp) and by the canonical sample profile (DeviceProfile.cpp, built with
// no oneDNN) alike; oneDnnStorageElements() verifies at first use that its table maps exactly these
// types, so the two cannot drift.
const std::vector<DataType>& oneDnnGraphStorageTypes();

}  // namespace kernelspec
}  // namespace sd

#if HAVE_ONEDNN

#include <graph/kernelspec/ElementTypeTable.h>
#include <oneapi/dnnl/dnnl_types.h>

#include <cstdint>
#include <initializer_list>
#include <utility>
#include <vector>

// oneDNN's ONE storage table (ADR-0154 VendorElementMap): which oneDNN element
// type holds each sd element kind. Shared by the oneDNN Graph lane
// (OneDnnGraphKernelExprLane, dnnl::graph::logical_tensor::data_type) and the
// eager primitive helpers (platform/mkldnn, dnnl::memory::data_type). Both C++
// enums are spelled with dnnl_data_type_t values, so the table is kept in the
// C enum and each API casts once.
//
// Storage is a vendor fact; what a lane or helper COMPUTES in is its own
// admission (the lane's bindable set, a helper's VendorOperandRule::
// computeTypes, oneDnnIsaComputes below). An unmapped type is declined, never
// substituted (the former helper switches mapped every unknown type to f32).
//
// Only TUs already compiled against oneDNN include this header; it pulls the
// C type header only, never dnnl.hpp / dnnl_graph.hpp.

namespace sd {
namespace kernelspec {

// F32/F16/BF16/F64, S32/S8/U8, BOOL (dnnl_boolean: one byte holding 0 / 1,
// sd BOOL's storage), FLOAT8 (OFP8 E4M3 = e4m3fn) and FLOAT8_E5M2. 16-bit and
// 64-bit integers and unsigned 16/32/64 have no oneDNN element.
const VendorElementMap<dnnl_data_type_t>& oneDnnStorageElements();

// Mapped by the storage table (any oneDNN API).
bool oneDnnStorageMapped(DataType type);

// The element type oneDNN's PRIMITIVE memory API (dnnl::memory::data_type)
// stores `type` in: the storage table minus dnnl_boolean, which only the Graph
// API spells. False when unmapped there.
bool oneDnnMemoryStorage(DataType type, dnnl_data_type_t& out);
bool oneDnnMemoryStorageMapped(DataType type);

// The element type oneDNN's GRAPH API (dnnl::graph::logical_tensor::
// data_type) stores `type` in: the storage table minus dnnl_f64, which the
// Graph API does not spell. False when unmapped there.
bool oneDnnGraphStorage(DataType type, dnnl_data_type_t& out);
bool oneDnnGraphStorageMapped(DataType type);

// Which of oneDNN's own data-type checks a primitive or a Graph op runs before it computes in a
// 16-bit float (oneDNN 3.8.1, src/cpu/platform.cpp:109-170). Every caller of the predicates below
// names the check its own primitive runs; there is no default.
//   DATA_TYPE  cpu::platform::has_data_type_support alone. Every eager CPU primitive this backend
//              builds checks this one only, forward AND backward: ref_eltwise.hpp:54 (forward) and
//              :137 (backward), with ref_eltwise_bwd_t<bf16/f16> registered on every ISA
//              (cpu_eltwise_list.cpp:99-100); ref_pooling, ref_softmax, ref_lrn, ref_convolution,
//              ref_matmul, ref_binary, ref_prelu and ref_resampling likewise; the forward RNN
//              (rnn/rnn_utils.hpp:699-715). oneDNN Graph's inference ops too: get_dtype_support_status
//              (graph/backend/dnnl/platform.cpp:37-56) for dir FWD_I, i.e. every eltwise, MatMul,
//              Binary, Reduction, Pool, SoftMax, LayerNorm, Interpolate, PReLU and an UNBIASED
//              Convolution/ConvTranspose (patterns/data_type_check_pass.hpp:37-120).
//   TRAINING   has_data_type_support AND has_training_support: batch normalization training or
//              backward ({ncsp,nspc,ref}_batch_normalization.hpp), the backward RNN
//              (rnn/rnn_utils.hpp:743), and every oneDNN Graph op whose dir is not inference
//              (BatchNormForwardTraining, a BIASED Convolution/ConvTranspose, every *Backward op).
enum class OneDnnTypeCheck : uint8_t { DATA_TYPE, TRAINING };

// "DATA_TYPE" / "TRAINING".
const char* oneDnnTypeCheckName(OneDnnTypeCheck check);

// oneDNN's mayiuse(level) at effective ISA `isa`: (isa & level) == level on the public dnnl_cpu_isa_t
// values, which carry the internal cpu_isa_t bit composition (dnnl_types.h dnnl_cpu_isa_t,
// src/cpu/x64/cpu_isa_traits.hpp:121-138): every level holds the bits of each level it includes, and
// avx2_vnni_2 (0x1f) is not included in avx512_core (0x27) nor the reverse.
bool oneDnnIsaIncludes(dnnl_cpu_isa_t isa, dnnl_cpu_isa_t level);

// Whether oneDNN's check `check` admits COMPUTE in `type` at effective CPU ISA `isa`: the ONE mirror
// of cpu::platform::has_data_type_support / has_training_support (oneDNN 3.8.1 src/cpu/platform.cpp
// :109-170; the Graph backend's has_cpu_data_type_support / has_cpu_training_support,
// graph/backend/dnnl/platform.cpp:99-166, state the same conditions). A oneDNN upgrade that moves
// them shows up as a diff here and in OneDnnIsaAdmissionMirrorTest's transcribed table.
//   FLOAT32   always.
//   BFLOAT16  DATA_TYPE: avx512_core || avx2_vnni_2.        TRAINING: avx512_core.
//   HALF      DATA_TYPE: avx512_core_fp16 || avx2_vnni_2.   TRAINING: avx512_core_fp16.
//   Every other type: false. This is the 16-bit float compute admission, not oneDNN's whole data-type
//   list: a primitive with another set (f64 reorder / matmul, int8 matmul) states its own computeTypes.
// TRAINING is the conjunction oneDNN Graph spells (data && training); on x64 it equals training alone.
//
// UNTESTED on this project's hosts (ADR-0102 "oneDNN 16-bit ISA classes"): BFLOAT16 on avx512_core
// without AVX512_BF16, where oneDNN EMULATES bf16 arithmetic, and on avx2_vnni_2; HALF on
// avx512_core_fp16 without AMX-FP16 and on avx2_vnni_2. They are admitted because oneDNN admits them
// (the delegate-and-document ruling for vendor paths no host here can run). The numerics argument for
// admitting them unmeasured is REASONING, not a measurement: every native fix-up band in the oneDNN
// helpers (onednnPrimitives.cpp) is keyed on input values and native's own semantics, never on the
// ISA, and the declared HALF/BFLOAT16 policy figures (TranscendentalUlpBounds.h) are f32 compute plus
// one storage round, the same composition the emulated path performs.
bool oneDnnIsaComputesAt(DataType type, OneDnnTypeCheck check, dnnl_cpu_isa_t isa);

// oneDnnIsaComputesAt at this process's dnnl_get_effective_cpu_isa(), so DNNL_MAX_CPU_ISA is honoured.
bool oneDnnIsaComputes(DataType type, OneDnnTypeCheck check);

// The ONE place a registration site or a capability list turns oneDnnIsaComputes into a storage-dtype
// list: appends each of `candidates` (BFLOAT16 and HALF by default; pass {BFLOAT16} alone for a row a
// primitive only ever proved for BFLOAT16) to `base`, each only when oneDnnIsaComputes(candidate,
// check) admits it on this host. A row-registration function and a VendorOperandRule's computeTypes
// must both build their 16-bit float claim from this helper (or from oneDnnIsaComputes directly) with
// the SAME check, so neither can claim a dtype the other declines. `base` is returned unfiltered
// (callers put FLOAT32, or whatever always-admitted types a row needs, in `base`).
std::vector<DataType> oneDnnIsaHalfTypes(std::vector<DataType> base, OneDnnTypeCheck check,
                                         std::initializer_list<DataType> candidates = {DataType::BFLOAT16,
                                                                                       DataType::HALF});

// The named dnnl_cpu_isa_t levels, ascending: the ISA classes the inventory report's
// ONEDNN_ISA_ADMISSION / OPENVINO_ISA_ADMISSION rows evaluate the mirrors at.
const std::vector<std::pair<const char*, dnnl_cpu_isa_t>>& oneDnnCpuIsaLevels();

// The name oneDnnCpuIsaLevels() gives `isa`, or "unnamed".
const char* oneDnnCpuIsaName(dnnl_cpu_isa_t isa);

// dnnl_get_effective_cpu_isa(): the level every effective-ISA predicate here evaluates at.
dnnl_cpu_isa_t oneDnnEffectiveCpuIsa();

// Whether the OpenVINO CPU plugin computes in `type` at effective CPU ISA `isa`: the mirror of
// OpenVINO's OWN rule, ov::intel_cpu::hasHardwareSupport (OpenVINO 2026.0.0
// src/plugins/intel_cpu/src/utils/precision_support.cpp:16-45), which asks its own oneDNN fork's
// mayiuse:
//   FLOAT32   always.
//   BFLOAT16  avx512_core || avx2_vnni_2 (hasBF16HardwareSupport, :27-34).
//   HALF      avx512_core_fp16 || avx2_vnni_2 (hasFP16HardwareSupport, :16-25).
//   Every other type: false (the OpenVINO lane's 16-bit compute admission only).
// It sits here because the plugin states it in oneDNN ISA levels and this process reads the ISA through
// the same dnnl_get_effective_cpu_isa(); it is OpenVINO's rule, not oneDNN's, and moves only with the
// vendored OpenVINO. Same UNTESTED classes as oneDnnIsaComputesAt (ADR-0102).
bool openVinoCpuIsaComputesAt(DataType type, dnnl_cpu_isa_t isa);

// openVinoCpuIsaComputesAt at this process's dnnl_get_effective_cpu_isa().
bool openVinoCpuIsaComputes(DataType type);

// Whether oneDNN's u8/s8 x s8 product (int8 convolution, deconvolution, matmul
// and the gemm_s8u8s32 under them) is the exact integer product on this
// machine: only where the effective ISA has VNNI (AVX2_VNNI, AVX2_VNNI_2,
// AVX512_CORE_VNNI and above), whose vpdpbusd adds four byte products straight
// into s32. Without it oneDNN multiplies with vpmaddubsw, which saturates the
// sum of two adjacent byte products at 16 bits (255 * 127 * 2 reads 32767), and
// for signed data it also halves the s8 weights when it reorders them
// (scale_adjust 0.5: a weight of 1 or -1 becomes 0). A row whose result must
// equal native's integer accumulation is registered, and admitted by its
// primitive's capability(), only where this holds; both read this one fact.
bool oneDnnInt8ProductExact();

}  // namespace kernelspec
}  // namespace sd

#endif  // HAVE_ONEDNN

#endif  // LIBND4J_KERNELSPEC_ONEDNNELEMENTS_H
