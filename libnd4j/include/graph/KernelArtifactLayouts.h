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
// Each compiled engine's KernelArtifactStore layout (ADR-0191): its file names, ABIs and directories, built from the
// live configuration on every call. One definition serves the engine that reads and writes the tier and the
// disk-cache inventory that reports and purges it in every native artifact, so both always agree.
//

#ifndef LIBND4J_GRAPH_KERNEL_ARTIFACT_LAYOUTS_H
#define LIBND4J_GRAPH_KERNEL_ARTIFACT_LAYOUTS_H

#include <graph/KernelArtifactStore.h>
#include <system/common.h>

namespace sd {
namespace graph {

/**
 * The Triton kernel tier: ttir_<16hex>.ptx + .meta in the Triton cache directory. Its lowering ABI is set only in a
 * runtime that contains the Triton lowering.
 */
SD_LIB_EXPORT KernelArtifactLayout tritonKernelArtifactLayout();

/**
 * The CUDA JIT compilers' tier (ADR-0175, ADR-0191 phase 2): jit_<64hex>.<payload> + .meta + .src in
 * <replay cache root>/jit/<engine>/, empty cacheDir when the replay cache is disabled or `engine` is not a JIT
 * engine. The key is the SHA-256 identity of the compile request; the directory names no device, so an entry is
 * served on every device and host of the same target arch (the arch is part of the identity). The lowering ABI is
 * the compiler version that produced the artifact ("nvrtc-<major>.<minor>"): the identity already holds the full
 * generated source, so no build-time lowering hash is needed. An empty `compilerVersion` (the inventory) reports
 * the tier without judging any entry lowering-abi stale.
 */
SD_LIB_EXPORT KernelArtifactLayout jitArtifactLayout(const std::string& engine, const std::string& compilerVersion);

/** Every JIT engine namespace jitArtifactLayout knows, in inventory order. */
SD_LIB_EXPORT const std::vector<std::string>& jitArtifactEngines();

/** The replay-cache-root subdirectory the OpenVINO compiled-model tier owns (the replay tier skips it). */
constexpr const char* kOpenVinoModelCacheSubdir = "openvino";

/**
 * The OpenVINO compiled-model tier: ovm_<64hex>.blob (ov::CompiledModel::export_model bytes) + .meta in
 * <replay cache root>/openvino/, empty cacheDir when the replay cache is disabled. A bundle directory and an offline
 * export directory hold the same entries. The key is the SHA-256 of the island model's deterministic serialization,
 * its compile configuration and the CPU device identity (OpenVinoGraphBackend::modelArtifactKey): the pre-compile
 * model is the key, as TTIR text is Triton's. The lowering ABI is therefore only the OpenVINO compiler identity (the
 * runtime build and the libnd4j compiler patch digest). An empty `loweringAbi` (the inventory, in any artifact)
 * reports the tier without judging any entry lowering-abi stale.
 */
SD_LIB_EXPORT KernelArtifactLayout openVinoModelArtifactLayout(const std::string& loweringAbi);

}  // namespace graph
}  // namespace sd

#endif  // LIBND4J_GRAPH_KERNEL_ARTIFACT_LAYOUTS_H
