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

#include <graph/kernelspec/KernelExprEmitter.h>
#include <graph/kernelspec/LaneKind.h>

namespace sd {
namespace kernelspec {

const char* laneKindName(LaneKind kind) {
  switch (kind) {
    case LaneKind::UNDECLARED: return "UNDECLARED";
    case LaneKind::LOWERING: return "LOWERING";
    case LaneKind::DELEGATION: return "DELEGATION";
  }
  return "UNDECLARED";
}

LaneKind expectedEngineLaneKind(const std::string& engine) {
  struct EngineKind {
    const char* engine;
    LaneKind kind;
  };
  // Compilation lanes: the lane emits the program's own target IR/source.
  // Delegation lanes: a vendor library implements the central regions.
  static const EngineKind kinds[] = {
      {kEngineTriton, LaneKind::LOWERING},       {kEngineVulkan, LaneKind::LOWERING},
      {kEngineCpuMlir, LaneKind::LOWERING},      {kEngineMlx, LaneKind::LOWERING},
      {kEngineStableHlo, LaneKind::LOWERING},    {kEngineHexagon, LaneKind::LOWERING},
      {kEngineNvrtc, LaneKind::LOWERING},        {kEnginePtx, LaneKind::LOWERING},
      // kEngineLevelZero registers its own SPIR-V KERNEL-flavor tables
      // (graph/levelzero/LevelZeroOpLowerings.cpp's
      // ensureLevelZeroKernelLaneMetadata, the same central
      // SD_VULKAN_*_TRANSLATIONS expansion Vulkan's SHADER flavor uses) and
      // compiles central programs itself, so it is LOWERING. Apple GPU
      // execution has no engine of its own: it is produced by kEngineMlx.
      {kEngineLevelZero, LaneKind::LOWERING},
      {kEngineOneDnnGraph, LaneKind::DELEGATION}, {kEngineOpenVino, LaneKind::DELEGATION},
      {kEngineAcl, LaneKind::DELEGATION},        {kEngineNnapi, LaneKind::DELEGATION},
  };
  for (const auto& entry : kinds)
    if (engine == entry.engine) return entry.kind;
  return LaneKind::UNDECLARED;
}

std::string laneRouteRejection(LaneKind kind, bool delegates) {
  if (kind == LaneKind::LOWERING && delegates)
    return "a LOWERING lane compiles central programs itself and cannot DELEGATE a region to a vendor ABI";
  return std::string();
}

std::string laneKindAuditFailure(const std::string& engine, LaneKind registered) {
  const LaneKind expected = expectedEngineLaneKind(engine);
  if (registered == LaneKind::UNDECLARED)
    return "lane " + engine + " registers no LaneKind (LaneTableTraits::kind); expected " + laneKindName(expected);
  if (expected == LaneKind::UNDECLARED)
    return "lane " + engine + " is not an engine with a known lane kind (registered " + laneKindName(registered) + ")";
  if (registered != expected)
    return "lane " + engine + " registers " + laneKindName(registered) + " but is a " + laneKindName(expected) +
           " engine";
  return std::string();
}

const char* laneMemoryDomainName(LaneMemoryDomain domain) {
  switch (domain) {
    case LaneMemoryDomain::UNDECLARED: return "UNDECLARED";
    case LaneMemoryDomain::HOST: return "HOST";
    case LaneMemoryDomain::DEVICE: return "DEVICE";
  }
  return "UNDECLARED";
}

LaneMemoryDomain engineMemoryDomain(const std::string& engine) {
  struct EngineDomain {
    const char* engine;
    LaneMemoryDomain domain;
  };
  // DEVICE: the lane's kernels bind device buffers (CUDA, Vulkan, Level Zero,
  // PJRT). HOST: the lane's kernels or its vendor library bind host buffers;
  // MLX and Hexagon read host memory the backend shares with the accelerator
  // (the evidence is in the F-b4a2 note).
  static const EngineDomain domains[] = {
      {kEngineTriton, LaneMemoryDomain::DEVICE},     {kEngineNvrtc, LaneMemoryDomain::DEVICE},
      {kEnginePtx, LaneMemoryDomain::DEVICE},        {kEngineVulkan, LaneMemoryDomain::DEVICE},
      {kEngineLevelZero, LaneMemoryDomain::DEVICE},  {kEngineStableHlo, LaneMemoryDomain::DEVICE},
      {kEngineCpuMlir, LaneMemoryDomain::HOST},      {kEngineMlx, LaneMemoryDomain::HOST},
      {kEngineHexagon, LaneMemoryDomain::HOST},      {kEngineOneDnnGraph, LaneMemoryDomain::HOST},
      {kEngineOpenVino, LaneMemoryDomain::HOST},     {kEngineAcl, LaneMemoryDomain::HOST},
      {kEngineNnapi, LaneMemoryDomain::HOST},
  };
  for (const auto& entry : domains)
    if (engine == entry.engine) return entry.domain;
  return LaneMemoryDomain::UNDECLARED;
}

std::string laneKernelStatusAuditFailure(const std::string& engine, bool recordsKernelStatus) {
  const LaneMemoryDomain domain = engineMemoryDomain(engine);
  if (domain == LaneMemoryDomain::UNDECLARED)
    return "lane " + engine + " has no memory domain (engineMemoryDomain), so no rule says whether its kernels " +
           "claim the kernel status record or rely on the host guard";
  if (domain == LaneMemoryDomain::DEVICE && !recordsKernelStatus)
    return "lane " + engine + " binds device memory but implements no recordKernelStatus (LaneKernelStatus), so a " +
           "refused index or cache window it admits cannot reach the kernel status record";
  return std::string();
}

const char* laneRouteClassName(LaneRouteClass route) {
  switch (route) {
    case LaneRouteClass::NONE: return "NONE";
    case LaneRouteClass::TRANSLATED: return "TRANSLATED";
    case LaneRouteClass::MAPPED_TRANSLATE: return "MAPPED_TRANSLATE";
    case LaneRouteClass::DELEGATED: return "DELEGATED";
    case LaneRouteClass::NATIVE_SUPPLY: return "NATIVE_SUPPLY";
  }
  return "NONE";
}

}  // namespace kernelspec
}  // namespace sd
