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

// Which native artifact this translation unit is compiled into, as the emitter reads it. These are the same answers
// as graph::dspIsCudaBuild() / graph::dspIsHostBuild() (graph/DspDeviceDispatch.h: the CUDA dispatch on SD_CUDA,
// the Vulkan dispatch on SD_VULKAN, the host dispatch otherwise, so Level Zero and TPU artifacts are host builds
// there). They are compile-time facts of the artifact, so the emitter reads them here instead of through the
// runtime dispatch header, which would pull NDArray, LaunchContext and GraphBackend into the lowering closure
// (ADR-0192).

#ifndef LIBND4J_KERNELSPEC_ARTIFACTKIND_H
#define LIBND4J_KERNELSPEC_ARTIFACTKIND_H

namespace sd {
namespace kernelspec {

// The CUDA artifact (graph::dspIsCudaBuild()).
constexpr bool kCudaArtifact =
#if defined(SD_CUDA)
    true;
#else
    false;
#endif

// A host artifact: neither the CUDA nor the Vulkan device dispatch (graph::dspIsHostBuild()).
constexpr bool kHostArtifact =
#if !defined(SD_CUDA) && !defined(SD_VULKAN)
    true;
#else
    false;
#endif

// A descriptor artifact (Vulkan, TPU): it links no native kernel, so every eager op runs on the artifact's own lane
// (DeclarableOp.cpp executeOnDescriptorArtifact) and an op's central program is the op there.
constexpr bool kDescriptorArtifact =
#if (defined(SD_VULKAN) && defined(HAVE_VULKAN) && HAVE_VULKAN) || defined(SD_TPU)
    true;
#else
    false;
#endif

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_ARTIFACTKIND_H
