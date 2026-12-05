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

#ifndef LIBND4J_KERNELSPEC_VENDORDEVICEAPIS_H
#define LIBND4J_KERNELSPEC_VENDORDEVICEAPIS_H

#include <graph/kernelspec/DeviceProfile.h>

#include <cstdint>
#include <vector>

namespace sd {
namespace kernelspec {

// The vendor API lists (DeviceProfile::apis) of the oneDNN Graph, MLX, ACL, NNAPI and OpenVINO
// graph engines, declared with no vendor SDK so that the registered device each backend builds
// and the canonical sample profiles (canonicalProfiles, DeviceProfile.cpp) read ONE list per
// engine. A mapped call resolves only on a device that lists its API (DeviceProfile::hasApi), so
// a sample that lists nothing never resolves a mapped call the registered device resolves, and
// the census then reports a route the runtime does not take. Every list below is the exact set
// the engine's registered builder declares; the functions that take a runtime fact (ACL's
// version, NNAPI's feature level) answer for that fact, and the canonical samples pass the
// fact the lane targets.

// oneDNN Graph: the graph API, and the static-view and window mappings
// (OneDnnGraphKernelExprLane.cpp). Declared unconditionally by buildOneDnnGraphDeviceProfile.
inline std::vector<DeviceApi> oneDnnGraphDeviceApis() {
  return {{"onednn.graph", 1}, {"onednn.static_view", 1}, {"onednn.window", 1}};
}

// MLX: "mlx.core" names the process's own linked MLX C++ API, revision 1 being the signatures of
// mx::sort, mx::argsort, mx::take_along_axis and mx::flip that MlxKernelExprLane.cpp's order
// mappings call.
inline std::vector<DeviceApi> mlxDeviceApis() { return {{"mlx.core", 1}}; }

// The ARM Compute Library release the lane targets: v25.04, the version libnd4j/cmake/Dependencies.cmake
// pins for the Android Tensor G3 provider (SDX_TENSOR_G3_ARMCOMPUTE_VERSION, rejected unless it
// is "v25.04") and for the Linux aarch64 package (ARMCOMPUTE_VERSION).
struct AclRuntimeVersion {
  int major;
  int minor;
};
constexpr AclRuntimeVersion kAclTargetRuntime = {25, 4};

// ACL: the NEGEMM entry (AclLaneMetadata.cpp's dense contraction mapping) is revision 2504 and is
// listed only by a runtime of exactly the targeted release: a different release is not assumed to
// keep the ABI.
inline std::vector<DeviceApi> aclDeviceApis(int runtimeMajor, int runtimeMinor) {
  std::vector<DeviceApi> apis;
  if (runtimeMajor == kAclTargetRuntime.major && runtimeMinor == kAclTargetRuntime.minor)
    apis.push_back({"acl.neon.negemm", 2504});
  return apis;
}

// ANEURALNETWORKS_FEATURE_LEVEL_6 as <android/NeuralNetworksTypes.h> spells it (1000006: levels
// after 5 are not Android API levels). NnapiGraphBackend.cpp asserts at compile time that this
// equals the SDK's enumerator.
constexpr int64_t kNnapiFeatureLevel6 = 1000006;

// NNAPI: the batch-matmul mapping is revision 6 and is listed only by a device that enumerates
// feature level 6 or later (ANeuralNetworksDevice_getFeatureLevel); table registration alone
// proves nothing.
inline std::vector<DeviceApi> nnapiDeviceApis(int64_t deviceFeatureLevel) {
  std::vector<DeviceApi> apis;
  if (deviceFeatureLevel >= kNnapiFeatureLevel6) apis.push_back({"android.nnapi", 6});
  return apis;
}

// OpenVINO: the lane's own two mapping namespaces, which every SDK build carries.
inline std::vector<DeviceApi> openVinoLaneApis() {
  return {{"openvino.static_view", 1}, {"openvino.window", 1}};
}

// The newest opset of the pinned OpenVINO SDK: OPENVINO_VERSION "2026.0.0"
// (libnd4j/cmake/Dependencies.cmake, setup_openvino). That release's ov::get_available_opsets()
// registers exactly opset1 through opset16 (src/core/src/opsets/opset.cpp), and its installed
// headers carry opset1.hpp through opset16.hpp.
constexpr int kOpenVinoPinnedLatestOpset = 16;

// OpenVINO as the pinned SDK declares it: the lane's namespaces and every opset the pinned
// release registers. OpenVinoKernelExprLane.cpp's openVinoAvailableApis() enumerates the opsets
// of the SDK actually linked and is the list the registered device carries; this is the list the
// canonical samples carry on every build. OpenVinoKernelExprLane.cpp stops the build when the SDK
// it compiles against has a different newest opset than kOpenVinoPinnedLatestOpset.
inline std::vector<DeviceApi> openVinoPinnedDeviceApis() {
  std::vector<DeviceApi> apis = openVinoLaneApis();
  for (int opset = 1; opset <= kOpenVinoPinnedLatestOpset; ++opset) apis.push_back({"openvino.opset", opset});
  return apis;
}

}  // namespace kernelspec
}  // namespace sd

#endif  // LIBND4J_KERNELSPEC_VENDORDEVICEAPIS_H
