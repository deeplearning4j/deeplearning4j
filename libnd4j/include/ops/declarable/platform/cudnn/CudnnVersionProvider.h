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
// @author Adam Gibson
//
// Centralized cuDNN version provider
// Replaces scattered #if CUDNN_VERSION checks with unified runtime validation
//

#ifndef SD_CUDNN_VERSION_PROVIDER_H
#define SD_CUDNN_VERSION_PROVIDER_H

#include <config.h>
#include <helpers/HelperVersionRegistry.h>

#if HAVE_CUDNN
#include <cudnn.h>
#endif

#include <system/BackendNamespace.h>

namespace sd {
namespace ops {
namespace platforms {
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_BEGIN
namespace cudnn {

// ============================================================================
// Centralized cuDNN Version Constants
// Previously scattered in cudnnUtils.h lines 37-38, 136-159
// ============================================================================

// Minimum supported cuDNN version
constexpr int CUDNN_MIN_SUPPORTED_VERSION = 7000;  // cuDNN 7.0.0

// Maximum supported cuDNN version (update as we test new versions)
constexpr int CUDNN_MAX_SUPPORTED_VERSION = 99999;  // No upper limit currently

// API change versions
constexpr int CUDNN_NEW_RNN_API_VER = 8001;      // cuDNN 8.0.1 - New RNN descriptor API
constexpr int CUDNN_CLIPPING_API_VER = 7201;    // cuDNN 7.2.1 - RNN clipping support

// Feature availability versions
constexpr int CUDNN_SWISH_VERSION = 8000;       // cuDNN 8.0.0 - Swish activation
constexpr int CUDNN_FLASH_ATTENTION_VERSION = 8900; // cuDNN 8.9.0 - Flash attention

// ============================================================================
// CudnnVersionProvider class
// ============================================================================

class SD_LIB_EXPORT CudnnVersionProvider {
 public:
  /**
   * Get compile-time cuDNN version
   */
  static HelperVersion getCompileTimeVersion() {
#if HAVE_CUDNN
    return HelperVersion(CUDNN_MAJOR, CUDNN_MINOR, CUDNN_PATCHLEVEL);
#else
    return HelperVersion(0, 0, 0);
#endif
  }

  /**
   * Get runtime cuDNN version
   */
  static HelperVersion getRuntimeVersion() {
#if HAVE_CUDNN
    size_t version = cudnnGetVersion();
    int major = static_cast<int>(version / 1000);
    int minor = static_cast<int>((version / 100) % 10);
    int patch = static_cast<int>(version % 100);
    return HelperVersion(major, minor, patch);
#else
    return HelperVersion(0, 0, 0);
#endif
  }

  /**
   * Get runtime version as integer (for direct comparison with constants)
   */
  static int getRuntimeVersionInt() {
#if HAVE_CUDNN
    return static_cast<int>(cudnnGetVersion());
#else
    return 0;
#endif
  }

  /**
   * Check if cuDNN is available
   */
  static bool isAvailable() {
#if HAVE_CUDNN
    return true;
#else
    return false;
#endif
  }

  /**
   * Get full HelperInfo for the registry
   */
  static HelperInfo getInfo() {
    HelperInfo info;
    info.name = HelperNames::CUDNN;

#if HAVE_CUDNN
    info.available = true;
    info.compileTime = getCompileTimeVersion();
    info.runtime = getRuntimeVersion();
    info.minSupported = HelperVersion::fromInt(CUDNN_MIN_SUPPORTED_VERSION);
    info.maxSupported = HelperVersion::fromInt(CUDNN_MAX_SUPPORTED_VERSION);
    info.versionCompatible = info.runtime.inRange(info.minSupported, info.maxSupported);

    // Set capabilities based on runtime version
    info.capabilities = HelperCapability::NONE;
    int ver = getRuntimeVersionInt();

    // Data type support (available in all supported versions)
    info.capabilities = info.capabilities | HelperCapability::FLOAT16_COMPUTE;

    // Activation capabilities
    if (ver >= CUDNN_SWISH_VERSION) {
      info.capabilities = info.capabilities | HelperCapability::SWISH;
    }
    // no MISH / GELU / HARDSWISH / SOFTPLUS capability: no cuDNN helper implements those ops (see cudnnUtils.h)

    // RNN capabilities
    if (ver >= CUDNN_NEW_RNN_API_VER) {
      info.capabilities = info.capabilities | HelperCapability::NEW_RNN_API;
    }

    // Advanced features
    if (ver >= CUDNN_FLASH_ATTENTION_VERSION) {
      info.capabilities = info.capabilities | HelperCapability::FLASH_ATTENTION;
    }

    // Tensor cores (available with appropriate hardware, indicated by version)
    if (ver >= 7000) {
      info.capabilities = info.capabilities | HelperCapability::TENSOR_CORES;
    }

    // Graph execution (cuDNN 8.0+)
    if (ver >= 8000) {
      info.capabilities = info.capabilities | HelperCapability::GRAPH_EXECUTION;
    }

    info.statusMessage = "cuDNN " + info.runtime.toString();
#else
    info.available = false;
    info.statusMessage = "cuDNN not available (HAVE_CUDNN not defined)";
#endif

    return info;
  }

  // ============================================================================
  // Feature availability checks (replace scattered #if CUDNN_VERSION checks)
  // ============================================================================

  static bool hasSwish() {
    return isAvailable() && getRuntimeVersionInt() >= CUDNN_SWISH_VERSION;
  }

  static bool hasNewRnnApi() {
    return isAvailable() && getRuntimeVersionInt() >= CUDNN_NEW_RNN_API_VER;
  }

  static bool hasClippingApi() {
    return isAvailable() && getRuntimeVersionInt() >= CUDNN_CLIPPING_API_VER;
  }

  static bool hasFlashAttention() {
    return isAvailable() && getRuntimeVersionInt() >= CUDNN_FLASH_ATTENTION_VERSION;
  }

  /**
   * Check if a specific operation is supported at runtime
   * @param opName Operation name (e.g., "swish")
   * @return true if operation is supported
   */
  static bool supportsOperation(const std::string& opName) {
    if (!isAvailable()) return false;

    if (opName == "swish") return hasSwish();
    if (opName == "flash_attention") return hasFlashAttention();

    // Default: assume supported for unknown operations
    return true;
  }

  /**
   * Get version requirement message for an operation
   */
  static std::string getVersionRequirement(const std::string& opName) {
    if (opName == "swish") return "cuDNN 8.0.0+";
    if (opName == "flash_attention") return "cuDNN 8.9.0+";
    return "cuDNN 7.0.0+";
  }
};

}  // namespace cudnn
SD_BACKEND_PLATFORMS_INLINE_NAMESPACE_END
}  // namespace platforms
}  // namespace ops
}  // namespace sd

#endif  // SD_CUDNN_VERSION_PROVIDER_H
