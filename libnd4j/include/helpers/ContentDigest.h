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
// The one full-width content digest of libnd4j: FIPS 180-4 SHA-256. A cache
// keyed by a short hash records this digest of the keyed content, so two
// different contents that share a key are told apart by content (the Vulkan
// SPIR-V disk cache's .meta contentDigest).

#ifndef LIBND4J_HELPERS_CONTENT_DIGEST_H
#define LIBND4J_HELPERS_CONTENT_DIGEST_H

#include <system/common.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace sd {

// Incremental SHA-256: update() any number of times, then hexDigest() once.
class SD_LIB_HIDDEN ContentDigest {
 public:
  void update(const void* data, size_t bytes);

  // The 64 lowercase hex digits of the digest of everything passed to
  // update(). Finalizes: a later update() or hexDigest() throws.
  std::string hexDigest();

 private:
  void compress(const uint8_t* block);

  uint32_t state_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buffer_[64] = {};
  size_t buffered_ = 0;
  uint64_t totalBytes_ = 0;
  bool finalized_ = false;
};

// SHA-256 of `bytes` bytes at `data`, as 64 lowercase hex digits.
SD_LIB_HIDDEN std::string sha256Hex(const void* data, size_t bytes);

}  // namespace sd

#endif  // LIBND4J_HELPERS_CONTENT_DIGEST_H
