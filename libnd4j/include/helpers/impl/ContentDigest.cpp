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

#include <helpers/ContentDigest.h>

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace sd {

namespace {

SD_INLINE uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

constexpr uint32_t kRoundConstants[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

}  // namespace

void ContentDigest::update(const void* data, size_t bytes) {
  if (finalized_) throw std::logic_error("ContentDigest::update after hexDigest");
  const auto* in = static_cast<const uint8_t*>(data);
  totalBytes_ += bytes;
  if (buffered_ > 0 && buffered_ + bytes >= sizeof(buffer_)) {
    const size_t take = sizeof(buffer_) - buffered_;
    std::memcpy(buffer_ + buffered_, in, take);
    compress(buffer_);
    buffered_ = 0;
    in += take;
    bytes -= take;
  }
  while (bytes >= sizeof(buffer_)) {
    compress(in);
    in += sizeof(buffer_);
    bytes -= sizeof(buffer_);
  }
  if (bytes > 0) {
    std::memcpy(buffer_ + buffered_, in, bytes);
    buffered_ += bytes;
  }
}

std::string ContentDigest::hexDigest() {
  if (finalized_) throw std::logic_error("ContentDigest::hexDigest called twice");
  // FIPS 180-4 5.1.1: a 1 bit, zeros to 448 mod 512 bits, then the message
  // length in bits as a big-endian 64-bit integer.
  const uint64_t bits = totalBytes_ * 8u;
  buffer_[buffered_++] = 0x80u;
  if (buffered_ > 56) {
    std::memset(buffer_ + buffered_, 0, sizeof(buffer_) - buffered_);
    compress(buffer_);
    buffered_ = 0;
  }
  if (buffered_ < 56) {
    std::memset(buffer_ + buffered_, 0, 56 - buffered_);
  }
  for (int i = 0; i < 8; ++i) {
    buffer_[56 + i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
  }
  compress(buffer_);
  buffered_ = 0;
  finalized_ = true;
  static constexpr char kHex[] = "0123456789abcdef";
  std::string hex(64, '\0');
  for (size_t i = 0; i < 8; ++i) {
    const uint32_t word = state_[i];
    char* dst = &hex[i * 8];
    dst[0] = kHex[(word >> 28) & 0xFu];
    dst[1] = kHex[(word >> 24) & 0xFu];
    dst[2] = kHex[(word >> 20) & 0xFu];
    dst[3] = kHex[(word >> 16) & 0xFu];
    dst[4] = kHex[(word >> 12) & 0xFu];
    dst[5] = kHex[(word >> 8) & 0xFu];
    dst[6] = kHex[(word >> 4) & 0xFu];
    dst[7] = kHex[word & 0xFu];
  }
  return hex;
}

void ContentDigest::compress(const uint8_t* block) {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) | (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
           (static_cast<uint32_t>(block[4 * i + 2]) << 8) | static_cast<uint32_t>(block[4 * i + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
  uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const uint32_t choose = (e & f) ^ (~e & g);
    const uint32_t t1 = h + s1 + choose + kRoundConstants[i] + w[i];
    const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t t2 = s0 + majority;
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  state_[0] += a;
  state_[1] += b;
  state_[2] += c;
  state_[3] += d;
  state_[4] += e;
  state_[5] += f;
  state_[6] += g;
  state_[7] += h;
}

std::string sha256Hex(const void* data, size_t bytes) {
  ContentDigest digest;
  digest.update(data, bytes);
  return digest.hexDigest();
}

}  // namespace sd
