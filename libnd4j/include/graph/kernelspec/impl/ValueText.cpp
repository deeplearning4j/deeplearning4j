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

#include <graph/kernelspec/TransientElementwiseRow.h>
#include <graph/kernelspec/ValueText.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>

namespace sd {
namespace kernelspec {

namespace {
const char* const kHexDigits = "0123456789abcdef";

constexpr int8_t kHexDecodeLut[256] = {
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, 10, 11, 12, 13, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
};

inline void advanceTokenSpan(const std::string& src, size_t& at, const char*& tokPtr, size_t& tokLen) {
  const size_t n = src.size();
  const char* const base = src.data();
  const char* const start = base + at;
  const char* const end = base + n;
  const char* p = start;
  while (p < end && *p != ' ') ++p;
  tokPtr = start;
  tokLen = static_cast<size_t>(p - start);
  at = (p == end) ? n : (static_cast<size_t>(p - base) + 1u);
}

inline bool sameDoubleBits(double a, double b) {
  uint64_t ba = 0;
  uint64_t bb = 0;
  std::memcpy(&ba, &a, sizeof(ba));
  std::memcpy(&bb, &b, sizeof(bb));
  return ba == bb;
}

inline bool isDefaultEpilogue(const EpiloguePlanRecord& e) {
  static const EpiloguePlanRecord kDef{};
  return e.producer == kDef.producer && e.bias == kDef.bias && e.activation == kDef.activation &&
         e.residual == kDef.residual && e.clampNan == kDef.clampNan && e.hasBetaTerm == kDef.hasBetaTerm &&
         e.numerics == kDef.numerics && e.activationNumerics == kDef.activationNumerics &&
         e.residualNumerics == kDef.residualNumerics && e.pickHazards == kDef.pickHazards &&
         e.pickNanWinner == kDef.pickNanWinner && e.pickTieWinner == kDef.pickTieWinner &&
         sameDoubleBits(e.alpha, kDef.alpha) && sameDoubleBits(e.betaTerm, kDef.betaTerm) &&
         sameDoubleBits(e.activationScale, kDef.activationScale) &&
         sameDoubleBits(e.activationAlpha, kDef.activationAlpha) &&
         sameDoubleBits(e.clampLow, kDef.clampLow) && sameDoubleBits(e.clampHigh, kDef.clampHigh) &&
         sameDoubleBits(e.clampLowCompare, kDef.clampLowCompare) &&
         sameDoubleBits(e.clampHighCompare, kDef.clampHighCompare);
}

inline bool isDefaultFusedChain(const graph::FusedChain& chain) {
  static const graph::FusedChain kDef{};
  if (chain.isFusedChainHead != kDef.isFusedChainHead ||
      chain.fusedChainHasClip != kDef.fusedChainHasClip ||
      chain.isFusedChainTail != kDef.isFusedChainTail ||
      chain.fusedChainLength != kDef.fusedChainLength ||
      !sameDoubleBits(chain.fusedChainClipMin, kDef.fusedChainClipMin) ||
      !sameDoubleBits(chain.fusedChainClipMax, kDef.fusedChainClipMax)) {
    return false;
  }
  for (int m = 0; m < graph::MAX_FUSED_CHAIN; ++m) {
    if (chain.fusedChainOpCodes[m] != kDef.fusedChainOpCodes[m] ||
        chain.fusedChainSlots[m] != kDef.fusedChainSlots[m] ||
        chain.fusedChainSecondaryInputSources[m] != kDef.fusedChainSecondaryInputSources[m] ||
        chain.fusedChainSecondaryPolicy[m] != kDef.fusedChainSecondaryPolicy[m] ||
        !sameDoubleBits(chain.fusedChainSecondaryConstant[m], kDef.fusedChainSecondaryConstant[m])) {
      return false;
    }
  }
  return true;
}

inline bool deviceProfileTextEqual(const DeviceProfile& a, const DeviceProfile& b) {
  if (a.ordinal != b.ordinal ||
      a.fp16 != b.fp16 || a.bf16 != b.bf16 || a.fp8 != b.fp8 || a.fp64 != b.fp64 ||
      a.int64 != b.int64 || a.int8 != b.int8 || a.storage16 != b.storage16 ||
      a.storage8 != b.storage8 || a.int8Dot != b.int8Dot || a.subgroups != b.subgroups ||
      a.atomics != b.atomics || a.hostMemory != b.hostMemory ||
      a.mapExtentsFromShapeTable != b.mapExtentsFromShapeTable ||
      a.subgroupSize != b.subgroupSize || a.maxWorkgroupSize != b.maxWorkgroupSize ||
      a.maxGroupCountX != b.maxGroupCountX || a.sharedMemoryBytes != b.sharedMemoryBytes ||
      a.fusedWorkingSetBytes != b.fusedWorkingSetBytes || a.registerFileBytes != b.registerFileBytes ||
      a.maxScanTileWidth != b.maxScanTileWidth ||
      a.floatEnvironment.arithmeticPreservesSubnormals != b.floatEnvironment.arithmeticPreservesSubnormals ||
      a.floatEnvironment.comparisonsPreserveSubnormals != b.floatEnvironment.comparisonsPreserveSubnormals ||
      a.floatEnvironment.conversionsPreserveSubnormals != b.floatEnvironment.conversionsPreserveSubnormals ||
      a.floatEnvironment.halfConversionsPreserveSubnormals != b.floatEnvironment.halfConversionsPreserveSubnormals ||
      a.floatEnvironment.bfloat16ConversionsPreserveSubnormals != b.floatEnvironment.bfloat16ConversionsPreserveSubnormals ||
      a.floatEnvironment.preservesSignedZero != b.floatEnvironment.preservesSignedZero ||
      a.floatEnvironment.preservesInfNan != b.floatEnvironment.preservesInfNan ||
      a.engine != b.engine || a.deviceId != b.deviceId || a.acceleratorName != b.acceleratorName ||
      a.storageTypes != b.storageTypes || a.computeTypes != b.computeTypes ||
      a.matrixUnitTypes != b.matrixUnitTypes || a.atomicTypes != b.atomicTypes ||
      a.quantizedFormats != b.quantizedFormats || a.apis.size() != b.apis.size()) {
    return false;
  }
  for (size_t i = 0; i < a.apis.size(); ++i) {
    if (a.apis[i].revision != b.apis[i].revision || a.apis[i].name != b.apis[i].name) return false;
  }
  return true;
}
inline char* appendIntBuf(char* dst, long long value) noexcept {
  static constexpr char kDigits100[201] =
      "0001020304050607080910111213141516171819"
      "2021222324252627282930313233343536373839"
      "4041424344454647484950515253545556575859"
      "6061626364656667686970717273747576777879"
      "8081828384858687888990919293949596979899";
  if (static_cast<unsigned long long>(value) < 10ULL) {
    *dst++ = static_cast<char>('0' + value);
    *dst++ = ' ';
    return dst;
  }
  if (static_cast<unsigned long long>(value) < 100ULL) {
    const size_t idx = static_cast<size_t>(value) * 2u;
    dst[0] = kDigits100[idx];
    dst[1] = kDigits100[idx + 1u];
    dst[2] = ' ';
    return dst + 3;
  }
  uint64_t mag = 0;
  if (value < 0) {
    *dst++ = '-';
    mag = static_cast<uint64_t>(-(value + 1)) + 1ULL;
  } else {
    mag = static_cast<uint64_t>(value);
  }
  char tmp[20];
  char* p = tmp + sizeof(tmp);
  while (mag >= 100ULL) {
    const uint64_t q = mag / 100ULL;
    const size_t r = static_cast<size_t>(mag - q * 100ULL) * 2u;
    mag = q;
    *--p = kDigits100[r + 1u];
    *--p = kDigits100[r];
  }
  if (mag >= 10ULL) {
    const size_t r = static_cast<size_t>(mag) * 2u;
    *--p = kDigits100[r + 1u];
    *--p = kDigits100[r];
  } else {
    *--p = static_cast<char>('0' + mag);
  }
  const size_t digits = static_cast<size_t>((tmp + sizeof(tmp)) - p);
  std::memcpy(dst, p, digits);
  dst += digits;
  *dst++ = ' ';
  return dst;
}

inline char* appendRealBuf(char* dst, double value) noexcept {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  for (int i = 0; i < 16; ++i) {
    *dst++ = kHexDigits[(bits >> ((15 - i) * 4)) & 0xF];
  }
  *dst++ = ' ';
  return dst;
}
}  // namespace

// ── ValueTextWriter ─────────────────────────────────────────────────────────

void ValueTextWriter::integer(long long value) {
  if (_out.empty() && _out.capacity() < 256u) _out.reserve(256u);
  if (static_cast<unsigned long long>(value) < 10ULL) {
    _out.push_back(static_cast<char>('0' + value));
    _out.push_back(' ');
    return;
  }
  if (static_cast<unsigned long long>(value) < 100ULL) {
    static constexpr char kDigits100[201] =
        "0001020304050607080910111213141516171819"
        "2021222324252627282930313233343536373839"
        "4041424344454647484950515253545556575859"
        "6061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";
    const size_t idx = static_cast<size_t>(value) * 2u;
    _out.push_back(kDigits100[idx]);
    _out.push_back(kDigits100[idx + 1u]);
    _out.push_back(' ');
    return;
  }
  char buf[24];
  char* end = appendIntBuf(buf, value);
  _out.append(buf, static_cast<size_t>(end - buf));
}

void ValueTextWriter::real(double value) {
  if (_out.empty() && _out.capacity() < 256u) _out.reserve(256u);
  char buf[17];
  char* end = appendRealBuf(buf, value);
  _out.append(buf, static_cast<size_t>(end - buf));
}

void ValueTextWriter::text(const std::string& value) {
  if (_out.empty() && _out.capacity() < 256u) _out.reserve(256u);
  const size_t n = value.size();
  const size_t total = n * 2 + 2;
  if (total <= 256u) {
    char buf[256];
    char* dst = buf;
    *dst++ = 's';
    const unsigned char* src = reinterpret_cast<const unsigned char*>(value.data());
    for (size_t i = 0; i < n; ++i) {
      const unsigned char c = src[i];
      *dst++ = kHexDigits[c >> 4];
      *dst++ = kHexDigits[c & 0xF];
    }
    *dst++ = ' ';
    _out.append(buf, total);
    return;
  }
  _out.reserve(_out.size() + total);
  _out.push_back('s');
  const unsigned char* src = reinterpret_cast<const unsigned char*>(value.data());
  size_t pos = 0;
  char buf[256];
  while (pos < n) {
    const size_t chunk = std::min<size_t>(n - pos, 128u);
    char* dst = buf;
    for (size_t i = 0; i < chunk; ++i) {
      const unsigned char c = src[pos + i];
      *dst++ = kHexDigits[c >> 4];
      *dst++ = kHexDigits[c & 0xF];
    }
    _out.append(buf, chunk * 2);
    pos += chunk;
  }
  _out.push_back(' ');
}

void ValueTextWriter::types(const std::vector<DataType>& values) {
  if (_out.empty() && _out.capacity() < 256u) _out.reserve(256u);
  char buf[256];
  char* p = appendIntBuf(buf, static_cast<long long>(values.size()));
  for (DataType type : values) {
    if (static_cast<size_t>(p - buf) > sizeof(buf) - 24u) {
      _out.append(buf, static_cast<size_t>(p - buf));
      p = buf;
    }
    p = appendIntBuf(p, static_cast<long long>(type));
  }
  _out.append(buf, static_cast<size_t>(p - buf));
}

void ValueTextWriter::operand(const SlotOperand& operand) {
  if (_out.empty() && _out.capacity() < 256u) _out.reserve(256u);
  // Batch all fixed scalar/shape/stride fields into one stack buffer append
  // (eliminates ~20 out-of-line basic_string::append calls per operand).
  char buf[512];
  char* p = buf;
  auto flushIfNeeded = [&](size_t need) {
    if (static_cast<size_t>(p - buf) + need > sizeof(buf)) {
      _out.append(buf, static_cast<size_t>(p - buf));
      p = buf;
    }
  };
  p = appendIntBuf(p, static_cast<long long>(operand.role));
  p = appendIntBuf(p, static_cast<long long>(operand.type));
  // A storage view's real array dtype; type is then the equal-width integer view (SlotOperand::liveType).
  p = appendIntBuf(p, static_cast<long long>(operand.liveType));
  p = appendIntBuf(p, static_cast<long long>(operand.shape.size()));
  for (LongType extent : operand.shape) {
    flushIfNeeded(24u);
    p = appendIntBuf(p, extent);
  }
  flushIfNeeded(24u);
  p = appendIntBuf(p, static_cast<long long>(operand.strides.size()));
  for (LongType stride : operand.strides) {
    flushIfNeeded(24u);
    p = appendIntBuf(p, stride);
  }
  flushIfNeeded(136u);
  p = appendIntBuf(p, static_cast<long long>(operand.order));
  p = appendIntBuf(p, static_cast<long long>(operand.quantFormat));
  *p++ = operand.flaggedEmpty ? '1' : '0';
  *p++ = ' ';
  *p++ = operand.valuesKnown ? '1' : '0';
  *p++ = ' ';
  *p++ = operand.valuesKeyed ? '1' : '0';
  *p++ = ' ';
  *p++ = operand.valuesPending ? '1' : '0';
  *p++ = ' ';
  *p++ = operand.keyedRangeKnown ? '1' : '0';
  *p++ = ' ';
  p = appendRealBuf(p, operand.keyedMin);
  p = appendRealBuf(p, operand.keyedMax);
  p = appendIntBuf(p, static_cast<long long>(operand.values.size()));
  for (double value : operand.values) {
    flushIfNeeded(17u);
    p = appendRealBuf(p, value);
  }
  // The plan wiring identity (SlotOperand::id): >= 0 a producing slot's flat output index, < 0 external input
  // -(id + 1), SlotOperand::kUnwiredOperand when none.
  flushIfNeeded(24u);
  p = appendIntBuf(p, static_cast<long long>(operand.id));
  _out.append(buf, static_cast<size_t>(p - buf));
}

void ValueTextWriter::operands(const std::vector<SlotOperand>& operands) {
  integer(static_cast<long long>(operands.size()));
  for (const SlotOperand& one : operands) operand(one);
}

void ValueTextWriter::flags(const graph::SlotFlags& flags) {
  char buf[224];
  char* p = buf;
  *p++ = flags.outputShapeDependsOnInputValues ? '1' : '0';
  *p++ = ' ';
  *p++ = flags.needsIntLongSync ? '1' : '0';
  *p++ = ' ';
  *p++ = flags.isCustomOp ? '1' : '0';
  *p++ = ' ';
  *p++ = flags.inPlaceFused ? '1' : '0';
  *p++ = ' ';
  *p++ = flags.isDynamicShape ? '1' : '0';
  *p++ = ' ';
  p = appendIntBuf(p, flags.inPlaceFusedInputIdx);
  p = appendIntBuf(p, flags.priorOutputInputs);
  p = appendIntBuf(p, flags.ltEpilogueType);
  p = appendIntBuf(p, flags.ltEpilogueBiasSourceIdx);
  p = appendIntBuf(p, flags.structuralIArgCount);
  // The chain's full epilogue (EpiloguePlanRecord), every field.
  p = appendIntBuf(p, flags.ltEpilogueResidualSourceIdx);
  p = appendIntBuf(p, flags.ltEpilogueMember);
  _out.append(buf, static_cast<size_t>(p - buf));
  const EpiloguePlanRecord& e = flags.ltEpilogue;
  if (isDefaultEpilogue(e)) {
    static const std::string kDefaultEpilogueText = []() {
      ValueTextWriter w;
      const EpiloguePlanRecord def{};
      for (long long value : {static_cast<long long>(def.producer), static_cast<long long>(def.bias),
                              static_cast<long long>(def.activation), static_cast<long long>(def.residual),
                              static_cast<long long>(def.clampNan), static_cast<long long>(def.hasBetaTerm),
                              static_cast<long long>(def.numerics), static_cast<long long>(def.activationNumerics),
                              static_cast<long long>(def.residualNumerics), static_cast<long long>(def.pickHazards),
                              static_cast<long long>(def.pickNanWinner), static_cast<long long>(def.pickTieWinner)})
        w.integer(value);
      for (double value : {def.alpha, def.betaTerm, def.activationScale, def.activationAlpha, def.clampLow,
                           def.clampHigh, def.clampLowCompare, def.clampHighCompare})
        w.real(value);
      std::string out = w.str();
      out.push_back(' ');
      return out;
    }();
    _out.append(kDefaultEpilogueText);
  } else {
    for (long long value : {static_cast<long long>(e.producer), static_cast<long long>(e.bias),
                            static_cast<long long>(e.activation), static_cast<long long>(e.residual),
                            static_cast<long long>(e.clampNan), static_cast<long long>(e.hasBetaTerm),
                            static_cast<long long>(e.numerics), static_cast<long long>(e.activationNumerics),
                            static_cast<long long>(e.residualNumerics), static_cast<long long>(e.pickHazards),
                            static_cast<long long>(e.pickNanWinner), static_cast<long long>(e.pickTieWinner)})
      integer(value);
    for (double value : {e.alpha, e.betaTerm, e.activationScale, e.activationAlpha, e.clampLow, e.clampHigh,
                         e.clampLowCompare, e.clampHighCompare})
      real(value);
  }
  integer(e.activationPending);
  integer(e.activationPendingSlot);
  integer(e.residualPendingSlot);
  integer(e.residualPendingOperand);
}

// Every member entry, not just the chain's length: the descriptor round-trips exactly.
void ValueTextWriter::fusedChain(const graph::FusedChain& chain) {
  if (isDefaultFusedChain(chain)) {
    static const std::string kDefaultFusedChainText = []() {
      ValueTextWriter w;
      const graph::FusedChain def{};
      for (bool value : {def.isFusedChainHead, def.fusedChainHasClip, def.isFusedChainTail}) w.flag(value);
      w.integer(def.fusedChainLength);
      for (int member = 0; member < graph::MAX_FUSED_CHAIN; ++member) {
        w.integer(def.fusedChainOpCodes[member]);
        w.integer(def.fusedChainSlots[member]);
        w.integer(def.fusedChainSecondaryInputSources[member]);
        w.integer(def.fusedChainSecondaryPolicy[member]);
        w.real(def.fusedChainSecondaryConstant[member]);
      }
      w.real(def.fusedChainClipMin);
      w.real(def.fusedChainClipMax);
      std::string out = w.str();
      out.push_back(' ');
      return out;
    }();
    _out.append(kDefaultFusedChainText);
    return;
  }
  for (bool value : {chain.isFusedChainHead, chain.fusedChainHasClip, chain.isFusedChainTail}) flag(value);
  integer(chain.fusedChainLength);
  for (int member = 0; member < graph::MAX_FUSED_CHAIN; ++member) {
    integer(chain.fusedChainOpCodes[member]);
    integer(chain.fusedChainSlots[member]);
    integer(chain.fusedChainSecondaryInputSources[member]);
    integer(chain.fusedChainSecondaryPolicy[member]);
    real(chain.fusedChainSecondaryConstant[member]);
  }
  real(chain.fusedChainClipMin);
  real(chain.fusedChainClipMax);
}

void ValueTextWriter::device(const DeviceProfile& device) {
  struct CachedDeviceText {
    bool valid = false;
    DeviceProfile profile;
    std::string encoded;
  };
  struct DeviceTextCacheTls {
    CachedDeviceText cache[4];
    size_t nextSlot = 0;
    size_t lastHit = 0;
  };
  thread_local DeviceTextCacheTls tls;
  if (tls.cache[tls.lastHit].valid && deviceProfileTextEqual(tls.cache[tls.lastHit].profile, device)) {
    _out.append(tls.cache[tls.lastHit].encoded);
    return;
  }
  for (size_t i = 0; i < 4; ++i) {
    if (i == tls.lastHit) continue;
    if (tls.cache[i].valid && deviceProfileTextEqual(tls.cache[i].profile, device)) {
      tls.lastHit = i;
      _out.append(tls.cache[i].encoded);
      return;
    }
  }
  const size_t startPos = _out.size();
  text(device.engine);
  text(device.deviceId);
  text(device.acceleratorName);
  integer(device.ordinal);
  types(device.storageTypes);
  types(device.computeTypes);
  for (bool capability : {device.fp16, device.bf16, device.fp8, device.fp64, device.int64, device.int8,
                          device.storage16, device.storage8, device.int8Dot, device.subgroups, device.atomics,
                          device.hostMemory, device.mapExtentsFromShapeTable})
    flag(capability);
  const auto& floating = device.floatEnvironment;
  for (bool property : {floating.arithmeticPreservesSubnormals, floating.comparisonsPreserveSubnormals,
                        floating.conversionsPreserveSubnormals, floating.halfConversionsPreserveSubnormals,
                        floating.bfloat16ConversionsPreserveSubnormals, floating.preservesSignedZero,
                        floating.preservesInfNan})
    flag(property);
  integer(device.subgroupSize);
  integer(device.maxWorkgroupSize);
  integer(device.maxGroupCountX);
  integer(device.sharedMemoryBytes);
  integer(device.fusedWorkingSetBytes);
  integer(device.registerFileBytes);
  integer(device.maxScanTileWidth);
  types(device.matrixUnitTypes);
  types(device.atomicTypes);
  integer(static_cast<long long>(device.quantizedFormats.size()));
  for (QuantFormat format : device.quantizedFormats) integer(static_cast<long long>(format));
  integer(static_cast<long long>(device.apis.size()));
  for (const auto& api : device.apis) {
    text(api.name);
    integer(api.revision);
  }
  const size_t slotIdx = tls.nextSlot & 3u;
  ++tls.nextSlot;
  CachedDeviceText& dst = tls.cache[slotIdx];
  dst.profile = device;
  dst.encoded.assign(_out.data() + startPos, _out.size() - startPos);
  dst.valid = true;
  tls.lastHit = slotIdx;
}

void ValueTextWriter::slot(const SlotDescriptor& slot) {
  if (_out.capacity() < _out.size() + 2048u) _out.reserve(_out.size() + 2048u);
  {
    char hdr[80];
    char* p = appendIntBuf(hdr, slot.opHash);
    p = appendIntBuf(p, slot.legacyFamily);
    p = appendIntBuf(p, slot.legacyOpNum);
    _out.append(hdr, static_cast<size_t>(p - hdr));
  }
  text(slot.opName);
  // A caller-resolved row has no (opHash, legacy) identity to re-derive it from, so the text names it;
  // resolvedRowByName restores the pointer.
  if (slot.resolvedRow != nullptr) {
    text(slot.resolvedRow->name);
  } else {
    _out.append("s ", 2u);
  }
  operands(slot.inputs);
  operands(slot.outputs);
  {
    char buf[256];
    char* p = buf;
    auto flushIfNeeded = [&](size_t need) {
      if (static_cast<size_t>(p - buf) + need > sizeof(buf)) {
        _out.append(buf, static_cast<size_t>(p - buf));
        p = buf;
      }
    };
    p = appendIntBuf(p, static_cast<long long>(slot.optionalOutputs.size()));
    for (uint8_t value : slot.optionalOutputs) {
      flushIfNeeded(8u);
      p = appendIntBuf(p, value);
    }
    flushIfNeeded(24u);
    p = appendIntBuf(p, static_cast<long long>(slot.sameInputViews.size()));
    for (const auto& views : slot.sameInputViews) {
      flushIfNeeded(48u);
      p = appendIntBuf(p, views.first);
      p = appendIntBuf(p, views.second);
    }
    flushIfNeeded(24u);
    p = appendIntBuf(p, static_cast<long long>(slot.iArgs.size()));
    for (LongType value : slot.iArgs) {
      flushIfNeeded(24u);
      p = appendIntBuf(p, value);
    }
    flushIfNeeded(24u);
    p = appendIntBuf(p, static_cast<long long>(slot.tArgs.size()));
    for (double value : slot.tArgs) {
      flushIfNeeded(17u);
      p = appendRealBuf(p, value);
    }
    flushIfNeeded(24u);
    p = appendIntBuf(p, static_cast<long long>(slot.bArgs.size()));
    for (uint8_t value : slot.bArgs) {
      flushIfNeeded(8u);
      p = appendIntBuf(p, value);
    }
    _out.append(buf, static_cast<size_t>(p - buf));
  }
  types(slot.dArgs);
  integer(static_cast<long long>(slot.sArgs.size()));
  for (const std::string& value : slot.sArgs) text(value);
  flags(slot.flags);
  fusedChain(slot.fusedChain);
  integer(static_cast<long long>(slot.opTraits));
  device(slot.device);
  if (!slot.rejection.empty()) {
    text(slot.rejection);
  } else {
    _out.append("s ", 2u);
  }
}

std::string ValueTextWriter::str() const {
  if (!_out.empty() && _out.back() == ' ') return _out.substr(0, _out.size() - 1);
  return _out;
}

// ── ValueTextReader ─────────────────────────────────────────────────────────

int ValueTextReader::hexDigit(char c) {
  return static_cast<int>(kHexDecodeLut[static_cast<unsigned char>(c)]);
}

std::string ValueTextReader::token() {
  if (failed()) return {};
  if (_at >= _text.size()) {
    fail("ends early at byte " + std::to_string(_at));
    return {};
  }
  const char* tokPtr = nullptr;
  size_t tokLen = 0;
  advanceTokenSpan(_text, _at, tokPtr, tokLen);
  return std::string(tokPtr, tokLen);
}

long long ValueTextReader::integer() {
  if (failed()) return 0;
  if (_at >= _text.size()) {
    fail("ends early at byte " + std::to_string(_at));
    return 0;
  }
  const char* tokPtr = nullptr;
  size_t tokLen = 0;
  advanceTokenSpan(_text, _at, tokPtr, tokLen);
  if (tokLen == 1) {
    const unsigned d = static_cast<unsigned>(static_cast<unsigned char>(tokPtr[0])) - '0';
    if (d <= 9u) return static_cast<long long>(d);
  } else if (tokLen > 1) {
    const bool neg = (tokPtr[0] == '-');
    size_t i = neg ? 1u : 0u;
    const size_t digits = tokLen - i;
    if (digits > 0u && digits <= 18u) {
      uint64_t acc = 0;
      bool ok = true;
      for (; i < tokLen; ++i) {
        const unsigned d = static_cast<unsigned>(static_cast<unsigned char>(tokPtr[i])) - '0';
        if (d > 9u) {
          ok = false;
          break;
        }
        acc = acc * 10ULL + static_cast<uint64_t>(d);
      }
      if (ok) {
        return neg ? -static_cast<long long>(acc) : static_cast<long long>(acc);
      }
    }
  }
  std::string value(tokPtr, tokLen);
  char* end = nullptr;
  const long long parsed = std::strtoll(value.c_str(), &end, 10);
  if (value.empty() || end == nullptr || *end != '\0') fail("token '" + value + "' is not an integer");
  return parsed;
}

size_t ValueTextReader::count() {
  const long long value = integer();
  if (!failed() && (value < 0 || static_cast<unsigned long long>(value) > _text.size()))
    fail("count " + std::to_string(value) + " is out of range");
  return failed() ? 0 : static_cast<size_t>(value);
}

double ValueTextReader::real() {
  if (failed()) return 0.0;
  if (_at >= _text.size()) {
    fail("ends early at byte " + std::to_string(_at));
    return 0.0;
  }
  const char* tokPtr = nullptr;
  size_t tokLen = 0;
  advanceTokenSpan(_text, _at, tokPtr, tokLen);
  if (tokLen != 16) {
    fail("token '" + std::string(tokPtr, tokLen) + "' is not a 64-bit pattern");
    return 0.0;
  }
  uint64_t bits = 0;
  for (size_t i = 0; i < 16; ++i) {
    const int digit = static_cast<int>(kHexDecodeLut[static_cast<unsigned char>(tokPtr[i])]);
    if (digit < 0) {
      fail("token '" + std::string(tokPtr, tokLen) + "' is not hexadecimal");
      return 0.0;
    }
    bits = (bits << 4) | static_cast<uint64_t>(digit);
  }
  double result = 0.0;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

std::string ValueTextReader::text() {
  if (failed()) return {};
  if (_at >= _text.size()) {
    fail("ends early at byte " + std::to_string(_at));
    return {};
  }
  const char* tokPtr = nullptr;
  size_t tokLen = 0;
  advanceTokenSpan(_text, _at, tokPtr, tokLen);
  if (tokLen == 0 || tokPtr[0] != 's' || ((tokLen - 1u) & 1u) != 0u) {
    fail("token '" + std::string(tokPtr, tokLen) + "' is not an encoded string");
    return {};
  }
  const size_t outLen = (tokLen - 1u) >> 1u;
  std::string result(outLen, '\0');
  if (outLen == 0) return result;
  char* dst = &result[0];
  const char* src = tokPtr + 1;
  for (size_t i = 0; i < outLen; ++i) {
    const int high = static_cast<int>(kHexDecodeLut[static_cast<unsigned char>(src[i << 1])]);
    const int low = static_cast<int>(kHexDecodeLut[static_cast<unsigned char>(src[(i << 1) | 1u])]);
    if ((high | low) < 0) {
      fail("token '" + std::string(tokPtr, tokLen) + "' is not an encoded string");
      return {};
    }
    dst[i] = static_cast<char>((high << 4) | low);
  }
  return result;
}

std::vector<DataType> ValueTextReader::types() {
  std::vector<DataType> result(count());
  for (DataType& type : result) type = static_cast<DataType>(integer());
  return result;
}

SlotOperand ValueTextReader::operand() {
  SlotOperand result;
  result.role = static_cast<OperandRole>(integer());
  result.type = static_cast<DataType>(integer());
  result.liveType = static_cast<DataType>(integer());
  result.shape.resize(count());
  for (LongType& extent : result.shape) extent = static_cast<LongType>(integer());
  result.strides.resize(count());
  for (LongType& stride : result.strides) stride = static_cast<LongType>(integer());
  result.order = static_cast<char>(integer());
  result.quantFormat = static_cast<QuantFormat>(integer());
  result.flaggedEmpty = flag();
  result.valuesKnown = flag();
  result.valuesKeyed = flag();
  result.valuesPending = flag();
  result.keyedRangeKnown = flag();
  result.keyedMin = real();
  result.keyedMax = real();
  result.values.resize(count());
  for (double& value : result.values) value = real();
  result.id = static_cast<LongType>(integer());
  return result;
}

std::vector<SlotOperand> ValueTextReader::operands() {
  std::vector<SlotOperand> result(count());
  for (SlotOperand& one : result) one = operand();
  return result;
}

graph::SlotFlags ValueTextReader::flags() {
  graph::SlotFlags result;
  for (bool* value : {&result.outputShapeDependsOnInputValues, &result.needsIntLongSync, &result.isCustomOp,
                      &result.inPlaceFused, &result.isDynamicShape})
    *value = flag();
  result.inPlaceFusedInputIdx = static_cast<int>(integer());
  result.priorOutputInputs = static_cast<int>(integer());
  result.ltEpilogueType = static_cast<int>(integer());
  result.ltEpilogueBiasSourceIdx = static_cast<int>(integer());
  result.structuralIArgCount = static_cast<int>(integer());
  result.ltEpilogueResidualSourceIdx = static_cast<int>(integer());
  result.ltEpilogueMember = static_cast<int>(integer());
  EpiloguePlanRecord& e = result.ltEpilogue;
  e.producer = static_cast<uint8_t>(integer());
  e.bias = static_cast<uint8_t>(integer());
  e.activation = static_cast<uint8_t>(integer());
  e.residual = static_cast<uint8_t>(integer());
  e.clampNan = static_cast<uint8_t>(integer());
  e.hasBetaTerm = static_cast<uint8_t>(integer());
  e.numerics = static_cast<uint32_t>(integer());
  e.activationNumerics = static_cast<uint32_t>(integer());
  e.residualNumerics = static_cast<uint32_t>(integer());
  e.pickHazards = static_cast<uint32_t>(integer());
  e.pickNanWinner = static_cast<int32_t>(integer());
  e.pickTieWinner = static_cast<int32_t>(integer());
  e.alpha = real();
  e.betaTerm = real();
  e.activationScale = real();
  e.activationAlpha = real();
  e.clampLow = real();
  e.clampHigh = real();
  e.clampLowCompare = real();
  e.clampHighCompare = real();
  e.activationPending = static_cast<uint8_t>(integer());
  e.activationPendingSlot = static_cast<int32_t>(integer());
  e.residualPendingSlot = static_cast<int32_t>(integer());
  e.residualPendingOperand = static_cast<int32_t>(integer());
  return result;
}

graph::FusedChain ValueTextReader::fusedChain() {
  graph::FusedChain result;
  for (bool* value : {&result.isFusedChainHead, &result.fusedChainHasClip, &result.isFusedChainTail}) *value = flag();
  result.fusedChainLength = static_cast<int>(integer());
  for (int member = 0; member < graph::MAX_FUSED_CHAIN; ++member) {
    result.fusedChainOpCodes[member] = static_cast<int>(integer());
    result.fusedChainSlots[member] = static_cast<int>(integer());
    result.fusedChainSecondaryInputSources[member] = static_cast<int>(integer());
    result.fusedChainSecondaryPolicy[member] = static_cast<int8_t>(integer());
    result.fusedChainSecondaryConstant[member] = real();
  }
  result.fusedChainClipMin = real();
  result.fusedChainClipMax = real();
  return result;
}

DeviceProfile ValueTextReader::device() {
  DeviceProfile device;
  device.engine = text();
  device.deviceId = text();
  device.acceleratorName = text();
  device.ordinal = static_cast<int>(integer());
  device.storageTypes = types();
  device.computeTypes = types();
  for (bool* capability : {&device.fp16, &device.bf16, &device.fp8, &device.fp64, &device.int64, &device.int8,
                           &device.storage16, &device.storage8, &device.int8Dot, &device.subgroups, &device.atomics,
                           &device.hostMemory, &device.mapExtentsFromShapeTable})
    *capability = flag();
  auto& floating = device.floatEnvironment;
  for (bool* property : {&floating.arithmeticPreservesSubnormals, &floating.comparisonsPreserveSubnormals,
                         &floating.conversionsPreserveSubnormals, &floating.halfConversionsPreserveSubnormals,
                         &floating.bfloat16ConversionsPreserveSubnormals, &floating.preservesSignedZero,
                         &floating.preservesInfNan})
    *property = flag();
  device.subgroupSize = static_cast<int>(integer());
  device.maxWorkgroupSize = static_cast<int>(integer());
  device.maxGroupCountX = static_cast<LongType>(integer());
  device.sharedMemoryBytes = static_cast<LongType>(integer());
  device.fusedWorkingSetBytes = static_cast<LongType>(integer());
  device.registerFileBytes = static_cast<LongType>(integer());
  device.maxScanTileWidth = static_cast<LongType>(integer());
  device.matrixUnitTypes = types();
  device.atomicTypes = types();
  device.quantizedFormats.resize(count());
  for (QuantFormat& format : device.quantizedFormats) format = static_cast<QuantFormat>(integer());
  device.apis.resize(count());
  for (auto& api : device.apis) {
    api.name = text();
    api.revision = static_cast<int>(integer());
  }
  return device;
}

SlotDescriptor ValueTextReader::slot() {
  SlotDescriptor decoded;
  decoded.opHash = static_cast<LongType>(integer());
  decoded.legacyFamily = static_cast<int>(integer());
  decoded.legacyOpNum = static_cast<int>(integer());
  decoded.opName = text();
  const std::string resolvedRowName = text();
  if (!failed() && !resolvedRowName.empty()) {
    decoded.resolvedRow = resolvedRowByName(resolvedRowName);
    if (decoded.resolvedRow == nullptr)
      fail("names resolved row '" + resolvedRowName + "', which is neither transient nor registered");
  }
  decoded.inputs = operands();
  decoded.outputs = operands();
  decoded.optionalOutputs.resize(count());
  for (uint8_t& value : decoded.optionalOutputs) value = static_cast<uint8_t>(integer());
  const size_t viewPairs = count();
  for (size_t pair = 0; pair < viewPairs && !failed(); ++pair) {
    const long long first = integer(), second = integer();
    if (first < 0 || second <= first || static_cast<size_t>(second) >= decoded.inputs.size()) {
      fail("has an invalid input-view pair");
      break;
    }
    decoded.sameInputViews.emplace_back(static_cast<int>(first), static_cast<int>(second));
  }
  decoded.iArgs.resize(count());
  for (LongType& value : decoded.iArgs) value = static_cast<LongType>(integer());
  decoded.tArgs.resize(count());
  for (double& value : decoded.tArgs) value = real();
  decoded.bArgs.resize(count());
  for (uint8_t& value : decoded.bArgs) value = static_cast<uint8_t>(integer());
  decoded.dArgs = types();
  decoded.sArgs.resize(count());
  for (std::string& value : decoded.sArgs) value = text();
  decoded.flags = flags();
  decoded.fusedChain = fusedChain();
  decoded.opTraits = static_cast<uint64_t>(integer());
  decoded.device = device();
  decoded.rejection = text();
  return decoded;
}

}  // namespace kernelspec
}  // namespace sd
