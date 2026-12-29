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

#include <graph/webgpu/WebPlanFormat.h>

#include <cstring>

namespace sd {
namespace graph {

namespace {

void writeU8(std::vector<uint8_t>& out, uint8_t v) { out.push_back(v); }

void writeU32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void writeU64(std::vector<uint8_t>& out, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
  }
}

void writeI64(std::vector<uint8_t>& out, int64_t v) {
  writeU64(out, static_cast<uint64_t>(v));
}

void writeString(std::vector<uint8_t>& out, const std::string& s) {
  writeU32(out, static_cast<uint32_t>(s.size()));
  out.insert(out.end(), s.begin(), s.end());
}

void writeBytes(std::vector<uint8_t>& out, const std::vector<uint8_t>& b) {
  writeU32(out, static_cast<uint32_t>(b.size()));
  out.insert(out.end(), b.begin(), b.end());
}

class Reader {
 public:
  Reader(const uint8_t* data, size_t size) : data_(data), size_(size), pos_(0) {}

  bool readU8(uint8_t& out) {
    if (pos_ + 1 > size_) return false;
    out = data_[pos_++];
    return true;
  }

  bool readU32(uint32_t& out) {
    if (pos_ + 4 > size_) return false;
    out = static_cast<uint32_t>(data_[pos_]) |
          (static_cast<uint32_t>(data_[pos_ + 1]) << 8) |
          (static_cast<uint32_t>(data_[pos_ + 2]) << 16) |
          (static_cast<uint32_t>(data_[pos_ + 3]) << 24);
    pos_ += 4;
    return true;
  }

  bool readU64(uint64_t& out) {
    if (pos_ + 8 > size_) return false;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
      v |= static_cast<uint64_t>(data_[pos_ + i]) << (i * 8);
    }
    pos_ += 8;
    out = v;
    return true;
  }

  bool readI64(int64_t& out) {
    uint64_t v = 0;
    if (!readU64(v)) return false;
    out = static_cast<int64_t>(v);
    return true;
  }

  bool readString(std::string& out) {
    uint32_t len = 0;
    if (!readU32(len) || pos_ + len > size_) return false;
    out.assign(reinterpret_cast<const char*>(data_ + pos_), len);
    pos_ += len;
    return true;
  }

  bool readBytes(std::vector<uint8_t>& out) {
    uint32_t len = 0;
    if (!readU32(len) || pos_ + len > size_) return false;
    out.assign(data_ + pos_, data_ + pos_ + len);
    pos_ += len;
    return true;
  }

  bool readExact(uint8_t* dst, size_t len) {
    if (pos_ + len > size_) return false;
    std::memcpy(dst, data_ + pos_, len);
    pos_ += len;
    return true;
  }

 private:
  const uint8_t* data_;
  size_t size_;
  size_t pos_;
};

}  // namespace

std::vector<uint8_t> serializeWebPlan(const WebPlan& plan) {
  std::vector<uint8_t> out;
  out.reserve(1024);

  // Header
  out.insert(out.end(), kSdwpMagic, kSdwpMagic + 4);
  writeU32(out, kSdwpVersion);
  writeU32(out, plan.flags);
  writeU32(out, static_cast<uint32_t>(plan.buffers.size()));
  writeU32(out, static_cast<uint32_t>(plan.weights.size()));
  writeU32(out, static_cast<uint32_t>(plan.shaders.size()));
  writeU32(out, static_cast<uint32_t>(plan.steps.size()));

  // Buffers
  for (const WebBufferDesc& b : plan.buffers) {
    writeU32(out, b.id);
    writeU8(out, static_cast<uint8_t>(b.kind));
    writeU8(out, static_cast<uint8_t>(b.dtype));
    writeU32(out, b.colorId);
    writeU64(out, b.byteSize);
    writeString(out, b.name);
    writeU32(out, static_cast<uint32_t>(b.shape.size()));
    for (int64_t dim : b.shape) writeI64(out, dim);
  }

  // Weights
  for (const WebWeightDesc& w : plan.weights) {
    writeU32(out, w.targetBufferId);
    writeU64(out, w.targetOffset);
    writeU64(out, w.byteLength);
    writeU8(out, static_cast<uint8_t>(w.dtype));
    writeU8(out, static_cast<uint8_t>(w.storageKind));
    writeString(out, w.sdzEntryName);
    writeU64(out, w.sdzEntryOffset);
    writeBytes(out, w.inlineBytes);
    writeString(out, w.name);
  }

  // Shaders
  for (const WebShaderDesc& s : plan.shaders) {
    writeU32(out, s.id);
    writeU8(out, static_cast<uint8_t>(s.format));
    writeU32(out, s.workgroupSize[0]);
    writeU32(out, s.workgroupSize[1]);
    writeU32(out, s.workgroupSize[2]);
    writeString(out, s.entryPoint);
    writeString(out, s.artifactPath);
    writeU32(out, static_cast<uint32_t>(s.bindings.size()));
    for (const WebShaderBindingDesc& sb : s.bindings) {
      writeU32(out, sb.binding);
      writeU8(out, static_cast<uint8_t>(sb.kind));
    }
  }

  // Steps
  for (const WebStepDesc& st : plan.steps) {
    writeU8(out, static_cast<uint8_t>(st.kind));
    switch (st.kind) {
      case WebStepKind::GPU_DISPATCH:
        writeU32(out, st.shaderId);
        writeU32(out, st.workgroups[0]);
        writeU32(out, st.workgroups[1]);
        writeU32(out, st.workgroups[2]);
        writeU32(out, static_cast<uint32_t>(st.bindings.size()));
        for (const WebDispatchBinding& db : st.bindings) {
          writeU32(out, db.binding);
          writeU32(out, db.bufferId);
          writeU64(out, db.offset);
          writeU64(out, db.size);
        }
        writeU32(out, st.shapeTableBinding);
        writeU32(out, static_cast<uint32_t>(st.shapeWords.size()));
        for (uint32_t word : st.shapeWords) writeU32(out, word);
        break;
      case WebStepKind::COPY_BUFFER:
        writeU32(out, st.srcBufferId);
        writeU64(out, st.srcOffset);
        writeU32(out, st.dstBufferId);
        writeU64(out, st.dstOffset);
        writeU64(out, st.copyByteLength);
        break;
      case WebStepKind::WRITE_UNIFORM:
        writeU32(out, st.dstBufferId);
        writeU64(out, st.dstOffset);
        writeBytes(out, st.uniformBytes);
        break;
      case WebStepKind::WASM_KERNEL:
        writeString(out, st.wasmExportName);
        writeU32(out, static_cast<uint32_t>(st.wasmArgBuffers.size()));
        for (uint32_t bufId : st.wasmArgBuffers) writeU32(out, bufId);
        break;
    }
  }

  return out;
}

bool deserializeWebPlan(const uint8_t* data, size_t size, WebPlan& out, std::string* errorOut) {
  auto fail = [&](const char* msg) {
    if (errorOut) *errorOut = msg;
    return false;
  };
  if (data == nullptr || size < 28) return fail("SDWP buffer too small");

  Reader r(data, size);
  uint8_t magic[4] = {};
  if (!r.readExact(magic, 4) || std::memcmp(magic, kSdwpMagic, 4) != 0) {
    return fail("SDWP invalid magic");
  }
  uint32_t version = 0;
  uint32_t numBuffers = 0, numWeights = 0, numShaders = 0, numSteps = 0;
  if (!r.readU32(version) || version != kSdwpVersion) return fail("SDWP unsupported version");
  if (!r.readU32(out.flags) || !r.readU32(numBuffers) || !r.readU32(numWeights) ||
      !r.readU32(numShaders) || !r.readU32(numSteps)) {
    return fail("SDWP truncated header");
  }

  out.buffers.clear();
  out.buffers.reserve(numBuffers);
  for (uint32_t i = 0; i < numBuffers; ++i) {
    WebBufferDesc b;
    uint8_t kind = 0, dtype = 0;
    uint32_t rank = 0;
    if (!r.readU32(b.id) || !r.readU8(kind) || !r.readU8(dtype) || !r.readU32(b.colorId) ||
        !r.readU64(b.byteSize) || !r.readString(b.name) || !r.readU32(rank)) {
      return fail("SDWP truncated buffer entry");
    }
    b.kind = static_cast<WebBufferKind>(kind);
    b.dtype = static_cast<WebDType>(dtype);
    b.shape.resize(rank);
    for (uint32_t d = 0; d < rank; ++d) {
      if (!r.readI64(b.shape[d])) return fail("SDWP truncated buffer shape");
    }
    out.buffers.push_back(std::move(b));
  }

  out.weights.clear();
  out.weights.reserve(numWeights);
  for (uint32_t i = 0; i < numWeights; ++i) {
    WebWeightDesc w;
    uint8_t dtype = 0, storageKind = 0;
    if (!r.readU32(w.targetBufferId) || !r.readU64(w.targetOffset) || !r.readU64(w.byteLength) ||
        !r.readU8(dtype) || !r.readU8(storageKind) || !r.readString(w.sdzEntryName) ||
        !r.readU64(w.sdzEntryOffset) || !r.readBytes(w.inlineBytes) || !r.readString(w.name)) {
      return fail("SDWP truncated weight entry");
    }
    w.dtype = static_cast<WebDType>(dtype);
    w.storageKind = static_cast<WebWeightStorage>(storageKind);
    out.weights.push_back(std::move(w));
  }

  out.shaders.clear();
  out.shaders.reserve(numShaders);
  for (uint32_t i = 0; i < numShaders; ++i) {
    WebShaderDesc s;
    uint8_t format = 0;
    uint32_t numBindings = 0;
    if (!r.readU32(s.id) || !r.readU8(format) || !r.readU32(s.workgroupSize[0]) ||
        !r.readU32(s.workgroupSize[1]) || !r.readU32(s.workgroupSize[2]) ||
        !r.readString(s.entryPoint) || !r.readString(s.artifactPath) || !r.readU32(numBindings)) {
      return fail("SDWP truncated shader entry");
    }
    s.format = static_cast<WebShaderFormat>(format);
    s.bindings.reserve(numBindings);
    for (uint32_t b = 0; b < numBindings; ++b) {
      WebShaderBindingDesc sb;
      uint8_t kind = 0;
      if (!r.readU32(sb.binding) || !r.readU8(kind)) return fail("SDWP truncated shader binding");
      sb.kind = static_cast<WebShaderBindingKind>(kind);
      s.bindings.push_back(sb);
    }
    out.shaders.push_back(std::move(s));
  }

  out.steps.clear();
  out.steps.reserve(numSteps);
  for (uint32_t i = 0; i < numSteps; ++i) {
    WebStepDesc st;
    uint8_t kind = 0;
    if (!r.readU8(kind)) return fail("SDWP truncated step kind");
    st.kind = static_cast<WebStepKind>(kind);
    switch (st.kind) {
      case WebStepKind::GPU_DISPATCH: {
        uint32_t numBindings = 0, numWords = 0;
        if (!r.readU32(st.shaderId) || !r.readU32(st.workgroups[0]) ||
            !r.readU32(st.workgroups[1]) || !r.readU32(st.workgroups[2]) ||
            !r.readU32(numBindings)) {
          return fail("SDWP truncated GPU_DISPATCH step");
        }
        st.bindings.reserve(numBindings);
        for (uint32_t b = 0; b < numBindings; ++b) {
          WebDispatchBinding db;
          if (!r.readU32(db.binding) || !r.readU32(db.bufferId) || !r.readU64(db.offset) ||
              !r.readU64(db.size)) {
            return fail("SDWP truncated dispatch binding");
          }
          st.bindings.push_back(db);
        }
        if (!r.readU32(st.shapeTableBinding) || !r.readU32(numWords)) {
          return fail("SDWP truncated shape table");
        }
        st.shapeWords.resize(numWords);
        for (uint32_t w = 0; w < numWords; ++w) {
          if (!r.readU32(st.shapeWords[w])) return fail("SDWP truncated shape word");
        }
        break;
      }
      case WebStepKind::COPY_BUFFER:
        if (!r.readU32(st.srcBufferId) || !r.readU64(st.srcOffset) || !r.readU32(st.dstBufferId) ||
            !r.readU64(st.dstOffset) || !r.readU64(st.copyByteLength)) {
          return fail("SDWP truncated COPY_BUFFER step");
        }
        break;
      case WebStepKind::WRITE_UNIFORM:
        if (!r.readU32(st.dstBufferId) || !r.readU64(st.dstOffset) || !r.readBytes(st.uniformBytes)) {
          return fail("SDWP truncated WRITE_UNIFORM step");
        }
        break;
      case WebStepKind::WASM_KERNEL: {
        uint32_t numArgs = 0;
        if (!r.readString(st.wasmExportName) || !r.readU32(numArgs)) {
          return fail("SDWP truncated WASM_KERNEL step");
        }
        st.wasmArgBuffers.resize(numArgs);
        for (uint32_t a = 0; a < numArgs; ++a) {
          if (!r.readU32(st.wasmArgBuffers[a])) return fail("SDWP truncated WASM_KERNEL arg");
        }
        break;
      }
      default:
        return fail("SDWP unknown step kind");
    }
    out.steps.push_back(std::move(st));
  }

  return true;
}

}  // namespace graph
}  // namespace sd
