/* SPDX-License-Identifier: Apache-2.0 */
#ifndef LIBND4J_GGML_BLOCK_DECODE_TEMPLATES_H
#define LIBND4J_GGML_BLOCK_DECODE_TEMPLATES_H

#include <system/common.h>
#include <cstdint>

namespace sd {
namespace kernelspec {
namespace ggml {
namespace tables {
#define GGML_COMMON_IMPL_CPP
#include <graph/kernelspec/GgmlCodebooks.h>
#undef GGML_COMMON_IMPL_CPP
#undef GGML_COMMON_IMPL
#undef GGML_TABLE_BEGIN
#undef GGML_TABLE_END
}
#if defined(__CUDACC__)
namespace device_tables {
#define GGML_COMMON_IMPL_CUDA
#include <graph/kernelspec/GgmlCodebooks.h>
#undef GGML_COMMON_IMPL_CUDA
#undef GGML_COMMON_IMPL
#undef GGML_TABLE_BEGIN
#undef GGML_TABLE_END
}
#endif

// Format numbers are the public ggml_dequantize iArgs, not ggml_type ordinals.
SD_HOST_DEVICE SD_INLINE int blockElements(int format) {
  return format <= 5 || format == 16 ? 32 : 256;
}
SD_HOST_DEVICE SD_INLINE int blockBytes(int format) {
  switch (format) {
    case 0: return 18; case 1: return 20; case 2: return 22; case 3: return 24;
    case 4: return 34; case 5: return 36; case 6: return 84; case 7: return 110;
    case 8: return 144; case 9: return 176; case 10: return 210; case 11: return 292;
    case 12: return 66; case 13: return 74; case 14: return 98; case 15: return 50;
    case 16: return 18; case 17: return 110; case 18: return 82; case 19: return 136;
    case 20: return 56; case 21: return 54; case 22: return 66;
    default: return -1;
  }
}

enum class Grid { IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ4_NL };
SD_HOST_DEVICE SD_INLINE int gridRows(Grid grid) {
  switch (grid) {
    case Grid::IQ2_XXS: case Grid::IQ3_XXS: return 256;
    case Grid::IQ2_XS: case Grid::IQ3_S: return 512;
    case Grid::IQ2_S: return 1024;
    case Grid::IQ1_S: return 2048;
    case Grid::IQ4_NL: return 16;
  }
  return 0;
}
SD_HOST_DEVICE SD_INLINE int gridWidth(Grid grid) {
  return grid == Grid::IQ4_NL ? 1 : (grid == Grid::IQ3_XXS || grid == Grid::IQ3_S ? 4 : 8);
}
SD_HOST_DEVICE SD_INLINE int gridByte(Grid grid, int row, int column) {
#if defined(__CUDA_ARCH__)
  using namespace device_tables;
#else
  using namespace tables;
#endif
  uint64_t word = 0;
  switch (grid) {
    case Grid::IQ2_XXS: word = iq2xxs_grid[row]; break;
    case Grid::IQ2_XS: word = iq2xs_grid[row]; break;
    case Grid::IQ2_S: word = iq2s_grid[row]; break;
    case Grid::IQ3_XXS: word = iq3xxs_grid[row]; break;
    case Grid::IQ3_S: word = iq3s_grid[row]; break;
    case Grid::IQ1_S: word = iq1s_grid[row]; break;
    case Grid::IQ4_NL: return kvalues_iq4nl[row];
  }
  const int byte = static_cast<int>((word >> (8 * column)) & 255);
  return grid == Grid::IQ1_S && byte >= 128 ? byte - 256 : byte;
}

// A scalar adapter and an emitter adapter instantiate this same block program.
// All positions below are relative to one complete, little-endian packed block.
// FP32 arithmetic has explicit rounding boundaries, matching ggml's reference
// dequantize_row_* expressions rather than contracting scale/min arithmetic.
struct Float {
  float value;
  SD_HOST_DEVICE Float(float x = 0) : value(x) {}
  SD_HOST_DEVICE operator float() const { return value; }
};
SD_HOST_DEVICE SD_INLINE Float operator+(Float x, Float y) {
#if defined(__CUDA_ARCH__)
  return Float(__fadd_rn(x.value, y.value));
#else
  volatile float z = x.value + y.value;
  return Float(z);
#endif
}
SD_HOST_DEVICE SD_INLINE Float operator-(Float x, Float y) {
#if defined(__CUDA_ARCH__)
  return Float(__fsub_rn(x.value, y.value));
#else
  volatile float z = x.value - y.value;
  return Float(z);
#endif
}
SD_HOST_DEVICE SD_INLINE Float operator*(Float x, Float y) {
#if defined(__CUDA_ARCH__)
  return Float(__fmul_rn(x.value, y.value));
#else
  volatile float z = x.value * y.value;
  return Float(z);
#endif
}
SD_HOST_DEVICE SD_INLINE Float operator+(Float x, float y) { return x + Float(y); }
SD_HOST_DEVICE SD_INLINE Float operator*(Float x, float y) { return x * Float(y); }

struct ScalarAccess {
  using Index = int64_t;
  using Real = Float;
  const uint8_t* bytes;
  int64_t stride = 1;
  SD_HOST_DEVICE SD_INLINE Index u8(Index at) const { return bytes[at * stride]; }
  SD_HOST_DEVICE SD_INLINE Index u16(Index at) const { return u8(at) | (u8(at + 1) << 8); }
  SD_HOST_DEVICE SD_INLINE Index u32(Index at) const { return u16(at) | (u16(at + 2) << 16); }
  SD_HOST_DEVICE SD_INLINE Index s8(Index at) const { const Index x = u8(at); return x < 128 ? x : x - 256; }
  SD_HOST_DEVICE SD_INLINE Float real(Index x) const { return Float(static_cast<float>(x)); }
  SD_HOST_DEVICE SD_INLINE Float f32(Index at) const {
    union { uint32_t u; float f; } bits;
    bits.u = static_cast<uint32_t>(u32(at));
    return Float(bits.f);
  }
  SD_HOST_DEVICE SD_INLINE Float halfBits(Index h) const {
    const uint32_t sign = (h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 31;
    const uint32_t mantissa = h & 1023;
    if (exponent == 0) {
      const float value = static_cast<float>(mantissa) * 0x1p-24f;
      return Float(sign ? -value : value);
    }
    union { uint32_t u; float f; } bits;
    bits.u = sign | ((exponent == 31 ? 255 : exponent + 112) << 23) | (mantissa << 13);
    return Float(bits.f);
  }
  SD_HOST_DEVICE SD_INLINE Float half(Index at) const { return halfBits(u16(at)); }
  template <typename T>
  SD_HOST_DEVICE SD_INLINE T pick(bool condition, T a, T b) const { return condition ? a : b; }
  SD_HOST_DEVICE SD_INLINE Index grid(Grid id, Index row, Index column) const {
    return gridByte(id, static_cast<int>(row), static_cast<int>(column));
  }
};

// One output element of a block. The adapter supplies byte loads, table reads,
// conversions and SELECT; the bit layout and equations live only here.
// Callers validate 0 <= format <= 22 and the complete packed extent first.
// Reference: ggml-org/ggml src/ggml-quants.c dequantize_row_<format>.
template <typename Access>
SD_HOST_DEVICE SD_INLINE typename Access::Real decode(Access& a, int format, typename Access::Index e) {
  using I = typename Access::Index;
  const I j = e % 32;
  const I group = e / 32;
  if (format <= 3) {
    const int affine = format == 1 || format == 3;
    const int high = format >= 2;
    const int qhOffset = affine ? 4 : 2;
    const int qsOffset = qhOffset + (high ? 4 : 0);
    I q = (a.u8(qsOffset + e % 16) >> (4 * (e / 16))) & 15;
    if (high) q = q | (((a.u32(qhOffset) >> e) & 1) << 4);
    if (!affine) q = q - (high ? 16 : 8);
    const auto value = a.half(0) * a.real(q);
    return affine ? value + a.half(2) : value;
  }
  if (format == 4 || format == 5) return a.half(0) * a.real(a.s8((format == 4 ? 2 : 4) + e));
  if (format == 6) {
    const I sc = a.u8(e / 16);
    const I q = (a.u8(16 + (e / 128) * 32 + e % 32) >> (2 * ((e % 128) / 32))) & 3;
    return (a.half(80) * a.real(sc & 15)) * a.real(q) - a.half(82) * a.real(sc >> 4);
  }
  if (format == 7) {
    const I s = e / 16;
    const I low = (a.u8(96 + s % 8) >> (4 * (s / 8))) & 15;
    const I high = (a.u8(104 + s % 4) >> (2 * (s / 4))) & 3;
    const I q = ((a.u8(32 + (e / 128) * 32 + e % 32) >> (2 * ((e % 128) / 32))) & 3) -
                a.pick((a.u8(e % 32) & (I(1) << (e / 32))) != 0, I(0), I(4));
    return (a.half(108) * a.real((low | (high << 4)) - 32)) * a.real(q);
  }
  if (format == 8 || format == 9) {
    const I s = group;
    const I lowScale = a.u8(4 + s % 4);
    const I lowMin = a.u8(8 + s % 4);
    const I packed = a.u8(12 + s % 4);
    const I scale = a.pick(s < 4, lowScale & 63, (packed & 15) | ((lowScale >> 6) << 4));
    const I min = a.pick(s < 4, lowMin & 63, (packed >> 4) | ((lowMin >> 6) << 4));
    I q = (a.u8((format == 8 ? 16 : 48) + (s / 2) * 32 + j) >> (4 * (s % 2))) & 15;
    if (format == 9) q = q | (((a.u8(16 + j) >> s) & 1) << 4);
    return (a.half(0) * a.real(scale)) * a.real(q) - a.half(2) * a.real(min);
  }
  if (format == 10) {
    const I quarter = (e % 128) / 32;
    const I ql = (a.u8((e / 128) * 64 + (quarter % 2) * 32 + j) >> (4 * (quarter / 2))) & 15;
    const I qh = (a.u8(128 + (e / 128) * 32 + j) >> (2 * quarter)) & 3;
    return (a.half(208) * a.real(a.s8(192 + e / 16))) * a.real((ql | (qh << 4)) - 32);
  }
  if (format == 11) return a.f32(0) * a.real(a.s8(4 + e));
  if (format == 16 || format == 19) {
    const I q = (a.u8((format == 16 ? 2 : 8) + group * 16 + j % 16) >> (4 * (j / 16))) & 15;
    auto d = a.half(0);
    if (format == 19) {
      const I scale = ((a.u8(4 + group / 2) >> (4 * (group % 2))) & 15) |
                      (((a.u16(2) >> (2 * group)) & 3) << 4);
      d = d * a.real(scale - 32);
    }
    return d * a.real(a.grid(Grid::IQ4_NL, q, I(0)));
  }
  if (format == 12 || format == 13 || format == 18) {
    const I l = j / 8;
    const I component = j % 8;
    I index, signs, scale;
    if (format == 12) {
      const I aux = a.u32(6 + group * 8);
      index = a.u8(2 + group * 8 + l);
      signs = (aux >> (7 * l)) & 127;
      scale = (aux >> 28) & 15;
    } else if (format == 13) {
      const I bits = a.u16(2 + group * 8 + 2 * l);
      index = bits & 511;
      signs = bits >> 9;
      scale = (a.u8(66 + group) >> (4 * (l / 2))) & 15;
    } else {
      index = a.u8(2 + group * 4 + l) | (((a.u8(66 + group) >> (2 * l)) & 3) << 8);
      signs = a.u8(34 + group * 4 + l);
      scale = (a.u8(74 + group) >> (4 * (l / 2))) & 15;
    }
    if (format != 18) {
      I parity = signs;
      parity = parity ^ (parity >> 4);
      parity = parity ^ (parity >> 2);
      parity = parity ^ (parity >> 1);
      signs = signs | ((parity & 1) << 7);
    }
    const auto d = (a.half(0) * (a.real(scale) + 0.5f)) * 0.25f;
    const Grid grid = format == 12 ? Grid::IQ2_XXS : (format == 13 ? Grid::IQ2_XS : Grid::IQ2_S);
    return (d * a.real(a.grid(grid, index, component))) * a.real(a.pick(((signs >> component) & 1) != 0, I(-1), I(1)));
  }
  if (format == 14 || format == 17) {
    const I l = j / 8;
    const I component = j % 8;
    I index = a.u8(2 + group * 8 + j / 4);
    I signs, scale;
    if (format == 14) {
      const I aux = a.u32(66 + group * 4);
      signs = (aux >> (7 * l)) & 127;
      I parity = signs;
      parity = parity ^ (parity >> 4);
      parity = parity ^ (parity >> 2);
      parity = parity ^ (parity >> 1);
      signs = signs | ((parity & 1) << 7);
      scale = (aux >> 28) & 15;
    } else {
      index = index | (((a.u8(66 + group) >> (j / 4)) & 1) << 8);
      signs = a.u8(74 + group * 4 + l);
      scale = (a.u8(106 + group / 2) >> (4 * (group % 2))) & 15;
    }
    const auto d = format == 14 ? (a.half(0) * (a.real(scale) + 0.5f)) * 0.5f :
                                 a.half(0) * a.real(1 + 2 * scale);
    return (d * a.real(a.grid(format == 14 ? Grid::IQ3_XXS : Grid::IQ3_S, index, component % 4))) *
           a.real(a.pick(((signs >> component) & 1) != 0, I(-1), I(1)));
  }
  if (format == 15 || format == 20) {
    const I l = j / 8;
    I index, scale, delta;
    auto d = a.half(0);
    if (format == 15) {
      const I high = a.u16(34 + 2 * group);
      index = a.u8(2 + group * 4 + l) | (((high >> (3 * l)) & 7) << 8);
      scale = (high >> 12) & 7;
      delta = (high >> 15) & 1;
    } else {
      const I h = a.u8(32 + group * 2 + l / 2);
      index = a.u8(group * 4 + l) | (((h >> (4 * (l % 2))) & 7) << 8);
      delta = (h >> (4 * (l % 2) + 3)) & 1;
      scale = (a.u16(48 + 2 * (group / 2)) >> (6 * (group % 2) + 3 * (l / 2))) & 7;
      const I bits = (a.u16(48) >> 12) | ((a.u16(50) >> 8) & 0xf0) |
                     ((a.u16(52) >> 4) & 0xf00) | (a.u16(54) & 0xf000);
      d = a.halfBits(bits);
    }
    const auto shifted = a.real(a.grid(Grid::IQ1_S, index, j % 8)) +
                         a.real(a.pick(delta != 0, I(-1), I(1))) * 0.125f;
    return (d * a.real(2 * scale + 1)) * shifted;
  }
  if (format == 21) {
    // 32-byte x 5 planes, then 16-byte x 5 planes, then 4-byte x 4 planes.
    const I plane = a.pick(e < 160, e / 32, a.pick(e < 240, (e - 160) / 16, (e - 240) / 4));
    const I at = a.pick(e < 160, e % 32, a.pick(e < 240, 32 + (e - 160) % 16, 48 + (e - 240) % 4));
    I power = I(1);
    for (int p = 0; p < 4; ++p) power = a.pick(plane > p, power * 3, power);
    const I q = (((a.u8(at) * power) & 255) * 3) >> 8;
    return a.real(q - 1) * a.half(52);
  }
  const I q = (a.u8((e / 128) * 32 + e % 32) >> (2 * ((e % 128) / 32))) & 3;
  return a.real(q - 1) * a.half(64);
}

}  // namespace ggml
}  // namespace kernelspec
}  // namespace sd
#endif
