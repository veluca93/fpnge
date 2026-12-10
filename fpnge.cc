// Copyright 2021 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef FPNGE_SELF_INCLUDE

#include "fpnge.h"
#include <algorithm>
#include <array>
#include <assert.h>
#include <cstddef>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#define FORCE_INLINE_LAMBDA
#define FORCE_INLINE __forceinline
#define NOINLINE __declspec(noinline)
#define __SSE4_1__ 1
#define __PCLMUL__ 1
#else
#define FORCE_INLINE_LAMBDA __attribute__((always_inline))
#define FORCE_INLINE __attribute__((always_inline)) inline
#define NOINLINE __attribute__((noinline))
#endif

#if defined(__x86_64__) || defined(__amd64__) || defined(__LP64) ||            \
    defined(_M_X64) || defined(_M_AMD64) ||                                    \
    (defined(_WIN64) && !defined(_M_ARM64))
#define PLATFORM_AMD64 1
#endif

#if defined(__AVX2__) || defined(__SSE4_1__)
#include <immintrin.h>
#else
#error Requires SSE4.1 support minimum
#endif

#if (defined(__clang__) || defined(__GNUC__)) && !defined(_MSC_VER) &&         \
    defined(PLATFORM_AMD64) && defined(__SSE4_1__) && !defined(__AVX2__) &&    \
    !defined(FPNGE_DISABLE_DYNAMIC_DISPATCH)
#define FPNGE_ENABLE_DYNAMIC_DISPATCH 1
#else
#define FPNGE_ENABLE_DYNAMIC_DISPATCH 0
#endif

#if FPNGE_ENABLE_DYNAMIC_DISPATCH
#define FPNGE_SELF_INCLUDE

namespace {
namespace sse41 {
#define FPNGE_AVX2 0
#define FPNGE_AVX512 0
#include "fpnge.cc"
#undef FPNGE_AVX2
#undef FPNGE_AVX512
} // namespace sse41

#ifdef __clang__
#pragma clang attribute push(                                                  \
    __attribute__((target("avx,avx2,pclmul,bmi2"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#pragma GCC target("avx,avx2,pclmul,bmi2")
#endif
namespace avx2 {
#define FPNGE_AVX2 1
#define FPNGE_PCLMUL 1
#define FPNGE_AVX512 0
#include "fpnge.cc"
#undef FPNGE_AVX2
#undef FPNGE_PCLMUL
#undef FPNGE_AVX512
} // namespace avx2
#ifdef __clang__
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
} // namespace

using EncodeImplFn = size_t (*)(size_t, size_t, const void *, size_t, size_t,
                                size_t, void *, const struct FPNGEOptions *);

static NOINLINE EncodeImplFn SelectEncodeImpl() {
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("pclmul") &&
      __builtin_cpu_supports("bmi2")) {
    return &avx2::FPNGEEncodeImpl;
  }
  return &sse41::FPNGEEncodeImpl;
}

extern "C" size_t FPNGEEncode(size_t bytes_per_channel, size_t num_channels,
                              const void *data, size_t width, size_t row_stride,
                              size_t height, void *output,
                              const struct FPNGEOptions *options) {
  static const EncodeImplFn impl = SelectEncodeImpl();
  return impl(bytes_per_channel, num_channels, data, width, row_stride, height,
              output, options);
}

#undef FPNGE_SELF_INCLUDE
#else // !FPNGE_ENABLE_DYNAMIC_DISPATCH
#ifdef __AVX2__
#define FPNGE_AVX2 1
#else
#define FPNGE_AVX2 0
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) &&  \
    defined(__AVX2__)
#define FPNGE_AVX512 1
#else
#define FPNGE_AVX512 0
#endif
#endif // FPNGE_ENABLE_DYNAMIC_DISPATCH

#endif // !FPNGE_SELF_INCLUDE

#if defined(FPNGE_SELF_INCLUDE) || !FPNGE_ENABLE_DYNAMIC_DISPATCH

#if FPNGE_AVX512
#define MM(f) _mm512_##f
#define MMSI(f) _mm512_##f##_si512
#define SET1_EPI64(x) _mm512_set1_epi64(x)
#define MIVEC __m512i
#define BCAST128 _mm512_broadcast_i32x4
#if (defined(__clang__) && __clang_major__ >= 5 &&                             \
     (!defined(__APPLE__) || __clang_major__ >= 7)) ||                         \
    (defined(__GNUC__) && __GNUC__ >= 10) ||                                   \
    (defined(_MSC_VER) && _MSC_VER >= 1910)
#define ZEXT128(v) _mm512_zextsi128_si512(v)
#else
#define ZEXT128(v) _mm512_inserti32x4(_mm512_setzero_si512(), (v), 0)
#endif
#define INT2VEC(v) ZEXT128(_mm_cvtsi32_si128(v))
#define SIMD_WIDTH 64
#define SIMD_MASK 0xffffffffffffffffULL
#elif FPNGE_AVX2
#define MM(f) _mm256_##f
#define MMSI(f) _mm256_##f##_si256
#define SET1_EPI64(x) _mm256_set1_epi64x(x)
#define MIVEC __m256i
#define BCAST128 _mm256_broadcastsi128_si256
// workaround for compilers not supporting _mm256_zextsi128_si256
#if (defined(__clang__) && __clang_major__ >= 5 &&                             \
     (!defined(__APPLE__) || __clang_major__ >= 7)) ||                         \
    (defined(__GNUC__) && __GNUC__ >= 10) ||                                   \
    (defined(_MSC_VER) && _MSC_VER >= 1910)
#define ZEXT128(v) _mm256_zextsi128_si256(v)
#elif defined(__OPTIMIZE__)
// technically incorrect, but should work fine most of the time
#define ZEXT128(v) _mm256_castsi128_si256(v)
#else
// _mm256_insert_epi32 is unavailable on MSVC 19.0, so prefer the following
#define ZEXT128(v) _mm256_inserti128_si256(_mm256_setzero_si256(), (v), 0)
#endif
#define INT2VEC(v) ZEXT128(_mm_cvtsi32_si128(v))
#define SIMD_WIDTH 32
#define SIMD_MASK 0xffffffffU
#else
#define MM(f) _mm_##f
#define MMSI(f) _mm_##f##_si128
#define SET1_EPI64(x) _mm_set1_epi64x(x)
#define MIVEC __m128i
#define BCAST128(v) (v)
#define ZEXT128(v) (v)
#define INT2VEC _mm_cvtsi32_si128
#define SIMD_WIDTH 16
#define SIMD_MASK 0xffffU
#endif

namespace {

alignas(16) constexpr uint8_t kBitReverseNibbleLookup[16] = {
    0b0000, 0b1000, 0b0100, 0b1100, 0b0010, 0b1010, 0b0110, 0b1110,
    0b0001, 0b1001, 0b0101, 0b1101, 0b0011, 0b1011, 0b0111, 0b1111,
};

static constexpr uint8_t kLZ77NBits[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
                                           1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                                           4, 4, 4, 4, 5, 5, 5, 5, 0};

static constexpr uint16_t kLZ77Base[29] = {
    3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
    31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};

static uint16_t BitReverse(size_t nbits, uint16_t bits) {
  uint16_t rev16 = (kBitReverseNibbleLookup[bits & 0xF] << 12) |
                   (kBitReverseNibbleLookup[(bits >> 4) & 0xF] << 8) |
                   (kBitReverseNibbleLookup[(bits >> 8) & 0xF] << 4) |
                   (kBitReverseNibbleLookup[bits >> 12]);
  return rev16 >> (16 - nbits);
}

struct HuffmanTable {
  uint8_t nbits[286];
  uint16_t end_bits;

  alignas(16) uint8_t approx_nbits[16];

  alignas(16) uint8_t first16_nbits[16];
  alignas(16) uint8_t first16_bits[16];

  alignas(16) uint8_t last16_nbits_rev[16];
  alignas(16) uint8_t last16_bits_rev[16];
  alignas(16) uint8_t first16_saved_nbits[16];
  alignas(16) uint8_t last16_saved_nbits_rev[16];

  static constexpr uint8_t kMidNBits = 12;

  alignas(16) uint8_t mid_lowbits[16];
  uint8_t mid_nbits;

  uint32_t lz77_length_nbits[259] = {};
  uint32_t lz77_length_bits[259] = {};
  uint32_t lz77_length_sym[259] = {};

  uint32_t dist_nbits, dist_bits;

  // Computes nbits[i] for i <= n, subject to min_limit[i] <= nbits[i] <=
  // max_limit[i], so to minimize sum(nbits[i] * freqs[i]).
  static void ComputeCodeLengths(const uint64_t *freqs, size_t n,
                                 uint8_t *min_limit, uint8_t *max_limit,
                                 uint8_t *nbits) {
    size_t precision = 0;
    uint64_t freqsum = 0;
    for (size_t i = 0; i < n; i++) {
      assert(freqs[i] != 0);
      freqsum += freqs[i];
      if (min_limit[i] < 1)
        min_limit[i] = 1;
      assert(min_limit[i] <= max_limit[i]);
      precision = std::max<size_t>(max_limit[i], precision);
    }
    uint64_t infty = freqsum * precision;
    std::vector<uint64_t> dynp(((1U << precision) + 1) * (n + 1), infty);
    auto d = [&](size_t sym, size_t off) -> uint64_t & {
      return dynp[sym * ((1 << precision) + 1) + off];
    };
    d(0, 0) = 0;
    for (size_t sym = 0; sym < n; sym++) {
      for (size_t bits = min_limit[sym]; bits <= max_limit[sym]; bits++) {
        size_t off_delta = 1U << (precision - bits);
        for (size_t off = 0; off + off_delta <= (1U << precision); off++) {
          d(sym + 1, off + off_delta) = std::min(
              d(sym, off) + freqs[sym] * bits, d(sym + 1, off + off_delta));
        }
      }
    }

    size_t sym = n;
    size_t off = 1U << precision;

    while (sym-- > 0) {
      assert(off > 0);
      for (size_t bits = min_limit[sym]; bits <= max_limit[sym]; bits++) {
        size_t off_delta = 1U << (precision - bits);
        if (off_delta <= off &&
            d(sym + 1, off) == d(sym, off - off_delta) + freqs[sym] * bits) {
          off -= off_delta;
          nbits[sym] = bits;
          break;
        }
      }
    }
  }

  void ComputeNBits(const uint64_t *collected_data) {
    constexpr uint64_t kBaselineData[286] = {
        113, 54, 28, 18, 12, 9, 7, 6, 5, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 4, 5, 6, 7, 9,
        12,  18, 29, 54, 1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1,   1,  1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1,
    };

    uint64_t data[286];

    for (size_t i = 0; i < 286; i++) {
      data[i] = collected_data[i] + kBaselineData[i];
    }

    // Compute Huffman code length ensuring that all the "fake" symbols for [16,
    // 240) and [255, 285) have their maximum length.
    uint64_t collapsed_data[16 + 14 + 16 + 2] = {};
    uint8_t collapsed_min_limit[16 + 14 + 16 + 2] = {};
    uint8_t collapsed_max_limit[16 + 14 + 16 + 2];
    for (size_t i = 0; i < 48; i++) {
      collapsed_max_limit[i] = 8;
    }
    for (size_t i = 0; i < 16; i++) {
      collapsed_data[i] = data[i];
    }
    for (size_t i = 0; i < 14; i++) {
      collapsed_data[16 + i] = 1;
      collapsed_min_limit[16 + i] = 8;
    }
    for (size_t j = 0; j < 16; j++) {
      collapsed_data[16 + 14 + j] += data[240 + j];
    }
    collapsed_data[16 + 14 + 16] = 1;
    collapsed_min_limit[16 + 14 + 16] = 8;
    collapsed_data[16 + 14 + 16 + 1] = data[285];

    uint8_t collapsed_nbits[48] = {};
    ComputeCodeLengths(collapsed_data, 48, collapsed_min_limit,
                       collapsed_max_limit, collapsed_nbits);

    // Compute "extra" code lengths for symbols >= 256, except 285.
    uint8_t tail_nbits[29] = {};
    uint8_t tail_min_limit[29] = {};
    uint8_t tail_max_limit[29] = {};
    for (size_t i = 0; i < 29; i++) {
      tail_min_limit[i] = 4;
      tail_max_limit[i] = 7;
    }
    ComputeCodeLengths(data + 256, 29, tail_min_limit, tail_max_limit,
                       tail_nbits);

    for (size_t i = 0; i < 16; i++) {
      nbits[i] = collapsed_nbits[i];
    }
    for (size_t i = 0; i < 14; i++) {
      for (size_t j = 0; j < 16; j++) {
        nbits[(i + 1) * 16 + j] = collapsed_nbits[16 + i] + 4;
      }
    }
    for (size_t i = 0; i < 16; i++) {
      nbits[240 + i] = collapsed_nbits[30 + i];
    }
    for (size_t i = 0; i < 29; i++) {
      nbits[256 + i] = collapsed_nbits[46] + tail_nbits[i];
    }
    nbits[285] = collapsed_nbits[47];
  }

  void ComputeCanonicalCode(const uint8_t *nbits, uint16_t *bits) {
    uint8_t code_length_counts[16] = {};
    for (size_t i = 0; i < 286; i++) {
      code_length_counts[nbits[i]]++;
    }
    uint16_t next_code[16] = {};
    uint16_t code = 0;
    for (size_t i = 1; i < 16; i++) {
      code = (code + code_length_counts[i - 1]) << 1;
      next_code[i] = code;
    }
    for (size_t i = 0; i < 286; i++) {
      bits[i] = BitReverse(nbits[i], next_code[nbits[i]]++);
    }
  }

  void FillNBits() {
    for (size_t i = 0; i < 16; i++) {
      first16_nbits[i] = nbits[i];
      last16_nbits_rev[i] = nbits[255 - i];
      first16_saved_nbits[i] = kMidNBits - nbits[i];
      last16_saved_nbits_rev[i] = kMidNBits - nbits[255 - i];
    }
    mid_nbits = nbits[16];
    assert(mid_nbits == kMidNBits);
    for (size_t i = 16; i < 240; i++) {
      assert(nbits[i] == kMidNBits);
    }
    // Construct lz77 lookup tables.
    for (size_t i = 0; i < 29; i++) {
      for (size_t j = 0; j < (1U << kLZ77NBits[i]); j++) {
        lz77_length_nbits[kLZ77Base[i] + j] = nbits[257 + i] + kLZ77NBits[i];
        lz77_length_sym[kLZ77Base[i] + j] = 257 + i;
      }
    }

    dist_nbits = 1;

    approx_nbits[0] =
        nbits[0] - 1; // subtract 1 as a fudge for catering for RLE
    for (size_t i = 1; i < 15; i++) {
      approx_nbits[i] = (nbits[i] + nbits[256 - i] + 1) / 2;
    }
    approx_nbits[15] = mid_nbits;
  }

  void FillBits() {
    uint16_t bits[286];
    ComputeCanonicalCode(nbits, bits);
    for (size_t i = 0; i < 16; i++) {
      first16_bits[i] = bits[i];
      last16_bits_rev[i] = bits[255 - i];
    }
    mid_lowbits[0] = mid_lowbits[15] = 0;
    for (size_t i = 16; i < 240; i += 16) {
      mid_lowbits[i / 16] = bits[i] & ((1U << (mid_nbits - 4)) - 1);
    }
    for (size_t i = 16; i < 240; i++) {
      assert((uint32_t(mid_lowbits[i / 16]) |
              (kBitReverseNibbleLookup[i % 16] << (mid_nbits - 4))) == bits[i]);
    }
    end_bits = bits[256];
    // Construct lz77 lookup tables.
    for (size_t i = 0; i < 29; i++) {
      for (size_t j = 0; j < (1U << kLZ77NBits[i]); j++) {
        lz77_length_bits[kLZ77Base[i] + j] =
            bits[257 + i] | (j << nbits[257 + i]);
      }
    }

    dist_bits = 0;
  }

  HuffmanTable(const uint64_t *collected_data) {
    ComputeNBits(collected_data);
    FillNBits();
    FillBits();
  }

  // estimate for CollectSymbolCounts
  // only fills nbits; skips computing actual codes
  HuffmanTable() {
    // the following is similar to ComputeNBits(0, 0, 0 ...), but much faster
    constexpr uint8_t collapsed_nbits[] = {
        2,  3,  4,  5,  5,  6,  6,  6,  7,  7,  7,  7,  8,  8,  8,  8,
        8,  8,  8,  8,  8,  7,  7,  7,  7,  6,  6,  6,  5,  5,  4,  3,

        13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
        13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 12, 12, 12, 8};
    for (size_t i = 0; i < 16; i++) {
      nbits[i] = collapsed_nbits[i];
      nbits[240 + i] = collapsed_nbits[16 + i];
    }
    for (size_t i = 16; i < 240; i++) {
      nbits[i] = 12;
    }
    for (size_t i = 0; i < 30; i++) {
      nbits[256 + i] = collapsed_nbits[32 + i];
    }

    FillNBits();
  }
};

struct BitWriter {
  FORCE_INLINE void Write(uint32_t count, uint64_t bits) {
    buffer |= bits << bits_in_buffer;
    bits_in_buffer += count;
    memcpy(out, &buffer, 8);
    size_t bytes_in_buffer = bits_in_buffer >> 3;
    bits_in_buffer &= 7;
    buffer >>= bytes_in_buffer * 8;
    out += bytes_in_buffer;
  }

  void ZeroPadToByte() {
    if (bits_in_buffer != 0) {
      Write(8 - bits_in_buffer, 0);
    }
  }

  void WriteBytes(const char *data, size_t count) {
    if (count > 0) {
      memcpy(out, data, count);
      out += count;
    }
  }

  unsigned char *out;
  uint32_t bits_in_buffer = 0;
  uint64_t buffer = 0;
};

static void WriteHuffmanCode(const HuffmanTable &table,
                             BitWriter *__restrict writer) {
  constexpr uint8_t kCodeLengthNbits[] = {
      4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0,
  };
  constexpr uint8_t kCodeLengthOrder[] = {
      16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
  };
  writer->Write(5, 29); // all lit/len codes
  writer->Write(5, 0);  // distance code up to dist, included
  writer->Write(4, 15); // all code length codes
  for (size_t i = 0; i < 19; i++) {
    writer->Write(3, kCodeLengthNbits[kCodeLengthOrder[i]]);
  }

  for (size_t i = 0; i < 286; i++) {
    writer->Write(4, kBitReverseNibbleLookup[table.nbits[i]]);
  }
  writer->Write(4, 0b1000);
}

#if defined(FPNGE_PCLMUL) || defined(__PCLMUL__)
alignas(32) static const uint8_t pshufb_shf_table[] = {
    0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a,
    0x8b, 0x8c, 0x8d, 0x8e, 0x8f, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
    0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};

class Crc32 {
  __m128i x0, x1, x2, x3;

  static inline __m128i double_xor(__m128i a, __m128i b, __m128i c) {
#if FPNGE_AVX512 || defined(__AVX512VL__)
    return _mm_ternarylogic_epi32(a, b, c, 0x96);
#else
    return _mm_xor_si128(_mm_xor_si128(a, b), c);
#endif
  }
  static inline __m128i do_one_fold(__m128i src, __m128i data) {
    const auto k1k2 = _mm_set_epi32(1, 0x54442bd4, 1, 0xc6e41596);
    return double_xor(_mm_clmulepi64_si128(src, k1k2, 0x01),
                      _mm_clmulepi64_si128(src, k1k2, 0x10), data);
  }

public:
  Crc32() {
    x0 = _mm_cvtsi32_si128(0x9db42487);
    x1 = _mm_setzero_si128();
    x2 = _mm_setzero_si128();
    x3 = _mm_setzero_si128();
  }
  size_t update(const unsigned char *__restrict data, size_t len) {
    auto amount = len & ~63;
    for (size_t i = 0; i < amount; i += 64) {
      x0 = do_one_fold(x0, _mm_loadu_si128((__m128i *)(data + i)));
      x1 = do_one_fold(x1, _mm_loadu_si128((__m128i *)(data + i + 0x10)));
      x2 = do_one_fold(x2, _mm_loadu_si128((__m128i *)(data + i + 0x20)));
      x3 = do_one_fold(x3, _mm_loadu_si128((__m128i *)(data + i + 0x30)));
    }
    return amount;
  }
  uint32_t update_final(const unsigned char *__restrict data, size_t len) {
    if (len >= 64) {
      update(data, len);
      data += len & ~63;
      len &= 63;
    }

    if (len >= 48) {
      auto t3 = x3;
      x3 = do_one_fold(x2, _mm_loadu_si128((__m128i *)data + 2));
      x2 = do_one_fold(x1, _mm_loadu_si128((__m128i *)data + 1));
      x1 = do_one_fold(x0, _mm_loadu_si128((__m128i *)data));
      x0 = t3;
    } else if (len >= 32) {
      auto t2 = x2;
      auto t3 = x3;
      x3 = do_one_fold(x1, _mm_loadu_si128((__m128i *)data + 1));
      x2 = do_one_fold(x0, _mm_loadu_si128((__m128i *)data));
      x1 = t3;
      x0 = t2;
    } else if (len >= 16) {
      auto t3 = x3;
      x3 = do_one_fold(x0, _mm_loadu_si128((__m128i *)data));
      x0 = x1;
      x1 = x2;
      x2 = t3;
    }
    data += len & 48;
    len &= 15;

    if (len > 0) {
      auto xmm_shl = _mm_loadu_si128((__m128i *)(pshufb_shf_table + len));
      auto xmm_shr = _mm_xor_si128(xmm_shl, _mm_set1_epi8(-128));

      auto t0 = _mm_loadu_si128((__m128i *)data);
      auto t1 = _mm_shuffle_epi8(x0, xmm_shl);

      x0 = _mm_or_si128(_mm_shuffle_epi8(x0, xmm_shr),
                        _mm_shuffle_epi8(x1, xmm_shl));
      x1 = _mm_or_si128(_mm_shuffle_epi8(x1, xmm_shr),
                        _mm_shuffle_epi8(x2, xmm_shl));
      x2 = _mm_or_si128(_mm_shuffle_epi8(x2, xmm_shr),
                        _mm_shuffle_epi8(x3, xmm_shl));
      x3 = _mm_or_si128(_mm_shuffle_epi8(x3, xmm_shr),
                        _mm_shuffle_epi8(t0, xmm_shl));

      x3 = do_one_fold(t1, x3);
    }

    const auto k3k4 = _mm_set_epi32(1, 0x751997d0, 0, 0xccaa009e);
    const auto k5k4 = _mm_set_epi32(1, 0x63cd6124, 0, 0xccaa009e);
    const auto poly = _mm_set_epi32(1, 0xdb710640, 0, 0xf7011641);

    x0 = double_xor(x1, _mm_clmulepi64_si128(x0, k3k4, 0x10),
                    _mm_clmulepi64_si128(x0, k3k4, 0x01));
    x0 = double_xor(x2, _mm_clmulepi64_si128(x0, k3k4, 0x10),
                    _mm_clmulepi64_si128(x0, k3k4, 0x01));
    x0 = double_xor(x3, _mm_clmulepi64_si128(x0, k3k4, 0x10),
                    _mm_clmulepi64_si128(x0, k3k4, 0x01));

    x1 =
        _mm_xor_si128(_mm_clmulepi64_si128(x0, k5k4, 0), _mm_srli_si128(x0, 8));

    x0 = _mm_slli_si128(x1, 4);
    x0 = _mm_clmulepi64_si128(x0, k5k4, 0x10);
#if FPNGE_AVX512 || defined(__AVX512VL__)
    x0 = _mm_ternarylogic_epi32(x0, x1, _mm_set_epi32(0, -1, -1, 0), 0x28);
#else
    x1 = _mm_and_si128(x1, _mm_set_epi32(0, -1, -1, 0));
    x0 = _mm_xor_si128(x0, x1);
#endif

    x1 = _mm_clmulepi64_si128(x0, poly, 0);
    x1 = _mm_clmulepi64_si128(x1, poly, 0x10);
#if FPNGE_AVX512 || defined(__AVX512VL__)
    x1 = _mm_ternarylogic_epi32(x1, x0, x0, 0xC3); // NOT(XOR(x1, x0))
#else
    x0 = _mm_xor_si128(x0, _mm_set_epi32(0, -1, -1, 0));
    x1 = _mm_xor_si128(x1, x0);
#endif
    return _mm_extract_epi32(x1, 2);
  }
};
#else
// from https://joelfilho.com/blog/2020/compile_time_lookup_tables_in_cpp/
template <std::size_t Length, typename Generator, std::size_t... Indexes>
constexpr auto lut_impl(Generator &&f, std::index_sequence<Indexes...>) {
  using content_type = decltype(f(std::size_t{0}));
  return std::array<content_type, Length>{{f(Indexes)...}};
}
template <std::size_t Length, typename Generator>
constexpr auto lut(Generator &&f) {
  return lut_impl<Length>(std::forward<Generator>(f),
                          std::make_index_sequence<Length>{});
}

constexpr uint32_t crc32_slice8_gen(unsigned n) {
  uint32_t crc = n & 0xff;
  for (int i = n >> 8; i >= 0; i--) {
    for (int j = 0; j < 8; j++) {
      crc = (crc >> 1) ^
            ((crc & 1) * 0xEDB88320); // 0xEDB88320 = CRC32 polynomial
    }
  }
  return crc;
}
static constexpr auto kCrcSlice8LUT = lut<256 * 8>(crc32_slice8_gen);

class Crc32 {
  uint32_t state;

  // this is based off Fast CRC32 slice-by-8:
  // https://create.stephan-brumme.com/crc32/
  static inline uint32_t crc_process_iter(uint32_t crc, const void *current) {
    uint32_t one, two;
    memcpy(&one, current, sizeof(one));
    memcpy(&two, static_cast<const char *>(current) + sizeof(one), sizeof(two));
    one ^= crc;
    return kCrcSlice8LUT[(two >> 24) & 0xFF] ^
           kCrcSlice8LUT[0x100 + ((two >> 16) & 0xFF)] ^
           kCrcSlice8LUT[0x200 + ((two >> 8) & 0xFF)] ^
           kCrcSlice8LUT[0x300 + (two & 0xFF)] ^
           kCrcSlice8LUT[0x400 + ((one >> 24) & 0xFF)] ^
           kCrcSlice8LUT[0x500 + ((one >> 16) & 0xFF)] ^
           kCrcSlice8LUT[0x600 + ((one >> 8) & 0xFF)] ^
           kCrcSlice8LUT[0x700 + (one & 0xFF)];
  }

public:
  Crc32() : state(0xffffffff) {}
  size_t update(const unsigned char *__restrict data, size_t len) {
    auto amount = len & ~7;
    for (size_t i = 0; i < amount; i += 8) {
      state = crc_process_iter(state, data + i);
    }
    return amount;
  }
  uint32_t update_final(const unsigned char *__restrict data, size_t len) {
    auto i = update(data, len);
    for (; i < len; i++) {
      state = (state >> 8) ^ kCrcSlice8LUT[(state & 0xFF) ^ data[i]];
    }
    return ~state;
  }
};

#endif

constexpr unsigned kAdler32Mod = 65521;

static void UpdateAdler32(uint32_t &s1, uint32_t &s2, uint8_t byte) {
  s1 += byte;
  s2 += s1;
  s1 %= kAdler32Mod;
  s2 %= kAdler32Mod;
}

static uint32_t hadd(MIVEC v) {
#if FPNGE_AVX512
  auto sum256 = _mm256_add_epi32(_mm512_castsi512_si256(v),
                                 _mm512_extracti64x4_epi64(v, 1));
  auto sum = _mm_add_epi32(_mm256_castsi256_si128(sum256),
                           _mm256_extracti128_si256(sum256, 1));
#elif FPNGE_AVX2
  auto sum =
      _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
#else
  auto sum = v;
#endif
  sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
  sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
  return _mm_cvtsi128_si32(sum);
}

template <size_t predictor>
static FORCE_INLINE MIVEC PredictVec(const unsigned char *current_buf,
                                     const unsigned char *top_buf,
                                     const unsigned char *left_buf,
                                     const unsigned char *topleft_buf,
                                     size_t offset) {
  auto data = MMSI(load)((MIVEC *)(current_buf + offset));
  if (predictor == 0) {
    return data;
  } else if (predictor == 1) {
    auto pred = MMSI(loadu)((MIVEC *)(left_buf + offset));
    return MM(sub_epi8)(data, pred);
  } else if (predictor == 2) {
    auto pred = MMSI(load)((MIVEC *)(top_buf + offset));
    return MM(sub_epi8)(data, pred);
  } else if (predictor == 3) {
    auto left = MMSI(loadu)((MIVEC *)(left_buf + offset));
    auto top = MMSI(load)((MIVEC *)(top_buf + offset));
    auto pred = MM(sub_epi8)(MM(add_epi8)(top, left), MM(avg_epu8)(top, left));
    return MM(sub_epi8)(data, pred);
  } else {
    auto left = MMSI(loadu)((MIVEC *)(left_buf + offset));
    auto top = MMSI(load)((MIVEC *)(top_buf + offset));
    auto c = MMSI(loadu)((MIVEC *)(topleft_buf + offset));

    auto a = MM(min_epu8)(left, top);
    auto b = MM(max_epu8)(left, top);

    auto pa = MM(subs_epu8)(b, c);
    auto pb = MM(subs_epu8)(c, a);

#if FPNGE_AVX512
    auto d_ba = MM(subs_epu8)(pb, pa);
    auto d_ab = MM(subs_epu8)(pa, pb);
    auto use_a = MM(cmple_epu8_mask)(pa, d_ba);
    auto use_b = MM(cmple_epu8_mask)(pb, d_ab);
    auto pred = MM(mask_mov_epi8)(MM(mask_mov_epi8)(c, use_b, b), use_a, a);
#else
    auto min_pab = MM(min_epu8)(pa, pb);
    auto pc = MM(sub_epi8)(MM(max_epu8)(pa, pb), min_pab);

    auto min_pabc = MM(min_epu8)(min_pab, pc);
    auto use_a = MM(cmpeq_epi8)(min_pabc, pa);
    auto use_b = MM(cmpeq_epi8)(min_pabc, pb);

    auto pred = MM(blendv_epi8)(MM(blendv_epi8)(c, b, use_b), a, use_a);
#endif
    return MM(sub_epi8)(data, pred);
  }
}

alignas(SIMD_WIDTH) constexpr int32_t _kMaskVec[] = {0,  0,  0,  0,
#if SIMD_WIDTH >= 32
                                                     0,  0,  0,  0,
#endif
#if SIMD_WIDTH == 64
                                                     0,  0,  0,  0,
                                                     0,  0,  0,  0,
                                                     -1, -1, -1, -1,
                                                     -1, -1, -1, -1,
#endif
#if SIMD_WIDTH >= 32
                                                     -1, -1, -1, -1,
#endif
                                                     -1, -1, -1, -1};
static const uint8_t *kMaskVec =
    reinterpret_cast<const uint8_t *>(_kMaskVec) + SIMD_WIDTH;

#if SIMD_WIDTH == 64
using LaneMask = uint64_t;
#else
using LaneMask = uint32_t;
#endif

static FORCE_INLINE LaneMask NonZeroMask(MIVEC v) {
#if SIMD_WIDTH == 64
  return ~uint64_t(_mm512_cmpeq_epi8_mask(v, _mm512_setzero_si512()));
#else
  uint32_t pdatais0 = MM(movemask_epi8)(MM(cmpeq_epi8)(v, MMSI(setzero)()));
  return uint32_t(SIMD_MASK) & ~pdatais0;
#endif
}

static FORCE_INLINE __m128i Extract128(MIVEC v, size_t lane) {
#if SIMD_WIDTH == 64
  switch (lane) {
  case 0:
    return _mm512_castsi512_si128(v);
  case 1:
    return _mm512_extracti32x4_epi32(v, 1);
  case 2:
    return _mm512_extracti32x4_epi32(v, 2);
  default:
    return _mm512_extracti32x4_epi32(v, 3);
  }
#elif SIMD_WIDTH == 32
  return lane == 0 ? _mm256_castsi256_si128(v)
                   : _mm256_extracti128_si256(v, 1);
#else
  (void)lane;
  return v;
#endif
}

template <size_t predictor, typename CB_FULL, typename CB_PARTIAL,
          typename CB_ADL, typename CB_RLE, typename CB_MIXED>
static FORCE_INLINE void
ProcessRow(size_t bytes_per_line, const unsigned char *current_row_buf,
           const unsigned char *top_buf, const unsigned char *left_buf,
           const unsigned char *topleft_buf, CB_FULL &&cb_full,
           CB_PARTIAL &&cb_partial, CB_ADL &&cb_adl, CB_RLE &&cb_rle,
           CB_MIXED &&cb_mixed) {
  constexpr LaneMask kLaneLo =
      SIMD_WIDTH == 64 ? LaneMask(0x0001000100010001ULL)
                       : (SIMD_WIDTH == 32 ? LaneMask(0x00010001u)
                                           : LaneMask(0x0001u));
  constexpr LaneMask kLaneHi = kLaneLo << 15;
  size_t run = 0;
  size_t i = 0;
  for (; i + SIMD_WIDTH <= bytes_per_line; i += SIMD_WIDTH) {
    auto pdata = PredictVec<predictor>(current_row_buf, top_buf, left_buf,
                                       topleft_buf, i);
    LaneMask nz = NonZeroMask(pdata);
    if ((((nz - kLaneLo) & ~nz) & kLaneHi) == 0) {
      if (run != 0) {
        cb_rle(run);
        run = 0;
      }
      cb_full(pdata);
    } else if (nz == 0) {
      run += SIMD_WIDTH;
    } else {
      cb_mixed(pdata, nz, run);
    }
    cb_adl(pdata, SIMD_WIDTH, i);
  }
  size_t bytes_remaining = bytes_per_line - i;
  if (bytes_remaining) {
    auto pdata = PredictVec<predictor>(current_row_buf, top_buf, left_buf,
                                       topleft_buf, i);
    LaneMask nz = NonZeroMask(pdata);
    for (size_t off = 0; off < bytes_remaining; off += 16) {
      size_t len = std::min<size_t>(16, bytes_remaining - off);
      uint32_t mask = (1u << len) - 1;
      if ((uint32_t(nz >> off) & mask) == 0 && run + len >= 16) {
        run += len;
      } else {
        if (run != 0) {
          cb_rle(run);
          run = 0;
        }
        cb_partial(ZEXT128(Extract128(pdata, off / 16)), len);
      }
    }
    cb_adl(pdata, bytes_remaining, i);
  }
  if (run != 0) {
    cb_rle(run);
  }
}

template <size_t predictor, typename CB_FULL, typename CB_PARTIAL,
          typename CB_ADL, typename CB_RLE>
static FORCE_INLINE void
ProcessRow(size_t bytes_per_line, const unsigned char *current_row_buf,
           const unsigned char *top_buf, const unsigned char *left_buf,
           const unsigned char *topleft_buf, CB_FULL &&cb_full,
           CB_PARTIAL &&cb_partial, CB_ADL &&cb_adl, CB_RLE &&cb_rle) {
  ProcessRow<predictor>(
      bytes_per_line, current_row_buf, top_buf, left_buf, topleft_buf,
      cb_full, cb_partial, cb_adl, cb_rle,
      [&](const MIVEC pdata, LaneMask nz, size_t &run) FORCE_INLINE_LAMBDA {
#if SIMD_WIDTH == 32
        if ((nz & 0xFFFFu) == 0) {
          cb_rle(run + 16);
          run = 0;
          cb_partial(ZEXT128(_mm256_extracti128_si256(pdata, 1)), 16);
        } else {
          if (run != 0) {
            cb_rle(run);
          }
          cb_partial(pdata, 16);
          run = 16;
        }
#elif SIMD_WIDTH == 64
        for (size_t lane = 0; lane < 4; ++lane) {
          if (uint16_t(nz >> (lane * 16)) == 0) {
            run += 16;
          } else {
            if (run != 0) {
              cb_rle(run);
              run = 0;
            }
            cb_partial(ZEXT128(Extract128(pdata, lane)), 16);
          }
        }
#else
        (void)pdata;
        (void)nz;
        (void)run;
#endif
      });
}

template <typename CB_FULL, typename CB_PARTIAL, typename CB_ADL,
          typename CB_RLE>
static void
ProcessRow(uint8_t predictor, size_t bytes_per_line,
           const unsigned char *current_row_buf, const unsigned char *top_buf,
           const unsigned char *left_buf, const unsigned char *topleft_buf,
           CB_FULL &&cb_full, CB_PARTIAL &&cb_partial, CB_ADL &&cb_adl,
           CB_RLE &&cb_rle) {
  if (predictor == 1) {
    ProcessRow<1>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb_full, cb_partial, cb_adl, cb_rle);
  } else if (predictor == 2) {
    ProcessRow<2>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb_full, cb_partial, cb_adl, cb_rle);
  } else if (predictor == 3) {
    ProcessRow<3>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb_full, cb_partial, cb_adl, cb_rle);
  } else if (predictor == 4) {
    ProcessRow<4>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb_full, cb_partial, cb_adl, cb_rle);
  } else {
    assert(predictor == 0);
    ProcessRow<0>(bytes_per_line, current_row_buf, top_buf, left_buf,
                  topleft_buf, cb_full, cb_partial, cb_adl, cb_rle);
  }
}

template <typename CB>
static FORCE_INLINE void ForAllRLESymbols(size_t length, CB &&cb) {
  assert(length >= 4);
  length -= 1;

  if (length < 258) {
    // fast path if long sequences are rare in the image
    cb(length, 1);
  } else {
    auto runs = length / 258;
    auto remain = length % 258;
    if (remain == 1 || remain == 2) {
      remain += 258 - 3;
      runs--;
      cb(3, 1);
    }
    if (runs) {
      cb(258, runs);
    }
    if (remain) {
      cb(remain, 1);
    }
  }
}

template <bool is_partial>
static FORCE_INLINE void
AddSavedCost(MIVEC bytes, size_t bytes_in_vec, MIVEC first16_saved_v,
             MIVEC last16_saved_rev_v, MIVEC &saved_direct,
             size_t &non_rle_bytes) {
  auto idx_lo = MM(adds_epu8)(bytes, MM(set1_epi8)(0x70));
  auto idx_hi =
      MM(adds_epu8)(MMSI(xor)(bytes, MM(set1_epi8)(-1)), MM(set1_epi8)(0x70));
#if FPNGE_AVX512
  MIVEC saved;
  if (is_partial) {
    assert(bytes_in_vec >= 1 && bytes_in_vec <= SIMD_WIDTH);
    __mmask64 active_mask = ~0ULL >> (64 - bytes_in_vec);
    saved = _mm512_or_si512(
        _mm512_maskz_shuffle_epi8(active_mask, first16_saved_v, idx_lo),
        _mm512_maskz_shuffle_epi8(active_mask, last16_saved_rev_v, idx_hi));
  } else {
    saved = _mm512_or_si512(_mm512_shuffle_epi8(first16_saved_v, idx_lo),
                            _mm512_shuffle_epi8(last16_saved_rev_v, idx_hi));
  }
#else
  if (is_partial) {
    MIVEC maskv = MMSI(loadu)((MIVEC *)(kMaskVec - bytes_in_vec));
    idx_lo = MMSI(or)(idx_lo, maskv);
    idx_hi = MMSI(or)(idx_hi, maskv);
  }
  auto saved = MMSI(or)(MM(shuffle_epi8)(first16_saved_v, idx_lo),
                        MM(shuffle_epi8)(last16_saved_rev_v, idx_hi));
#endif
  saved_direct =
      MM(add_epi32)(saved_direct, MM(sad_epu8)(saved, MMSI(setzero)()));
  non_rle_bytes += is_partial ? bytes_in_vec : SIMD_WIDTH;
}

template <size_t pred, bool store_pred>
static void
TryPredictor(size_t bytes_per_line, const unsigned char *current_row_buf,
             const unsigned char *top_buf, const unsigned char *left_buf,
             const unsigned char *topleft_buf, unsigned char *predicted_data,
             const HuffmanTable &table, size_t &best_cost, uint8_t &predictor) {
  size_t cost_rle = 0;
  size_t non_rle_bytes = 0;
  MIVEC saved_direct = MMSI(setzero)();
  const auto first16_saved_v =
      BCAST128(_mm_load_si128((const __m128i *)table.first16_saved_nbits));
  const auto last16_saved_rev_v =
      BCAST128(_mm_load_si128((const __m128i *)table.last16_saved_nbits_rev));
  auto cost_full_cb = [&](const MIVEC bytes) FORCE_INLINE_LAMBDA {
    AddSavedCost<false>(bytes, SIMD_WIDTH, first16_saved_v, last16_saved_rev_v,
                        saved_direct, non_rle_bytes);
  };
  auto cost_partial_cb = [&](const MIVEC bytes,
                             const size_t bytes_in_vec) FORCE_INLINE_LAMBDA {
    AddSavedCost<true>(bytes, bytes_in_vec, first16_saved_v, last16_saved_rev_v,
                       saved_direct, non_rle_bytes);
  };
  auto rle_cost_cb = [&](size_t run) FORCE_INLINE_LAMBDA {
    cost_rle += table.first16_nbits[0];
    ForAllRLESymbols(run, [&](size_t len, size_t count) {
      cost_rle += (table.dist_nbits + table.lz77_length_nbits[len]) * count;
    });
  };
  if (store_pred) {
    ProcessRow<pred>(
        bytes_per_line, current_row_buf, top_buf, left_buf, topleft_buf,
        cost_full_cb, cost_partial_cb,
        [=](const MIVEC pdata, size_t, size_t i) {
          MMSI(store)((MIVEC *)(predicted_data + i), pdata);
        },
        rle_cost_cb);
  } else {
    ProcessRow<pred>(
        bytes_per_line, current_row_buf, top_buf, left_buf, topleft_buf,
        cost_full_cb, cost_partial_cb, [](const MIVEC, size_t, size_t) {},
        rle_cost_cb);
  }
  size_t cost = cost_rle + non_rle_bytes * HuffmanTable::kMidNBits -
                hadd(saved_direct);
  if (cost < best_cost) {
    best_cost = cost;
    predictor = pred;
  }
}

template <size_t W> struct Simd;

template <> struct Simd<SIMD_WIDTH> {
  using Vec = MIVEC;
  static FORCE_INLINE Vec setzero() { return MMSI(setzero)(); }
  static FORCE_INLINE Vec set1_epi8(char v) { return MM(set1_epi8)(v); }
  static FORCE_INLINE Vec set1_epi16(short v) { return MM(set1_epi16)(v); }
  static FORCE_INLINE Vec set1_epi32(int v) { return MM(set1_epi32)(v); }
  static FORCE_INLINE Vec set1_epi64x(int64_t v) { return SET1_EPI64(v); }
  static FORCE_INLINE Vec bcast128(__m128i v) { return BCAST128(v); }
  static FORCE_INLINE Vec bit_and(Vec a, Vec b) { return MMSI(and)(a, b); }
  static FORCE_INLINE Vec bit_andnot(Vec a, Vec b) {
    return MMSI(andnot)(a, b);
  }
  static FORCE_INLINE Vec bit_or(Vec a, Vec b) { return MMSI(or)(a, b); }
  static FORCE_INLINE Vec bit_xor(Vec a, Vec b) { return MMSI(xor)(a, b); }
  static FORCE_INLINE Vec add_epi16(Vec a, Vec b) {
    return MM(add_epi16)(a, b);
  }
  static FORCE_INLINE Vec adds_epu8(Vec a, Vec b) {
    return MM(adds_epu8)(a, b);
  }
  static FORCE_INLINE Vec subs_epu8(Vec a, Vec b) {
    return MM(subs_epu8)(a, b);
  }
  template <int N> static FORCE_INLINE Vec slli_epi16(Vec a) {
    return MM(slli_epi16)(a, N);
  }
  template <int N> static FORCE_INLINE Vec srli_epi16(Vec a) {
    return MM(srli_epi16)(a, N);
  }
  template <int N> static FORCE_INLINE Vec srli_epi32(Vec a) {
    return MM(srli_epi32)(a, N);
  }
  static FORCE_INLINE Vec unpacklo_epi8(Vec a, Vec b) {
    return MM(unpacklo_epi8)(a, b);
  }
  static FORCE_INLINE Vec unpackhi_epi8(Vec a, Vec b) {
    return MM(unpackhi_epi8)(a, b);
  }
  static FORCE_INLINE Vec shuffle_epi8(Vec a, Vec b) {
    return MM(shuffle_epi8)(a, b);
  }
  static FORCE_INLINE Vec maddubs_epi16(Vec a, Vec b) {
    return MM(maddubs_epi16)(a, b);
  }
  static FORCE_INLINE Vec madd_epi16(Vec a, Vec b) {
    return MM(madd_epi16)(a, b);
  }
  static FORCE_INLINE Vec mulhi_epu16(Vec a, Vec b) {
    return MM(mulhi_epu16)(a, b);
  }
  static FORCE_INLINE Vec sad_epu8(Vec a, Vec b) { return MM(sad_epu8)(a, b); }
  static FORCE_INLINE void store(void *p, Vec v) { MMSI(store)((Vec *)p, v); }
#if FPNGE_AVX2
  static FORCE_INLINE Vec sllv_epi32(Vec a, Vec b) {
    return MM(sllv_epi32)(a, b);
  }
  static FORCE_INLINE Vec srlv_epi64(Vec a, Vec b) {
    return MM(srlv_epi64)(a, b);
  }
#endif
#if FPNGE_AVX512
  using Mask = __mmask64;
  static constexpr Mask kAllMask = ~0ULL;
  static FORCE_INLINE Mask active_mask(size_t n) { return ~0ULL >> (64 - n); }
  static FORCE_INLINE Vec maskz_shuffle_epi8(Mask k, Vec a, Vec b) {
    return _mm512_maskz_shuffle_epi8(k, a, b);
  }
  static FORCE_INLINE Vec mask_shuffle_epi8(Vec src, Mask k, Vec a, Vec b) {
    return _mm512_mask_shuffle_epi8(src, k, a, b);
  }
  static FORCE_INLINE Vec mask_mov_epi8(Vec src, Mask k, Vec a) {
    return _mm512_mask_mov_epi8(src, k, a);
  }
  static FORCE_INLINE Mask movepi8_mask(Vec a) {
    return _mm512_movepi8_mask(a);
  }
#endif
};

#if SIMD_WIDTH == 64
template <> struct Simd<16> {
  using Vec = __m128i;
  using Mask = __mmask16;
  static constexpr Mask kAllMask = 0xFFFFu;
  static FORCE_INLINE Mask active_mask(size_t n) {
    return static_cast<__mmask16>(0xFFFFu >> (16 - n));
  }
  static FORCE_INLINE Vec setzero() { return _mm_setzero_si128(); }
  static FORCE_INLINE Vec set1_epi8(char v) { return _mm_set1_epi8(v); }
  static FORCE_INLINE Vec set1_epi16(short v) { return _mm_set1_epi16(v); }
  static FORCE_INLINE Vec set1_epi32(int v) { return _mm_set1_epi32(v); }
  static FORCE_INLINE Vec set1_epi64x(int64_t v) { return _mm_set1_epi64x(v); }
  static FORCE_INLINE Vec bcast128(__m128i v) { return v; }
  static FORCE_INLINE Vec bit_and(Vec a, Vec b) { return _mm_and_si128(a, b); }
  static FORCE_INLINE Vec bit_andnot(Vec a, Vec b) {
    return _mm_andnot_si128(a, b);
  }
  static FORCE_INLINE Vec bit_or(Vec a, Vec b) { return _mm_or_si128(a, b); }
  static FORCE_INLINE Vec bit_xor(Vec a, Vec b) { return _mm_xor_si128(a, b); }
  static FORCE_INLINE Vec add_epi16(Vec a, Vec b) {
    return _mm_add_epi16(a, b);
  }
  static FORCE_INLINE Vec adds_epu8(Vec a, Vec b) {
    return _mm_adds_epu8(a, b);
  }
  static FORCE_INLINE Vec subs_epu8(Vec a, Vec b) {
    return _mm_subs_epu8(a, b);
  }
  template <int N> static FORCE_INLINE Vec slli_epi16(Vec a) {
    return _mm_slli_epi16(a, N);
  }
  template <int N> static FORCE_INLINE Vec srli_epi16(Vec a) {
    return _mm_srli_epi16(a, N);
  }
  template <int N> static FORCE_INLINE Vec srli_epi32(Vec a) {
    return _mm_srli_epi32(a, N);
  }
  static FORCE_INLINE Vec unpacklo_epi8(Vec a, Vec b) {
    return _mm_unpacklo_epi8(a, b);
  }
  static FORCE_INLINE Vec unpackhi_epi8(Vec a, Vec b) {
    return _mm_unpackhi_epi8(a, b);
  }
  static FORCE_INLINE Vec shuffle_epi8(Vec a, Vec b) {
    return _mm_shuffle_epi8(a, b);
  }
  static FORCE_INLINE Vec maddubs_epi16(Vec a, Vec b) {
    return _mm_maddubs_epi16(a, b);
  }
  static FORCE_INLINE Vec madd_epi16(Vec a, Vec b) {
    return _mm_madd_epi16(a, b);
  }
  static FORCE_INLINE Vec mulhi_epu16(Vec a, Vec b) {
    return _mm_mulhi_epu16(a, b);
  }
  static FORCE_INLINE Vec sad_epu8(Vec a, Vec b) {
    return _mm_sad_epu8(a, b);
  }
  static FORCE_INLINE void store(void *p, Vec v) {
    _mm_store_si128((__m128i *)p, v);
  }
  static FORCE_INLINE Vec sllv_epi32(Vec a, Vec b) {
    return _mm_sllv_epi32(a, b);
  }
  static FORCE_INLINE Vec srlv_epi64(Vec a, Vec b) {
    return _mm_srlv_epi64(a, b);
  }
  static FORCE_INLINE Vec maskz_shuffle_epi8(Mask k, Vec a, Vec b) {
    return _mm_maskz_shuffle_epi8(k, a, b);
  }
  static FORCE_INLINE Vec mask_shuffle_epi8(Vec src, Mask k, Vec a, Vec b) {
    return _mm_mask_shuffle_epi8(src, k, a, b);
  }
  static FORCE_INLINE Vec mask_mov_epi8(Vec src, Mask k, Vec a) {
    return _mm_mask_mov_epi8(src, k, a);
  }
  static FORCE_INLINE Mask movepi8_mask(Vec a) {
    return _mm_movepi8_mask(a);
  }
};
#endif

template <size_t W = SIMD_WIDTH>
static FORCE_INLINE void PackBitsLong(typename Simd<W>::Vec nbits,
                                      typename Simd<W>::Vec bits_lo,
                                      typename Simd<W>::Vec bits_hi,
                                      uint32_t *nbits_a, uint64_t *bits_a) {
  using S = Simd<W>;
  auto zero = S::setzero();
  auto nbits0 = S::unpacklo_epi8(nbits, zero);
  auto nbits1 = S::unpackhi_epi8(nbits, zero);
  auto bits0 = S::unpacklo_epi8(bits_lo, bits_hi);
  auto bits1 = S::unpackhi_epi8(bits_lo, bits_hi);

  // 16 -> 32
  auto mask16 = S::set1_epi32(0xFFFF);
  auto nbits0_32_lo = S::bit_and(nbits0, mask16);
  auto nbits1_32_lo = S::bit_and(nbits1, mask16);

  auto bits0_32_lo = S::bit_and(bits0, mask16);
  auto bits1_32_lo = S::bit_and(bits1, mask16);
#if FPNGE_AVX2
  auto bits0_32_hi =
      S::sllv_epi32(S::template srli_epi32<16>(bits0), nbits0_32_lo);
  auto bits1_32_hi =
      S::sllv_epi32(S::template srli_epi32<16>(bits1), nbits1_32_lo);
#else
  // emulate variable shift by abusing float exponents
  // this works because Huffman symbols are not allowed to exceed 15 bits, so
  // will fit within a float's mantissa and (number << 15) won't overflow when
  // converted back to a signed int
  auto bits0_32_hi =
      _mm_castps_si128(MM(cvtepi32_ps)(MM(srli_epi32)(bits0, 16)));
  auto bits1_32_hi =
      _mm_castps_si128(MM(cvtepi32_ps)(MM(srli_epi32)(bits1, 16)));

  // add shift amount to the exponent
  bits0_32_hi = MM(add_epi32)(bits0_32_hi, MM(slli_epi32)(nbits0_32_lo, 23));
  bits1_32_hi = MM(add_epi32)(bits1_32_hi, MM(slli_epi32)(nbits1_32_lo, 23));

  bits0_32_hi = MM(cvtps_epi32)(_mm_castsi128_ps(bits0_32_hi));
  bits1_32_hi = MM(cvtps_epi32)(_mm_castsi128_ps(bits1_32_hi));
#endif

  auto ones16 = S::set1_epi16(1);
  nbits0 = S::madd_epi16(nbits0, ones16);
  nbits1 = S::madd_epi16(nbits1, ones16);
  auto bits0_32 = S::bit_or(bits0_32_lo, bits0_32_hi);
  auto bits1_32 = S::bit_or(bits1_32_lo, bits1_32_hi);

  // 32 -> 64
#if FPNGE_AVX2
  auto nbits_inv0_64_lo = S::subs_epu8(S::set1_epi64x(32), nbits0);
  auto nbits_inv1_64_lo = S::subs_epu8(S::set1_epi64x(32), nbits1);
  bits0 = S::sllv_epi32(bits0_32, nbits_inv0_64_lo);
  bits1 = S::sllv_epi32(bits1_32, nbits_inv1_64_lo);
  bits0 = S::srlv_epi64(bits0, nbits_inv0_64_lo);
  bits1 = S::srlv_epi64(bits1, nbits_inv1_64_lo);
#else
  auto nbits0_64_lo = MMSI(and)(nbits0, MM(set1_epi64x)(0xFFFFFFFF));
  auto nbits1_64_lo = MMSI(and)(nbits1, MM(set1_epi64x)(0xFFFFFFFF));
  // just do two shifts for SSE variant
  auto bits0_64_lo = MMSI(and)(bits0_32, MM(set1_epi64x)(0xFFFFFFFF));
  auto bits1_64_lo = MMSI(and)(bits1_32, MM(set1_epi64x)(0xFFFFFFFF));
  auto bits0_64_hi = MM(srli_epi64)(bits0_32, 32);
  auto bits1_64_hi = MM(srli_epi64)(bits1_32, 32);

  bits0_64_hi = _mm_blend_epi16(
      _mm_sll_epi64(bits0_64_hi, nbits0_64_lo),
      _mm_sll_epi64(bits0_64_hi,
                    _mm_unpackhi_epi64(nbits0_64_lo, nbits0_64_lo)),
      0xf0);
  bits1_64_hi = _mm_blend_epi16(
      _mm_sll_epi64(bits1_64_hi, nbits1_64_lo),
      _mm_sll_epi64(bits1_64_hi,
                    _mm_unpackhi_epi64(nbits1_64_lo, nbits1_64_lo)),
      0xf0);

  bits0 = MMSI(or)(bits0_64_lo, bits0_64_hi);
  bits1 = MMSI(or)(bits1_64_lo, bits1_64_hi);
#endif

  auto bit_count = S::maddubs_epi16(nbits, S::set1_epi8(1));
  auto nbits01 = S::madd_epi16(bit_count, ones16);

  // nbits_a <= 48 as we have at most 12 bits per symbol, so the call to the
  // writer is safe.
  S::store(nbits_a, nbits01);
  S::store(bits_a, bits0);
  S::store(bits_a + W / 8, bits1);
}

template <size_t W = SIMD_WIDTH>
static FORCE_INLINE void
WriteBitsLong(typename Simd<W>::Vec nbits, typename Simd<W>::Vec bits_lo,
              typename Simd<W>::Vec bits_hi, size_t bytes_in_vec,
              BitWriter &writer) {
  alignas(W) uint32_t nbits_a[W / 4];
  alignas(W) uint64_t bits_a[W / 4];
  PackBitsLong<W>(nbits, bits_lo, bits_hi, nbits_a, bits_a);

  static constexpr uint8_t kPerm16[] = {0, 1, 2, 3};
  static constexpr uint8_t kPerm32[] = {0, 1, 4, 5, 2, 3, 6, 7};
  static constexpr uint8_t kPerm64[] = {0, 1, 8,  9,  2, 3, 10, 11,
                                        4, 5, 12, 13, 6, 7, 14, 15};
  const uint8_t *perm = W == 64 ? kPerm64 : (W == 32 ? kPerm32 : kPerm16);

  const size_t nchunks = (bytes_in_vec + 3) >> 2;
  for (size_t ii = 0; ii < nchunks; ii++) {
    writer.Write(nbits_a[ii], bits_a[perm[ii]]);
  }
}

// as above, but where nbits <= 8, so we can ignore bits_hi
template <size_t W = SIMD_WIDTH>
static FORCE_INLINE void PackBitsShort(typename Simd<W>::Vec nbits,
                                       typename Simd<W>::Vec bits,
                                       uint64_t *nbits_a, uint64_t *bits_a) {
  using S = Simd<W>;
  auto bit_count = S::sad_epu8(nbits, S::setzero());
  S::store(nbits_a, bit_count);

  // 8 -> 16
  auto prod = S::template slli_epi16<8>(S::shuffle_epi8(
      S::bcast128(_mm_set_epi32(
          //  since we can't handle 8 bits, we'll under-shift
          //  it and do an extra shift later on
          -1, 0xffffff80, 0x40201008, 0x040201ff)),
      nbits));
  auto lo_byte_mask = S::set1_epi16(0xff);
  auto bits_hi = S::mulhi_epu16(S::bit_andnot(lo_byte_mask, bits), prod);
  bits_hi = S::add_epi16(bits_hi, bits_hi); // fix under-shifting
  bits = S::bit_or(S::bit_and(bits, lo_byte_mask), bits_hi);
  nbits = S::maddubs_epi16(nbits, S::set1_epi8(1));

  // 16 -> 32
  auto mask16 = S::set1_epi32(0xFFFF);
  auto nbits_32_lo = S::bit_and(nbits, mask16);
  auto bits_32_lo = S::bit_and(bits, mask16);
  auto bits_32_hi = S::template srli_epi32<16>(bits);
#if FPNGE_AVX2
  bits_32_hi = S::sllv_epi32(bits_32_hi, nbits_32_lo);
#else
  // need to avoid overflow when converting float -> int, because it converts to
  // a signed int; do this by offsetting the shift by 1
  nbits_32_lo = MM(add_epi16)(nbits_32_lo, MM(set1_epi32)(0xFFFF));
  bits_32_hi = _mm_castps_si128(MM(cvtepi32_ps)(bits_32_hi));
  bits_32_hi = MM(add_epi32)(bits_32_hi, MM(slli_epi32)(nbits_32_lo, 23));
  bits_32_hi = MM(cvtps_epi32)(_mm_castsi128_ps(bits_32_hi));
  bits_32_hi = MM(add_epi32)(bits_32_hi, bits_32_hi); // fix under-shifting
#endif
  nbits = S::madd_epi16(nbits, S::set1_epi16(1));
  bits = S::bit_or(bits_32_lo, bits_32_hi);

  // 32 -> 64
#if FPNGE_AVX2
  auto nbits_inv_64_lo = S::subs_epu8(S::set1_epi64x(32), nbits);
  bits = S::sllv_epi32(bits, nbits_inv_64_lo);
  bits = S::srlv_epi64(bits, nbits_inv_64_lo);
#else
  auto nbits_64_lo = MMSI(and)(nbits, MM(set1_epi64x)(0xFFFFFFFF));
  auto bits_64_lo = MMSI(and)(bits, MM(set1_epi64x)(0xFFFFFFFF));
  auto bits_64_hi = MM(srli_epi64)(bits, 32);
  bits_64_hi = _mm_blend_epi16(
      _mm_sll_epi64(bits_64_hi, nbits_64_lo),
      _mm_sll_epi64(bits_64_hi, _mm_unpackhi_epi64(nbits_64_lo, nbits_64_lo)),
      0xf0);
  bits = MMSI(or)(bits_64_lo, bits_64_hi);
#endif

  S::store(bits_a, bits);
}

static FORCE_INLINE void EmitShortChunk(uint32_t count, uint64_t bits64,
                                        BitWriter &writer) {
  if (count + writer.bits_in_buffer > 63) {
    // hope this case rarely occurs
    writer.Write(16, bits64 & 0xffff);
    bits64 >>= 16;
    count -= 16;
  }
  writer.Write(count, bits64);
}

template <size_t W = SIMD_WIDTH>
static FORCE_INLINE void WriteBitsShort(typename Simd<W>::Vec nbits,
                                        typename Simd<W>::Vec bits,
                                        size_t bytes_in_vec,
                                        BitWriter &writer) {
  alignas(W) uint64_t nbits_a[W / 8];
  alignas(W) uint64_t bits_a[W / 8];
  PackBitsShort<W>(nbits, bits, nbits_a, bits_a);

  const size_t nchunks = (bytes_in_vec + 7) >> 3;
  for (size_t ii = 0; ii < nchunks; ii++) {
    EmitShortChunk(static_cast<uint32_t>(nbits_a[ii]), bits_a[ii], writer);
  }
}

static FORCE_INLINE void AddApproxCost(MIVEC &total, MIVEC pdata,
                                       MIVEC bit_costs) {
  auto approx_sym = MM(min_epu8)(MM(abs_epi8)(pdata), MM(set1_epi8)(15));
  auto cost = MM(shuffle_epi8)(bit_costs, approx_sym);
  total = MM(add_epi64)(total, MM(sad_epu8)(cost, MMSI(setzero)()));
}
static FORCE_INLINE void AddApproxCost(MIVEC &total, MIVEC pdata,
                                       MIVEC bit_costs, MIVEC maskv) {
  auto approx_sym = MM(min_epu8)(MM(abs_epi8)(pdata), MM(set1_epi8)(15));
  auto cost = MM(shuffle_epi8)(bit_costs, approx_sym);
  auto cost_mask = MMSI(and)(maskv, cost);
  total = MM(add_epi64)(total, MM(sad_epu8)(cost, cost_mask));
}

static uint8_t
SelectPredictor(size_t bytes_per_line, const unsigned char *current_row_buf,
                const unsigned char *top_buf, const unsigned char *left_buf,
                const unsigned char *topleft_buf, unsigned char *paeth_data,
                const HuffmanTable &table, const struct FPNGEOptions *options) {
  if (options->predictor <= 4) {
    return options->predictor;
  }
  if (options->predictor == FPNGE_PREDICTOR_APPROX) {
    auto bit_costs = BCAST128(_mm_load_si128((__m128i *)(table.approx_nbits)));
    size_t i = 0;
    auto cost1 = MMSI(setzero)();
    auto cost2 = MMSI(setzero)();
    auto cost3 = MMSI(setzero)();
    auto cost4 = MMSI(setzero)();
    MIVEC pdata;

    for (; i + SIMD_WIDTH <= bytes_per_line; i += SIMD_WIDTH) {
      pdata =
          PredictVec<1>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost1, pdata, bit_costs);

      pdata =
          PredictVec<2>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost2, pdata, bit_costs);

      pdata =
          PredictVec<3>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost3, pdata, bit_costs);

      pdata =
          PredictVec<4>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost4, pdata, bit_costs);
      MMSI(store)((MIVEC *)(paeth_data + i), pdata);
    }

    size_t bytes_remaining =
        bytes_per_line ^ i; // equivalent to `bytes_per_line - i`
    if (bytes_remaining) {
      auto maskv = MMSI(loadu)((MIVEC *)(kMaskVec - bytes_remaining));

      pdata =
          PredictVec<1>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost1, pdata, bit_costs, maskv);

      pdata =
          PredictVec<2>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost2, pdata, bit_costs, maskv);

      pdata =
          PredictVec<3>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost3, pdata, bit_costs, maskv);

      pdata =
          PredictVec<4>(current_row_buf, top_buf, left_buf, topleft_buf, i);
      AddApproxCost(cost4, pdata, bit_costs, maskv);
      MMSI(store)((MIVEC *)(paeth_data + i), pdata);
    }

    uint8_t predictor = 1;
    size_t best_cost = hadd(cost1);
    auto test_cost = [&](MIVEC costv, uint8_t pred) {
      size_t cost = hadd(costv);
      if (cost < best_cost) {
        best_cost = cost;
        predictor = pred;
      }
    };
    test_cost(cost2, 2);
    test_cost(cost3, 3);
    test_cost(cost4, 4);
    return predictor;
  }

  assert(options->predictor == FPNGE_PREDICTOR_BEST);
  uint8_t predictor;
  size_t best_cost = ~0U;
  TryPredictor<1, /*store_pred=*/false>(bytes_per_line, current_row_buf,
                                        top_buf, left_buf, topleft_buf, nullptr,
                                        table, best_cost, predictor);
  TryPredictor<2, /*store_pred=*/false>(bytes_per_line, current_row_buf,
                                        top_buf, left_buf, topleft_buf, nullptr,
                                        table, best_cost, predictor);
  TryPredictor<3, /*store_pred=*/false>(bytes_per_line, current_row_buf,
                                        top_buf, left_buf, topleft_buf, nullptr,
                                        table, best_cost, predictor);
  TryPredictor<4, /*store_pred=*/true>(bytes_per_line, current_row_buf, top_buf,
                                       left_buf, topleft_buf, paeth_data, table,
                                       best_cost, predictor);
  return predictor;
}

template <size_t W = SIMD_WIDTH> struct EncodeLuts {
  using S = Simd<W>;
  using Vec = typename S::Vec;
  Vec first16_nbits, last16_nbits_rev;
  Vec first16_bits, last16_bits_rev;
  Vec mid_lowbits, bitrev;

  explicit FORCE_INLINE EncodeLuts(const HuffmanTable &table)
      : first16_nbits(
            S::bcast128(_mm_load_si128((const __m128i *)table.first16_nbits))),
        last16_nbits_rev(S::bcast128(
            _mm_load_si128((const __m128i *)table.last16_nbits_rev))),
        first16_bits(
            S::bcast128(_mm_load_si128((const __m128i *)table.first16_bits))),
        last16_bits_rev(S::bcast128(
            _mm_load_si128((const __m128i *)table.last16_bits_rev))),
        mid_lowbits(
            S::bcast128(_mm_load_si128((const __m128i *)table.mid_lowbits))),
        bitrev(S::bcast128(
            _mm_load_si128((const __m128i *)kBitReverseNibbleLookup))) {}
};

template <bool is_partial, size_t W = SIMD_WIDTH>
static FORCE_INLINE bool
LookupHuffman(typename Simd<W>::Vec bytes, size_t bytes_in_vec,
              const EncodeLuts<W> &luts, typename Simd<W>::Vec &nbits,
              typename Simd<W>::Vec &bits_lo, typename Simd<W>::Vec &bits_hi) {
#if FPNGE_AVX512
  using S = Simd<W>;
  auto idx_lo = S::adds_epu8(bytes, S::set1_epi8(0x70));
  auto idx_hi =
      S::adds_epu8(S::bit_xor(bytes, S::set1_epi8(-1)), S::set1_epi8(0x70));
  typename S::Mask active = S::kAllMask;
  if (is_partial) {
    assert(bytes_in_vec >= 1 && bytes_in_vec <= W);
    active = S::active_mask(bytes_in_vec);
    nbits = S::bit_or(
        S::maskz_shuffle_epi8(active, luts.first16_nbits, idx_lo),
        S::maskz_shuffle_epi8(active, luts.last16_nbits_rev, idx_hi));
    bits_lo = S::bit_or(
        S::maskz_shuffle_epi8(active, luts.first16_bits, idx_lo),
        S::maskz_shuffle_epi8(active, luts.last16_bits_rev, idx_hi));
  } else {
    nbits = S::bit_or(S::shuffle_epi8(luts.first16_nbits, idx_lo),
                      S::shuffle_epi8(luts.last16_nbits_rev, idx_hi));
    bits_lo = S::bit_or(S::shuffle_epi8(luts.first16_bits, idx_lo),
                        S::shuffle_epi8(luts.last16_bits_rev, idx_hi));
  }
  typename S::Mask is_mid_mask = S::movepi8_mask(S::bit_and(idx_lo, idx_hi));
  if (is_partial) {
    is_mid_mask &= active;
  }
  if (is_mid_mask != 0) {
    auto idx_mid_lo =
        S::bit_and(S::template srli_epi16<4>(bytes), S::set1_epi8(0x0F));
    auto idx_mid_hi = S::bit_and(bytes, S::set1_epi8(0x0F));
    bits_lo = S::mask_shuffle_epi8(bits_lo, is_mid_mask, luts.mid_lowbits,
                                   idx_mid_lo);
    bits_hi = S::maskz_shuffle_epi8(is_mid_mask, luts.bitrev, idx_mid_hi);
    nbits = S::mask_mov_epi8(nbits, is_mid_mask,
                             S::set1_epi8(HuffmanTable::kMidNBits));
    return true;
  }
  return false;
#else
  MIVEC maskv = is_partial ? MMSI(loadu)((MIVEC *)(kMaskVec - bytes_in_vec))
                           : MMSI(setzero)();
  auto idx_lo = MM(adds_epu8)(bytes, MM(set1_epi8)(0x70));
  auto idx_hi =
      MM(adds_epu8)(MMSI(xor)(bytes, MM(set1_epi8)(-1)), MM(set1_epi8)(0x70));
  if (is_partial) {
    idx_lo = MMSI(or)(idx_lo, maskv);
    idx_hi = MMSI(or)(idx_hi, maskv);
  }

  nbits = MMSI(or)(MM(shuffle_epi8)(luts.first16_nbits, idx_lo),
                   MM(shuffle_epi8)(luts.last16_nbits_rev, idx_hi));
  bits_lo = MMSI(or)(MM(shuffle_epi8)(luts.first16_bits, idx_lo),
                     MM(shuffle_epi8)(luts.last16_bits_rev, idx_hi));
  auto is_mid = MMSI(and)(idx_lo, idx_hi);
  if (is_partial) {
    is_mid = MMSI(andnot)(maskv, is_mid);
  }
  if (MM(movemask_epi8)(is_mid) != 0) {
    auto not_mid_bit7 = MMSI(andnot)(is_mid, MM(set1_epi8)(-128));
    auto idx_mid_lo = MMSI(or)(
        MMSI(and)(MM(srli_epi16)(bytes, 4), MM(set1_epi8)(0x0F)), not_mid_bit7);
    auto idx_mid_hi =
        MMSI(or)(MMSI(and)(bytes, MM(set1_epi8)(0x0F)), not_mid_bit7);

    bits_lo = MMSI(or)(bits_lo, MM(shuffle_epi8)(luts.mid_lowbits, idx_mid_lo));
    bits_hi = MM(shuffle_epi8)(luts.bitrev, idx_mid_hi);
    nbits = MM(blendv_epi8)(nbits, MM(set1_epi8)(HuffmanTable::kMidNBits),
                            is_mid);
    return true;
  }
  return false;
#endif
}

template <bool is_partial, size_t W = SIMD_WIDTH>
static FORCE_INLINE void
EncodeVec(typename Simd<W>::Vec bytes, size_t bytes_in_vec,
          const EncodeLuts<W> &luts, BitWriter &lw) {
  typename Simd<W>::Vec nbits, bits_lo, bits_hi;
  if (LookupHuffman<is_partial, W>(bytes, bytes_in_vec, luts, nbits, bits_lo,
                                   bits_hi)) {
    WriteBitsLong<W>(nbits, bits_lo, bits_hi, bytes_in_vec, lw);
  } else {
    WriteBitsShort<W>(nbits, bits_lo, bytes_in_vec, lw);
  }
}

static NOINLINE void EncodePartialChunk(const MIVEC bytes,
                                          const size_t bytes_in_vec,
                                          const HuffmanTable &table,
                                          BitWriter *__restrict writer) {
  BitWriter lw = *writer;
#if SIMD_WIDTH == 64
  assert(bytes_in_vec >= 1 && bytes_in_vec <= 16);
  EncodeLuts<16> luts(table);
  EncodeVec<true, 16>(_mm512_castsi512_si128(bytes), bytes_in_vec, luts, lw);
#else
  EncodeLuts<> luts(table);
  EncodeVec<true>(bytes, bytes_in_vec, luts, lw);
#endif
  *writer = lw;
}

static FORCE_INLINE void EncodeRLELocal(size_t run, const HuffmanTable &table,
                                        BitWriter &lw) {
  lw.Write(table.first16_nbits[0], table.first16_bits[0]);
  ForAllRLESymbols(run, [&](size_t len, size_t count) {
    uint32_t bits = (table.dist_bits << table.lz77_length_nbits[len]) |
                    table.lz77_length_bits[len];
    auto nbits = table.lz77_length_nbits[len] + table.dist_nbits;
    while (count--) {
      lw.Write(nbits, bits);
    }
  });
}

static NOINLINE void EncodeRLE(size_t run, const HuffmanTable &table,
                               BitWriter *__restrict writer) {
  BitWriter lw = *writer;
  EncodeRLELocal(run, table, lw);
  *writer = lw;
}

#if SIMD_WIDTH == 64
static NOINLINE void EncodeMixed64(const MIVEC pdata, uint64_t nz, size_t &run,
                                   const HuffmanTable &table,
                                   BitWriter *__restrict writer) {
  BitWriter lw = *writer;
  EncodeLuts<16> luts(table);
  const __m128i lanes[4] = {
      _mm512_castsi512_si128(pdata),
      _mm512_extracti32x4_epi32(pdata, 1),
      _mm512_extracti32x4_epi32(pdata, 2),
      _mm512_extracti32x4_epi32(pdata, 3),
  };
  for (size_t lane = 0; lane < 4; ++lane) {
    if (uint16_t(nz >> (lane * 16)) == 0) {
      run += 16;
    } else {
      if (run != 0) {
        EncodeRLELocal(run, table, lw);
        run = 0;
      }
      EncodeVec<false, 16>(lanes[lane], 16, luts, lw);
    }
  }
  *writer = lw;
}
#endif

template <size_t predictor>
static NOINLINE void
EncodeRowImpl(size_t bytes_per_line,
              const unsigned char *__restrict current_row_buf,
              const unsigned char *__restrict top_buf,
              const unsigned char *__restrict left_buf,
              const unsigned char *__restrict topleft_buf,
              const HuffmanTable &table, uint32_t &s1, uint32_t &s2,
              BitWriter *__restrict writer) {
  auto adler_accum_s1 = INT2VEC(s1);
  auto adler_accum_s2 = INT2VEC(s2);
  auto adler_s1_sum = MMSI(setzero)();

  uint16_t bytes_since_flush = 1;

  auto flush_adler = [&]() FORCE_INLINE_LAMBDA {
    adler_accum_s2 = MM(add_epi32)(
        adler_accum_s2,
        MM(slli_epi32)(adler_s1_sum,
                       SIMD_WIDTH == 64 ? 6 : (SIMD_WIDTH == 32 ? 5 : 4)));
    adler_s1_sum = MMSI(setzero)();

    uint32_t ls1 = hadd(adler_accum_s1);
    uint32_t ls2 = hadd(adler_accum_s2);
    ls1 %= kAdler32Mod;
    ls2 %= kAdler32Mod;
    s1 = ls1;
    s2 = ls2;
    adler_accum_s1 = INT2VEC(s1);
    adler_accum_s2 = INT2VEC(s2);
    bytes_since_flush = 0;
  };

  BitWriter lw = *writer;
  EncodeLuts<> luts(table);

  auto encode_full_cb = [&](const MIVEC bytes) FORCE_INLINE_LAMBDA {
    EncodeVec<false>(bytes, SIMD_WIDTH, luts, lw);
  };

  auto encode_partial_cb = [&](const MIVEC bytes,
                               const size_t bytes_in_vec) FORCE_INLINE_LAMBDA {
    *writer = lw;
    EncodePartialChunk(bytes, bytes_in_vec, table, writer);
    lw = *writer;
  };

  auto adler_chunk_cb = [&](const MIVEC pdata, size_t bytes_in_vec,
                            size_t) FORCE_INLINE_LAMBDA {
    bytes_since_flush += bytes_in_vec;
    auto bytes = pdata;

    alignas(SIMD_WIDTH) static constexpr int8_t kAdlerMuls[SIMD_WIDTH] = {
#if SIMD_WIDTH == 64
        64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49,
        48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33,
#endif
#if SIMD_WIDTH >= 32
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
#endif
        16, 15, 14, 13, 12, 11, 10, 9,  8,  7,  6,  5,  4,  3,  2,  1};
    auto muls = MMSI(load)((const MIVEC *)kAdlerMuls);

    if (bytes_in_vec < SIMD_WIDTH) {
      adler_accum_s2 = MM(add_epi32)(
          MM(mul_epu32)(MM(set1_epi32)(bytes_in_vec), adler_accum_s1),
          adler_accum_s2);
      bytes =
          MMSI(andnot)(MMSI(loadu)((MIVEC *)(kMaskVec - bytes_in_vec)), bytes);
      muls = MM(add_epi8)(muls, MM(set1_epi8)(bytes_in_vec - SIMD_WIDTH));
    } else {
      adler_s1_sum = MM(add_epi32)(adler_s1_sum, adler_accum_s1);
    }

    adler_accum_s1 =
        MM(add_epi32)(adler_accum_s1, MM(sad_epu8)(bytes, MMSI(setzero)()));

    auto bytesmuls = MM(maddubs_epi16)(bytes, muls);
    adler_accum_s2 = MM(add_epi32)(
        adler_accum_s2, MM(madd_epi16)(bytesmuls, MM(set1_epi16)(1)));

    if (bytes_since_flush >= 5552 - SIMD_WIDTH) {
      flush_adler();
    }
  };

  auto encode_rle_cb = [&](size_t run) FORCE_INLINE_LAMBDA {
    *writer = lw;
    EncodeRLE(run, table, writer);
    lw = *writer;
  };

#if SIMD_WIDTH == 64
  auto encode_mixed_cb = [&](const MIVEC pdata, uint64_t nz,
                             size_t &run) FORCE_INLINE_LAMBDA {
    *writer = lw;
    EncodeMixed64(pdata, nz, run, table, writer);
    lw = *writer;
  };
  ProcessRow<predictor>(bytes_per_line, current_row_buf, top_buf, left_buf,
                        topleft_buf, encode_full_cb, encode_partial_cb,
                        adler_chunk_cb, encode_rle_cb, encode_mixed_cb);
#else
  ProcessRow<predictor>(bytes_per_line, current_row_buf, top_buf, left_buf,
                        topleft_buf, encode_full_cb, encode_partial_cb,
                        adler_chunk_cb, encode_rle_cb);
#endif

  flush_adler();
  *writer = lw;
}

static void
EncodeOneRow(size_t bytes_per_line, const unsigned char *current_row_buf,
             const unsigned char *top_buf, const unsigned char *left_buf,
             const unsigned char *topleft_buf, unsigned char *paeth_data,
             const HuffmanTable &table, uint32_t &s1, uint32_t &s2,
             BitWriter *__restrict writer, const struct FPNGEOptions *options) {
  uint8_t predictor =
      SelectPredictor(bytes_per_line, current_row_buf, top_buf, left_buf,
                      topleft_buf, paeth_data, table, options);

  writer->Write(table.first16_nbits[predictor], table.first16_bits[predictor]);
  UpdateAdler32(s1, s2, predictor);

  if (options->predictor > 4 && predictor == 4) {
    // re-use Paeth data
    EncodeRowImpl<0>(bytes_per_line, paeth_data, nullptr, nullptr, nullptr,
                     table, s1, s2, writer);
  } else if (predictor == 1) {
    EncodeRowImpl<1>(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, table, s1, s2, writer);
  } else if (predictor == 2) {
    EncodeRowImpl<2>(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, table, s1, s2, writer);
  } else if (predictor == 3) {
    EncodeRowImpl<3>(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, table, s1, s2, writer);
  } else if (predictor == 4) {
    EncodeRowImpl<4>(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, table, s1, s2, writer);
  } else {
    assert(predictor == 0);
    EncodeRowImpl<0>(bytes_per_line, current_row_buf, top_buf, left_buf,
                     topleft_buf, table, s1, s2, writer);
  }
}

static void
CollectSymbolCounts(size_t bytes_per_line, const unsigned char *current_row_buf,
                    const unsigned char *top_buf, const unsigned char *left_buf,
                    const unsigned char *topleft_buf, unsigned char *paeth_data,
                    uint64_t *__restrict symbol_counts,
                    const struct FPNGEOptions *options) {

  auto encode_chunk_cb = [&](const MIVEC pdata, const size_t bytes_in_vec) {
    alignas(SIMD_WIDTH) uint8_t predicted_data[SIMD_WIDTH];
    MMSI(store)((MIVEC *)predicted_data, pdata);
    for (size_t i = 0; i < bytes_in_vec; i++) {
      symbol_counts[predicted_data[i]] += 1;
    }
  };

  auto adler_chunk_cb = [&](const MIVEC, size_t, size_t) {};

  auto encode_rle_cb = [&](size_t run) {
    symbol_counts[0] += 1;
    constexpr size_t kLZ77Sym[] = {
        0,   0,   0,   257, 258, 259, 260, 261, 262, 263, 264, 265, 265, 266,
        266, 267, 267, 268, 268, 269, 269, 269, 269, 270, 270, 270, 270, 271,
        271, 271, 271, 272, 272, 272, 272, 273, 273, 273, 273, 273, 273, 273,
        273, 274, 274, 274, 274, 274, 274, 274, 274, 275, 275, 275, 275, 275,
        275, 275, 275, 276, 276, 276, 276, 276, 276, 276, 276, 277, 277, 277,
        277, 277, 277, 277, 277, 277, 277, 277, 277, 277, 277, 277, 277, 278,
        278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278, 278,
        278, 279, 279, 279, 279, 279, 279, 279, 279, 279, 279, 279, 279, 279,
        279, 279, 279, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280, 280,
        280, 280, 280, 280, 280, 281, 281, 281, 281, 281, 281, 281, 281, 281,
        281, 281, 281, 281, 281, 281, 281, 281, 281, 281, 281, 281, 281, 281,
        281, 281, 281, 281, 281, 281, 281, 281, 281, 282, 282, 282, 282, 282,
        282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282,
        282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 282, 283,
        283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283,
        283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283, 283,
        283, 283, 283, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
        284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284, 284,
        284, 284, 284, 284, 284, 284, 285,
    };
    ForAllRLESymbols(run, [&](size_t len, size_t count) {
      symbol_counts[kLZ77Sym[len]] += count;
    });
  };

  auto encode_full_cb = [&](const MIVEC pdata) FORCE_INLINE_LAMBDA {
    encode_chunk_cb(pdata, SIMD_WIDTH);
  };

  if (options->predictor == FPNGE_PREDICTOR_APPROX) {
    // filter selection here seems to be slightly more effective when using the
    // approximate selector; more investigation is probably warranted
    HuffmanTable dummy_table;
    uint8_t predictor =
        SelectPredictor(bytes_per_line, current_row_buf, top_buf, left_buf,
                        topleft_buf, paeth_data, dummy_table, options);
    if (predictor == 4) {
      ProcessRow<0>(bytes_per_line, paeth_data, nullptr, nullptr, nullptr,
                    encode_full_cb, encode_chunk_cb, adler_chunk_cb,
                    encode_rle_cb);
    } else {
      ProcessRow(predictor, bytes_per_line, current_row_buf, top_buf, left_buf,
                 topleft_buf, encode_full_cb, encode_chunk_cb, adler_chunk_cb,
                 encode_rle_cb);
    }
  } else {
    uint8_t predictor = options->predictor > 4 ? 4 : options->predictor;
    ProcessRow(predictor, bytes_per_line, current_row_buf, top_buf, left_buf,
               topleft_buf, encode_full_cb, encode_chunk_cb, adler_chunk_cb,
               encode_rle_cb);
  }
}

static void AppendBE32(size_t value, BitWriter *__restrict writer) {
  writer->Write(8, value >> 24);
  writer->Write(8, (value >> 16) & 0xFF);
  writer->Write(8, (value >> 8) & 0xFF);
  writer->Write(8, value & 0xFF);
}

static void WriteHeader(size_t width, size_t height, size_t bytes_per_channel,
                        size_t num_channels, char cicp_colorspace,
                        const FPNGEAdditionalChunk *additional_chunks,
                        int num_additional_chunks,
                        BitWriter *__restrict writer) {
  constexpr uint8_t kPNGHeader[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  for (size_t i = 0; i < 8; i++) {
    writer->Write(8, kPNGHeader[i]);
  }
  // Length
  writer->Write(32, 0x0d000000);
  assert(writer->bits_in_buffer == 0);
  unsigned char *crc_start = writer->out;
  // IHDR
  writer->Write(32, 0x52444849);
  AppendBE32(width, writer);
  AppendBE32(height, writer);
  // Bit depth
  writer->Write(8, bytes_per_channel * 8);
  // Colour type
  constexpr uint8_t numc_to_colour_type[] = {0, 0, 4, 2, 6};
  writer->Write(8, numc_to_colour_type[num_channels]);
  // Compression, filter and interlace methods.
  writer->Write(24, 0);
  assert(writer->bits_in_buffer == 0);
  uint32_t crc = Crc32().update_final(crc_start, writer->out - crc_start);
  AppendBE32(crc, writer);

  if (cicp_colorspace == FPNGE_CICP_PQ) {
    writer->Write(32, 0x04000000);
    writer->Write(32, 0x50434963); // cICP
    writer->Write(32, 0x01001009); // PQ, Rec2020
    writer->Write(32, 0xfe23234d); // CRC
  }
  for (int i = 0; i < num_additional_chunks; i++) {
    AppendBE32(additional_chunks[i].data_size, writer);
    unsigned char *crc_start = writer->out;
    uint32_t name = 0;
    memcpy(&name, additional_chunks[i].name, 4);
    writer->Write(32, name);
    writer->WriteBytes(additional_chunks[i].data,
                       additional_chunks[i].data_size);
    uint32_t crc = Crc32().update_final(crc_start, writer->out - crc_start);
    AppendBE32(crc, writer);
  }
}

void CopyRow(unsigned char *dst, const unsigned char *src, size_t nb_channels,
             size_t bytes_per_channel, FPNGEColorChannelOrder order,
             size_t width) {
  if (order == FPNGE_ORDER_RGB || nb_channels <= 2) {
    memcpy(dst, src, nb_channels * bytes_per_channel * width);
    return;
  }
  size_t x = 0;
  if (nb_channels == 4 && bytes_per_channel == 1) {
    for (; x + SIMD_WIDTH / 4 <= width; x += SIMD_WIDTH / 4) {
      auto vec = MMSI(loadu)((MIVEC *)(src + x * 4));
      auto shuf = MM(shuffle_epi8)(
          vec, BCAST128(_mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14,
                                      13, 12, 15)));
      MMSI(storeu)((MIVEC *)(dst + x * 4), shuf);
    }
  } else if (nb_channels == 4 && bytes_per_channel == 2) {
    for (; x + SIMD_WIDTH / 8 <= width; x += SIMD_WIDTH / 8) {
      auto vec = MMSI(loadu)((MIVEC *)(src + x * 8));
      auto shuf = MM(shuffle_epi8)(
          vec, BCAST128(_mm_setr_epi8(4, 5, 2, 3, 0, 1, 6, 7, 12, 13, 10, 11, 8,
                                      9, 14, 15)));
      MMSI(storeu)((MIVEC *)(dst + x * 8), shuf);
    }
  } else if (nb_channels == 3 && bytes_per_channel == 1) {
    for (; x + 16 <= width; x += 16) {
      auto vec1 = _mm_loadu_si128((__m128i *)(src + x * 3));
      auto vec2 = _mm_loadu_si128((__m128i *)(src + x * 3 + 16));
      auto vec3 = _mm_loadu_si128((__m128i *)(src + x * 3 + 32));
      auto s1a =
          _mm_setr_epi8(2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 14, 13, 12, -1);
      auto s1b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, -1, 1);
      auto shuf1 = _mm_or_si128(_mm_shuffle_epi8(vec1, s1a),
                                _mm_shuffle_epi8(vec2, s1b));
      auto s2a = _mm_setr_epi8(-1, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, -1, -1);
      auto s2b =
          _mm_setr_epi8(0, -1, 4, 3, 2, 7, 6, 5, 10, 9, 8, 13, 12, 11, -1, 15);
      auto s2c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, 0, -1);
      auto shuf2 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(vec1, s2a),
                                             _mm_shuffle_epi8(vec2, s2b)),
                                _mm_shuffle_epi8(vec3, s2c));
      auto s3b = _mm_setr_epi8(14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, -1, -1);
      auto s3c =
          _mm_setr_epi8(-1, 3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10, 15, 14, 13);
      auto shuf3 = _mm_or_si128(_mm_shuffle_epi8(vec2, s3b),
                                _mm_shuffle_epi8(vec3, s3c));

      _mm_storeu_si128((__m128i *)(dst + x * 3), shuf1);
      _mm_storeu_si128((__m128i *)(dst + x * 3 + 16), shuf2);
      _mm_storeu_si128((__m128i *)(dst + x * 3 + 32), shuf3);
    }
  } else if (nb_channels == 3 && bytes_per_channel == 2) {
    for (; x + 8 <= width; x += 8) {
      auto vec1 = _mm_loadu_si128((__m128i *)(src + x * 6));
      auto vec2 = _mm_loadu_si128((__m128i *)(src + x * 6 + 16));
      auto vec3 = _mm_loadu_si128((__m128i *)(src + x * 6 + 32));
      auto s1a =
          _mm_setr_epi8(4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7, -1, -1, 14, 15);
      auto s1b = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               0, 1, -1, -1);
      auto shuf1 = _mm_or_si128(_mm_shuffle_epi8(vec1, s1a),
                                _mm_shuffle_epi8(vec2, s1b));
      auto s2a = _mm_setr_epi8(12, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, -1, -1);
      auto s2b =
          _mm_setr_epi8(-1, -1, 6, 7, 4, 5, 2, 3, 12, 13, 10, 11, 8, 9, -1, -1);
      auto s2c = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, 2, 3);
      auto shuf2 = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(vec1, s2a),
                                             _mm_shuffle_epi8(vec2, s2b)),
                                _mm_shuffle_epi8(vec3, s2c));
      auto s3b = _mm_setr_epi8(-1, -1, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1,
                               -1, -1, -1, -1);
      auto s3c =
          _mm_setr_epi8(0, 1, -1, -1, 8, 9, 6, 7, 4, 5, 14, 15, 12, 13, 10, 11);
      auto shuf3 = _mm_or_si128(_mm_shuffle_epi8(vec2, s3b),
                                _mm_shuffle_epi8(vec3, s3c));

      _mm_storeu_si128((__m128i *)(dst + x * 6), shuf1);
      _mm_storeu_si128((__m128i *)(dst + x * 6 + 16), shuf2);
      _mm_storeu_si128((__m128i *)(dst + x * 6 + 32), shuf3);
    }
  }
  for (; x < width; x++) {
    if (nb_channels == 3 && bytes_per_channel == 1) {
      dst[x * 3] = src[x * 3 + 2];
      dst[x * 3 + 1] = src[x * 3 + 1];
      dst[x * 3 + 2] = src[x * 3];
    }
    if (nb_channels == 3 && bytes_per_channel == 2) {
      dst[x * 6] = src[x * 6 + 4];
      dst[x * 6 + 1] = src[x * 6 + 5];
      dst[x * 6 + 2] = src[x * 6 + 2];
      dst[x * 6 + 3] = src[x * 6 + 3];
      dst[x * 6 + 4] = src[x * 6];
      dst[x * 6 + 5] = src[x * 6 + 1];
    }
    if (nb_channels == 4 && bytes_per_channel == 1) {
      dst[x * 4] = src[x * 4 + 2];
      dst[x * 4 + 1] = src[x * 4 + 1];
      dst[x * 4 + 2] = src[x * 4];
      dst[x * 4 + 3] = src[x * 4 + 3];
    }
    if (nb_channels == 4 && bytes_per_channel == 2) {
      dst[x * 8] = src[x * 8 + 4];
      dst[x * 8 + 1] = src[x * 8 + 5];
      dst[x * 8 + 2] = src[x * 8 + 2];
      dst[x * 8 + 3] = src[x * 8 + 3];
      dst[x * 8 + 4] = src[x * 8];
      dst[x * 8 + 5] = src[x * 8 + 1];
      dst[x * 8 + 6] = src[x * 8 + 6];
      dst[x * 8 + 7] = src[x * 8 + 7];
    }
  }
}

} // namespace

#ifdef FPNGE_SELF_INCLUDE
static NOINLINE size_t FPNGEEncodeImpl(size_t bytes_per_channel,
                                       size_t num_channels,
#else
extern "C" size_t FPNGEEncode(size_t bytes_per_channel, size_t num_channels,
#endif
                              const void *data, size_t width, size_t row_stride,
                              size_t height, void *output,
                              const struct FPNGEOptions *options) {
  assert(bytes_per_channel == 1 || bytes_per_channel == 2);
  assert(num_channels != 0 && num_channels <= 4);
  size_t bytes_per_line = bytes_per_channel * num_channels * width;
  assert(row_stride >= bytes_per_line);

  // allows for padding, and for extra initial space for the "left" pixel for
  // predictors.
  size_t bytes_per_line_buf =
      (bytes_per_line + 4 * bytes_per_channel + SIMD_WIDTH - 1) / SIMD_WIDTH *
      SIMD_WIDTH;

  // Extra space for alignment purposes.
  std::vector<unsigned char> buf(bytes_per_line_buf * 2 + SIMD_WIDTH - 1 +
                                 4 * bytes_per_channel);
  unsigned char *aligned_buf_ptr = buf.data() + 4 * bytes_per_channel;
  aligned_buf_ptr += (intptr_t)aligned_buf_ptr % SIMD_WIDTH
                         ? (SIMD_WIDTH - (intptr_t)aligned_buf_ptr % SIMD_WIDTH)
                         : 0;

  std::vector<unsigned char> pdata_buf(bytes_per_line_buf + SIMD_WIDTH - 1);
  unsigned char *aligned_pdata_ptr = pdata_buf.data();
  aligned_pdata_ptr +=
      (intptr_t)aligned_pdata_ptr % SIMD_WIDTH
          ? (SIMD_WIDTH - (intptr_t)aligned_pdata_ptr % SIMD_WIDTH)
          : 0;

  struct FPNGEOptions default_options;
  if (options == nullptr) {
    FPNGEFillOptions(&default_options, FPNGE_COMPRESS_LEVEL_DEFAULT,
                     FPNGE_CICP_NONE);
    options = &default_options;
  }

  // options sanity check
  assert(options->predictor >= 0 && options->predictor <= FPNGE_PREDICTOR_BEST);
  assert(options->huffman_sample >= 0 && options->huffman_sample <= 127);

  unsigned char *out_start = static_cast<unsigned char *>(output);
  BitWriter writer;
  writer.out = out_start;

  WriteHeader(width, height, bytes_per_channel, num_channels,
              options->cicp_colorspace, options->additional_chunks,
              options->num_additional_chunks, &writer);

  assert(writer.bits_in_buffer == 0);
  unsigned char *chunk_length_pos = writer.out;
  writer.out += 4; // Skip space for length.
  unsigned char *crc_pos = writer.out;
  writer.Write(32, 0x54414449); // IDAT
  // Deflate header
  writer.Write(8, 8);  // deflate with smallest window
  writer.Write(8, 29); // cfm+flg check value

  uint64_t symbol_counts[286] = {};

  // Sample rows in the center of the image.
  size_t y0 = height * (127 - options->huffman_sample) / 256;
  size_t y1 = height * (129 + options->huffman_sample) / 256;
  if (y1 == 0 && height > 0) { // for 1 pixel high images
    y1 = 1;
  }

  for (size_t y = y0; y < y1; y++) {
    const unsigned char *current_row_in =
        static_cast<const unsigned char *>(data) + row_stride * y;
    unsigned char *current_row_buf =
        aligned_buf_ptr + (y % 2 ? bytes_per_line_buf : 0);
    const unsigned char *top_buf =
        aligned_buf_ptr + ((y + 1) % 2 ? bytes_per_line_buf : 0);
    const unsigned char *left_buf =
        current_row_buf - bytes_per_channel * num_channels;
    const unsigned char *topleft_buf =
        top_buf - bytes_per_channel * num_channels;

    CopyRow(current_row_buf, current_row_in, num_channels, bytes_per_channel,
            (FPNGEColorChannelOrder)options->channel_order, width);
    if (y == y0 && y != 0) {
      continue;
    }

    CollectSymbolCounts(bytes_per_line, current_row_buf, top_buf, left_buf,
                        topleft_buf, aligned_pdata_ptr, symbol_counts, options);
  }

  memset(buf.data(), 0, buf.size());

  HuffmanTable huffman_table(symbol_counts);

  // Single block, dynamic huffman
  writer.Write(3, 0b101);
  WriteHuffmanCode(huffman_table, &writer);

  Crc32 crc;
  uint32_t s1 = 1;
  uint32_t s2 = 0;
  for (size_t y = 0; y < height; y++) {
    const unsigned char *current_row_in =
        static_cast<const unsigned char *>(data) + row_stride * y;
    unsigned char *current_row_buf =
        aligned_buf_ptr + (y % 2 ? bytes_per_line_buf : 0);
    const unsigned char *top_buf =
        aligned_buf_ptr + ((y + 1) % 2 ? bytes_per_line_buf : 0);
    const unsigned char *left_buf =
        current_row_buf - bytes_per_channel * num_channels;
    const unsigned char *topleft_buf =
        top_buf - bytes_per_channel * num_channels;

    CopyRow(current_row_buf, current_row_in, num_channels, bytes_per_channel,
            (FPNGEColorChannelOrder)options->channel_order, width);

    EncodeOneRow(bytes_per_line, current_row_buf, top_buf, left_buf,
                 topleft_buf, aligned_pdata_ptr, huffman_table, s1, s2, &writer,
                 options);

    crc_pos += crc.update(crc_pos, writer.out - crc_pos);
  }

  // EOB
  writer.Write(huffman_table.nbits[256], huffman_table.end_bits);

  writer.ZeroPadToByte();
  assert(writer.bits_in_buffer == 0);
  s1 %= kAdler32Mod;
  s2 %= kAdler32Mod;
  uint32_t adler32 = (s2 << 16) | s1;
  AppendBE32(adler32, &writer);

  size_t data_len = static_cast<size_t>(writer.out - chunk_length_pos - 8);
  chunk_length_pos[0] = data_len >> 24;
  chunk_length_pos[1] = (data_len >> 16) & 0xFF;
  chunk_length_pos[2] = (data_len >> 8) & 0xFF;
  chunk_length_pos[3] = data_len & 0xFF;

  auto final_crc = crc.update_final(crc_pos, writer.out - crc_pos);
  AppendBE32(final_crc, &writer);

  // IEND
  writer.Write(32, 0);
  writer.Write(32, 0x444e4549);
  writer.Write(32, 0x826042ae);

  return static_cast<size_t>(writer.out - out_start);
}

#undef MM
#undef MMSI
#undef SET1_EPI64
#undef MIVEC
#undef BCAST128
#undef ZEXT128
#undef INT2VEC
#undef SIMD_WIDTH
#undef SIMD_MASK

#endif // defined(FPNGE_SELF_INCLUDE) || !FPNGE_ENABLE_DYNAMIC_DISPATCH
