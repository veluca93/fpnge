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
#if defined(_M_X64) || defined(_M_AMD64) || defined(_M_IX86)
#define __SSE4_1__ 1
#define __PCLMUL__ 1
#endif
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

#ifdef __AVX2__
#define FPNGE_COMPILE_AVX2 1
#else
#define FPNGE_COMPILE_AVX2 0
#endif

#ifdef __PCLMUL__
#define FPNGE_COMPILE_PCLMUL 1
#else
#define FPNGE_COMPILE_PCLMUL 0
#endif

#if (defined(__clang__) && __clang_major__ >= 18 && __clang_major__ <= 21) ||  \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 14 &&             \
     __GNUC__ <= 15)
#define FPNGE_HAS_EVEX512_FEATURE 1
#define FPNGE_EVEX512_TARGET ",evex512"
#else
#define FPNGE_HAS_EVEX512_FEATURE 0
#define FPNGE_EVEX512_TARGET ""
#endif

#if (defined(__EVEX256__) && !defined(__EVEX512__)) ||                         \
    (FPNGE_HAS_EVEX512_FEATURE && defined(__AVX512F__) && !defined(__EVEX512__))
#define FPNGE_ALLOW_EVEX512 0
#else
#define FPNGE_ALLOW_EVEX512 1
#endif

#if FPNGE_ALLOW_EVEX512 && defined(__AVX512F__) && defined(__AVX512BW__) &&    \
    defined(__AVX512VL__) && defined(__AVX2__)
#define FPNGE_COMPILE_AVX512 1
#else
#define FPNGE_COMPILE_AVX512 0
#endif

#ifdef __AVX512VBMI__
#define FPNGE_COMPILE_AVX512VBMI 1
#else
#define FPNGE_COMPILE_AVX512VBMI 0
#endif

#ifdef __VPCLMULQDQ__
#define FPNGE_COMPILE_VPCLMULQDQ 1
#else
#define FPNGE_COMPILE_VPCLMULQDQ 0
#endif

#if !FPNGE_ALLOW_EVEX512 ||                                                    \
    (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_AVX2 && defined(__BMI2__) &&        \
     FPNGE_COMPILE_PCLMUL && FPNGE_COMPILE_AVX512VBMI &&                       \
     FPNGE_COMPILE_VPCLMULQDQ)
#define FPNGE_NEED_AVX512VBMI_DISPATCH 0
#elif (defined(__clang__) && __clang_major__ >= 11) ||                         \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 8)
#define FPNGE_NEED_AVX512VBMI_DISPATCH 1
#else
#define FPNGE_NEED_AVX512VBMI_DISPATCH 0
#endif

#if !FPNGE_ALLOW_EVEX512 ||                                                    \
    (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_AVX2 && defined(__BMI2__) &&        \
     FPNGE_COMPILE_PCLMUL)
#define FPNGE_NEED_AVX512_DISPATCH 0
#else
#define FPNGE_NEED_AVX512_DISPATCH 1
#endif

#if FPNGE_COMPILE_AVX512 ||                                                    \
    (FPNGE_COMPILE_AVX2 && defined(__BMI2__) && FPNGE_COMPILE_PCLMUL)
#define FPNGE_NEED_AVX2_DISPATCH 0
#else
#define FPNGE_NEED_AVX2_DISPATCH 1
#endif

#if ((defined(__clang__) && __clang_major__ >= 5) ||                           \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 6)) &&           \
    !defined(_MSC_VER) && defined(PLATFORM_AMD64) &&                           \
    (defined(__SSE4_1__) || FPNGE_COMPILE_AVX2) &&                             \
    (FPNGE_NEED_AVX2_DISPATCH || FPNGE_NEED_AVX512_DISPATCH ||                 \
     FPNGE_NEED_AVX512VBMI_DISPATCH) &&                                        \
    !defined(FPNGE_DISABLE_DYNAMIC_DISPATCH)
#define FPNGE_ENABLE_DYNAMIC_DISPATCH 1
#else
#define FPNGE_ENABLE_DYNAMIC_DISPATCH 0
#endif

#if FPNGE_ENABLE_DYNAMIC_DISPATCH
#define FPNGE_SELF_INCLUDE

namespace {
namespace base {
#define FPNGE_AVX2 FPNGE_COMPILE_AVX2
#define FPNGE_PCLMUL FPNGE_COMPILE_PCLMUL
#define FPNGE_AVX512 FPNGE_COMPILE_AVX512
#define FPNGE_AVX512VBMI (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_AVX512VBMI)
#define FPNGE_VPCLMULQDQ                                                       \
  (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_PCLMUL && FPNGE_COMPILE_VPCLMULQDQ)
#include "fpnge.cc"
#undef FPNGE_AVX2
#undef FPNGE_PCLMUL
#undef FPNGE_AVX512
#undef FPNGE_AVX512VBMI
#undef FPNGE_VPCLMULQDQ
} // namespace base

#if FPNGE_NEED_AVX2_DISPATCH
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
#define FPNGE_AVX512VBMI 0
#define FPNGE_VPCLMULQDQ 0
#include "fpnge.cc"
#undef FPNGE_AVX2
#undef FPNGE_PCLMUL
#undef FPNGE_AVX512
#undef FPNGE_AVX512VBMI
#undef FPNGE_VPCLMULQDQ
} // namespace avx2
#ifdef __clang__
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
#endif // FPNGE_NEED_AVX2_DISPATCH

#if FPNGE_NEED_AVX512_DISPATCH
#ifdef __clang__
#pragma clang attribute push(                                                  \
    __attribute__((target("avx,avx2,pclmul,bmi2,avx512f,avx512bw,avx512vl"     \
                          FPNGE_EVEX512_TARGET))),                             \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#if FPNGE_HAS_EVEX512_FEATURE
#pragma GCC target("avx,avx2,pclmul,bmi2,avx512f,avx512bw,avx512vl,evex512")
#else
#pragma GCC target("avx,avx2,pclmul,bmi2,avx512f,avx512bw,avx512vl")
#endif
#endif
namespace avx512 {
#define FPNGE_AVX2 1
#define FPNGE_PCLMUL 1
#define FPNGE_AVX512 1
#define FPNGE_AVX512VBMI 0
#define FPNGE_VPCLMULQDQ 0
#include "fpnge.cc"
#undef FPNGE_AVX2
#undef FPNGE_PCLMUL
#undef FPNGE_AVX512
#undef FPNGE_AVX512VBMI
#undef FPNGE_VPCLMULQDQ
} // namespace avx512
#ifdef __clang__
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
#endif // FPNGE_NEED_AVX512_DISPATCH

#if FPNGE_NEED_AVX512VBMI_DISPATCH
#ifdef __clang__
#pragma clang attribute push(                                                  \
    __attribute__((target(                                                     \
        "avx,avx2,pclmul,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,"           \
        "vpclmulqdq" FPNGE_EVEX512_TARGET))),                                  \
    apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#if FPNGE_HAS_EVEX512_FEATURE
#pragma GCC target("avx,avx2,pclmul,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,vpclmulqdq,evex512")
#else
#pragma GCC target("avx,avx2,pclmul,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,vpclmulqdq")
#endif
#endif
namespace avx512vbmi {
#define FPNGE_AVX2 1
#define FPNGE_PCLMUL 1
#define FPNGE_AVX512 1
#define FPNGE_AVX512VBMI 1
#define FPNGE_VPCLMULQDQ 1
#include "fpnge.cc"
#undef FPNGE_AVX2
#undef FPNGE_PCLMUL
#undef FPNGE_AVX512
#undef FPNGE_AVX512VBMI
#undef FPNGE_VPCLMULQDQ
} // namespace avx512vbmi
#ifdef __clang__
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
#endif // FPNGE_NEED_AVX512VBMI_DISPATCH
} // namespace

using EncodeImplFn = size_t (*)(size_t, size_t, const void *, size_t, size_t,
                                size_t, void *, size_t,
                                const struct FPNGEOptions *);

static NOINLINE EncodeImplFn SelectEncodeImpl() {
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("pclmul") &&
      __builtin_cpu_supports("bmi2")) {
#if FPNGE_NEED_AVX512_DISPATCH || FPNGE_NEED_AVX512VBMI_DISPATCH
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
#if FPNGE_NEED_AVX512VBMI_DISPATCH
      if (__builtin_cpu_supports("avx512vbmi") &&
          __builtin_cpu_supports("vpclmulqdq")) {
        return &avx512vbmi::FPNGEEncodeImpl;
      }
#endif
#if FPNGE_NEED_AVX512_DISPATCH
      return &avx512::FPNGEEncodeImpl;
#endif
    }
#endif
#if FPNGE_NEED_AVX2_DISPATCH
    return &avx2::FPNGEEncodeImpl;
#endif
  }
  return &base::FPNGEEncodeImpl;
}

extern "C" size_t FPNGEEncode(size_t bytes_per_channel, size_t num_channels,
                              const void *data, size_t width, size_t row_stride,
                              size_t height, void *output, size_t output_size,
                              const struct FPNGEOptions *options) {
  static const EncodeImplFn impl = SelectEncodeImpl();
  return impl(bytes_per_channel, num_channels, data, width, row_stride, height,
              output, output_size, options);
}

#undef FPNGE_SELF_INCLUDE
#else // !FPNGE_ENABLE_DYNAMIC_DISPATCH
#define FPNGE_AVX2 FPNGE_COMPILE_AVX2
#define FPNGE_PCLMUL FPNGE_COMPILE_PCLMUL
#define FPNGE_AVX512 FPNGE_COMPILE_AVX512
#define FPNGE_AVX512VBMI (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_AVX512VBMI)
#define FPNGE_VPCLMULQDQ                                                       \
  (FPNGE_COMPILE_AVX512 && FPNGE_COMPILE_PCLMUL && FPNGE_COMPILE_VPCLMULQDQ)
#endif // FPNGE_ENABLE_DYNAMIC_DISPATCH

#endif // !FPNGE_SELF_INCLUDE

#if defined(FPNGE_SELF_INCLUDE) || !FPNGE_ENABLE_DYNAMIC_DISPATCH

namespace {

template <size_t W> struct Simd;

#define FPNGE_DEFINE_SIMD_COMMON(VEC, PFX, SI)                                 \
  using Vec = VEC;                                                             \
  static FORCE_INLINE Vec setzero() { return PFX##_setzero_##SI(); }           \
  static FORCE_INLINE Vec load(const void *p) {                                \
    return PFX##_load_##SI(reinterpret_cast<const VEC *>(p));                  \
  }                                                                            \
  static FORCE_INLINE Vec loadu(const void *p) {                               \
    return PFX##_loadu_##SI(reinterpret_cast<const VEC *>(p));                 \
  }                                                                            \
  static FORCE_INLINE void store(void *p, Vec v) {                             \
    PFX##_store_##SI(reinterpret_cast<VEC *>(p), v);                           \
  }                                                                            \
  static FORCE_INLINE void storeu(void *p, Vec v) {                            \
    PFX##_storeu_##SI(reinterpret_cast<VEC *>(p), v);                          \
  }                                                                            \
  static FORCE_INLINE Vec set1_epi8(char v) { return PFX##_set1_epi8(v); }     \
  static FORCE_INLINE Vec set1_epi16(short v) { return PFX##_set1_epi16(v); }  \
  static FORCE_INLINE Vec set1_epi32(int v) { return PFX##_set1_epi32(v); }    \
  static FORCE_INLINE Vec bit_and(Vec a, Vec b) {                              \
    return PFX##_and_##SI(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec bit_andnot(Vec a, Vec b) {                           \
    return PFX##_andnot_##SI(a, b);                                            \
  }                                                                            \
  static FORCE_INLINE Vec bit_or(Vec a, Vec b) { return PFX##_or_##SI(a, b); } \
  static FORCE_INLINE Vec bit_xor(Vec a, Vec b) {                              \
    return PFX##_xor_##SI(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec add_epi8(Vec a, Vec b) {                             \
    return PFX##_add_epi8(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec sub_epi8(Vec a, Vec b) {                             \
    return PFX##_sub_epi8(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec adds_epu8(Vec a, Vec b) {                            \
    return PFX##_adds_epu8(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec subs_epu8(Vec a, Vec b) {                            \
    return PFX##_subs_epu8(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec min_epu8(Vec a, Vec b) {                             \
    return PFX##_min_epu8(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec max_epu8(Vec a, Vec b) {                             \
    return PFX##_max_epu8(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec avg_epu8(Vec a, Vec b) {                             \
    return PFX##_avg_epu8(a, b);                                               \
  }                                                                            \
  static FORCE_INLINE Vec abs_epi8(Vec a) { return PFX##_abs_epi8(a); }        \
  static FORCE_INLINE Vec add_epi16(Vec a, Vec b) {                            \
    return PFX##_add_epi16(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec add_epi32(Vec a, Vec b) {                            \
    return PFX##_add_epi32(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec add_epi64(Vec a, Vec b) {                            \
    return PFX##_add_epi64(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec mul_epu32(Vec a, Vec b) {                            \
    return PFX##_mul_epu32(a, b);                                              \
  }                                                                            \
  static FORCE_INLINE Vec mulhi_epu16(Vec a, Vec b) {                          \
    return PFX##_mulhi_epu16(a, b);                                            \
  }                                                                            \
  static FORCE_INLINE Vec maddubs_epi16(Vec a, Vec b) {                        \
    return PFX##_maddubs_epi16(a, b);                                          \
  }                                                                            \
  static FORCE_INLINE Vec madd_epi16(Vec a, Vec b) {                           \
    return PFX##_madd_epi16(a, b);                                             \
  }                                                                            \
  static FORCE_INLINE Vec sad_epu8(Vec a, Vec b) {                             \
    return PFX##_sad_epu8(a, b);                                               \
  }                                                                            \
  template <int N> static FORCE_INLINE Vec slli_epi16(Vec a) {                 \
    return PFX##_slli_epi16(a, N);                                             \
  }                                                                            \
  template <int N> static FORCE_INLINE Vec srli_epi16(Vec a) {                 \
    return PFX##_srli_epi16(a, N);                                             \
  }                                                                            \
  template <int N> static FORCE_INLINE Vec slli_epi32(Vec a) {                 \
    return PFX##_slli_epi32(a, N);                                             \
  }                                                                            \
  template <int N> static FORCE_INLINE Vec srli_epi32(Vec a) {                 \
    return PFX##_srli_epi32(a, N);                                             \
  }                                                                            \
  static FORCE_INLINE Vec shuffle_epi8(Vec a, Vec b) {                         \
    return PFX##_shuffle_epi8(a, b);                                           \
  }                                                                            \
  static FORCE_INLINE Vec unpacklo_epi8(Vec a, Vec b) {                        \
    return PFX##_unpacklo_epi8(a, b);                                          \
  }                                                                            \
  static FORCE_INLINE Vec unpackhi_epi8(Vec a, Vec b) {                        \
    return PFX##_unpackhi_epi8(a, b);                                          \
  }

#define FPNGE_DEFINE_SIMD_VECMASK(VEC, PFX)                                    \
  using LaneMask = uint32_t;                                                   \
  static FORCE_INLINE Vec cmpeq_epi8(Vec a, Vec b) {                           \
    return PFX##_cmpeq_epi8(a, b);                                             \
  }                                                                            \
  static FORCE_INLINE uint32_t movemask_epi8(Vec a) {                          \
    return static_cast<uint32_t>(PFX##_movemask_epi8(a));                      \
  }                                                                            \
  static FORCE_INLINE LaneMask nonzero_mask(Vec v) {                           \
    return kMask & ~movemask_epi8(cmpeq_epi8(v, setzero()));                   \
  }                                                                            \
  static FORCE_INLINE Vec blendv_epi8(Vec a, Vec b, Vec mask) {                \
    return PFX##_blendv_epi8(a, b, mask);                                      \
  }

#define FPNGE_DEFINE_SIMD_VARSHIFT(VEC, PFX)                                   \
  static FORCE_INLINE Vec sllv_epi32(Vec a, Vec count) {                       \
    return PFX##_sllv_epi32(a, count);                                         \
  }                                                                            \
  static FORCE_INLINE Vec srlv_epi64(Vec a, Vec count) {                       \
    return PFX##_srlv_epi64(a, count);                                         \
  }

#define FPNGE_DEFINE_SIMD_KMASK(VEC, PFX, MASK, WIDTH)                         \
  using Mask = MASK;                                                           \
  enum : MASK { kAllMask = static_cast<MASK>(~0ULL) };                         \
  static FORCE_INLINE Mask active_mask(size_t n) {                             \
    return static_cast<Mask>(static_cast<MASK>(~0ULL) >> ((WIDTH) - n));       \
  }                                                                            \
  static FORCE_INLINE Vec mask_mov_epi8(Vec src, Mask k, Vec a) {              \
    return PFX##_mask_mov_epi8(src, k, a);                                     \
  }                                                                            \
  /* Use mask_mov_epi8 + shuffle_epi8 (folds to masked vpshufb) to avoid   */  \
  /* Clang 21 avx512vlbwintrin.h no-evex512 inline errors in _mm_mask_*_epi8.*/ \
  static FORCE_INLINE Vec maskz_shuffle_epi8(Mask k, Vec a, Vec b) {           \
    return mask_mov_epi8(setzero(), k, shuffle_epi8(a, b));                    \
  }                                                                            \
  static FORCE_INLINE Mask movepi8_mask(Vec a) {                               \
    return PFX##_movepi8_mask(a);                                              \
  }

template <> struct Simd<16> {
  enum : size_t { kWidth = 16 };
  enum : uint32_t { kMask = 0xffffU, kLaneLo = 0x0001u };
  FPNGE_DEFINE_SIMD_COMMON(__m128i, _mm, si128)
  FPNGE_DEFINE_SIMD_VECMASK(__m128i, _mm)
#if FPNGE_AVX2
  FPNGE_DEFINE_SIMD_VARSHIFT(__m128i, _mm)
#endif
#if FPNGE_AVX512
  FPNGE_DEFINE_SIMD_KMASK(__m128i, _mm, __mmask16, 16)
#endif
  static FORCE_INLINE Vec set1_epi64(long long v) {
    return _mm_set1_epi64x(v);
  }
  static FORCE_INLINE Vec bcast128(__m128i v) { return v; }
  static FORCE_INLINE Vec zext128(__m128i v) { return v; }
  static FORCE_INLINE Vec int2vec(int v) { return _mm_cvtsi32_si128(v); }
  static FORCE_INLINE __m128i extract128(Vec v, size_t) { return v; }
};

#if FPNGE_AVX2
template <> struct Simd<32> {
  enum : size_t { kWidth = 32 };
  enum : uint32_t { kMask = 0xffffffffU, kLaneLo = 0x00010001u };
  FPNGE_DEFINE_SIMD_COMMON(__m256i, _mm256, si256)
  FPNGE_DEFINE_SIMD_VECMASK(__m256i, _mm256)
  FPNGE_DEFINE_SIMD_VARSHIFT(__m256i, _mm256)
  static FORCE_INLINE Vec set1_epi64(long long v) {
    return _mm256_set1_epi64x(v);
  }
  static FORCE_INLINE Vec bcast128(__m128i v) {
    return _mm256_broadcastsi128_si256(v);
  }
  static FORCE_INLINE Vec zext128(__m128i v) {
    // workaround for compilers not supporting _mm256_zextsi128_si256
#if (defined(__clang__) && __clang_major__ >= 5 &&                             \
     (!defined(__APPLE__) || __clang_major__ >= 7)) ||                         \
    (defined(__GNUC__) && __GNUC__ >= 10) ||                                   \
    (defined(_MSC_VER) && _MSC_VER >= 1910)
    return _mm256_zextsi128_si256(v);
#else
    // _mm256_insert_epi32 is unavailable on MSVC 19.0, so prefer the following
    return _mm256_inserti128_si256(_mm256_setzero_si256(), v, 0);
#endif
  }
  static FORCE_INLINE Vec int2vec(int v) {
    return zext128(_mm_cvtsi32_si128(v));
  }
  static FORCE_INLINE __m128i extract128(Vec v, size_t lane) {
    return lane == 0 ? _mm256_castsi256_si128(v)
                     : _mm256_extracti128_si256(v, 1);
  }
};
#endif

#if FPNGE_AVX512
template <> struct Simd<64> {
  using LaneMask = uint64_t;
  enum : size_t { kWidth = 64 };
  enum : uint64_t { kLaneLo = 0x0001000100010001ULL };
  FPNGE_DEFINE_SIMD_COMMON(__m512i, _mm512, si512)
  FPNGE_DEFINE_SIMD_VARSHIFT(__m512i, _mm512)
  FPNGE_DEFINE_SIMD_KMASK(__m512i, _mm512, __mmask64, 64)
  static FORCE_INLINE Vec set1_epi64(long long v) {
    return _mm512_set1_epi64(v);
  }
  static FORCE_INLINE Vec bcast128(__m128i v) {
    return _mm512_broadcast_i32x4(v);
  }
  static FORCE_INLINE Vec zext128(__m128i v) {
#if (defined(__clang__) && __clang_major__ >= 5 &&                             \
     (!defined(__APPLE__) || __clang_major__ >= 7)) ||                         \
    (defined(__GNUC__) && __GNUC__ >= 10) ||                                   \
    (defined(_MSC_VER) && _MSC_VER >= 1910)
    return _mm512_zextsi128_si512(v);
#else
    return _mm512_inserti32x4(_mm512_setzero_si512(), v, 0);
#endif
  }
  static FORCE_INLINE Vec int2vec(int v) {
    return zext128(_mm_cvtsi32_si128(v));
  }
  static FORCE_INLINE LaneMask nonzero_mask(Vec v) {
    return ~static_cast<uint64_t>(
        _mm512_cmpeq_epi8_mask(v, _mm512_setzero_si512()));
  }
  static FORCE_INLINE __m128i extract128(Vec v, size_t lane) {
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
  }
};
#endif

#undef FPNGE_DEFINE_SIMD_COMMON
#undef FPNGE_DEFINE_SIMD_VECMASK
#undef FPNGE_DEFINE_SIMD_VARSHIFT
#undef FPNGE_DEFINE_SIMD_KMASK

#if FPNGE_AVX512
constexpr size_t kSimdWidth = 64;
#elif FPNGE_AVX2
constexpr size_t kSimdWidth = 32;
#else
constexpr size_t kSimdWidth = 16;
#endif
using DefaultSimd = Simd<kSimdWidth>;
using Vec = DefaultSimd::Vec;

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

static constexpr uint64_t kBaselineData[286] = {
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

static void ComputeCanonicalCode(const uint8_t *nbits, uint16_t *bits,
                                 size_t n = 286) {
  uint16_t code_length_counts[16] = {};
  for (size_t i = 0; i < n; i++) {
    code_length_counts[nbits[i]]++;
  }
  code_length_counts[0] = 0;
  uint16_t next_code[16] = {};
  uint16_t code = 0;
  for (size_t i = 1; i < 16; i++) {
    code = static_cast<uint16_t>((code + code_length_counts[i - 1]) << 1);
    next_code[i] = code;
  }
  for (size_t i = 0; i < n; i++) {
    bits[i] = nbits[i] ? BitReverse(nbits[i], next_code[nbits[i]]++) : 0;
  }
}

// Exact length-limited Huffman code lengths via Moffat & Katajainen's
// prefix-count Package-Merge (globally optimal for max_len <= 15).
static void ComputeCodeLengthsLimited(const uint64_t *freqs, size_t n,
                                      size_t max_len, uint8_t *nbits) {
  constexpr size_t kMaxSyms = 286;
  constexpr size_t kMaxList = 2 * kMaxSyms;
  assert(n >= 1 && n <= kMaxSyms && max_len >= 1 && max_len <= 15);
  std::fill(nbits, nbits + n, 0);
  std::pair<uint64_t, uint16_t> leaves[kMaxSyms];
  size_t k = 0;
  for (size_t i = 0; i < n; i++) {
    if (freqs[i] > 0) {
      leaves[k++] = {freqs[i], static_cast<uint16_t>(i)};
    }
  }
  assert(k <= (size_t(1) << max_len));
  if (k <= 1) {
    nbits[k ? leaves[0].second : 0] = 1;
    return;
  }
  std::sort(leaves, leaves + k);

  uint64_t w_buf[2][kMaxList];
  uint16_t leaf_prefix[15][kMaxList];
  size_t prev_len = 0;
  for (size_t lvl = 0; lvl < max_len; lvl++) {
    const uint64_t *prev_w = w_buf[(lvl + 1) & 1];
    uint64_t *cur_w = w_buf[lvl & 1];
    const size_t num_pkgs = prev_len / 2;
    size_t a = 0, b = 0, m = 0;
    leaf_prefix[lvl][0] = 0;
    while (a < k || b < num_pkgs) {
      uint64_t pw = (b < num_pkgs) ? (prev_w[2 * b] + prev_w[2 * b + 1]) : 0;
      if (b >= num_pkgs || (a < k && leaves[a].first <= pw)) {
        cur_w[m] = leaves[a].first;
        a++;
      } else {
        cur_w[m] = pw;
        b++;
      }
      m++;
      leaf_prefix[lvl][m] = static_cast<uint16_t>(a);
    }
    prev_len = m;
  }

  size_t take = 2 * k - 2;
  assert(take <= prev_len);
  for (size_t lvl = max_len; lvl-- > 0;) {
    size_t a = leaf_prefix[lvl][take];
    for (size_t i = 0; i < a; i++) {
      nbits[leaves[i].second]++;
    }
    take = 2 * (take - a);
  }
  assert(take == 0);
#ifndef NDEBUG
  uint32_t kraft = 0;
  for (size_t i = 0; i < k; i++) {
    uint8_t d = nbits[leaves[i].second];
    assert(d >= 1 && d <= max_len);
    kraft += uint32_t(1) << (max_len - d);
  }
  assert(kraft == (uint32_t(1) << max_len));
#endif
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

#if FPNGE_AVX512VBMI
  alignas(64) uint8_t short_nbits_lut[64] = {};
  alignas(64) uint8_t short_bits_lut[64] = {};
  alignas(64) uint8_t short_saved_lut[64] = {};
#endif

  alignas(16) uint8_t mid_lowbits[16];
  alignas(16) uint8_t mid_nibble_lo[16];
  alignas(16) uint8_t mid_nibble_hi[16];
  uint8_t mid_nbits;

  uint32_t lz77_length_nbits[259] = {};
  uint32_t lz77_length_bits[259] = {};

  template <typename T>
  static void RunCodeLengthsDP(const uint64_t *freqs, size_t n,
                               const uint8_t *min_limit,
                               const uint8_t *max_limit, size_t precision,
                               size_t max_off, uint64_t freqsum, uint8_t *nbits,
                               T *dynp, uint64_t mid_and_tail_freq = 0,
                               uint8_t *mid_nbits_out = nullptr) {
    const size_t stride = max_off + 1;
    const T infty = static_cast<T>(freqsum * precision);
    std::fill(dynp, dynp + stride * (n + 1), infty);
    dynp[0] = 0;
    for (size_t sym = 0; sym < n; sym++) {
      const T *prev_row = dynp + sym * stride;
      T *cur_row = dynp + (sym + 1) * stride;
      const T f = static_cast<T>(freqs[sym]);
      for (size_t bits = min_limit[sym]; bits <= max_limit[sym]; bits++) {
        const size_t off_delta = size_t(1) << (precision - bits);
        const T add = f * static_cast<T>(bits);
        for (size_t off = 0; off + off_delta <= max_off; off++) {
          T cand = prev_row[off] + add;
          if (cand < cur_row[off + off_delta]) {
            cur_row[off + off_delta] = cand;
          }
        }
      }
    }

    size_t sym = n;
    size_t off = max_off;
    if (mid_nbits_out != nullptr) {
      uint8_t best_mid = 12;
      uint64_t best_cost = ~uint64_t{0};
      for (uint8_t m = 9; m <= 12; m++) {
        // Reserve 2^(12 - m) of 256 Kraft slots for the tail so the canonical
        // mid-code start is always 16-aligned (avoiding any mid_offset).
        size_t tail_slots = size_t(1) << (12 - m);
        size_t cand_off = 256 - tail_slots - (size_t(224) >> (m - 8));
        uint64_t cost = static_cast<uint64_t>(dynp[n * stride + cand_off]) +
                        mid_and_tail_freq * m;
        if (cost < best_cost) {
          best_cost = cost;
          best_mid = m;
          off = cand_off;
        }
      }
      *mid_nbits_out = best_mid;
    }
    while (sym-- > 0) {
      assert(off > 0);
      const T *prev_row = dynp + sym * stride;
      const T cur_val = dynp[(sym + 1) * stride + off];
      const T f = static_cast<T>(freqs[sym]);
      for (size_t bits = min_limit[sym]; bits <= max_limit[sym]; bits++) {
        const size_t off_delta = size_t(1) << (precision - bits);
        if (off_delta <= off &&
            cur_val == prev_row[off - off_delta] + f * static_cast<T>(bits)) {
          off -= off_delta;
          nbits[sym] = bits;
          break;
        }
      }
    }
  }

  // Computes nbits[i] for i <= n, subject to min_limit[i] <= nbits[i] <=
  // max_limit[i], so to minimize sum(nbits[i] * freqs[i]).
  static void ComputeCodeLengths(const uint64_t *freqs, size_t n,
                                 uint8_t *min_limit, uint8_t *max_limit,
                                 uint8_t *nbits, size_t target_slots = 0,
                                 uint64_t mid_and_tail_freq = 0,
                                 uint8_t *mid_nbits_out = nullptr) {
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
    const size_t max_off =
        target_slots ? target_slots : (size_t(1) << precision);
    const size_t total_elems = (max_off + 1) * (n + 1);
    constexpr size_t kMaxStackElems = 34 * 242;
    if (total_elems <= kMaxStackElems && precision > 0 &&
        freqsum < (uint64_t(1) << 31) / precision) {
      uint32_t stack_dp[kMaxStackElems];
      RunCodeLengthsDP(freqs, n, min_limit, max_limit, precision, max_off,
                       freqsum, nbits, stack_dp, mid_and_tail_freq,
                       mid_nbits_out);
    } else {
      std::vector<uint64_t> heap_dp(total_elems);
      RunCodeLengthsDP(freqs, n, min_limit, max_limit, precision, max_off,
                       freqsum, nbits, heap_dp.data(), mid_and_tail_freq,
                       mid_nbits_out);
    }
  }

  void ComputeNBits(const uint64_t *collected_data) {
    uint64_t data[286];

    for (size_t i = 0; i < 286; i++) {
      data[i] = collected_data[i] + kBaselineData[i];
    }

    // Solve DP once over up to 241 Kraft slots for the 33 free symbols,
    // then select m in {9..12} minimizing cost over remaining free/mid/tail
    // slots.
    uint64_t free_data[33];
    uint8_t free_min[33] = {};
    uint8_t free_max[33];
    for (size_t i = 0; i < 33; i++) {
      free_max[i] = 8;
    }
    for (size_t i = 0; i < 16; i++) {
      free_data[i] = data[i];
    }
    for (size_t j = 0; j < 16; j++) {
      free_data[16 + j] = data[240 + j];
    }
    free_data[32] = data[285];

    uint64_t mid_and_tail_freq = 0;
    for (size_t i = 16; i < 240; i++) {
      mid_and_tail_freq += data[i];
    }
    for (size_t i = 256; i < 285; i++) {
      mid_and_tail_freq += data[i];
    }

    uint8_t free_nbits[33] = {};
    uint8_t chosen_mid_nbits = 12;
    ComputeCodeLengths(free_data, 33, free_min, free_max, free_nbits, 256 - 15,
                       mid_and_tail_freq, &chosen_mid_nbits);

    // Compute "extra" code lengths for symbols >= 256, except 285.
    // Allocating 2^(12 - chosen_mid_nbits) out of 256 Kraft slots
    // (tail_base = chosen_mid_nbits - 4) keeps the canonical start code for
    // mid symbols 16-aligned (mid_offset == 0).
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
      nbits[i] = free_nbits[i];
    }
    for (size_t i = 16; i < 240; i++) {
      nbits[i] = chosen_mid_nbits;
    }
    for (size_t i = 0; i < 16; i++) {
      nbits[240 + i] = free_nbits[16 + i];
    }
    uint8_t tail_base = chosen_mid_nbits - 4;
    for (size_t i = 0; i < 29; i++) {
      nbits[256 + i] = tail_base + tail_nbits[i];
    }
    nbits[285] = free_nbits[32];
  }

  void FillNBits() {
    mid_nbits = nbits[16];
    assert(mid_nbits >= 9 && mid_nbits <= 12);
    for (size_t i = 16; i < 240; i++) {
      assert(nbits[i] == mid_nbits);
    }
    for (size_t i = 0; i < 16; i++) {
      first16_nbits[i] = nbits[i];
      last16_nbits_rev[i] = nbits[255 - i];
      first16_saved_nbits[i] = mid_nbits - nbits[i];
      last16_saved_nbits_rev[i] = mid_nbits - nbits[255 - i];
#if FPNGE_AVX512VBMI
      short_nbits_lut[i] = nbits[240 + i];
      short_nbits_lut[16 + i] = nbits[i];
      short_saved_lut[i] = mid_nbits - nbits[240 + i];
      short_saved_lut[16 + i] = first16_saved_nbits[i];
#endif
    }
    // Construct lz77 lookup tables.
    for (size_t i = 0; i < 29; i++) {
      for (size_t j = 0; j < (1U << kLZ77NBits[i]); j++) {
        lz77_length_nbits[kLZ77Base[i] + j] = nbits[257 + i] + kLZ77NBits[i];
      }
    }

    approx_nbits[0] =
        (nbits[0] <= 2)
            ? static_cast<uint8_t>(std::max<int>(1, 2 * nbits[0] - 2))
            : static_cast<uint8_t>(2 * nbits[0]);
    for (size_t i = 1; i < 15; i++) {
      approx_nbits[i] = nbits[i] + nbits[256 - i];
    }
    approx_nbits[15] = static_cast<uint8_t>(2 * mid_nbits);
  }

  void FillBits() {
    uint16_t bits[286];
    ComputeCanonicalCode(nbits, bits);
    for (size_t i = 0; i < 16; i++) {
      first16_bits[i] = bits[i];
      last16_bits_rev[i] = bits[255 - i];
#if FPNGE_AVX512VBMI
      short_bits_lut[i] = bits[240 + i];
      short_bits_lut[16 + i] = bits[i];
#endif
    }
    assert((BitReverse(mid_nbits, bits[16]) & 15) == 0);
    memset(mid_lowbits, 0, sizeof(mid_lowbits));
    const uint16_t low_mask = (1U << (mid_nbits - 4)) - 1;
    for (size_t i = 16; i < 240; i++) {
      mid_lowbits[i >> 4] = static_cast<uint8_t>(bits[i] & low_mask);
    }
    for (size_t j = 0; j < 16; j++) {
      uint16_t rev =
          static_cast<uint16_t>(kBitReverseNibbleLookup[j]) << (mid_nbits - 4);
      mid_nibble_lo[j] = static_cast<uint8_t>(rev & 0xFF);
      mid_nibble_hi[j] = static_cast<uint8_t>(rev >> 8);
    }
#ifndef NDEBUG
    for (size_t i = 16; i < 240; i++) {
      uint8_t lo = mid_lowbits[i >> 4] | mid_nibble_lo[i & 15];
      uint8_t hi = mid_nibble_hi[i & 15];
      assert((uint16_t(lo) | (uint16_t(hi) << 8)) == bits[i]);
    }
#endif
    end_bits = bits[256];
    // Construct lz77 lookup tables.
    for (size_t i = 0; i < 29; i++) {
      for (size_t j = 0; j < (1U << kLZ77NBits[i]); j++) {
        lz77_length_bits[kLZ77Base[i] + j] =
            bits[257 + i] | (j << nbits[257 + i]);
      }
    }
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

struct FullHuffmanTable {
  alignas(64) uint8_t nbits[286];
  alignas(64) uint16_t bits[286];
  alignas(16) uint8_t approx_nbits[16];
#if FPNGE_AVX512VBMI
  alignas(64) uint8_t bits_lo[256];
  alignas(64) uint8_t bits_hi[256];
#else
  alignas(16) uint8_t first16_nbits[16];
  alignas(16) uint8_t last16_nbits_rev[16];
  alignas(16) uint8_t first16_blo[16];
  alignas(16) uint8_t last16_blo_rev[16];
  alignas(16) uint8_t first16_bhi[16];
  alignas(16) uint8_t last16_bhi_rev[16];
  bool short_has_long;
#endif
  uint32_t lz77_length_nbits[259] = {};
  uint32_t lz77_length_bits[259] = {};
  uint16_t end_bits;

  explicit FullHuffmanTable(const uint64_t *collected_data) {
    uint64_t data[286];
    for (size_t i = 0; i < 286; i++) {
      data[i] = collected_data[i] + kBaselineData[i];
    }
    ComputeCodeLengthsLimited(data, 286, 14, nbits);
    ComputeCanonicalCode(nbits, bits, 286);
#if FPNGE_AVX512VBMI
    for (size_t i = 0; i < 256; i++) {
      bits_lo[i] = static_cast<uint8_t>(bits[i] & 0xFF);
      bits_hi[i] = static_cast<uint8_t>(bits[i] >> 8);
    }
#else
    short_has_long = false;
    for (size_t i = 0; i < 16; i++) {
      first16_nbits[i] = nbits[i];
      first16_blo[i] = static_cast<uint8_t>(bits[i] & 0xFF);
      first16_bhi[i] = static_cast<uint8_t>(bits[i] >> 8);
      size_t j = 255 - i;
      last16_nbits_rev[i] = nbits[j];
      last16_blo_rev[i] = static_cast<uint8_t>(bits[j] & 0xFF);
      last16_bhi_rev[i] = static_cast<uint8_t>(bits[j] >> 8);
      if (nbits[i] > 8 || nbits[j] > 8) {
        short_has_long = true;
      }
    }
#endif
    for (size_t i = 0; i < 29; i++) {
      for (size_t j = 0; j < (1U << kLZ77NBits[i]); j++) {
        lz77_length_nbits[kLZ77Base[i] + j] = nbits[257 + i] + kLZ77NBits[i];
        lz77_length_bits[kLZ77Base[i] + j] =
            bits[257 + i] | (j << nbits[257 + i]);
      }
    }
    end_bits = bits[256];
    approx_nbits[0] =
        (nbits[0] <= 2)
            ? static_cast<uint8_t>(std::max<int>(1, 2 * nbits[0] - 2))
            : static_cast<uint8_t>(2 * nbits[0]);
    for (size_t i = 1; i < 15; i++) {
      approx_nbits[i] = nbits[i] + nbits[256 - i];
    }
    uint64_t mid_sum = 0, mid_cnt = 0;
    for (size_t i = 15; i <= 241; i++) {
      mid_sum += data[i] * nbits[i];
      mid_cnt += data[i];
    }
    approx_nbits[15] = static_cast<uint8_t>(
        std::min<uint64_t>(28, (2 * mid_sum + mid_cnt / 2) / mid_cnt));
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

static void WriteHuffmanCode(const uint8_t *nbits,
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
    writer->Write(4, kBitReverseNibbleLookup[nbits[i]]);
  }
  writer->Write(4, 0b1000);
}

#if FPNGE_PCLMUL
alignas(32) static const uint8_t pshufb_shf_table[] = {
    0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a,
    0x8b, 0x8c, 0x8d, 0x8e, 0x8f, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05,
    0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};

class Crc32 {
  __m128i x0, x1, x2, x3;

  static inline __m128i double_xor(__m128i a, __m128i b, __m128i c) {
#if FPNGE_AVX512
    return _mm_ternarylogic_epi32(a, b, c, 0x96);
#else
    return _mm_xor_si128(_mm_xor_si128(a, b), c);
#endif
  }
  static inline __m128i do_one_fold(__m128i src, __m128i data, __m128i k) {
    return double_xor(_mm_clmulepi64_si128(src, k, 0x01),
                      _mm_clmulepi64_si128(src, k, 0x10), data);
  }
  static inline __m128i do_one_fold(__m128i src, __m128i data) {
    return do_one_fold(src, data, _mm_set_epi32(1, 0x54442bd4, 1, 0xc6e41596));
  }

public:
  Crc32() {
    x0 = _mm_cvtsi32_si128(0x9db42487);
    x1 = _mm_setzero_si128();
    x2 = _mm_setzero_si128();
    x3 = _mm_setzero_si128();
  }
  size_t update(const unsigned char *__restrict data, size_t len) {
#if FPNGE_VPCLMULQDQ
    if (len < 64) {
      return 0;
    }
    auto fold512 = [](__m512i src, __m512i d, __m512i k) FORCE_INLINE_LAMBDA {
      return _mm512_ternarylogic_epi32(_mm512_clmulepi64_epi128(src, k, 0x01),
                                       _mm512_clmulepi64_epi128(src, k, 0x10),
                                       d, 0x96);
    };
    const auto k64 =
        _mm512_broadcast_i32x4(_mm_set_epi32(1, 0x54442bd4, 1, 0xc6e41596));
    __m512i v0 = _mm512_castsi128_si512(x0);
    v0 = _mm512_inserti32x4(v0, x1, 1);
    v0 = _mm512_inserti32x4(v0, x2, 2);
    v0 = _mm512_inserti32x4(v0, x3, 3);
    size_t i = 0;
    if (len >= 256) {
      const auto k256 =
          _mm512_broadcast_i32x4(_mm_set_epi32(1, 0x1542778a, 1, 0x322d1430));
      const auto k128 =
          _mm512_broadcast_i32x4(_mm_set_epi32(1, 0xe88ef372, 1, 0x4a7fe880));
      __m512i v[4] = {
          v0,
          _mm512_loadu_si512(reinterpret_cast<const __m512i *>(data)),
          _mm512_loadu_si512(reinterpret_cast<const __m512i *>(data + 64)),
          _mm512_loadu_si512(reinterpret_cast<const __m512i *>(data + 128)),
      };
      i = 192;
      for (; i + 256 <= len; i += 256) {
        for (size_t j = 0; j < 4; ++j) {
          v[j] = fold512(
              v[j],
              _mm512_loadu_si512(
                  reinterpret_cast<const __m512i *>(data + i + j * 64)),
              k256);
        }
      }
      v[2] = fold512(v[0], v[2], k128);
      v[3] = fold512(v[1], v[3], k128);
      v0 = fold512(v[2], v[3], k64);
    }
    for (; i + 64 <= len; i += 64) {
      v0 = fold512(
          v0, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(data + i)),
          k64);
    }
    x0 = _mm512_castsi512_si128(v0);
    x1 = _mm512_extracti32x4_epi32(v0, 1);
    x2 = _mm512_extracti32x4_epi32(v0, 2);
    x3 = _mm512_extracti32x4_epi32(v0, 3);
    return i;
#else
    size_t i = 0;
    if (len >= 128) {
      const auto k128 = _mm_set_epi32(1, 0xe88ef372, 1, 0x4a7fe880);
      __m128i y[8] = {
          x0,
          x1,
          x2,
          x3,
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(data)),
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 0x10)),
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 0x20)),
          _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 0x30)),
      };
      i = 64;
      for (; i + 128 <= len; i += 128) {
        for (size_t j = 0; j < 8; ++j) {
          y[j] = do_one_fold(y[j],
                             _mm_loadu_si128(reinterpret_cast<const __m128i *>(
                                 data + i + j * 16)),
                             k128);
        }
      }
      x0 = do_one_fold(y[0], y[4]);
      x1 = do_one_fold(y[1], y[5]);
      x2 = do_one_fold(y[2], y[6]);
      x3 = do_one_fold(y[3], y[7]);
    }
    for (; i + 64 <= len; i += 64) {
      x0 = do_one_fold(
          x0, _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + i)));
      x1 = do_one_fold(x1, _mm_loadu_si128(reinterpret_cast<const __m128i *>(
                               data + i + 0x10)));
      x2 = do_one_fold(x2, _mm_loadu_si128(reinterpret_cast<const __m128i *>(
                               data + i + 0x20)));
      x3 = do_one_fold(x3, _mm_loadu_si128(reinterpret_cast<const __m128i *>(
                               data + i + 0x30)));
    }
    return i;
#endif
  }
  uint32_t update_final(const unsigned char *__restrict data, size_t len) {
    if (len >= 64) {
      size_t done = update(data, len);
      data += done;
      len -= done;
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

      alignas(16) uint8_t tail[16] = {};
      memcpy(tail, data, len);
      auto t0 = _mm_load_si128(reinterpret_cast<const __m128i *>(tail));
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

    x0 = double_xor(x1, _mm_clmulepi64_si128(x0, k3k4, 0x10),
                    _mm_clmulepi64_si128(x0, k3k4, 0x01));
    x0 = double_xor(x2, _mm_clmulepi64_si128(x0, k3k4, 0x10),
                    _mm_clmulepi64_si128(x0, k3k4, 0x01));
    x0 = double_xor(x3, _mm_clmulepi64_si128(x0, k3k4, 0x10),
                    _mm_clmulepi64_si128(x0, k3k4, 0x01));

    // 3-multiply 96-bit Barrett reduction.
    x0 = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x00),
                       _mm_srli_si128(x0, 8));
    const auto barrett = _mm_set_epi64x(
        static_cast<long long>(0x1db710641ULL),
        static_cast<long long>(0xb4e5b025f7011641ULL));
    x1 = _mm_clmulepi64_si128(x0, barrett, 0x00);
    x1 = _mm_clmulepi64_si128(x1, barrett, 0x10);
    return ~static_cast<uint32_t>(_mm_extract_epi32(_mm_xor_si128(x0, x1), 2));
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
    auto amount = len & ~size_t{7};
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

template <bool odd_lanes_zero = false>
static FORCE_INLINE uint32_t hadd(Vec v) {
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
  if (!odd_lanes_zero) {
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
  }
  return _mm_cvtsi128_si32(sum);
}

static FORCE_INLINE Vec ShiftLeftBytes(Vec v, size_t bpp) {
  using S = DefaultSimd;
  alignas(16) unsigned char tmp[16 + S::kWidth];
  _mm_store_si128(reinterpret_cast<__m128i *>(tmp), _mm_setzero_si128());
  S::storeu(tmp + 16, v);
  return S::loadu(tmp + 16 - bpp);
}

static FORCE_INLINE Vec ShiftRightBytes(Vec v, size_t shift) {
  using S = DefaultSimd;
  alignas(S::kWidth) unsigned char tmp[S::kWidth * 2];
  S::store(tmp, v);
  S::store(tmp + S::kWidth, S::setzero());
  return S::loadu(tmp + shift);
}

template <size_t predictor>
static FORCE_INLINE Vec PredictVecRaw(Vec data, Vec top, Vec left, Vec c) {
  using S = DefaultSimd;
  (void)top;
  (void)left;
  (void)c;
  if (predictor == 0) {
    return data;
  } else if (predictor == 1) {
    return S::sub_epi8(data, left);
  } else if (predictor == 2) {
    return S::sub_epi8(data, top);
  } else if (predictor == 3) {
    auto pred = S::sub_epi8(S::add_epi8(top, left), S::avg_epu8(top, left));
    return S::sub_epi8(data, pred);
  } else {
    auto a = S::min_epu8(left, top);
    auto b = S::max_epu8(left, top);

    auto pa = S::subs_epu8(b, c);
    auto pb = S::subs_epu8(c, a);

#if FPNGE_AVX512
    auto d_ba = S::subs_epu8(pb, pa);
    auto d_ab = S::subs_epu8(pa, pb);
    auto use_a = _mm512_cmple_epu8_mask(pa, d_ba);
    auto use_b = _mm512_cmple_epu8_mask(pb, d_ab);
    auto pred = S::mask_mov_epi8(S::mask_mov_epi8(c, use_b, b), use_a, a);
#else
    auto min_pab = S::min_epu8(pa, pb);
    auto pc = S::sub_epi8(S::max_epu8(pa, pb), min_pab);

    auto min_pabc = S::min_epu8(min_pab, pc);
    auto use_a = S::cmpeq_epi8(min_pabc, pa);
    auto use_b = S::cmpeq_epi8(min_pabc, pb);

    auto pred = S::blendv_epi8(S::blendv_epi8(c, b, use_b), a, use_a);
#endif
    return S::sub_epi8(data, pred);
  }
}

template <size_t predictor, bool is_first = false>
static FORCE_INLINE Vec PredictVec(const unsigned char *cur,
                                   const unsigned char *top, size_t bpp,
                                   size_t off) {
  using S = DefaultSimd;
  auto data = S::loadu(cur + off);
  if (predictor == 0) {
    return data;
  }
  auto zero = S::setzero();
  auto topv = (predictor >= 2) ? S::loadu(top + off) : zero;
  if (predictor == 2) {
    return S::sub_epi8(data, topv);
  }
  ptrdiff_t loff = static_cast<ptrdiff_t>(off) - static_cast<ptrdiff_t>(bpp);
  auto left = is_first ? ShiftLeftBytes(data, bpp) : S::loadu(cur + loff);
  auto tl = (predictor == 4)
                ? (is_first ? ShiftLeftBytes(topv, bpp) : S::loadu(top + loff))
                : zero;
  return PredictVecRaw<predictor>(data, topv, left, tl);
}

template <size_t predictor>
static FORCE_INLINE Vec PredictTailVec(const unsigned char *cur,
                                       const unsigned char *top, size_t bpp,
                                       size_t bytes_per_line, size_t i) {
  using S = DefaultSimd;
  if (bytes_per_line < S::kWidth + bpp) {
    return (i == 0) ? PredictVec<predictor, true>(cur, top, bpp, 0)
                    : PredictVec<predictor, false>(cur, top, bpp, i);
  }
  size_t shift = S::kWidth - (bytes_per_line - i);
  return ShiftRightBytes(
      PredictVec<predictor, false>(cur, top, bpp, bytes_per_line - S::kWidth),
      shift);
}

alignas(kSimdWidth) constexpr int32_t _kMaskVec[] = {0,  0,  0,  0,
#if FPNGE_AVX2
                                                     0,  0,  0,  0,
#endif
#if FPNGE_AVX512
                                                     0,  0,  0,  0,
                                                     0,  0,  0,  0,
                                                     -1, -1, -1, -1,
                                                     -1, -1, -1, -1,
#endif
#if FPNGE_AVX2
                                                     -1, -1, -1, -1,
#endif
                                                     -1, -1, -1, -1};
static const uint8_t *kMaskVec =
    reinterpret_cast<const uint8_t *>(_kMaskVec) + kSimdWidth;

template <size_t predictor, typename CB_FULL, typename CB_PARTIAL,
          typename CB_ADL, typename CB_RLE, typename CB_MIXED>
static FORCE_INLINE void
ProcessRow(size_t bytes_per_line, const unsigned char *current_row_buf,
           const unsigned char *top_buf, size_t bpp, CB_FULL &&cb_full,
           CB_PARTIAL &&cb_partial, CB_ADL &&cb_adl, CB_RLE &&cb_rle,
           CB_MIXED &&cb_mixed) {
  using S = DefaultSimd;
  using LaneMask = S::LaneMask;
  constexpr LaneMask kLaneLo = S::kLaneLo;
  constexpr LaneMask kLaneHi = kLaneLo << 15;
  size_t run = 0;
  size_t i = 0;
  auto handle_full = [&](Vec pdata, size_t off) FORCE_INLINE_LAMBDA {
    LaneMask nz = S::nonzero_mask(pdata);
    if (nz == 0) {
      run += S::kWidth;
      cb_adl(pdata, S::kWidth, off, true);
      return;
    } else if ((((nz - kLaneLo) & ~nz) & kLaneHi) == 0) {
      if (run != 0) {
        cb_rle(run);
        run = 0;
      }
      cb_full(pdata);
    } else {
      cb_mixed(pdata, nz, run);
    }
    cb_adl(pdata, S::kWidth, off, false);
  };
  if (S::kWidth <= bytes_per_line) {
    handle_full(PredictVec<predictor, true>(current_row_buf, top_buf, bpp, 0),
                0);
    i = S::kWidth;
  }
  for (; i + S::kWidth <= bytes_per_line; i += S::kWidth) {
    handle_full(PredictVec<predictor, false>(current_row_buf, top_buf, bpp, i),
                i);
  }
  size_t bytes_remaining = bytes_per_line - i;
  if (bytes_remaining) {
    auto pdata =
        PredictTailVec<predictor>(current_row_buf, top_buf, bpp, bytes_per_line,
                                  i);
    LaneMask nz = S::nonzero_mask(pdata);
    for (size_t off = 0; off < bytes_remaining; off += 16) {
      size_t len = std::min<size_t>(16, bytes_remaining - off);
      uint32_t mask = (1u << len) - 1;
      if ((static_cast<uint32_t>(nz >> off) & mask) == 0 && run + len >= 16) {
        run += len;
      } else {
        if (run != 0) {
          cb_rle(run);
          run = 0;
        }
        cb_partial(S::zext128(S::extract128(pdata, off / 16)), len);
      }
    }
    cb_adl(pdata, bytes_remaining, i, false);
  }
  if (run != 0) {
    cb_rle(run);
  }
}

template <size_t predictor, typename CB_FULL, typename CB_PARTIAL,
          typename CB_ADL, typename CB_RLE>
static FORCE_INLINE void
ProcessRow(size_t bytes_per_line, const unsigned char *current_row_buf,
           const unsigned char *top_buf, size_t bpp, CB_FULL &&cb_full,
           CB_PARTIAL &&cb_partial, CB_ADL &&cb_adl, CB_RLE &&cb_rle) {
  using S = DefaultSimd;
  ProcessRow<predictor>(
      bytes_per_line, current_row_buf, top_buf, bpp, cb_full, cb_partial,
      cb_adl, cb_rle,
      [&](const Vec pdata, S::LaneMask nz, size_t &run) FORCE_INLINE_LAMBDA {
#if FPNGE_AVX512
        for (size_t lane = 0; lane < 4; ++lane) {
          if (uint16_t(nz >> (lane * 16)) == 0) {
            run += 16;
          } else {
            if (run != 0) {
              cb_rle(run);
              run = 0;
            }
            cb_partial(S::zext128(S::extract128(pdata, lane)), 16);
          }
        }
#elif FPNGE_AVX2
        if ((nz & 0xFFFFu) == 0) {
          cb_rle(run + 16);
          run = 0;
          cb_partial(S::zext128(_mm256_extracti128_si256(pdata, 1)), 16);
        } else {
          if (run != 0) {
            cb_rle(run);
          }
          cb_partial(pdata, 16);
          run = 16;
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
static void ProcessRow(uint8_t predictor, size_t bytes_per_line,
                       const unsigned char *current_row_buf,
                       const unsigned char *top_buf, size_t bpp,
                       CB_FULL &&cb_full, CB_PARTIAL &&cb_partial,
                       CB_ADL &&cb_adl, CB_RLE &&cb_rle) {
  if (predictor == 1) {
    ProcessRow<1>(bytes_per_line, current_row_buf, top_buf, bpp, cb_full,
                  cb_partial, cb_adl, cb_rle);
  } else if (predictor == 2) {
    ProcessRow<2>(bytes_per_line, current_row_buf, top_buf, bpp, cb_full,
                  cb_partial, cb_adl, cb_rle);
  } else if (predictor == 3) {
    ProcessRow<3>(bytes_per_line, current_row_buf, top_buf, bpp, cb_full,
                  cb_partial, cb_adl, cb_rle);
  } else if (predictor == 4) {
    ProcessRow<4>(bytes_per_line, current_row_buf, top_buf, bpp, cb_full,
                  cb_partial, cb_adl, cb_rle);
  } else {
    assert(predictor == 0);
    ProcessRow<0>(bytes_per_line, current_row_buf, top_buf, bpp, cb_full,
                  cb_partial, cb_adl, cb_rle);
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

struct CostLuts {
  using S = DefaultSimd;
#if FPNGE_AVX512VBMI
  __m512i short_saved;
  explicit FORCE_INLINE CostLuts(const HuffmanTable &table)
      : short_saved(S::load(table.short_saved_lut)) {}
  FORCE_INLINE Vec LookupSavedMask(Vec bytes, S::Mask active) const {
    auto shifted = S::add_epi8(bytes, S::set1_epi8(16));
    S::Mask is_short =
        _mm512_cmplt_epu8_mask(shifted, S::set1_epi8(32)) & active;
    return _mm512_maskz_permutexvar_epi8(is_short, shifted, short_saved);
  }
  FORCE_INLINE Vec LookupSavedFull(Vec bytes) const {
    auto shifted = S::add_epi8(bytes, S::set1_epi8(16));
    S::Mask is_short = _mm512_cmplt_epu8_mask(shifted, S::set1_epi8(32));
    return _mm512_maskz_permutexvar_epi8(is_short, shifted, short_saved);
  }
#else
  Vec first16_saved, last16_saved_rev;
  explicit FORCE_INLINE CostLuts(const HuffmanTable &table)
      : first16_saved(S::bcast128(
            _mm_load_si128((const __m128i *)table.first16_saved_nbits))),
        last16_saved_rev(S::bcast128(
            _mm_load_si128((const __m128i *)table.last16_saved_nbits_rev))) {}
  FORCE_INLINE Vec LookupSavedFull(Vec bytes) const {
    auto idx_lo = S::adds_epu8(bytes, S::set1_epi8(0x70));
    auto idx_hi =
        S::adds_epu8(S::bit_xor(bytes, S::set1_epi8(-1)), S::set1_epi8(0x70));
    return S::bit_or(S::shuffle_epi8(first16_saved, idx_lo),
                     S::shuffle_epi8(last16_saved_rev, idx_hi));
  }
#if FPNGE_AVX512
  FORCE_INLINE Vec LookupSavedMask(Vec bytes, S::Mask active) const {
    auto idx_lo = S::adds_epu8(bytes, S::set1_epi8(0x70));
    auto idx_hi =
        S::adds_epu8(S::bit_xor(bytes, S::set1_epi8(-1)), S::set1_epi8(0x70));
    return S::bit_or(S::maskz_shuffle_epi8(active, first16_saved, idx_lo),
                     S::maskz_shuffle_epi8(active, last16_saved_rev, idx_hi));
  }
#else
  FORCE_INLINE Vec LookupSavedPartial(Vec bytes, size_t len) const {
    auto maskv = S::loadu(kMaskVec - len);
    auto idx_lo = S::bit_or(S::adds_epu8(bytes, S::set1_epi8(0x70)), maskv);
    auto idx_hi = S::bit_or(
        S::adds_epu8(S::bit_xor(bytes, S::set1_epi8(-1)), S::set1_epi8(0x70)),
        maskv);
    return S::bit_or(S::shuffle_epi8(first16_saved, idx_lo),
                     S::shuffle_epi8(last16_saved_rev, idx_hi));
  }
#endif
#endif
};

template <size_t W = kSimdWidth>
static FORCE_INLINE void
PackBitsLong(typename Simd<W>::Vec nbits, typename Simd<W>::Vec bits_lo,
             typename Simd<W>::Vec bits_hi, uint32_t *nbits_a,
             uint64_t *bits_a) {
  using S = Simd<W>;
  auto nbits0 = S::unpacklo_epi8(nbits, S::setzero());
  auto nbits1 = S::unpackhi_epi8(nbits, S::setzero());
  typename S::Vec bits0 = S::unpacklo_epi8(bits_lo, bits_hi);
  typename S::Vec bits1 = S::unpackhi_epi8(bits_lo, bits_hi);

  // 16 -> 32
  auto nbits0_32_lo = S::bit_and(nbits0, S::set1_epi32(0xFFFF));
  auto nbits1_32_lo = S::bit_and(nbits1, S::set1_epi32(0xFFFF));

  auto bits0_32_lo = S::bit_and(bits0, S::set1_epi32(0xFFFF));
  auto bits1_32_lo = S::bit_and(bits1, S::set1_epi32(0xFFFF));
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
      _mm_castps_si128(_mm_cvtepi32_ps(_mm_srli_epi32(bits0, 16)));
  auto bits1_32_hi =
      _mm_castps_si128(_mm_cvtepi32_ps(_mm_srli_epi32(bits1, 16)));

  // add shift amount to the exponent
  bits0_32_hi = _mm_add_epi32(bits0_32_hi, _mm_slli_epi32(nbits0_32_lo, 23));
  bits1_32_hi = _mm_add_epi32(bits1_32_hi, _mm_slli_epi32(nbits1_32_lo, 23));

  bits0_32_hi = _mm_cvttps_epi32(_mm_castsi128_ps(bits0_32_hi));
  bits1_32_hi = _mm_cvttps_epi32(_mm_castsi128_ps(bits1_32_hi));
#endif

  nbits0 = S::madd_epi16(nbits0, S::set1_epi16(1));
  nbits1 = S::madd_epi16(nbits1, S::set1_epi16(1));
  auto bits0_32 = S::bit_or(bits0_32_lo, bits0_32_hi);
  auto bits1_32 = S::bit_or(bits1_32_lo, bits1_32_hi);

  // 32 -> 64
#if FPNGE_AVX2
  auto nbits_inv0_64_lo = S::subs_epu8(S::set1_epi64(32), nbits0);
  auto nbits_inv1_64_lo = S::subs_epu8(S::set1_epi64(32), nbits1);
  bits0 = S::sllv_epi32(bits0_32, nbits_inv0_64_lo);
  bits1 = S::sllv_epi32(bits1_32, nbits_inv1_64_lo);
  bits0 = S::srlv_epi64(bits0, nbits_inv0_64_lo);
  bits1 = S::srlv_epi64(bits1, nbits_inv1_64_lo);
#else
  auto nbits0_64_lo = _mm_and_si128(nbits0, _mm_set1_epi64x(0xFFFFFFFF));
  auto nbits1_64_lo = _mm_and_si128(nbits1, _mm_set1_epi64x(0xFFFFFFFF));
  // just do two shifts for SSE variant
  auto bits0_64_lo = _mm_and_si128(bits0_32, _mm_set1_epi64x(0xFFFFFFFF));
  auto bits1_64_lo = _mm_and_si128(bits1_32, _mm_set1_epi64x(0xFFFFFFFF));
  auto bits0_64_hi = _mm_srli_epi64(bits0_32, 32);
  auto bits1_64_hi = _mm_srli_epi64(bits1_32, 32);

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

  bits0 = _mm_or_si128(bits0_64_lo, bits0_64_hi);
  bits1 = _mm_or_si128(bits1_64_lo, bits1_64_hi);
#endif

  auto bit_count = S::maddubs_epi16(nbits, S::set1_epi8(1));
  auto nbits01 = S::madd_epi16(bit_count, S::set1_epi16(1));

  // nbits_a <= 56 as we have at most 14 bits per symbol (56 + 7 = 63 < 64),
  // so the call to the writer is safe.
  S::store(nbits_a, nbits01);
  S::store(bits_a, bits0);
  S::store(reinterpret_cast<typename S::Vec *>(bits_a) + 1, bits1);
}

template <size_t W = kSimdWidth>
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
template <size_t W = kSimdWidth>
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
  auto bits_hi =
      S::mulhi_epu16(S::bit_andnot(S::set1_epi16(0xff), bits), prod);
  bits_hi = S::add_epi16(bits_hi, bits_hi); // fix under-shifting
  bits = S::bit_or(S::bit_and(bits, S::set1_epi16(0xff)), bits_hi);
  nbits = S::maddubs_epi16(nbits, S::set1_epi8(1));

  // 16 -> 32
  auto nbits_32_lo = S::bit_and(nbits, S::set1_epi32(0xFFFF));
  auto bits_32_lo = S::bit_and(bits, S::set1_epi32(0xFFFF));
  auto bits_32_hi = S::template srli_epi32<16>(bits);
#if FPNGE_AVX2
  bits_32_hi = S::sllv_epi32(bits_32_hi, nbits_32_lo);
#else
  // need to avoid overflow when converting float -> int, because it converts to
  // a signed int; do this by offsetting the shift by 1 (without wrap-below-0
  // on zero-length partial-tail lanes).
  nbits_32_lo = _mm_subs_epu16(nbits_32_lo, _mm_set1_epi32(1));
  bits_32_hi = _mm_castps_si128(_mm_cvtepi32_ps(bits_32_hi));
  bits_32_hi = _mm_add_epi32(bits_32_hi, _mm_slli_epi32(nbits_32_lo, 23));
  bits_32_hi = _mm_cvttps_epi32(_mm_castsi128_ps(bits_32_hi));
  bits_32_hi = _mm_add_epi32(bits_32_hi, bits_32_hi); // fix under-shifting
#endif
  nbits = S::madd_epi16(nbits, S::set1_epi16(1));
  bits = S::bit_or(bits_32_lo, bits_32_hi);

  // 32 -> 64
#if FPNGE_AVX2
  auto nbits_inv_64_lo = S::subs_epu8(S::set1_epi64(32), nbits);
  bits = S::sllv_epi32(bits, nbits_inv_64_lo);
  bits = S::srlv_epi64(bits, nbits_inv_64_lo);
#else
  auto nbits_64_lo = _mm_and_si128(nbits, _mm_set1_epi64x(0xFFFFFFFF));
  auto bits_64_lo = _mm_and_si128(bits, _mm_set1_epi64x(0xFFFFFFFF));
  auto bits_64_hi = _mm_srli_epi64(bits, 32);
  bits_64_hi = _mm_blend_epi16(
      _mm_sll_epi64(bits_64_hi, nbits_64_lo),
      _mm_sll_epi64(bits_64_hi, _mm_unpackhi_epi64(nbits_64_lo, nbits_64_lo)),
      0xf0);
  bits = _mm_or_si128(bits_64_lo, bits_64_hi);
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

template <size_t W = kSimdWidth>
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

static FORCE_INLINE Vec ApproxCostVec(Vec pdata, Vec bit_costs) {
  using S = DefaultSimd;
  return S::shuffle_epi8(bit_costs,
                         S::min_epu8(S::abs_epi8(pdata), S::set1_epi8(15)));
}
static FORCE_INLINE void AddApproxCost(Vec &total, Vec pdata, Vec bit_costs,
                                       Vec maskv) {
  using S = DefaultSimd;
  auto cost = ApproxCostVec(pdata, bit_costs);
  auto cost_mask = S::bit_and(maskv, cost);
  total = S::add_epi64(total, S::sad_epu8(cost, cost_mask));
}

static FORCE_INLINE void PredictAll4(Vec cur, Vec top, Vec left, Vec tl,
                                     Vec p[4]) {
  p[0] = PredictVecRaw<1>(cur, top, left, tl);
  p[1] = PredictVecRaw<2>(cur, top, left, tl);
  p[2] = PredictVecRaw<3>(cur, top, left, tl);
  p[3] = PredictVecRaw<4>(cur, top, left, tl);
}

static FORCE_INLINE void PredictTailAll4(const unsigned char *cur_row,
                                         const unsigned char *top_row,
                                         size_t bpp, size_t bytes_per_line,
                                         size_t i, Vec p[4]) {
  using S = DefaultSimd;
  bool shift_tail = bytes_per_line >= S::kWidth + bpp;
  size_t off = shift_tail ? (bytes_per_line - S::kWidth) : i;
  Vec cur = S::loadu(cur_row + off);
  Vec top = S::loadu(top_row + off);
  Vec left, tl;
  if (!shift_tail && off == 0) {
    left = ShiftLeftBytes(cur, bpp);
    tl = ShiftLeftBytes(top, bpp);
  } else {
    ptrdiff_t loff = static_cast<ptrdiff_t>(off) - static_cast<ptrdiff_t>(bpp);
    left = S::loadu(cur_row + loff);
    tl = S::loadu(top_row + loff);
  }
  PredictAll4(cur, top, left, tl, p);
  if (shift_tail) {
    size_t shift = S::kWidth - (bytes_per_line - i);
    for (int k = 0; k < 4; ++k) {
      p[k] = ShiftRightBytes(p[k], shift);
    }
  }
}

static uint8_t SelectPredictorApprox(
    size_t bytes_per_line, const unsigned char *__restrict current_row_buf,
    const unsigned char *__restrict top_buf, size_t bpp,
    unsigned char *__restrict paeth_data, const uint8_t approx_nbits[16]) {
  using S = DefaultSimd;
  const auto vzero = S::setzero();
  const auto bit_costs =
      S::bcast128(_mm_load_si128((const __m128i *)(approx_nbits)));
  size_t i = 0;
  Vec cost[4] = {vzero, vzero, vzero, vzero};
  Vec p[4];

  if (S::kWidth <= bytes_per_line) {
    auto cur = S::loadu(current_row_buf);
    auto top = S::loadu(top_buf);
    PredictAll4(cur, top, ShiftLeftBytes(cur, bpp), ShiftLeftBytes(top, bpp), p);
    for (int k = 0; k < 4; ++k) {
      cost[k] = S::sad_epu8(ApproxCostVec(p[k], bit_costs), vzero);
    }
    S::store(paeth_data, p[3]);
    i = S::kWidth;
  }

  // Batch 8 vectors in uint8_t accumulators (8 * 28 = 224 <= 255).
  const size_t full_end = bytes_per_line & ~(S::kWidth - 1);
  while (i < full_end) {
    Vec acc[4] = {vzero, vzero, vzero, vzero};
    size_t blk_end = std::min(full_end, i + 8 * S::kWidth);
    for (; i < blk_end; i += S::kWidth) {
      ptrdiff_t loff = static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(bpp);
      auto cur = S::loadu(current_row_buf + i);
      auto top = S::loadu(top_buf + i);
      auto left = S::loadu(current_row_buf + loff);
      auto tl = S::loadu(top_buf + loff);
      PredictAll4(cur, top, left, tl, p);
      for (int k = 0; k < 4; ++k) {
        acc[k] = S::add_epi8(acc[k], ApproxCostVec(p[k], bit_costs));
      }
      S::store(paeth_data + i, p[3]);
    }
    for (int k = 0; k < 4; ++k) {
      cost[k] = S::add_epi64(cost[k], S::sad_epu8(acc[k], vzero));
    }
  }

  size_t bytes_remaining = bytes_per_line - i;
  if (bytes_remaining) {
    auto maskv = S::loadu(kMaskVec - bytes_remaining);
    PredictTailAll4(current_row_buf, top_buf, bpp, bytes_per_line, i, p);
    for (int k = 0; k < 4; ++k) {
      AddApproxCost(cost[k], p[k], bit_costs, maskv);
    }
    S::store(paeth_data + i, p[3]);
  }

  uint8_t predictor = 1;
  size_t best_cost = hadd<true>(cost[0]);
  for (uint8_t k = 1; k < 4; ++k) {
    size_t c = hadd<true>(cost[k]);
    if (c < best_cost) {
      best_cost = c;
      predictor = k + 1;
    }
  }
  return predictor;
}

static uint8_t SelectPredictor(size_t bytes_per_line,
                               const unsigned char *__restrict current_row_buf,
                               const unsigned char *__restrict top_buf,
                               size_t bpp, unsigned char *__restrict paeth_data,
                               const HuffmanTable &table,
                               const struct FPNGEOptions *options) {
  using S = DefaultSimd;
  if (options->predictor <= 4) {
    return options->predictor;
  }
  const auto vzero = S::setzero();
  if (options->predictor == FPNGE_PREDICTOR_APPROX) {
    return SelectPredictorApprox(bytes_per_line, current_row_buf, top_buf, bpp,
                                 paeth_data, table.approx_nbits);
  }

  // Fused single-pass 4-predictor exact evaluation with 16-byte aligned RLE
  // and 16-vector uint8_t batching (max saved <= 11 -> 16 * 11 = 176 <= 255).
  assert(options->predictor == FPNGE_PREDICTOR_BEST);
  const CostLuts luts(table);
  using LaneMask = typename S::LaneMask;
  constexpr LaneMask kLaneLo = S::kLaneLo;
  constexpr LaneMask kLaneHi = kLaneLo << 15;

  struct PredState {
    Vec saved;
    size_t run;
    size_t rle;
    size_t nrle;
  };
  PredState st[4];
  for (auto &ps : st) {
    ps = {vzero, 0, 0, 0};
  }

  auto flush_rle = [&](size_t run, size_t &cost_rle) FORCE_INLINE_LAMBDA {
    cost_rle += table.first16_nbits[0];
    ForAllRLESymbols(run, [&](size_t len, size_t count) {
      cost_rle += (1 + table.lz77_length_nbits[len]) * count;
    });
  };

  auto eval_full_vec = [&](Vec bytes, Vec &acc,
                           PredState &ps) FORCE_INLINE_LAMBDA {
    LaneMask nz = S::nonzero_mask(bytes);
    if (nz == 0) {
      ps.run += S::kWidth;
      return;
    } else if ((((nz - kLaneLo) & ~nz) & kLaneHi) != 0) {
#if FPNGE_AVX512
      typename S::Mask active = 0;
      for (size_t lane = 0; lane < 4; ++lane) {
        if (uint16_t(nz >> (lane * 16)) == 0) {
          ps.run += 16;
        } else {
          if (ps.run != 0) {
            flush_rle(ps.run, ps.rle);
            ps.run = 0;
          }
          active |= (typename S::Mask(0xFFFFu) << (lane * 16));
          ps.nrle += 16;
        }
      }
      acc = S::add_epi8(acc, luts.LookupSavedMask(bytes, active));
#elif FPNGE_AVX2
      if ((nz & 0xFFFFu) == 0) {
        flush_rle(ps.run + 16, ps.rle);
        ps.run = 0;
        acc = S::add_epi8(
            acc, luts.LookupSavedPartial(
                     S::zext128(_mm256_extracti128_si256(bytes, 1)), 16));
        ps.nrle += 16;
      } else {
        if (ps.run != 0) {
          flush_rle(ps.run, ps.rle);
        }
        acc = S::add_epi8(acc, luts.LookupSavedPartial(bytes, 16));
        ps.nrle += 16;
        ps.run = 16;
      }
#endif
      return;
    }
    if (ps.run != 0) {
      flush_rle(ps.run, ps.rle);
      ps.run = 0;
    }
    acc = S::add_epi8(acc, luts.LookupSavedFull(bytes));
    ps.nrle += S::kWidth;
  };

  auto eval_tail_vec = [&](Vec bytes, size_t bytes_rem,
                           PredState &ps) FORCE_INLINE_LAMBDA {
    LaneMask nz = S::nonzero_mask(bytes);
#if FPNGE_AVX512
    typename S::Mask active = 0;
    for (size_t off = 0; off < bytes_rem; off += 16) {
      size_t len = std::min<size_t>(16, bytes_rem - off);
      uint32_t mask = (1u << len) - 1;
      if ((static_cast<uint32_t>(nz >> off) & mask) == 0 && ps.run + len >= 16) {
        ps.run += len;
      } else {
        if (ps.run != 0) {
          flush_rle(ps.run, ps.rle);
          ps.run = 0;
        }
        active |= (typename S::Mask(mask) << off);
        ps.nrle += len;
      }
    }
    if (active) {
      ps.saved = S::add_epi32(
          ps.saved, S::sad_epu8(luts.LookupSavedMask(bytes, active), vzero));
    }
#else
    Vec acc = vzero;
    for (size_t off = 0; off < bytes_rem; off += 16) {
      size_t len = std::min<size_t>(16, bytes_rem - off);
      uint32_t mask = (1u << len) - 1;
      if ((static_cast<uint32_t>(nz >> off) & mask) == 0 && ps.run + len >= 16) {
        ps.run += len;
      } else {
        if (ps.run != 0) {
          flush_rle(ps.run, ps.rle);
          ps.run = 0;
        }
        acc = S::add_epi8(
            acc, luts.LookupSavedPartial(
                     S::zext128(S::extract128(bytes, off / 16)), len));
        ps.nrle += len;
      }
    }
    ps.saved = S::add_epi32(ps.saved, S::sad_epu8(acc, vzero));
#endif
  };

  Vec p[4];
  size_t i = 0;
  if (S::kWidth <= bytes_per_line) {
    Vec acc[4] = {vzero, vzero, vzero, vzero};
    auto cur = S::loadu(current_row_buf);
    auto top = S::loadu(top_buf);
    PredictAll4(cur, top, ShiftLeftBytes(cur, bpp), ShiftLeftBytes(top, bpp), p);
    S::store(paeth_data, p[3]);
    for (int k = 0; k < 4; ++k) {
      eval_full_vec(p[k], acc[k], st[k]);
      st[k].saved = S::add_epi32(st[k].saved, S::sad_epu8(acc[k], vzero));
    }
    i = S::kWidth;
  }

  const size_t full_end_best = bytes_per_line & ~(S::kWidth - 1);
  while (i < full_end_best) {
    Vec acc[4] = {vzero, vzero, vzero, vzero};
    size_t blk_end = std::min(full_end_best, i + 16 * S::kWidth);
    for (; i < blk_end; i += S::kWidth) {
      ptrdiff_t loff = static_cast<ptrdiff_t>(i) - static_cast<ptrdiff_t>(bpp);
      auto cur = S::loadu(current_row_buf + i);
      auto top = S::loadu(top_buf + i);
      auto left = S::loadu(current_row_buf + loff);
      auto tl = S::loadu(top_buf + loff);
      PredictAll4(cur, top, left, tl, p);
      S::store(paeth_data + i, p[3]);
      for (int k = 0; k < 4; ++k) {
        eval_full_vec(p[k], acc[k], st[k]);
      }
    }
    for (int k = 0; k < 4; ++k) {
      st[k].saved = S::add_epi32(st[k].saved, S::sad_epu8(acc[k], vzero));
    }
  }

  size_t bytes_rem = bytes_per_line - i;
  if (bytes_rem) {
    PredictTailAll4(current_row_buf, top_buf, bpp, bytes_per_line, i, p);
    S::store(paeth_data + i, p[3]);
    for (int k = 0; k < 4; ++k) {
      eval_tail_vec(p[k], bytes_rem, st[k]);
    }
  }
  for (int k = 0; k < 4; ++k) {
    if (st[k].run) {
      flush_rle(st[k].run, st[k].rle);
    }
  }

  uint8_t predictor = 1;
  size_t best_cost =
      st[0].rle + st[0].nrle * table.mid_nbits - hadd<true>(st[0].saved);
  for (uint8_t k = 1; k < 4; ++k) {
    size_t c =
        st[k].rle + st[k].nrle * table.mid_nbits - hadd<true>(st[k].saved);
    if (c < best_cost) {
      best_cost = c;
      predictor = k + 1;
    }
  }
  return predictor;
}

template <size_t W = kSimdWidth> struct EncodeLuts {
  using S = Simd<W>;
  using V = typename S::Vec;
  V first16_nbits, last16_nbits_rev;
  V first16_bits, last16_bits_rev;
  V mid_lowbits, mid_nibble_lo, mid_nibble_hi, mid_nbits;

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
        mid_nibble_lo(
            S::bcast128(_mm_load_si128((const __m128i *)table.mid_nibble_lo))),
        mid_nibble_hi(
            S::bcast128(_mm_load_si128((const __m128i *)table.mid_nibble_hi))),
        mid_nbits(S::set1_epi8(table.mid_nbits)) {}

  template <bool is_partial>
  FORCE_INLINE bool Lookup(V bytes, size_t bytes_in_vec, V &nbits, V &bits_lo,
                           V &bits_hi) const {
#if FPNGE_AVX512
    auto idx_lo = S::adds_epu8(bytes, S::set1_epi8(0x70));
    auto idx_hi =
        S::adds_epu8(S::bit_xor(bytes, S::set1_epi8(-1)), S::set1_epi8(0x70));
    typename S::Mask active = S::kAllMask;
    if (is_partial) {
      assert(bytes_in_vec >= 1 && bytes_in_vec <= W);
      active = S::active_mask(bytes_in_vec);
      nbits = S::bit_or(S::maskz_shuffle_epi8(active, first16_nbits, idx_lo),
                        S::maskz_shuffle_epi8(active, last16_nbits_rev, idx_hi));
      bits_lo =
          S::bit_or(S::maskz_shuffle_epi8(active, first16_bits, idx_lo),
                    S::maskz_shuffle_epi8(active, last16_bits_rev, idx_hi));
    } else {
      nbits = S::bit_or(S::shuffle_epi8(first16_nbits, idx_lo),
                        S::shuffle_epi8(last16_nbits_rev, idx_hi));
      bits_lo = S::bit_or(S::shuffle_epi8(first16_bits, idx_lo),
                          S::shuffle_epi8(last16_bits_rev, idx_hi));
    }
    typename S::Mask is_mid_mask = S::movepi8_mask(S::bit_and(idx_lo, idx_hi));
    if (is_partial) {
      is_mid_mask &= active;
    }
    if (is_mid_mask != 0) {
      auto idx_mid_lo =
          S::bit_and(S::template srli_epi16<4>(bytes), S::set1_epi8(0x0F));
      auto idx_mid_hi = S::bit_and(bytes, S::set1_epi8(0x0F));
      auto mid_lo = S::bit_or(S::shuffle_epi8(mid_lowbits, idx_mid_lo),
                              S::shuffle_epi8(mid_nibble_lo, idx_mid_hi));
      bits_lo = S::mask_mov_epi8(bits_lo, is_mid_mask, mid_lo);
      bits_hi = S::maskz_shuffle_epi8(is_mid_mask, mid_nibble_hi, idx_mid_hi);
      nbits = S::mask_mov_epi8(nbits, is_mid_mask, mid_nbits);
      return true;
    }
    return false;
#else
    V maskv = is_partial ? S::loadu(kMaskVec - bytes_in_vec) : S::setzero();
    auto idx_lo = S::adds_epu8(bytes, S::set1_epi8(0x70));
    auto idx_hi =
        S::adds_epu8(S::bit_xor(bytes, S::set1_epi8(-1)), S::set1_epi8(0x70));
    if (is_partial) {
      idx_lo = S::bit_or(idx_lo, maskv);
      idx_hi = S::bit_or(idx_hi, maskv);
    }

    nbits = S::bit_or(S::shuffle_epi8(first16_nbits, idx_lo),
                      S::shuffle_epi8(last16_nbits_rev, idx_hi));
    bits_lo = S::bit_or(S::shuffle_epi8(first16_bits, idx_lo),
                        S::shuffle_epi8(last16_bits_rev, idx_hi));
    auto is_mid = S::bit_and(idx_lo, idx_hi);
    if (is_partial) {
      is_mid = S::bit_andnot(maskv, is_mid);
    }
    if (S::movemask_epi8(is_mid) != 0) {
      auto not_mid_bit7 = S::bit_andnot(is_mid, S::set1_epi8(-128));
      auto idx_mid_lo = S::bit_or(
          S::bit_and(S::template srli_epi16<4>(bytes), S::set1_epi8(0x0F)),
          not_mid_bit7);
      auto idx_mid_hi =
          S::bit_or(S::bit_and(bytes, S::set1_epi8(0x0F)), not_mid_bit7);

      bits_lo =
          S::bit_or(bits_lo, S::bit_or(S::shuffle_epi8(mid_lowbits, idx_mid_lo),
                                       S::shuffle_epi8(mid_nibble_lo, idx_mid_hi)));
      bits_hi = S::shuffle_epi8(mid_nibble_hi, idx_mid_hi);
      nbits = S::blendv_epi8(nbits, mid_nbits, is_mid);
      return true;
    }
    return false;
#endif
  }
};

#if FPNGE_AVX512VBMI
template <> struct EncodeLuts<64> {
  using S = Simd<64>;
  using V = __m512i;
  V short_nbits, short_bits;
  V mid_lowbits, mid_nibble_lo, mid_nibble_hi, mid_nbits;

  explicit FORCE_INLINE EncodeLuts(const HuffmanTable &table)
      : short_nbits(S::load(table.short_nbits_lut)),
        short_bits(S::load(table.short_bits_lut)),
        mid_lowbits(
            S::bcast128(_mm_load_si128((const __m128i *)table.mid_lowbits))),
        mid_nibble_lo(
            S::bcast128(_mm_load_si128((const __m128i *)table.mid_nibble_lo))),
        mid_nibble_hi(
            S::bcast128(_mm_load_si128((const __m128i *)table.mid_nibble_hi))),
        mid_nbits(S::set1_epi8(table.mid_nbits)) {}

  template <bool is_partial>
  FORCE_INLINE bool Lookup(V bytes, size_t bytes_in_vec, V &nbits, V &bits_lo,
                           V &bits_hi) const {
    auto shifted = S::add_epi8(bytes, S::set1_epi8(16));
    __mmask64 is_short = _mm512_cmplt_epu8_mask(shifted, S::set1_epi8(32));
    __mmask64 active = S::kAllMask;
    if (is_partial) {
      assert(bytes_in_vec >= 1 && bytes_in_vec <= 64);
      active = S::active_mask(bytes_in_vec);
      is_short &= active;
    }
    bits_lo = _mm512_maskz_permutexvar_epi8(is_short, shifted, short_bits);
    __mmask64 is_mid_mask = active & ~is_short;
    if (is_mid_mask != 0) {
      if (is_partial) {
        nbits = _mm512_maskz_permutexvar_epi8(is_short, shifted, short_nbits);
        nbits = S::mask_mov_epi8(nbits, is_mid_mask, mid_nbits);
      } else {
        nbits =
            _mm512_mask_permutexvar_epi8(mid_nbits, is_short, shifted, short_nbits);
      }
      auto idx_mid_lo =
          S::bit_and(S::srli_epi16<4>(bytes), S::set1_epi8(0x0F));
      auto idx_mid_hi = S::bit_and(bytes, S::set1_epi8(0x0F));
      auto mid_lo = S::bit_or(S::shuffle_epi8(mid_lowbits, idx_mid_lo),
                              S::shuffle_epi8(mid_nibble_lo, idx_mid_hi));
      bits_lo = S::mask_mov_epi8(bits_lo, is_mid_mask, mid_lo);
      bits_hi = S::maskz_shuffle_epi8(is_mid_mask, mid_nibble_hi, idx_mid_hi);
      return true;
    }
    nbits = is_partial
                ? _mm512_maskz_permutexvar_epi8(is_short, shifted, short_nbits)
                : _mm512_permutexvar_epi8(shifted, short_nbits);
    return false;
  }
};
#endif

template <bool is_partial, size_t W = kSimdWidth>
static FORCE_INLINE void
EncodeVec(typename Simd<W>::Vec bytes, size_t bytes_in_vec,
          const EncodeLuts<W> &luts, BitWriter &lw) {
  typename Simd<W>::Vec nbits, bits_lo, bits_hi;
  if (luts.template Lookup<is_partial>(bytes, bytes_in_vec, nbits, bits_lo,
                                       bits_hi)) {
    WriteBitsLong<W>(nbits, bits_lo, bits_hi, bytes_in_vec, lw);
  } else {
    WriteBitsShort<W>(nbits, bits_lo, bytes_in_vec, lw);
  }
}

#if FPNGE_AVX512
static NOINLINE void EncodePartialChunk(const Vec bytes,
                                          const size_t bytes_in_vec,
                                          const HuffmanTable &table,
                                          BitWriter *__restrict writer) {
  BitWriter lw = *writer;
  assert(bytes_in_vec >= 1 && bytes_in_vec <= 16);
  EncodeLuts<16> luts(table);
  EncodeVec<true, 16>(_mm512_castsi512_si128(bytes), bytes_in_vec, luts, lw);
  *writer = lw;
}
#endif

static FORCE_INLINE void EncodeRLELocal(size_t run, const HuffmanTable &table,
                                        BitWriter &lw) {
  lw.Write(table.first16_nbits[0], table.first16_bits[0]);
  ForAllRLESymbols(run, [&](size_t len, size_t count) {
    uint32_t bits = table.lz77_length_bits[len];
    auto nbits = table.lz77_length_nbits[len] + 1;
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

#if FPNGE_AVX512
static NOINLINE void EncodeMixed64(const Vec pdata, uint64_t nz, size_t &run,
                                   const HuffmanTable &table,
                                   BitWriter *__restrict writer) {
  BitWriter lw = *writer;
  EncodeLuts<16> luts(table);
  for (size_t lane = 0; lane < 4; ++lane) {
    if (uint16_t(nz >> (lane * 16)) == 0) {
      run += 16;
    } else {
      if (run != 0) {
        EncodeRLELocal(run, table, lw);
        run = 0;
      }
      EncodeVec<false, 16>(Simd<64>::extract128(pdata, lane), 16, luts, lw);
    }
  }
  *writer = lw;
}
#endif

struct SimdAdler32 {
  using S = DefaultSimd;
  uint32_t s1;
  uint32_t s2;
  Vec accum_s1;
  Vec accum_s2;
  Vec s1_sum;
  uint16_t bytes_since_flush;

  SimdAdler32(uint32_t init_s1, uint32_t init_s2, uint16_t init_bytes = 0)
      : s1(init_s1), s2(init_s2), accum_s1(S::int2vec(init_s1)),
        accum_s2(S::int2vec(init_s2)), s1_sum(S::setzero()),
        bytes_since_flush(init_bytes) {}

  FORCE_INLINE void Flush() {
    accum_s2 = S::add_epi32(
        accum_s2,
        S::slli_epi32<kSimdWidth == 64 ? 6 : (kSimdWidth == 32 ? 5 : 4)>(
            s1_sum));
    s1_sum = S::setzero();
    s1 = hadd<true>(accum_s1) % kAdler32Mod;
    s2 = hadd(accum_s2) % kAdler32Mod;
    accum_s1 = S::int2vec(s1);
    accum_s2 = S::int2vec(s2);
    bytes_since_flush = 0;
  }

  FORCE_INLINE void UpdateVec(Vec pdata, size_t bytes_in_vec) {
    bytes_since_flush += bytes_in_vec;
    auto bytes = pdata;

    alignas(S::kWidth) static constexpr int8_t kAdlerMuls[S::kWidth] = {
#if FPNGE_AVX512
        64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 49,
        48, 47, 46, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33,
#endif
#if FPNGE_AVX2
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
#endif
        16, 15, 14, 13, 12, 11, 10, 9,  8,  7,  6,  5,  4,  3,  2,  1};
    auto muls = S::load(kAdlerMuls);

    if (bytes_in_vec < S::kWidth) {
      accum_s2 = S::add_epi32(
          S::mul_epu32(S::set1_epi32(bytes_in_vec), accum_s1), accum_s2);
      bytes = S::bit_andnot(S::loadu(kMaskVec - bytes_in_vec), bytes);
      muls = S::add_epi8(muls, S::set1_epi8(bytes_in_vec - S::kWidth));
    } else {
      s1_sum = S::add_epi32(s1_sum, accum_s1);
    }

    accum_s1 = S::add_epi32(accum_s1, S::sad_epu8(bytes, S::setzero()));

    auto bytesmuls = S::maddubs_epi16(bytes, muls);
    accum_s2 =
        S::add_epi32(accum_s2, S::madd_epi16(bytesmuls, S::set1_epi16(1)));

    if (bytes_since_flush >= 5552 - S::kWidth) {
      Flush();
    }
  }

  FORCE_INLINE void UpdateZeroVec() {
    bytes_since_flush += S::kWidth;
    s1_sum = S::add_epi32(s1_sum, accum_s1);
    if (bytes_since_flush >= 5552 - S::kWidth) {
      Flush();
    }
  }
};

template <size_t predictor>
static NOINLINE void
EncodeRowImpl(size_t bytes_per_line,
              const unsigned char *__restrict current_row_buf,
              const unsigned char *__restrict top_buf, size_t bpp,
              const HuffmanTable &table, uint32_t &s1, uint32_t &s2,
              BitWriter *__restrict writer) {
  using S = DefaultSimd;
  SimdAdler32 adler(s1, s2, 1);

  BitWriter lw = *writer;
  EncodeLuts<> luts(table);

  auto encode_full_cb = [&](const Vec bytes) FORCE_INLINE_LAMBDA {
    EncodeVec<false>(bytes, S::kWidth, luts, lw);
  };

  auto encode_partial_cb = [&](const Vec bytes,
                               const size_t bytes_in_vec) FORCE_INLINE_LAMBDA {
#if FPNGE_AVX512
    *writer = lw;
    EncodePartialChunk(bytes, bytes_in_vec, table, writer);
    lw = *writer;
#else
    EncodeVec<true>(bytes, bytes_in_vec, luts, lw);
#endif
  };

  auto adler_chunk_cb = [&](const Vec pdata, size_t bytes_in_vec, size_t,
                            bool is_zero) FORCE_INLINE_LAMBDA {
    if (is_zero) {
      adler.UpdateZeroVec();
    } else {
      adler.UpdateVec(pdata, bytes_in_vec);
    }
  };

  auto encode_rle_cb = [&](size_t run) FORCE_INLINE_LAMBDA {
    *writer = lw;
    EncodeRLE(run, table, writer);
    lw = *writer;
  };

#if FPNGE_AVX512
  auto encode_mixed_cb = [&](const Vec pdata, uint64_t nz,
                             size_t &run) FORCE_INLINE_LAMBDA {
    *writer = lw;
    EncodeMixed64(pdata, nz, run, table, writer);
    lw = *writer;
  };
  ProcessRow<predictor>(bytes_per_line, current_row_buf, top_buf, bpp,
                        encode_full_cb, encode_partial_cb, adler_chunk_cb,
                        encode_rle_cb, encode_mixed_cb);
#else
  ProcessRow<predictor>(bytes_per_line, current_row_buf, top_buf, bpp,
                        encode_full_cb, encode_partial_cb, adler_chunk_cb,
                        encode_rle_cb);
#endif

  adler.Flush();
  s1 = adler.s1;
  s2 = adler.s2;
  *writer = lw;
}

static void
EncodeOneRow(size_t bytes_per_line, const unsigned char *current_row_buf,
             const unsigned char *top_buf, size_t bpp,
             unsigned char *paeth_data, const HuffmanTable &table, uint32_t &s1,
             uint32_t &s2, BitWriter *__restrict writer,
             const struct FPNGEOptions *options) {
  uint8_t predictor = SelectPredictor(bytes_per_line, current_row_buf, top_buf,
                                      bpp, paeth_data, table, options);

  writer->Write(table.first16_nbits[predictor], table.first16_bits[predictor]);
  UpdateAdler32(s1, s2, predictor);

  if (options->predictor > 4 && predictor == 4) {
    // re-use Paeth data
    EncodeRowImpl<0>(bytes_per_line, paeth_data, nullptr, bpp, table, s1, s2,
                     writer);
  } else if (predictor == 1) {
    EncodeRowImpl<1>(bytes_per_line, current_row_buf, top_buf, bpp, table, s1,
                     s2, writer);
  } else if (predictor == 2) {
    EncodeRowImpl<2>(bytes_per_line, current_row_buf, top_buf, bpp, table, s1,
                     s2, writer);
  } else if (predictor == 3) {
    EncodeRowImpl<3>(bytes_per_line, current_row_buf, top_buf, bpp, table, s1,
                     s2, writer);
  } else if (predictor == 4) {
    EncodeRowImpl<4>(bytes_per_line, current_row_buf, top_buf, bpp, table, s1,
                     s2, writer);
  } else {
    assert(predictor == 0);
    EncodeRowImpl<0>(bytes_per_line, current_row_buf, top_buf, bpp, table, s1,
                     s2, writer);
  }
}

static void
CollectSymbolCounts(size_t bytes_per_line, const unsigned char *current_row_buf,
                    const unsigned char *top_buf, size_t bpp,
                    unsigned char *paeth_data,
                    uint64_t *__restrict symbol_counts,
                    uint64_t (*__restrict striped_counts)[256],
                    const struct FPNGEOptions *options) {

  using S = DefaultSimd;
  auto encode_chunk_cb = [&](const Vec pdata,
                             const size_t bytes_in_vec) FORCE_INLINE_LAMBDA {
    alignas(S::kWidth) uint8_t predicted_data[S::kWidth];
    S::store(predicted_data, pdata);
    size_t k = 0;
    for (; k + 4 <= bytes_in_vec; k += 4) {
      striped_counts[0][predicted_data[k]] += 1;
      striped_counts[1][predicted_data[k + 1]] += 1;
      striped_counts[2][predicted_data[k + 2]] += 1;
      striped_counts[3][predicted_data[k + 3]] += 1;
    }
    for (; k < bytes_in_vec; k++) {
      striped_counts[0][predicted_data[k]] += 1;
    }
  };

  auto adler_chunk_cb = [&](const Vec, size_t, size_t, bool) {};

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

  auto encode_full_cb = [&](const Vec pdata) FORCE_INLINE_LAMBDA {
    encode_chunk_cb(pdata, S::kWidth);
  };

  if (options->predictor == FPNGE_PREDICTOR_APPROX) {
    // filter selection here seems to be slightly more effective when using the
    // approximate selector; more investigation is probably warranted
    static const HuffmanTable dummy_table;
    uint8_t predictor = SelectPredictor(
        bytes_per_line, current_row_buf, top_buf, bpp, paeth_data, dummy_table,
        options);
    if (predictor == 4) {
      ProcessRow<0>(bytes_per_line, paeth_data, nullptr, bpp, encode_full_cb,
                    encode_chunk_cb, adler_chunk_cb, encode_rle_cb);
    } else {
      ProcessRow(predictor, bytes_per_line, current_row_buf, top_buf, bpp,
                 encode_full_cb, encode_chunk_cb, adler_chunk_cb,
                 encode_rle_cb);
    }
  } else {
    uint8_t predictor = options->predictor > 4 ? 4 : options->predictor;
    ProcessRow(predictor, bytes_per_line, current_row_buf, top_buf, bpp,
               encode_full_cb, encode_chunk_cb, adler_chunk_cb, encode_rle_cb);
  }
}

static bool IsValidAdditionalChunkName(const char name[4]) {
  for (size_t i = 0; i < 4; i++) {
    unsigned char c = static_cast<unsigned char>(name[i]);
    if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'))) {
      return false;
    }
  }
  return memcmp(name, "IHDR", 4) != 0 && memcmp(name, "IDAT", 4) != 0 &&
         memcmp(name, "IEND", 4) != 0 && memcmp(name, "PLTE", 4) != 0;
}

static void AppendBE32(uint32_t value, BitWriter *__restrict writer) {
  writer->Write(8, (value >> 24) & 0xFF);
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
  AppendBE32(static_cast<uint32_t>(width), writer);
  AppendBE32(static_cast<uint32_t>(height), writer);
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
    AppendBE32(static_cast<uint32_t>(additional_chunks[i].data_size), writer);
    unsigned char *chunk_crc_start = writer->out;
    uint32_t name = 0;
    memcpy(&name, additional_chunks[i].name, 4);
    writer->Write(32, name);
    writer->WriteBytes(additional_chunks[i].data,
                       static_cast<size_t>(additional_chunks[i].data_size));
    uint32_t chunk_crc =
        Crc32().update_final(chunk_crc_start, writer->out - chunk_crc_start);
    AppendBE32(chunk_crc, writer);
  }
}

static FORCE_INLINE bool ShouldSwap16(size_t bytes_per_channel,
                                      char byte_order) {
  if (bytes_per_channel != 2)
    return false;
  if (byte_order == FPNGE_ENDIAN_LITTLE)
    return true;
  if (byte_order == FPNGE_ENDIAN_NATIVE) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) &&                \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    return false;
#else
    return true;
#endif
  }
  return false;
}

void CopyRow(unsigned char *dst, const unsigned char *src, size_t nb_channels,
             size_t bytes_per_channel, FPNGEColorChannelOrder order,
             bool swap_16, size_t width) {
  using S = DefaultSimd;
  if (order == FPNGE_ORDER_RGB || nb_channels <= 2) {
    if (!swap_16) {
      memcpy(dst, src, nb_channels * bytes_per_channel * width);
      return;
    }
    const size_t nbytes = nb_channels * 2 * width;
    const auto swap_mask = S::bcast128(
        _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14));
    size_t i = 0;
    for (; i + S::kWidth <= nbytes; i += S::kWidth) {
      auto vec = S::loadu(src + i);
      S::storeu(dst + i, S::shuffle_epi8(vec, swap_mask));
    }
    for (; i < nbytes; i += 2) {
      dst[i] = src[i + 1];
      dst[i + 1] = src[i];
    }
    return;
  }
  size_t x = 0;
  if (nb_channels == 4 && bytes_per_channel == 1) {
    for (; x + S::kWidth / 4 <= width; x += S::kWidth / 4) {
      auto vec = S::loadu(src + x * 4);
      auto shuf = S::shuffle_epi8(
          vec, S::bcast128(_mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11,
                                         14, 13, 12, 15)));
      S::storeu(dst + x * 4, shuf);
    }
  } else if (nb_channels == 4 && bytes_per_channel == 2) {
    const auto shuf_mask =
        swap_16
            ? S::bcast128(_mm_setr_epi8(5, 4, 3, 2, 1, 0, 7, 6, 13, 12, 11, 10,
                                        9, 8, 15, 14))
            : S::bcast128(_mm_setr_epi8(4, 5, 2, 3, 0, 1, 6, 7, 12, 13, 10, 11,
                                        8, 9, 14, 15));
    for (; x + S::kWidth / 8 <= width; x += S::kWidth / 8) {
      auto vec = S::loadu(src + x * 8);
      auto shuf = S::shuffle_epi8(vec, shuf_mask);
      S::storeu(dst + x * 8, shuf);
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
    const auto swap128 =
        _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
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
      if (swap_16) {
        shuf1 = _mm_shuffle_epi8(shuf1, swap128);
        shuf2 = _mm_shuffle_epi8(shuf2, swap128);
        shuf3 = _mm_shuffle_epi8(shuf3, swap128);
      }

      _mm_storeu_si128((__m128i *)(dst + x * 6), shuf1);
      _mm_storeu_si128((__m128i *)(dst + x * 6 + 16), shuf2);
      _mm_storeu_si128((__m128i *)(dst + x * 6 + 32), shuf3);
    }
  }
  const size_t lo = swap_16 ? 1 : 0, hi = swap_16 ? 0 : 1;
  for (; x < width; x++) {
    if (nb_channels == 3 && bytes_per_channel == 1) {
      dst[x * 3] = src[x * 3 + 2];
      dst[x * 3 + 1] = src[x * 3 + 1];
      dst[x * 3 + 2] = src[x * 3];
    }
    if (nb_channels == 3 && bytes_per_channel == 2) {
      dst[x * 6] = src[x * 6 + 4 + lo];
      dst[x * 6 + 1] = src[x * 6 + 4 + hi];
      dst[x * 6 + 2] = src[x * 6 + 2 + lo];
      dst[x * 6 + 3] = src[x * 6 + 2 + hi];
      dst[x * 6 + 4] = src[x * 6 + lo];
      dst[x * 6 + 5] = src[x * 6 + hi];
    }
    if (nb_channels == 4 && bytes_per_channel == 1) {
      dst[x * 4] = src[x * 4 + 2];
      dst[x * 4 + 1] = src[x * 4 + 1];
      dst[x * 4 + 2] = src[x * 4];
      dst[x * 4 + 3] = src[x * 4 + 3];
    }
    if (nb_channels == 4 && bytes_per_channel == 2) {
      dst[x * 8] = src[x * 8 + 4 + lo];
      dst[x * 8 + 1] = src[x * 8 + 4 + hi];
      dst[x * 8 + 2] = src[x * 8 + 2 + lo];
      dst[x * 8 + 3] = src[x * 8 + 2 + hi];
      dst[x * 8 + 4] = src[x * 8 + lo];
      dst[x * 8 + 5] = src[x * 8 + hi];
      dst[x * 8 + 6] = src[x * 8 + 6 + lo];
      dst[x * 8 + 7] = src[x * 8 + 6 + hi];
    }
  }
}

static void UpdateAdler32Span(uint32_t &s1, uint32_t &s2,
                              const unsigned char *p, size_t n) {
  using S = DefaultSimd;
  size_t i = 0;
  if (n >= S::kWidth) {
    SimdAdler32 adler(s1, s2);
    for (; i + S::kWidth <= n; i += S::kWidth) {
      adler.UpdateVec(S::loadu(p + i), S::kWidth);
    }
    adler.Flush();
    s1 = adler.s1;
    s2 = adler.s2;
  }
  for (; i < n; i++) {
    UpdateAdler32(s1, s2, p[i]);
  }
}

static bool ShouldUseStoredBlock(size_t height, size_t sampled_rows,
                                 size_t bytes_per_line,
                                 const uint64_t *symbol_counts,
                                 const uint8_t *nbits, uint8_t filter_sym) {
  if (height == 0 || sampled_rows == 0) {
    return false;
  }
  uint64_t est_bits = uint64_t(sampled_rows) * nbits[filter_sym];
  for (size_t s = 0; s < 256; s++) {
    est_bits += symbol_counts[s] * nbits[s];
  }
  for (size_t i = 0; i < 29; i++) {
    est_bits += symbol_counts[257 + i] * (nbits[257 + i] + kLZ77NBits[i] + 1);
  }
  uint64_t total_raw_bytes = uint64_t(height) * (bytes_per_line + 1);
  uint64_t stored_bits =
      total_raw_bytes * 8 + ((total_raw_bytes + 65534) / 65535) * 40;
  uint64_t huff_bits = (est_bits / sampled_rows) * height +
                       ((est_bits % sampled_rows) * height) / sampled_rows;
  if (sampled_rows < height) {
    huff_bits += huff_bits / 64;
  }
  huff_bits += 1224; // Dynamic Huffman header (~153 bytes)
  return huff_bits >= stored_bits;
}

static void StoreBE32(unsigned char *dst, uint32_t v) {
  dst[0] = (v >> 24) & 0xFF;
  dst[1] = (v >> 16) & 0xFF;
  dst[2] = (v >> 8) & 0xFF;
  dst[3] = v & 0xFF;
}

static constexpr size_t kMaxIdatChunkSize = size_t{16} << 20; // 16 MiB

struct IdatWriter {
  BitWriter &writer;
  Crc32 crc;
  unsigned char *len_pos = nullptr;
  unsigned char *crc_pos = nullptr;
  bool ok = true;

  explicit IdatWriter(BitWriter &w) : writer(w) { Begin(); }

  void Begin() {
    len_pos = writer.out;
    writer.out += 4;
    crc_pos = writer.out;
    writer.WriteBytes("IDAT", 4);
    crc = Crc32();
  }

  void End() {
    size_t len = static_cast<size_t>(writer.out - len_pos - 8);
    if (len > size_t{0x7FFFFFFFu}) {
      ok = false;
    }
    StoreBE32(len_pos, static_cast<uint32_t>(len));
    unsigned char crc_be[4];
    StoreBE32(crc_be, crc.update_final(crc_pos, writer.out - crc_pos));
    writer.WriteBytes(reinterpret_cast<const char *>(crc_be), 4);
  }

  void Update() {
    if (static_cast<size_t>(writer.out - len_pos - 8) >= kMaxIdatChunkSize) {
      End();
      Begin();
    } else if (writer.out - crc_pos >= 8192) {
      crc_pos += crc.update(crc_pos, writer.out - crc_pos);
    }
  }
};

static NOINLINE void
EncodeStoredRows(const void *data, size_t width, size_t row_stride, size_t y0,
                 size_t y1, size_t num_channels, size_t bytes_per_channel,
                 size_t bytes_per_line, const struct FPNGEOptions *options,
                 bool swap_16, bool is_last, uint32_t &s1, uint32_t &s2,
                 IdatWriter &idat) {
  uint64_t stream_rem = uint64_t(y1 - y0) * (1 + bytes_per_line);
  size_t blk_rem = 0;
  auto emit = [&](const unsigned char *p, size_t n) {
    while (n > 0) {
      if (blk_rem == 0) {
        size_t chunk =
            static_cast<size_t>(std::min<uint64_t>(65535, stream_rem));
        uint16_t len = uint16_t(chunk);
        uint16_t nlen = uint16_t(~len);
        const unsigned char hdr[4] = {uint8_t(len), uint8_t(len >> 8),
                                      uint8_t(nlen), uint8_t(nlen >> 8)};
        idat.Update();
        idat.writer.Write(3, (is_last && chunk == stream_rem) ? 0b001 : 0b000);
        idat.writer.ZeroPadToByte();
        idat.writer.WriteBytes(reinterpret_cast<const char *>(hdr), 4);
        blk_rem = chunk;
      }
      size_t take = std::min(n, blk_rem);
      idat.writer.WriteBytes(reinterpret_cast<const char *>(p), take);
      p += take;
      n -= take;
      blk_rem -= take;
      stream_rem -= take;
    }
  };
  const bool need_copy =
      swap_16 ||
      (options->channel_order != FPNGE_ORDER_RGB && num_channels > 2);
  std::vector<unsigned char> row_buf(need_copy ? bytes_per_line : 0);
  for (size_t y = y0; y < y1; y++) {
    const unsigned char *row =
        static_cast<const unsigned char *>(data) + row_stride * y;
    if (need_copy) {
      CopyRow(row_buf.data(), row, num_channels, bytes_per_channel,
              (FPNGEColorChannelOrder)options->channel_order, swap_16, width);
      row = row_buf.data();
    }
    const uint8_t filter = 0;
    UpdateAdler32(s1, s2, filter);
    emit(&filter, 1);
    UpdateAdler32Span(s1, s2, row, bytes_per_line);
    emit(row, bytes_per_line);
    idat.Update();
  }
}

static FORCE_INLINE void WriteScalarChunk(const uint8_t *p, size_t len,
                                          const uint8_t *nbits,
                                          const uint16_t *bits, BitWriter &lw) {
  size_t k = 0;
  for (; k + 4 <= len; k += 4) {
    uint32_t x0 = p[k], x1 = p[k + 1], x2 = p[k + 2], x3 = p[k + 3];
    uint32_t n0 = nbits[x0], n1 = nbits[x1], n2 = nbits[x2], n3 = nbits[x3];
    uint64_t b01 = uint64_t(bits[x0]) | (uint64_t(bits[x1]) << n0);
    uint64_t b23 = uint64_t(bits[x2]) | (uint64_t(bits[x3]) << n2);
    uint32_t n01 = n0 + n1;
    lw.Write(n01 + n2 + n3, b01 | (b23 << n01));
  }
  for (; k < len; k++) {
    lw.Write(nbits[p[k]], bits[p[k]]);
  }
}

static NOINLINE void EncodeRLEFull256(size_t run, const FullHuffmanTable &table,
                                      BitWriter *__restrict writer) {
  BitWriter lw = *writer;
  lw.Write(table.nbits[0], table.bits[0]);
  ForAllRLESymbols(run, [&](size_t len, size_t count) {
    uint32_t b = table.lz77_length_bits[len];
    uint32_t nb = table.lz77_length_nbits[len] + 1;
    while (count--) {
      lw.Write(nb, b);
    }
  });
  *writer = lw;
}

#if FPNGE_AVX512
static NOINLINE void EncodePartialFull256(const Vec pdata, size_t len,
                                          const FullHuffmanTable &table,
                                          BitWriter *__restrict writer) {
  alignas(64) uint8_t tmp[64];
  Simd<64>::store(tmp, pdata);
  BitWriter lw = *writer;
  WriteScalarChunk(tmp, len, table.nbits, table.bits, lw);
  *writer = lw;
}

static NOINLINE void EncodeMixedFull256(const Vec pdata, uint64_t nz,
                                        size_t &run,
                                        const FullHuffmanTable &table,
                                        BitWriter *__restrict writer) {
  alignas(64) uint8_t tmp[64];
  Simd<64>::store(tmp, pdata);
  BitWriter lw = *writer;
  for (size_t lane = 0; lane < 4; ++lane) {
    if (uint16_t(nz >> (lane * 16)) == 0) {
      run += 16;
    } else {
      if (run != 0) {
        *writer = lw;
        EncodeRLEFull256(run, table, writer);
        lw = *writer;
        run = 0;
      }
      WriteScalarChunk(tmp + lane * 16, 16, table.nbits, table.bits, lw);
    }
  }
  *writer = lw;
}
#endif

template <size_t predictor>
static NOINLINE void EncodeRowFull256Impl(
    size_t bytes_per_line, const unsigned char *__restrict cur,
    const unsigned char *__restrict top, size_t bpp,
    const FullHuffmanTable &table, uint32_t &s1, uint32_t &s2,
    BitWriter *__restrict writer) {
  using S = DefaultSimd;
  SimdAdler32 adler(s1, s2, 1);
  BitWriter lw = *writer;

#if FPNGE_AVX512VBMI
  const __m512i n0 = S::load(table.nbits + 0), n1 = S::load(table.nbits + 64),
                n2 = S::load(table.nbits + 128),
                n3 = S::load(table.nbits + 192);
  const __m512i l0 = S::load(table.bits_lo + 0),
                l1 = S::load(table.bits_lo + 64),
                l2 = S::load(table.bits_lo + 128),
                l3 = S::load(table.bits_lo + 192);
  const __m512i h0 = S::load(table.bits_hi + 0),
                h1 = S::load(table.bits_hi + 64),
                h2 = S::load(table.bits_hi + 128),
                h3 = S::load(table.bits_hi + 192);
#else
  const Vec f16_nb =
      S::bcast128(_mm_load_si128((const __m128i *)table.first16_nbits));
  const Vec l16_nb =
      S::bcast128(_mm_load_si128((const __m128i *)table.last16_nbits_rev));
  const Vec f16_lo =
      S::bcast128(_mm_load_si128((const __m128i *)table.first16_blo));
  const Vec l16_lo =
      S::bcast128(_mm_load_si128((const __m128i *)table.last16_blo_rev));
  const bool short_has_long = table.short_has_long;
#endif
  auto partial_cb = [&](const Vec pdata, size_t n) FORCE_INLINE_LAMBDA {
#if FPNGE_AVX512
    *writer = lw;
    EncodePartialFull256(pdata, n, table, writer);
    lw = *writer;
#else
    alignas(S::kWidth) uint8_t tmp[S::kWidth];
    S::store(tmp, pdata);
    WriteScalarChunk(tmp, n, table.nbits, table.bits, lw);
#endif
  };
  auto full_cb = [&](const Vec pdata) FORCE_INLINE_LAMBDA {
#if FPNGE_AVX512VBMI
    __mmask64 hi = _mm512_movepi8_mask(pdata);
    __m512i nb = S::mask_mov_epi8(_mm512_permutex2var_epi8(n0, pdata, n1), hi,
                                  _mm512_permutex2var_epi8(n2, pdata, n3));
    __m512i blo = S::mask_mov_epi8(_mm512_permutex2var_epi8(l0, pdata, l1), hi,
                                   _mm512_permutex2var_epi8(l2, pdata, l3));
    if (_mm512_cmpgt_epu8_mask(nb, S::set1_epi8(8)) != 0) {
      __m512i bhi = S::mask_mov_epi8(_mm512_permutex2var_epi8(h0, pdata, h1),
                                     hi, _mm512_permutex2var_epi8(h2, pdata, h3));
      WriteBitsLong<64>(nb, blo, bhi, 64, lw);
    } else {
      WriteBitsShort<64>(nb, blo, 64, lw);
    }
#else
    auto idx_lo = S::adds_epu8(pdata, S::set1_epi8(0x70));
    auto idx_hi =
        S::adds_epu8(S::bit_xor(pdata, S::set1_epi8(-1)), S::set1_epi8(0x70));
#if FPNGE_AVX512
    bool all_short = S::movepi8_mask(S::bit_and(idx_lo, idx_hi)) == 0;
#else
    bool all_short = S::movemask_epi8(S::bit_and(idx_lo, idx_hi)) == 0;
#endif
    if (all_short) {
      auto nb = S::bit_or(S::shuffle_epi8(f16_nb, idx_lo),
                          S::shuffle_epi8(l16_nb, idx_hi));
      auto blo = S::bit_or(S::shuffle_epi8(f16_lo, idx_lo),
                           S::shuffle_epi8(l16_lo, idx_hi));
      if (short_has_long &&
#if FPNGE_AVX512
          _mm512_cmpgt_epu8_mask(nb, S::set1_epi8(8)) != 0
#else
          S::movemask_epi8(S::adds_epu8(nb, S::set1_epi8(119))) != 0
#endif
      ) {
        auto f16_hi =
            S::bcast128(_mm_load_si128((const __m128i *)table.first16_bhi));
        auto l16_hi =
            S::bcast128(_mm_load_si128((const __m128i *)table.last16_bhi_rev));
        auto bhi = S::bit_or(S::shuffle_epi8(f16_hi, idx_lo),
                             S::shuffle_epi8(l16_hi, idx_hi));
        WriteBitsLong<S::kWidth>(nb, blo, bhi, S::kWidth, lw);
      } else {
        WriteBitsShort<S::kWidth>(nb, blo, S::kWidth, lw);
      }
    } else {
      alignas(S::kWidth) uint8_t tmp[S::kWidth];
      S::store(tmp, pdata);
      WriteScalarChunk(tmp, S::kWidth, table.nbits, table.bits, lw);
    }
#endif
  };
  auto adler_cb = [&](const Vec pdata, size_t n, size_t,
                      bool is_zero) FORCE_INLINE_LAMBDA {
    if (is_zero) {
      adler.UpdateZeroVec();
    } else {
      adler.UpdateVec(pdata, n);
    }
  };
  auto rle_cb = [&](size_t run) FORCE_INLINE_LAMBDA {
    *writer = lw;
    EncodeRLEFull256(run, table, writer);
    lw = *writer;
  };
#if FPNGE_AVX512
  auto mixed_cb = [&](const Vec pdata, uint64_t nz,
                      size_t &run) FORCE_INLINE_LAMBDA {
    *writer = lw;
    EncodeMixedFull256(pdata, nz, run, table, writer);
    lw = *writer;
  };
  ProcessRow<predictor>(bytes_per_line, cur, top, bpp, full_cb, partial_cb,
                        adler_cb, rle_cb, mixed_cb);
#else
  ProcessRow<predictor>(bytes_per_line, cur, top, bpp, full_cb, partial_cb,
                        adler_cb, rle_cb);
#endif
  adler.Flush();
  s1 = adler.s1;
  s2 = adler.s2;
  *writer = lw;
}

static void EncodeOneRowFull256(size_t bytes_per_line,
                                const unsigned char *cur,
                                const unsigned char *top, size_t bpp,
                                unsigned char *paeth_data,
                                const FullHuffmanTable &table, uint32_t &s1,
                                uint32_t &s2, BitWriter *__restrict writer,
                                const struct FPNGEOptions *options) {
  uint8_t pred = options->predictor <= 4
                     ? options->predictor
                     : SelectPredictorApprox(bytes_per_line, cur, top, bpp,
                                             paeth_data, table.approx_nbits);
  writer->Write(table.nbits[pred], table.bits[pred]);
  UpdateAdler32(s1, s2, pred);

  if (options->predictor > 4 && pred == 4) {
    EncodeRowFull256Impl<0>(bytes_per_line, paeth_data, nullptr, bpp, table, s1,
                            s2, writer);
  } else if (pred == 1) {
    EncodeRowFull256Impl<1>(bytes_per_line, cur, top, bpp, table, s1, s2,
                            writer);
  } else if (pred == 2) {
    EncodeRowFull256Impl<2>(bytes_per_line, cur, top, bpp, table, s1, s2,
                            writer);
  } else if (pred == 3) {
    EncodeRowFull256Impl<3>(bytes_per_line, cur, top, bpp, table, s1, s2,
                            writer);
  } else if (pred == 4) {
    EncodeRowFull256Impl<4>(bytes_per_line, cur, top, bpp, table, s1, s2,
                            writer);
  } else {
    assert(pred == 0);
    EncodeRowFull256Impl<0>(bytes_per_line, cur, top, bpp, table, s1, s2,
                            writer);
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
                              size_t height, void *output, size_t output_size,
                              const struct FPNGEOptions *options) {
  size_t required_output = FPNGEOutputAllocSize(
      bytes_per_channel, num_channels, width, height, options);
  if (required_output == 0 || output_size < required_output ||
      data == nullptr || output == nullptr) {
    return 0;
  }
  size_t max_sz = ~size_t{0};
  size_t bpp = bytes_per_channel * num_channels;
  size_t bytes_per_line = bpp * width;
  if (row_stride < bytes_per_line ||
      (height > 1 && row_stride > (max_sz - bytes_per_line) / (height - 1))) {
    return 0;
  }

  struct FPNGEOptions effective_options;
  if (options == nullptr) {
    FPNGEFillOptions(&effective_options, FPNGE_COMPRESS_LEVEL_DEFAULT,
                     FPNGE_CICP_NONE);
  } else {
    effective_options = *options;
  }
  options = &effective_options;

  // options sanity check
  if (static_cast<unsigned char>(options->predictor) > FPNGE_PREDICTOR_STORED ||
      static_cast<unsigned char>(options->huffman_sample) > 127 ||
      (options->channel_order != FPNGE_ORDER_RGB &&
       options->channel_order != FPNGE_ORDER_BGR) ||
      static_cast<unsigned char>(options->byte_order) > FPNGE_ENDIAN_NATIVE ||
      (options->full_huffman != 0 && options->full_huffman != 1) ||
      (options->cicp_colorspace != FPNGE_CICP_NONE &&
       options->cicp_colorspace != FPNGE_CICP_PQ)) {
    return 0;
  }
  const bool swap_16 = ShouldSwap16(bytes_per_channel, options->byte_order);
  // Keep 32-bit predictor cost accumulators well below INT32_MAX/UINT32_MAX.
  if ((effective_options.predictor == FPNGE_PREDICTOR_APPROX ||
       effective_options.predictor == FPNGE_PREDICTOR_BEST) &&
      bytes_per_line >= (size_t{1} << 27)) {
    effective_options.predictor = FPNGE_PREDICTOR_FIXED_PAETH;
  }
  for (int i = 0; i < options->num_additional_chunks; i++) {
    const FPNGEAdditionalChunk &chunk = options->additional_chunks[i];
    if ((chunk.data_size > 0 && chunk.data == nullptr) ||
        !IsValidAdditionalChunkName(chunk.name)) {
      return 0;
    }
  }

  unsigned char *out_start = static_cast<unsigned char *>(output);
  BitWriter writer;
  writer.out = out_start;

  WriteHeader(width, height, bytes_per_channel, num_channels,
              options->cicp_colorspace, options->additional_chunks,
              options->num_additional_chunks, &writer);

  IdatWriter idat(writer);
  // Deflate header
  writer.Write(8, 8);  // deflate with smallest window
  writer.Write(8, 29); // cfm+flg check value

  uint32_t s1 = 1;
  uint32_t s2 = 0;

  auto finish_png = [&]() -> size_t {
    assert(writer.bits_in_buffer == 0);
    s1 %= kAdler32Mod;
    s2 %= kAdler32Mod;
    idat.Update();
    AppendBE32((s2 << 16) | s1, &writer);
    idat.End();
    if (!idat.ok) {
      return 0;
    }

    // IEND (write exact 12 bytes without BitWriter::Write 8-byte overshoot)
    static constexpr char kIend[12] = {0, 0, 0, 0, 'I', 'E',
                                       'N', 'D', '\xae', '\x42', '\x60', '\x82'};
    writer.WriteBytes(kIend, sizeof(kIend));

    return static_cast<size_t>(writer.out - out_start);
  };

  if (options->predictor == FPNGE_PREDICTOR_STORED) {
    EncodeStoredRows(data, width, row_stride, 0, height, num_channels,
                     bytes_per_channel, bytes_per_line, options, swap_16,
                     /*is_last=*/true, s1, s2, idat);
    return finish_png();
  }

  // Round row buffer size up to a multiple of kSimdWidth.
  size_t line_slack = kSimdWidth - 1;
  if (bytes_per_line > max_sz - line_slack) {
    return 0;
  }
  size_t bytes_per_line_buf =
      (bytes_per_line + line_slack) / kSimdWidth * kSimdWidth;
  if (bytes_per_line_buf > (max_sz - (kSimdWidth - 1)) / 2) {
    return 0;
  }

  const bool zero_copy =
      !swap_16 &&
      (options->channel_order == FPNGE_ORDER_RGB || num_channels <= 2) &&
      bytes_per_line >= kSimdWidth + bpp;
  alignas(kSimdWidth) static constexpr unsigned char kZeroRow[4096] = {};
  std::vector<unsigned char> buf;
  unsigned char *aligned_buf_ptr = nullptr;
  const unsigned char *zero_top = kZeroRow;
  if (zero_copy) {
    if (bytes_per_line > sizeof(kZeroRow)) {
      buf.resize(bytes_per_line);
      zero_top = buf.data();
    }
  } else {
    // Extra space for alignment purposes.
    buf.resize(bytes_per_line_buf * 2 + kSimdWidth - 1);
    aligned_buf_ptr = buf.data();
    uintptr_t buf_misalign =
        reinterpret_cast<uintptr_t>(aligned_buf_ptr) & (kSimdWidth - 1);
    if (buf_misalign != 0) {
      aligned_buf_ptr += kSimdWidth - buf_misalign;
    }
  }

  alignas(kSimdWidth) unsigned char stack_pdata[4096];
  std::vector<unsigned char> pdata_buf;
  unsigned char *aligned_pdata_ptr = nullptr;
  if (options->predictor == FPNGE_PREDICTOR_APPROX ||
      options->predictor == FPNGE_PREDICTOR_BEST) {
    if (bytes_per_line_buf <= sizeof(stack_pdata)) {
      aligned_pdata_ptr = stack_pdata;
    } else {
      pdata_buf.resize(bytes_per_line_buf + kSimdWidth - 1);
      aligned_pdata_ptr = pdata_buf.data();
      uintptr_t pdata_misalign =
          reinterpret_cast<uintptr_t>(aligned_pdata_ptr) & (kSimdWidth - 1);
      if (pdata_misalign != 0) {
        aligned_pdata_ptr += kSimdWidth - pdata_misalign;
      }
    }
  }

  auto get_row = [&](size_t y, const unsigned char *&cur,
                     const unsigned char *&top) FORCE_INLINE_LAMBDA {
    const unsigned char *in =
        static_cast<const unsigned char *>(data) + row_stride * y;
    if (zero_copy) {
      cur = in;
      top = (y == 0) ? zero_top : (in - row_stride);
    } else {
      unsigned char *cur_copy =
          aligned_buf_ptr + (y % 2 ? bytes_per_line_buf : 0);
      top = aligned_buf_ptr + ((y + 1) % 2 ? bytes_per_line_buf : 0);
      CopyRow(cur_copy, in, num_channels, bytes_per_channel,
              (FPNGEColorChannelOrder)options->channel_order, swap_16, width);
      cur = cur_copy;
    }
  };

  auto get_row_cached = [&](size_t y, size_t &last_copied,
                            const unsigned char *&cur,
                            const unsigned char *&top) FORCE_INLINE_LAMBDA {
    if (!zero_copy) {
      if (y == 0) {
        memset(aligned_buf_ptr + bytes_per_line_buf, 0, bytes_per_line);
      } else if (last_copied != y - 1) {
        get_row(y - 1, cur, top);
      }
    }
    get_row(y, cur, top);
    last_copied = y;
  };

  const uint8_t filter_sym =
      static_cast<unsigned char>(options->predictor) <= 4
          ? static_cast<uint8_t>(options->predictor)
          : 4;

  const uint64_t raw_bytes = uint64_t(height) * (1 + bytes_per_line);
  size_t num_blocks = 1;
  if (height >= 256 && raw_bytes >= (size_t(4) << 20)) {
    num_blocks = static_cast<size_t>(
        std::min<uint64_t>(8, raw_bytes / (size_t(2) << 20)));
  }

  for (size_t blk = 0; blk < num_blocks; blk++) {
    const size_t by0 =
        static_cast<size_t>((static_cast<uint64_t>(height) * blk) / num_blocks);
    const size_t by1 = static_cast<size_t>(
        (static_cast<uint64_t>(height) * (blk + 1)) / num_blocks);
    const size_t bh = by1 - by0;
    const bool is_last = (blk + 1 == num_blocks);

    uint64_t symbol_counts[286] = {};
    uint64_t striped_counts[4][256] = {};

    size_t sy0 = static_cast<size_t>(
        (static_cast<uint64_t>(bh) * (127 - options->huffman_sample)) / 256);
    size_t sy1 = static_cast<size_t>(
        (static_cast<uint64_t>(bh) * (129 + options->huffman_sample)) / 256);
    size_t n_sample =
        std::min(bh, std::max<size_t>(bh >= 4 ? 4 : 1, sy1 - sy0));
    size_t step = (bh > n_sample && n_sample > 0) ? (bh / n_sample) : 1;
    size_t sample_last = ~size_t(0), sampled_rows = 0;
    for (size_t y = by0 + step / 2; y < by1 && sampled_rows < n_sample;
         y += step, sampled_rows++) {
      const unsigned char *current_row_buf, *top_buf;
      get_row_cached(y, sample_last, current_row_buf, top_buf);
      CollectSymbolCounts(bytes_per_line, current_row_buf, top_buf, bpp,
                          aligned_pdata_ptr, symbol_counts, striped_counts,
                          options);
    }
    for (size_t s = 0; s < 256; s++) {
      symbol_counts[s] += striped_counts[0][s] + striped_counts[1][s] +
                          striped_counts[2][s] + striped_counts[3][s];
    }

    auto emit_block = [&](const auto &tbl, auto &&encode_row) {
      if (ShouldUseStoredBlock(bh, sampled_rows, bytes_per_line, symbol_counts,
                               tbl.nbits, filter_sym)) {
        EncodeStoredRows(data, width, row_stride, by0, by1, num_channels,
                         bytes_per_channel, bytes_per_line, options, swap_16,
                         is_last, s1, s2, idat);
        return;
      }
      writer.Write(3, is_last ? 0b101 : 0b100);
      WriteHuffmanCode(tbl.nbits, &writer);

      size_t enc_last = ~size_t(0);
      for (size_t y = by0; y < by1; y++) {
        const unsigned char *current_row_buf, *top_buf;
        get_row_cached(y, enc_last, current_row_buf, top_buf);
        encode_row(current_row_buf, top_buf);
        idat.Update();
      }

      writer.Write(tbl.nbits[256], tbl.end_bits);
    };

    if (options->full_huffman) {
      FullHuffmanTable table(symbol_counts);
      emit_block(table, [&](const unsigned char *cur, const unsigned char *top) {
        EncodeOneRowFull256(bytes_per_line, cur, top, bpp, aligned_pdata_ptr,
                            table, s1, s2, &writer, options);
      });
    } else {
      HuffmanTable huffman_table(symbol_counts);
      emit_block(huffman_table,
                 [&](const unsigned char *cur, const unsigned char *top) {
                   EncodeOneRow(bytes_per_line, cur, top, bpp,
                                aligned_pdata_ptr, huffman_table, s1, s2,
                                &writer, options);
                 });
    }
  }

  writer.ZeroPadToByte();
  return finish_png();
}

#endif // defined(FPNGE_SELF_INCLUDE) || !FPNGE_ENABLE_DYNAMIC_DISPATCH
