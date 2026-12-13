// Copyright 2026 Google LLC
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

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "fpnge.h"
#include "lodepng.h"

#define FAIL(...)                                        \
  do {                                                   \
    std::fprintf(stderr, "%s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__);                   \
    std::fputc('\n', stderr);                            \
    std::abort();                                        \
  } while (0)

namespace {

struct PngChunk {
  std::string name;
  std::string data;

  bool operator==(const PngChunk &other) const {
    return name == other.name && data == other.data;
  }
  bool operator!=(const PngChunk &other) const { return !(*this == other); }
};

LodePNGColorType GetExpectedColorType(size_t num_channels) {
  switch (num_channels) {
  case 1:
    return LCT_GREY;
  case 2:
    return LCT_GREY_ALPHA;
  case 3:
    return LCT_RGB;
  case 4:
    return LCT_RGBA;
  default:
    return LCT_MAX_OCTET_VALUE;
  }
}

std::vector<uint8_t> ConvertToExpectedRgbOrder(
    const std::vector<uint8_t> &raw_pixels, size_t row_stride, size_t width,
    size_t height, size_t bytes_per_channel, size_t num_channels,
    FPNGEColorChannelOrder channel_order, FPNGEByteOrder byte_order) {
  const size_t bytes_per_pixel = bytes_per_channel * num_channels;
  const size_t bytes_per_line = bytes_per_pixel * width;
  std::vector<uint8_t> expected(bytes_per_line * height);
  bool swap_16 = false;
  if (bytes_per_channel == 2) {
    if (byte_order == FPNGE_ENDIAN_LITTLE) {
      swap_16 = true;
    } else if (byte_order == FPNGE_ENDIAN_NATIVE) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) &&                \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
      swap_16 = false;
#else
      swap_16 = true;
#endif
    }
  }

  for (size_t y = 0; y < height; ++y) {
    const uint8_t *src_row = raw_pixels.data() + y * row_stride;
    uint8_t *dst_row = expected.data() + y * bytes_per_line;

    if (channel_order == FPNGE_ORDER_RGB || num_channels <= 2) {
      std::memcpy(dst_row, src_row, bytes_per_line);
    } else if (bytes_per_channel == 1) {
      for (size_t x = 0; x < width; ++x) {
        const uint8_t *src_pixel = src_row + x * num_channels;
        uint8_t *dst_pixel = dst_row + x * num_channels;
        dst_pixel[0] = src_pixel[2];
        dst_pixel[1] = src_pixel[1];
        dst_pixel[2] = src_pixel[0];
        if (num_channels == 4) {
          dst_pixel[3] = src_pixel[3];
        }
      }
    } else {
      for (size_t x = 0; x < width; ++x) {
        const uint8_t *src_pixel = src_row + x * num_channels * 2;
        uint8_t *dst_pixel = dst_row + x * num_channels * 2;
        dst_pixel[0] = src_pixel[4];
        dst_pixel[1] = src_pixel[5];
        dst_pixel[2] = src_pixel[2];
        dst_pixel[3] = src_pixel[3];
        dst_pixel[4] = src_pixel[0];
        dst_pixel[5] = src_pixel[1];
        if (num_channels == 4) {
          dst_pixel[6] = src_pixel[6];
          dst_pixel[7] = src_pixel[7];
        }
      }
    }

    if (swap_16) {
      for (size_t i = 0; i < bytes_per_line; i += 2) {
        std::swap(dst_row[i], dst_row[i + 1]);
      }
    }
  }

  return expected;
}

struct Xorshift32 {
  uint32_t s;
  explicit Xorshift32(uint32_t seed) : s(seed ? seed : 1u) {}
  uint32_t Next() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
  }
};

void WriteSample(uint8_t *dst, uint16_t val, size_t bytes_per_channel,
                 FPNGEByteOrder byte_order) {
  if (bytes_per_channel == 1) {
    dst[0] = static_cast<uint8_t>(val);
    return;
  }
  bool little = (byte_order == FPNGE_ENDIAN_LITTLE);
  if (byte_order == FPNGE_ENDIAN_NATIVE) {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) &&                \
    __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    little = false;
#else
    little = true;
#endif
  }
  if (little) {
    dst[0] = static_cast<uint8_t>(val & 0xFFu);
    dst[1] = static_cast<uint8_t>(val >> 8);
  } else {
    dst[0] = static_cast<uint8_t>(val >> 8);
    dst[1] = static_cast<uint8_t>(val & 0xFFu);
  }
}

void FillStructuredPixels(std::vector<uint8_t> &raw_pixels, size_t width,
                          size_t height, size_t row_stride,
                          size_t bytes_per_line, size_t bytes_per_channel,
                          size_t num_channels, FPNGEByteOrder byte_order,
                          uint8_t pattern_mode, bool tile_input,
                          uint8_t fill_byte, uint32_t seed,
                          const std::vector<uint8_t> &remaining,
                          FuzzedDataProvider &fdp) {
  Xorshift32 rng(seed);
  const size_t bpp = bytes_per_channel * num_channels;

  if (pattern_mode <= 1) {
    // Raw fuzzed bytes (padded or tiled), preserving byte-level fuzz control.
    if (!remaining.empty()) {
      if (tile_input) {
        for (size_t i = 0; i < raw_pixels.size(); ++i) {
          raw_pixels[i] = remaining[i % remaining.size()];
        }
      } else {
        std::memcpy(raw_pixels.data(), remaining.data(),
                    std::min(remaining.size(), raw_pixels.size()));
      }
    } else if (tile_input) {
      for (size_t i = 0; i < raw_pixels.size(); ++i) {
        raw_pixels[i] = static_cast<uint8_t>(fill_byte + i * 37u);
      }
    }
  } else if (pattern_mode <= 3) {
    // 2D smooth gradients with bounded noise and occasional spikes to exercise
    // all PNG predictors, row-to-row switching, 16-bit hi/lo structure, and
    // full-256 SIMD-fast-path <-> scalar-fallback transitions.
    uint16_t base[4], dx[4], dy[4];
    const int32_t slope_range = (bytes_per_channel == 1) ? 32 : 512;
    for (size_t c = 0; c < num_channels; ++c) {
      base[c] = fdp.ConsumeIntegral<uint16_t>();
      dx[c] = static_cast<uint16_t>(
          fdp.ConsumeIntegralInRange<int32_t>(-slope_range, slope_range));
      dy[c] = static_cast<uint16_t>(
          fdp.ConsumeIntegralInRange<int32_t>(-slope_range, slope_range));
    }
    const unsigned noise_bits = fdp.ConsumeIntegralInRange<unsigned>(0, 5);
    const uint32_t noise_mask = (1u << noise_bits) - 1u;
    const uint32_t spike_mask =
        (1u << fdp.ConsumeIntegralInRange<unsigned>(3, 9)) - 1u;
    const size_t flip_y = height / 2;
    for (size_t y = 0; y < height; ++y) {
      uint8_t *row = raw_pixels.data() + y * row_stride;
      const uint32_t ry = static_cast<uint32_t>(y >= flip_y ? y - flip_y : y);
      for (size_t x = 0; x < width; ++x) {
        uint8_t *px = row + x * bpp;
        for (size_t c = 0; c < num_channels; ++c) {
          uint32_t r = rng.Next();
          const uint16_t cur_dy =
              (y >= flip_y) ? static_cast<uint16_t>(0u - dy[c]) : dy[c];
          uint32_t v = static_cast<uint32_t>(base[c]) +
                       static_cast<uint32_t>(x) * dx[c] + ry * cur_dy;
          v += (r & noise_mask);
          if ((r & spike_mask) == 0) {
            v += (r >> 16);
          }
          WriteSample(px + c * bytes_per_channel, static_cast<uint16_t>(v),
                      bytes_per_channel, byte_order);
        }
      }
    }
  } else if (pattern_mode == 4) {
    // Flat UI-like bands and rectangles with sharp edges to exercise long RLE
    // zero runs, boundary lengths, and EncodeMixed transitions.
    const size_t num_rects = fdp.ConsumeIntegralInRange<size_t>(1, 12);
    for (size_t i = 0; i < num_rects; ++i) {
      const size_t y0 = fdp.ConsumeIntegralInRange<size_t>(0, height - 1);
      const size_t y1 = fdp.ConsumeIntegralInRange<size_t>(y0, height - 1);
      const size_t x0 = fdp.ConsumeIntegralInRange<size_t>(0, width - 1);
      const size_t x1 = fdp.ConsumeIntegralInRange<size_t>(x0, width - 1);
      uint8_t color[8];
      for (size_t b = 0; b < bpp; ++b) {
        color[b] = fdp.ConsumeIntegral<uint8_t>();
      }
      const bool striped = fdp.ConsumeBool();
      for (size_t y = y0; y <= y1; ++y) {
        uint8_t *row = raw_pixels.data() + y * row_stride;
        for (size_t x = x0; x <= x1; ++x) {
          uint8_t *px = row + x * bpp;
          if (striped && ((x ^ y) & 1u)) {
            for (size_t b = 0; b < bpp; ++b) {
              px[b] = static_cast<uint8_t>(color[b] ^ 0x5Au);
            }
          } else {
            std::memcpy(px, color, bpp);
          }
        }
      }
    }
  } else if (pattern_mode == 5) {
    // Power-law / heavily skewed distribution across all 256 byte values to
    // stress Package-Merge depth-14 length limiting.
    const uint8_t shift = fdp.ConsumeIntegral<uint8_t>();
    for (size_t y = 0; y < height; ++y) {
      uint8_t *row = raw_pixels.data() + y * row_stride;
      for (size_t i = 0; i < bytes_per_line; ++i) {
        uint32_t r = rng.Next();
        unsigned bucket = 0;
        uint32_t t = r | (1u << 23);
        while ((t & 1u) == 0) {
          t >>= 1;
          ++bucket;
        }
        unsigned bits = std::min<unsigned>(bucket, 8u);
        uint32_t mask = (bits == 8u) ? 0xFFu : ((1u << bits) - 1u);
        uint8_t delta = static_cast<uint8_t>((r >> 16) & mask);
        row[i] = static_cast<uint8_t>((r & (1u << 31)) ? (shift - delta)
                                                       : (shift + delta));
      }
    }
  } else if (pattern_mode == 6) {
    // High-entropy or mixed compressible/incompressible regions to trigger
    // single-block and multi-block stored-block fallbacks (including 3-block
    // Huffman->Stored->Huffman and Stored->Huffman->Stored).
    const unsigned layout = tile_input ? (fill_byte & 3u) : 4u;
    const size_t t1 = height / 3;
    const size_t t2 = (height * 2) / 3;
    for (size_t y = 0; y < height; ++y) {
      bool is_random = true;
      if (layout == 0) {
        is_random = (y >= height / 2);
      } else if (layout == 1) {
        is_random = (y < height / 2);
      } else if (layout == 2) {
        is_random = (y >= t1 && y < t2);
      } else if (layout == 3) {
        is_random = (y < t1 || y >= t2);
      }
      if (!is_random) {
        continue;
      }
      uint8_t *row = raw_pixels.data() + y * row_stride;
      for (size_t i = 0; i < bytes_per_line; ++i) {
        row[i] = static_cast<uint8_t>(rng.Next());
      }
    }
  } else {
    // Row-by-row mixed modes (flat, horizontal ramp, vertical repeat, noise)
    // to exercise aggressive predictor switching across rows.
    for (size_t y = 0; y < height; ++y) {
      uint8_t *row = raw_pixels.data() + y * row_stride;
      const uint32_t mode = rng.Next() & 3u;
      if (mode == 0) {
        std::memset(row, static_cast<int>(rng.Next() & 0xFFu), bytes_per_line);
      } else if (mode == 1) {
        uint8_t v = static_cast<uint8_t>(rng.Next());
        uint8_t step = static_cast<uint8_t>((rng.Next() & 7u) + 1u);
        for (size_t i = 0; i < bytes_per_line; ++i) {
          row[i] = static_cast<uint8_t>(v + i * step);
        }
      } else if (mode == 2 && y > 0) {
        std::memcpy(row, raw_pixels.data() + (y - 1) * row_stride,
                    bytes_per_line);
        if (bytes_per_line > 0) {
          row[rng.Next() % bytes_per_line] ^=
              static_cast<uint8_t>(rng.Next() | 1u);
        }
      } else {
        for (size_t i = 0; i < bytes_per_line; ++i) {
          row[i] = static_cast<uint8_t>(rng.Next());
        }
      }
    }
  }

  // Poison inter-row stride padding so any over-read past bytes_per_line
  // corrupts encoded pixels and is caught by round-trip verification.
  if (row_stride > bytes_per_line) {
    for (size_t y = 0; y + 1 < height; ++y) {
      uint8_t *pad = raw_pixels.data() + y * row_stride + bytes_per_line;
      for (size_t i = 0; i < row_stride - bytes_per_line; ++i) {
        pad[i] = static_cast<uint8_t>(0xA5u ^ (y * 31u) ^ (i * 17u));
      }
    }
  }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  FuzzedDataProvider fdp(data, size);

  const uint32_t flags = fdp.ConsumeIntegral<uint32_t>();
  const size_t bytes_per_channel = (flags & 1u) ? 2 : 1;
  const size_t num_channels = ((flags >> 1) & 3u) + 1;
  const bool use_default_options = ((flags >> 3) & 1u) != 0;
  const int channel_order =
      ((flags >> 4) & 1u) ? FPNGE_ORDER_BGR : FPNGE_ORDER_RGB;
  const int cicp_colorspace =
      ((flags >> 5) & 1u) ? FPNGE_CICP_PQ : FPNGE_CICP_NONE;
  const int predictor =
      static_cast<int>(((flags >> 6) & 7u) % (FPNGE_PREDICTOR_STORED + 1));
  const bool full_huffman = ((flags >> 9) & 1u) != 0;
  const FPNGEByteOrder byte_order = static_cast<FPNGEByteOrder>(
      ((flags >> 10) & 3u) % (FPNGE_ENDIAN_NATIVE + 1));
  const uint8_t pattern_mode = static_cast<uint8_t>((flags >> 12) & 7u);
  const size_t size_mode = (flags >> 15) & 15u;
  const size_t num_chunks = (flags >> 19) & 3u;
  const bool tile_input = ((flags >> 21) & 1u) != 0;
  const bool null_empty_chunk_ptr = ((flags >> 22) & 1u) != 0;
  const int huffman_sample = static_cast<int>((flags >> 23) & 127u);
  const uint8_t fill_byte = fdp.ConsumeIntegral<uint8_t>();

  size_t width = 1;
  size_t height = 1;
  bool is_multiblock = false;
  const size_t bpp = num_channels * bytes_per_channel;
  if (size_mode < 8) {
    width = fdp.ConsumeIntegralInRange<size_t>(1, 32);
    height = fdp.ConsumeIntegralInRange<size_t>(1, 16);
  } else if (size_mode < 12) {
    // Routinely cross 16/32/64-byte SIMD chunks and the zero_copy threshold.
    width = fdp.ConsumeIntegralInRange<size_t>(1, 160);
    height = fdp.ConsumeIntegralInRange<size_t>(1, 32);
  } else if (size_mode == 12) {
    width = fdp.ConsumeIntegralInRange<size_t>(1, 1024);
    height = fdp.ConsumeIntegralInRange<size_t>(1, 8);
  } else if (size_mode == 13) {
    // Cross the 4096-byte kZeroRow/stack_pdata threshold for all bpp values.
    const size_t base_w = (4096 + bpp - 1) / bpp;
    const size_t min_w = (base_w > 16) ? (base_w - 16) : 1;
    width = fdp.ConsumeIntegralInRange<size_t>(min_w, base_w + 128);
    height = fdp.ConsumeIntegralInRange<size_t>(1, 4);
  } else if (size_mode == 14) {
    width = fdp.ConsumeIntegralInRange<size_t>(1, 16);
    height = fdp.ConsumeIntegralInRange<size_t>(1, 1024);
  } else if (fdp.ConsumeIntegralInRange<uint8_t>(0, 7) == 0) {
    // Occasionally exceed the 4 MiB / height >= 256 multi-block DEFLATE
    // threshold (up to ~6.5 MiB / 3 blocks), including mixed
    // compressible/incompressible regions.
    is_multiblock = true;
    width = (16384 + bpp - 1) / bpp + fdp.ConsumeIntegralInRange<size_t>(0, 16);
    height = fdp.ConsumeIntegralInRange<size_t>(256, 400);
  } else {
    // Medium-large 2D images with rich histograms (fast to decode, stresses
    // Package-Merge depth limiting and sampling).
    width = fdp.ConsumeIntegralInRange<size_t>(64, 256);
    height = fdp.ConsumeIntegralInRange<size_t>(32, 128);
  }

  const size_t bytes_per_line = width * num_channels * bytes_per_channel;
  const size_t extra_stride = fdp.ConsumeIntegralInRange<size_t>(0, 64);
  const size_t row_stride = bytes_per_line + extra_stride;

  FPNGEOptions options;
  std::vector<PngChunk> expected_ancillary;
  std::vector<FPNGEAdditionalChunk> raw_additional_chunks;

  if (!use_default_options) {
    FPNGEFillOptions(&options, FPNGE_COMPRESS_LEVEL_DEFAULT, cicp_colorspace);
    options.predictor = static_cast<char>(predictor);
    options.huffman_sample = static_cast<char>(huffman_sample);
    options.channel_order = static_cast<char>(channel_order);
    options.byte_order = static_cast<char>(byte_order);
    options.full_huffman = full_huffman ? 1 : 0;

    if (cicp_colorspace == FPNGE_CICP_PQ) {
      expected_ancillary.push_back(
          PngChunk{"cICP", std::string("\x09\x10\x00\x01", 4)});
    }

    expected_ancillary.reserve(expected_ancillary.size() + num_chunks);
    raw_additional_chunks.reserve(num_chunks);

    for (size_t i = 0; i < num_chunks; ++i) {
      // Generate a private safe-to-copy ancillary chunk name [a-z]{2}[A-Z][a-z]
      // per PNG spec 5.4 so LodePNG does not interpret public chunk payloads.
      uint16_t name_bits = fdp.ConsumeIntegral<uint16_t>();
      std::string name(4, '\0');
      name[0] = static_cast<char>('a' + (name_bits % 26));
      name_bits /= 26;
      name[1] = static_cast<char>('a' + (name_bits % 26));
      name_bits /= 26;
      name[2] = static_cast<char>('A' + (name_bits % 26));
      name_bits /= 26;
      name[3] = static_cast<char>('a' + (name_bits % 26));

      const size_t chunk_len = fdp.ConsumeIntegralInRange<size_t>(0, 64);
      std::string chunk_data = fdp.ConsumeBytesAsString(chunk_len);
      expected_ancillary.push_back(
          PngChunk{std::move(name), std::move(chunk_data)});
    }

    const size_t cicp_offset = (cicp_colorspace == FPNGE_CICP_PQ) ? 1 : 0;
    for (size_t i = 0; i < num_chunks; ++i) {
      const PngChunk &stored = expected_ancillary[cicp_offset + i];
      FPNGEAdditionalChunk chunk;
      std::memcpy(chunk.name, stored.name.data(), 4);
      chunk.data = (stored.data.empty() && null_empty_chunk_ptr)
                       ? nullptr
                       : stored.data.data();
      chunk.data_size = static_cast<int>(stored.data.size());
      raw_additional_chunks.push_back(chunk);
    }

    options.num_additional_chunks =
        static_cast<int>(raw_additional_chunks.size());
    options.additional_chunks =
        raw_additional_chunks.empty() ? nullptr : raw_additional_chunks.data();
  }

  const size_t input_size = (height - 1) * row_stride + bytes_per_line;
  const uint32_t pixel_seed =
      fdp.ConsumeIntegral<uint32_t>() ^ (flags * 0x9E3779B9u);
  const uint8_t effective_mode = (is_multiblock && tile_input) ? 6 : pattern_mode;
  const std::vector<uint8_t> remaining =
      (effective_mode <= 1) ? fdp.ConsumeRemainingBytes<uint8_t>()
                            : std::vector<uint8_t>{};

  const FPNGEByteOrder effective_byte_order =
      !use_default_options ? byte_order : FPNGE_ENDIAN_BIG;
  std::vector<uint8_t> raw_pixels(input_size, fill_byte);
  FillStructuredPixels(raw_pixels, width, height, row_stride, bytes_per_line,
                       bytes_per_channel, num_channels, effective_byte_order,
                       effective_mode, tile_input, fill_byte, pixel_seed,
                       remaining, fdp);

  const size_t alloc_size = FPNGEOutputAllocSize(
      bytes_per_channel, num_channels, width, height,
      use_default_options ? nullptr : &options);
  std::vector<uint8_t> output(alloc_size, 0);

  if (alloc_size > 0) {
    const size_t undersized = FPNGEEncode(
        bytes_per_channel, num_channels, raw_pixels.data(), width, row_stride,
        height, output.data(), alloc_size - 1,
        use_default_options ? nullptr : &options);
    if (undersized != 0) {
      FAIL("FPNGEEncode accepted undersized output_size=%zu < alloc_size=%zu",
           alloc_size - 1, alloc_size);
    }
  }
  if (!use_default_options) {
    auto expect_reject = [&](const FPNGEOptions &bad_opt, const char *label) {
      std::vector<uint8_t> tmp;
      const size_t need = FPNGEOutputAllocSize(bytes_per_channel, num_channels,
                                               width, height, &bad_opt);
      if (need > output.size()) {
        tmp.resize(need);
      }
      uint8_t *dst = tmp.empty() ? output.data() : tmp.data();
      size_t dst_sz = tmp.empty() ? output.size() : tmp.size();
      if (FPNGEEncode(bytes_per_channel, num_channels, raw_pixels.data(), width,
                      row_stride, height, dst, dst_sz, &bad_opt) != 0) {
        FAIL("FPNGEEncode accepted invalid %s", label);
      }
    };
    FPNGEOptions bad = options;
    bad.full_huffman = 2;
    expect_reject(bad, "full_huffman");
    bad = options;
    bad.predictor = FPNGE_PREDICTOR_STORED + 1;
    expect_reject(bad, "predictor");
    bad = options;
    bad.byte_order = FPNGE_ENDIAN_NATIVE + 1;
    expect_reject(bad, "byte_order");
    bad = options;
    bad.channel_order = 2;
    expect_reject(bad, "channel_order");
    bad = options;
    bad.huffman_sample = -1;
    expect_reject(bad, "huffman_sample");
    bad = options;
    bad.cicp_colorspace = 2;
    expect_reject(bad, "cicp_colorspace");
    const FPNGEAdditionalChunk bad_chunks[4] = {
        {{'1', '2', '3', '4'}, nullptr, 0},
        {{'I', 'H', 'D', 'R'}, nullptr, 0},
        {{'A', 'b', 'c', 'd'}, nullptr, 0},
        {{'a', 'b', 'c', 'd'}, nullptr, 0},
    };
    bad = options;
    bad.num_additional_chunks = 1;
    bad.additional_chunks = &bad_chunks[fill_byte & 3u];
    expect_reject(bad, "additional chunk name");
    if (cicp_colorspace != FPNGE_CICP_NONE) {
      const FPNGEAdditionalChunk dup_cicp = {{'c', 'I', 'C', 'P'}, nullptr, 0};
      bad = options;
      bad.num_additional_chunks = 1;
      bad.additional_chunks = &dup_cicp;
      expect_reject(bad, "duplicate cICP chunk");
    }
    FPNGEFillOptions(nullptr, FPNGE_COMPRESS_LEVEL_DEFAULT, FPNGE_CICP_NONE);
    FPNGEFillOptions(&bad, FPNGE_COMPRESS_LEVEL_DEFAULT, 256);
    expect_reject(bad, "out-of-range cicp_colorspace from FPNGEFillOptions");
  }
  if (FPNGEOutputAllocSize(3, num_channels, width, height, nullptr) != 0 ||
      FPNGEOutputAllocSize(bytes_per_channel, 5, width, height, nullptr) != 0 ||
      FPNGEOutputAllocSize(bytes_per_channel, num_channels, 0, height,
                           nullptr) != 0 ||
      FPNGEOutputAllocSize(bytes_per_channel, num_channels,
                           size_t{0x80000000u}, 1, nullptr) != 0 ||
      FPNGEOutputAllocSize(2, 4, size_t{0x7FFFFFFFu}, size_t{0x7FFFFFFFu},
                           nullptr) != 0) {
    FAIL("FPNGEOutputAllocSize accepted invalid or overflowing parameters");
  }
  if (FPNGEEncode(bytes_per_channel, num_channels, raw_pixels.data(), 0,
                  row_stride, height, output.data(), output.size(),
                  use_default_options ? nullptr : &options) != 0 ||
      FPNGEEncode(bytes_per_channel, num_channels, raw_pixels.data(), width,
                  bytes_per_line - 1, height, output.data(), output.size(),
                  use_default_options ? nullptr : &options) != 0) {
    FAIL("FPNGEEncode accepted invalid dimensions or stride");
  }

  const size_t encoded_size = FPNGEEncode(
      bytes_per_channel, num_channels, raw_pixels.data(), width, row_stride,
      height, output.data(), output.size(),
      use_default_options ? nullptr : &options);

  if (encoded_size == 0 || encoded_size > output.size()) {
    FAIL("FPNGEEncode returned invalid encoded_size=%zu for buffer size=%zu",
         encoded_size, output.size());
  }

  static constexpr std::array<uint8_t, 8> kPngSignature = {
      0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
  if (encoded_size < kPngSignature.size() ||
      std::memcmp(output.data(), kPngSignature.data(), kPngSignature.size()) !=
          0) {
    FAIL("Encoded output lacks valid PNG signature (encoded_size=%zu)",
         encoded_size);
  }

  lodepng::State state;
  unsigned int inspected_width = 0;
  unsigned int inspected_height = 0;
  if (const unsigned int inspect_error =
          lodepng_inspect(&inspected_width, &inspected_height, &state,
                          output.data(), encoded_size);
      inspect_error != 0) {
    FAIL("lodepng_inspect failed (%u): %s", inspect_error,
         lodepng_error_text(inspect_error));
  }

  std::vector<unsigned char> decoded_pixels;
  unsigned int decoded_width = 0;
  unsigned int decoded_height = 0;
  if (const unsigned int decode_error = lodepng::decode(
          decoded_pixels, decoded_width, decoded_height, output.data(),
          encoded_size, state.info_png.color.colortype,
          state.info_png.color.bitdepth);
      decode_error != 0) {
    FAIL("lodepng::decode failed (%u): %s", decode_error,
         lodepng_error_text(decode_error));
  }

  const LodePNGColorType expected_color_type =
      GetExpectedColorType(num_channels);
  if (inspected_width != width || inspected_height != height ||
      decoded_width != width || decoded_height != height ||
      state.info_png.color.bitdepth != bytes_per_channel * 8 ||
      state.info_png.color.colortype != expected_color_type) {
    FAIL("Header mismatch: inspected=%ux%u decoded=%ux%u bitdepth=%u "
         "colortype=%d, expected=%zux%zu bitdepth=%zu colortype=%d",
         inspected_width, inspected_height, decoded_width, decoded_height,
         state.info_png.color.bitdepth,
         static_cast<int>(state.info_png.color.colortype), width, height,
         bytes_per_channel * 8, static_cast<int>(expected_color_type));
  }

  const size_t expected_raw_size = lodepng_get_raw_size(
      decoded_width, decoded_height, &state.info_png.color);
  if (decoded_pixels.size() != bytes_per_line * height ||
      decoded_pixels.size() != expected_raw_size) {
    FAIL("Decoded pixel buffer size mismatch: got %zu, expected %zu (raw=%zu)",
         decoded_pixels.size(), bytes_per_line * height, expected_raw_size);
  }

  std::vector<PngChunk> actual_ancillary;
  const uint8_t *chunk = output.data() + kPngSignature.size();
  const uint8_t *const end = output.data() + encoded_size;
  size_t chunk_index = 0;
  bool saw_idat = false;
  std::string last_chunk_type;
  size_t last_chunk_length = 0;

  while (chunk < end) {
    if (end - chunk < 12 ||
        lodepng_chunk_length(chunk) > static_cast<size_t>(end - chunk - 12)) {
      FAIL("Truncated PNG chunk at offset %zu",
           static_cast<size_t>(chunk - output.data()));
    }
    if (lodepng_chunk_check_crc(chunk) != 0) {
      FAIL("Invalid PNG chunk CRC at chunk_index=%zu", chunk_index);
    }
    char type_buf[5] = {};
    lodepng_chunk_type(type_buf, chunk);
    const std::string type_str(type_buf);
    const size_t chunk_length = lodepng_chunk_length(chunk);
    if (chunk_index == 0 && type_str != "IHDR") {
      FAIL("First PNG chunk must be IHDR, got %s", type_str.c_str());
    }
    if (type_str == "IDAT") {
      saw_idat = true;
    }
    if (type_str != "IHDR" && type_str != "IDAT" && type_str != "IEND") {
      actual_ancillary.push_back(PngChunk{
          type_str,
          std::string(
              reinterpret_cast<const char *>(lodepng_chunk_data_const(chunk)),
              chunk_length),
      });
    }
    last_chunk_type = type_str;
    last_chunk_length = chunk_length;
    ++chunk_index;
    chunk = lodepng_chunk_next_const(chunk, end);
  }

  if (chunk != end || chunk_index < 3 || !saw_idat ||
      last_chunk_type != "IEND" || last_chunk_length != 0) {
    FAIL("Invalid PNG chunk framing: chunk_count=%zu saw_idat=%d "
         "last_chunk=%s(%zuB)",
         chunk_index, saw_idat ? 1 : 0, last_chunk_type.c_str(),
         last_chunk_length);
  }

  if (actual_ancillary != expected_ancillary) {
    FAIL("Ancillary chunk mismatch: got %zu chunks, expected %zu chunks",
         actual_ancillary.size(), expected_ancillary.size());
  }

  const FPNGEColorChannelOrder expected_order =
      (!use_default_options && options.channel_order == FPNGE_ORDER_BGR)
          ? FPNGE_ORDER_BGR
          : FPNGE_ORDER_RGB;
  const FPNGEByteOrder expected_byte_order =
      !use_default_options ? byte_order : FPNGE_ENDIAN_BIG;
  const std::vector<uint8_t> expected_pixels = ConvertToExpectedRgbOrder(
      raw_pixels, row_stride, width, height, bytes_per_channel, num_channels,
      expected_order, expected_byte_order);

  if (decoded_pixels != expected_pixels) {
    for (size_t i = 0; i < expected_pixels.size(); ++i) {
      if (decoded_pixels[i] != expected_pixels[i]) {
        const size_t row = i / bytes_per_line;
        const size_t col =
            (i % bytes_per_line) / (bytes_per_channel * num_channels);
        FAIL("Decoded pixel mismatch at byte %zu (row %zu, col %zu): got %u, "
             "expected %u",
             i, row, col, static_cast<unsigned>(decoded_pixels[i]),
             static_cast<unsigned>(expected_pixels[i]));
      }
    }
  }

  return 0;
}
