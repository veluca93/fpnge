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
#ifndef FPNGE_H
#define FPNGE_H
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

enum FPNGECicpColorspace { FPNGE_CICP_NONE, FPNGE_CICP_PQ };

enum FPNGEOptionsPredictor {
  FPNGE_PREDICTOR_FIXED_NOOP,
  FPNGE_PREDICTOR_FIXED_SUB,
  FPNGE_PREDICTOR_FIXED_TOP,
  FPNGE_PREDICTOR_FIXED_AVG,
  FPNGE_PREDICTOR_FIXED_PAETH,
  FPNGE_PREDICTOR_APPROX,
  FPNGE_PREDICTOR_STORED // Uncompressed deflate stored blocks (PNG filter 0)
};

enum FPNGEColorChannelOrder {
  FPNGE_ORDER_RGB,
  FPNGE_ORDER_BGR,
};

enum FPNGEByteOrder {
  FPNGE_ENDIAN_BIG = 0,
  FPNGE_ENDIAN_LITTLE = 1,
  FPNGE_ENDIAN_NATIVE = 2,
};

struct FPNGEAdditionalChunk {
  char name[4];
  const char *data;
  int data_size;
};

struct FPNGEOptions {
  char predictor;       // FPNGEOptionsPredictor
  char huffman_sample;  // 0-127: how much of the image to sample
  char cicp_colorspace; // FPNGECicpColorspace
  char channel_order;   // FPNGEColorChannelOrder
  char byte_order;      // FPNGEByteOrder (for 16-bit input)
  char full_huffman;    // 0 = fast SIMD Huffman, 1 = full-256 Huffman
  int num_additional_chunks;
  const struct FPNGEAdditionalChunk *additional_chunks;
};

#define FPNGE_COMPRESS_LEVEL_DEFAULT 4
#define FPNGE_COMPRESS_LEVEL_BEST 5
static inline void FPNGEFillOptions(struct FPNGEOptions *options, int level,
                                    int cicp_colorspace) {
  if (options == NULL) {
    return;
  }
  options->cicp_colorspace =
      (cicp_colorspace >= 0 && cicp_colorspace <= 127)
          ? (char)cicp_colorspace
          : (char)-1;
  options->huffman_sample = 1;
  options->num_additional_chunks = 0;
  options->additional_chunks = NULL;
  options->channel_order = FPNGE_ORDER_RGB;
  options->byte_order = FPNGE_ENDIAN_BIG;
  options->full_huffman = 0;
  switch (level) {
  case 0:
    options->predictor = FPNGE_PREDICTOR_STORED;
    break;
  case 1:
    options->predictor = FPNGE_PREDICTOR_FIXED_TOP;
    break;
  case 2:
    options->predictor = FPNGE_PREDICTOR_FIXED_PAETH;
    break;
  case 3:
    options->predictor = FPNGE_PREDICTOR_APPROX;
    break;
  case 5:
    options->huffman_sample = 23;
    options->predictor = FPNGE_PREDICTOR_APPROX;
    options->full_huffman = 1;
    break;
  default:
    options->predictor = FPNGE_PREDICTOR_APPROX;
    options->full_huffman = 1;
    break;
  }
}

// bytes_per_channel = 1/2 for 8-bit and 16-bit. num_channels: 1/2/3/4
// (G/GA/RGB/RGBA). 16-bit inputs default to big-endian (PNG network order)
// and can be configured via options->byte_order.
// Returns 0 on invalid arguments or insufficient output_size.
size_t FPNGEEncode(size_t bytes_per_channel, size_t num_channels,
                   const void *data, size_t width, size_t row_stride,
                   size_t height, void *output, size_t output_size,
                   const struct FPNGEOptions *options);

// Computes an upper bound on the output buffer size for FPNGEEncode, including
// any additional_chunks when options != NULL. Returns 0 on invalid parameters
// or size_t overflow.
static inline size_t FPNGEOutputAllocSize(size_t bytes_per_channel,
                                          size_t num_channels, size_t width,
                                          size_t height,
                                          const struct FPNGEOptions *options) {
  if ((bytes_per_channel != 1 && bytes_per_channel != 2) ||
      num_channels == 0 || num_channels > 4 || width == 0 ||
      width > (size_t)0x7FFFFFFFu || height == 0 ||
      height > (size_t)0x7FFFFFFFu) {
    return 0;
  }
  size_t max_sz = (~(size_t)0) >> (sizeof(size_t) >= 8 ? 8 : 1);
  size_t bpp = bytes_per_channel * num_channels;
  if (width > (size_t)0x3FFFFFFFu / bpp || width > (max_sz - 2) / (2 * bpp)) {
    return 0;
  }
  size_t row_bound = 2 * bpp * width + 2;
  if (height > (max_sz - 2048) / row_bound) {
    return 0;
  }
  // likely an overestimate
  size_t total = 2048 + row_bound * height;
  size_t idat_overhead = (total / (size_t)(16u << 20)) * 12;
  if (idat_overhead > max_sz - total) {
    return 0;
  }
  total += idat_overhead;
  if (options == NULL) {
    return total;
  }
  if (options->num_additional_chunks < 0 ||
      (options->num_additional_chunks > 0 &&
       options->additional_chunks == NULL)) {
    return 0;
  }
  for (int i = 0; i < options->num_additional_chunks; i++) {
    int data_size = options->additional_chunks[i].data_size;
    if (data_size < 0 || (size_t)data_size > (size_t)0x7FFFFFFFu) {
      return 0;
    }
    size_t chunk_bytes = 12 + (size_t)data_size;
    if (chunk_bytes > max_sz - total) {
      return 0;
    }
    total += chunk_bytes;
  }
  return total;
}

#ifdef __cplusplus
}
#endif

#endif
