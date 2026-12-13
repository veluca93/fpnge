#!/bin/bash -e
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

mkdir -p build/fuzz_corpus

fetch_file() {
  local dst="$1" url="$2"
  if [ ! -f "$dst" ]; then
    wget -O "${dst}.tmp" "$url"
    mv "${dst}.tmp" "$dst"
  fi
}

fetch_file build/lodepng.cpp https://raw.githubusercontent.com/lvandeve/lodepng/8c6a9e30576f07bf470ad6f09458a2dcd7a6a84a/lodepng.cpp
fetch_file build/lodepng.h https://raw.githubusercontent.com/lvandeve/lodepng/8c6a9e30576f07bf470ad6f09458a2dcd7a6a84a/lodepng.h
[ -f build/lodepng_fuzz.o ] || clang++ -O2 -fsanitize=address -c build/lodepng.cpp -o build/lodepng_fuzz.o

python3 - build/fuzz_corpus <<'PY'
import os, sys

out_dir = sys.argv[1]

def enc_range(val, lo, hi):
  assert lo <= val <= hi, f"{val} out of range [{lo}, {hi}]"
  rng = hi - lo
  n = 0
  while (rng >> (n * 8)) > 0:
    n += 1
  return (val - lo).to_bytes(n, "little")

def make_seed(
    *, bpc=1, ch=3, default_opt=0, bgr=0, pq=0, pred=5, full_huff=1,
    endian=0, pat=2, size_mode=8, chunks=(), tile=0, null_chunk=0, sample=1,
    fill=0, w=64, h=16, stride=0, seed=0x12345678, raw=b"", multiblock=False,
):
  flags = (
      ((bpc == 2) << 0)
      | ((ch - 1) << 1)
      | (default_opt << 3)
      | (bgr << 4)
      | (pq << 5)
      | (pred << 6)
      | (full_huff << 9)
      | (endian << 10)
      | (pat << 12)
      | (size_mode << 15)
      | (len(chunks) << 19)
      | (tile << 21)
      | (null_chunk << 22)
      | (sample << 23)
  )
  front = bytearray()
  back = [flags.to_bytes(4, "little"), bytes([fill])]
  bpp = bpc * ch
  if size_mode < 8:
    back += [enc_range(w, 1, 32), enc_range(h, 1, 16)]
    actual_w, actual_h = w, h
  elif size_mode < 12:
    back += [enc_range(w, 1, 160), enc_range(h, 1, 32)]
    actual_w, actual_h = w, h
  elif size_mode == 12:
    back += [enc_range(w, 1, 1024), enc_range(h, 1, 8)]
    actual_w, actual_h = w, h
  elif size_mode == 13:
    base_w = (4096 + bpp - 1) // bpp
    min_w = max(1, base_w - 16)
    back += [enc_range(w, min_w, base_w + 128), enc_range(h, 1, 4)]
    actual_w, actual_h = w, h
  elif size_mode == 14:
    back += [enc_range(w, 1, 16), enc_range(h, 1, 1024)]
    actual_w, actual_h = w, h
  elif multiblock:
    back += [enc_range(0, 0, 7), enc_range(w, 0, 16), enc_range(h, 256, 400)]
    actual_w, actual_h = (16384 + bpp - 1) // bpp + w, h
  else:
    back += [enc_range(1, 0, 7), enc_range(w, 64, 256), enc_range(h, 32, 128)]
    actual_w, actual_h = w, h
  back.append(enc_range(stride, 0, 64))
  if not default_opt:
    for idx, data in enumerate(chunks):
      back.append((idx * 37 + 1).to_bytes(2, "little"))
      back.append(enc_range(len(data), 0, 64))
      front.extend(data)
  back.append(seed.to_bytes(4, "little"))
  eff_mode = 6 if (multiblock and tile) else pat
  if eff_mode in (2, 3):
    srange = 32 if bpc == 1 else 512
    for c in range(ch):
      back.append(((c * 131 + 17) & 0xFFFF).to_bytes(2, "little"))
      back.append(enc_range(3 * c - 4 if bpc == 1 else 97 * c - 120, -srange, srange))
      back.append(enc_range(5 - 2 * c if bpc == 1 else 140 - 73 * c, -srange, srange))
    back.append(enc_range(2, 0, 5))
    back.append(enc_range(5, 3, 9))
  elif eff_mode == 4:
    rects = [
        (0, actual_h // 2, 0, actual_w // 2, 0x20, 0),
        (actual_h // 4, actual_h - 1, actual_w // 3, actual_w - 1, 0xD0, 1),
        (actual_h // 2, actual_h - 1, 0, actual_w - 1, 0x77, 0),
    ]
    back.append(enc_range(len(rects), 1, 12))
    for y0, y1, x0, x1, col, striped in rects:
      y0, y1 = min(y0, actual_h - 1), min(y1, actual_h - 1)
      x0, x1 = min(x0, actual_w - 1), min(x1, actual_w - 1)
      back += [
          enc_range(y0, 0, actual_h - 1),
          enc_range(y1, y0, actual_h - 1),
          enc_range(x0, 0, actual_w - 1),
          enc_range(x1, x0, actual_w - 1),
      ]
      for b in range(bpp):
        back.append(bytes([(col + b * 41) & 0xFF]))
      back.append(enc_range(striped, 0, 1))
  elif eff_mode == 5:
    back.append(bytes([0x40]))
  return bytes(front) + raw + b"".join(reversed(back))

seeds = [
    # Small/narrow raw & tiled inputs, default options, ancillary chunks, stride.
    make_seed(bpc=1, ch=1, default_opt=1, pat=0, size_mode=0, w=1, h=1, raw=b"\x7f"),
    make_seed(bpc=1, ch=3, pred=0, full_huff=0, pat=0, size_mode=0, w=17, h=7, stride=5, raw=bytes(range(64))),
    make_seed(bpc=1, ch=4, bgr=1, pq=1, pred=1, full_huff=0, pat=1, tile=1, size_mode=1, w=31, h=9, stride=13, chunks=(b"", b"hello"), null_chunk=1, raw=b"\x00\x01\xfe\xff\x80"),
    make_seed(bpc=2, ch=3, bgr=1, endian=1, pred=2, full_huff=0, pat=2, size_mode=8, w=70, h=12, stride=6),
    make_seed(bpc=2, ch=4, bgr=0, endian=2, pred=3, full_huff=1, pat=2, size_mode=8, w=97, h=16, stride=19),
    make_seed(bpc=2, ch=4, bgr=1, endian=0, pred=4, full_huff=1, pat=2, size_mode=8, w=71, h=12, stride=5),
    # Stored blocks (level 0) across 8-bit/16-bit/BGR/endian/stride (including non-multiple-of-16 3ch BGR tail).
    make_seed(bpc=1, ch=3, bgr=1, pred=6, full_huff=0, pat=2, size_mode=8, w=83, h=10, stride=7),
    make_seed(bpc=2, ch=4, bgr=1, endian=1, pred=6, full_huff=0, pat=4, size_mode=8, w=65, h=8, stride=11),
    # Medium SIMD-crossing widths (1-4ch, 32-sym & full-256) with 2D gradients, UI bands, skewed, random, mixed rows.
    make_seed(bpc=1, ch=1, pred=5, full_huff=0, pat=2, size_mode=9, w=131, h=24, sample=1),
    make_seed(bpc=1, ch=1, pred=0, full_huff=1, pat=2, size_mode=9, w=131, h=24, sample=23),
    make_seed(bpc=1, ch=2, pred=4, full_huff=0, pat=4, size_mode=9, w=145, h=20, sample=0),
    make_seed(bpc=1, ch=4, pred=5, full_huff=1, pat=4, size_mode=10, w=150, h=28, sample=1),
    # Exact RLE remain==1/2 zero-run lengths (260/261 zeros) in ForAllRLESymbols.
    make_seed(bpc=1, ch=1, pred=0, full_huff=1, pat=0, size_mode=12, w=262, h=2, fill=0, raw=b"\x01" + b"\x00" * 260 + b"\x01"),
    make_seed(bpc=1, ch=1, pred=0, full_huff=0, pat=0, size_mode=12, w=263, h=2, fill=0, raw=b"\x01" + b"\x00" * 261 + b"\x01"),
    # Skewed power-law distributions (including large 256x128 sample=127 hitting Package-Merge depth-14 clamping).
    make_seed(bpc=1, ch=3, pred=5, full_huff=0, pat=5, size_mode=15, w=128, h=64, sample=23),
    make_seed(bpc=1, ch=3, pred=5, full_huff=1, pat=5, size_mode=15, w=256, h=128, sample=127),
    make_seed(bpc=1, ch=3, pred=5, full_huff=0, pat=6, size_mode=9, w=120, h=24, tile=0),
    make_seed(bpc=1, ch=3, pred=5, full_huff=1, pat=6, size_mode=9, w=120, h=24, tile=0),
    make_seed(bpc=1, ch=4, pred=5, full_huff=1, pat=6, size_mode=9, w=120, h=24, tile=1, fill=2),
    make_seed(bpc=1, ch=3, pred=5, full_huff=0, pat=7, size_mode=10, w=129, h=30, sample=5),
    make_seed(bpc=1, ch=3, pred=5, full_huff=1, pat=7, size_mode=10, w=129, h=30, sample=127),
    # Wide rows crossing the 4096-byte kZeroRow / stack_pdata threshold (1ch, 4ch, 16-bit).
    make_seed(bpc=1, ch=1, pred=5, full_huff=1, pat=4, size_mode=13, w=4160, h=3, stride=17),
    make_seed(bpc=1, ch=4, pred=5, full_huff=0, pat=2, size_mode=13, w=1040, h=3, stride=9),
    make_seed(bpc=2, ch=3, endian=0, pred=5, full_huff=1, pat=2, size_mode=13, w=700, h=3, stride=4),
    # Tall narrow images exercising huffman_sample striding.
    make_seed(bpc=1, ch=3, pred=5, full_huff=0, pat=7, size_mode=14, w=7, h=512, sample=1),
    make_seed(bpc=1, ch=3, pred=5, full_huff=1, pat=5, size_mode=14, w=13, h=512, sample=23),
    # Multi-block DEFLATE (>= 4 MiB, height >= 256): 2-block and 3-block dynamic<->stored transitions.
    make_seed(bpc=1, ch=4, pred=5, full_huff=0, pat=4, size_mode=15, w=3, h=256, tile=0, multiblock=True),
    make_seed(bpc=1, ch=4, pred=5, full_huff=1, pat=2, size_mode=15, w=3, h=392, tile=1, fill=2, multiblock=True),
    make_seed(bpc=1, ch=4, pred=5, full_huff=1, pat=2, size_mode=15, w=3, h=392, tile=1, fill=3, multiblock=True),
]

for i, data in enumerate(seeds):
  with open(os.path.join(out_dir, f"seed_{i:02d}.bin"), "wb") as f:
    f.write(data)
PY

COMMON_FLAGS=(-O2 -g -Wall -Wextra -Werror -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=all -Ibuild build/lodepng_fuzz.o fpnge.cc fpnge_fuzzer.cc)
CPU_FLAGS="$(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null || true)"

TARGETS=(build/fpnge_fuzzer build/fpnge_fuzzer_dispatch)
clang++ -march=native "${COMMON_FLAGS[@]}" -o build/fpnge_fuzzer
clang++ -msse4.1 -mno-pclmul "${COMMON_FLAGS[@]}" -o build/fpnge_fuzzer_dispatch

if grep -qw avx512vbmi <<<"$CPU_FLAGS"; then
  clang++ -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx2 -mbmi2 -mpclmul -mno-avx512vbmi -DFPNGE_DISABLE_DYNAMIC_DISPATCH "${COMMON_FLAGS[@]}" -o build/fpnge_fuzzer_avx512
  TARGETS+=(build/fpnge_fuzzer_avx512)
fi
if grep -qw avx512f <<<"$CPU_FLAGS"; then
  clang++ -mavx2 -mbmi2 -mpclmul -DFPNGE_DISABLE_DYNAMIC_DISPATCH "${COMMON_FLAGS[@]}" -o build/fpnge_fuzzer_avx2
  TARGETS+=(build/fpnge_fuzzer_avx2)
fi

clang++ -msse4.1 -mno-pclmul -DFPNGE_DISABLE_DYNAMIC_DISPATCH "${COMMON_FLAGS[@]}" -o build/fpnge_fuzzer_nopclmul
TARGETS+=(build/fpnge_fuzzer_nopclmul)

# Split -max_total_time evenly across all targets, and preserve user-supplied
# corpus directory precedence if one is passed.
NUM_TARGETS="${#TARGETS[@]}"
HAS_CORPUS=0
HAS_TIME=0
FUZZ_ARGS=()
for arg in "$@"; do
  if [[ "$arg" != -* ]]; then
    HAS_CORPUS=1
    FUZZ_ARGS+=("$arg")
  elif [[ "$arg" =~ ^-max_total_time=([0-9]+)$ ]]; then
    HAS_TIME=1
    TOTAL_T="${BASH_REMATCH[1]}"
    if [ "$TOTAL_T" -gt 0 ]; then
      PER_T=$(( (TOTAL_T + NUM_TARGETS - 1) / NUM_TARGETS ))
      FUZZ_ARGS+=("-max_total_time=${PER_T}")
    else
      FUZZ_ARGS+=("$arg")
    fi
  else
    FUZZ_ARGS+=("$arg")
  fi
done
if [ "$HAS_TIME" -eq 0 ] && [ "$#" -eq 0 ]; then
  FUZZ_ARGS+=("-max_total_time=10")
fi

for bin in "${TARGETS[@]}"; do
  if [ "$HAS_CORPUS" -eq 1 ]; then
    "./$bin" "${FUZZ_ARGS[@]}" build/fuzz_corpus
  else
    "./$bin" build/fuzz_corpus "${FUZZ_ARGS[@]}"
  fi
done
