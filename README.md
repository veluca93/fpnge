# Fast PNG Encoder
This is a fast PNG encoder for x86/x86-64 using SIMD (SSE4.1 minimum, with
AVX2, AVX-512, and AVX-512+VBMI backends and runtime dynamic dispatch on
x86-64 GCC/Clang) and fast Huffman / adaptive multi-block DEFLATE coding.
Single-core speed at the default level (`-4`) on an Intel Xeon Ice Lake-SP is
~430–1370 MP/s with AVX2 and ~530–1600 MP/s with AVX-512+VBMI on 8-bit content
(~180–520 MP/s and ~240–720 MP/s on 16-bit), depending on content.

It supports 8- and 16-bit content (big-, little-, or native-endian), 1 to 4
channels (RGB or BGR), compression levels 0 (stored) to 5, custom ancillary
chunks, and [cICP chunks](https://www.w3.org/TR/png/#cICP-chunk) for signaling
HDR content.
