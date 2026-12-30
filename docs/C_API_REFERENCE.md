# libjpeg-turbo C API → Rust Mapping Reference

> Every public C function from `turbojpeg.h` and `jpeglib.h` with description and Rust equivalent.
> ✅ = end-to-end public equivalent, ❌ = not yet, 🔶 = partial or different surface, N/A = not applicable in Rust
> If support only exists through a different Rust API surface, an internal helper, or a storage-only `TjHandle` field, use `🔶` rather than `✅`.

---

## TurboJPEG 3.0 API (`turbojpeg.h`)

### Handle Lifecycle

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3Init(initType)` | Create compress/decompress/transform handle | `TjHandle::new()` | ✅ |
| `tj3Destroy(handle)` | Destroy handle | `Drop` (RAII) | ✅ |

### Parameter Get/Set

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3Set(handle, param, value)` | Set integer parameter | `TjHandle::set()` | ✅ |
| `tj3Get(handle, param)` | Get integer parameter | `TjHandle::get()` | ✅ |

`TjHandle` get/set exists, but several parameters below are only partially wired through `compress()` / `decompress()`.

**All 26 TJPARAM values:**

| TJPARAM | Description | Rust | Status |
|---|---|---|---|
| `STOPONWARNING` | Treat warnings as fatal, including stray marker-byte recovery | `Decoder::set_stop_on_warning()` | ✅ |
| `BOTTOMUP` | Bottom-up row order | `Encoder::bottom_up()` / `ScanlineDecoder::set_bottom_up()` | ✅ |
| `NOREALLOC` | Disable output buffer realloc | `TjHandle::compress_into(&buf)` honors NOREALLOC, returns `BufferTooSmall{need,got}` on overflow | ✅ |
| `QUALITY` | Lossy quality 1-100 | `quality: u8` param | ✅ |
| `SUBSAMP` | Chroma subsampling | `subsampling: Subsampling` param | ✅ |
| `JPEGWIDTH` | JPEG image width (read-only) | `Decoder::header().width` — every `TjHandle` decompress publishes the SOF's width, unaffected by scaling or cropping, and a fresh handle reports -1 (P4-200, #621; cross-validated by `capi_decomp_parameters`) | ✅ |
| `JPEGHEIGHT` | JPEG image height (read-only) | `Decoder::header().height` — as `JPEGWIDTH` (P4-200, #621) | ✅ |
| `PRECISION` | Sample precision 2-16 bits | `compress_12bit()`, `compress_16bit()`, `decompress_12bit()`, `decompress_16bit()`, `compress_lossless_arbitrary()` / `decompress_lossless_arbitrary()`; a decompress publishes the SOF's `data_precision` (P4-203, #625) | 🔶 |
| `COLORSPACE` | JPEG colorspace | `Encoder::colorspace()` / `Decoder::set_output_colorspace()` | 🔶 |
| `FASTUPSAMPLE` | Nearest-neighbor upsampling | `Decoder::set_fast_upsample()` | ✅ |
| `FASTDCT` | Fast DCT/IDCT algorithm | `Decoder::set_fast_dct()` | ✅ |
| `OPTIMIZE` | Optimized Huffman tables | `compress_optimized()` | ✅ |
| `PROGRESSIVE` | Progressive JPEG mode | `compress_progressive()` | ✅ |
| `SCANLIMIT` | Max progressive scans | `DecodeLimits::max_scans` / `Decoder::set_scan_limit()`; every `TjHandle` decompress entry point (P4-199, #620). Refused after the header is read and published, while the remaining scans are located, where upstream refuses from its progress monitor during the decode; `tj3DecompressHeader` applies it in neither | ✅ |
| `ARITHMETIC` | Arithmetic entropy coding | `compress_arithmetic()`, `TransformOptions::arithmetic` | ✅ |
| `LOSSLESS` | Lossless JPEG mode | `compress_lossless()` | ✅ |
| `LOSSLESSPSV` | Lossless predictor 1-7 | `Encoder::lossless_predictor()` | ✅ |
| `LOSSLESSPT` | Lossless point transform below the sample precision (0–15 at 16 bits) | `Encoder::lossless_point_transform()` (0–7 at 8 bits) | ✅ |
| `RESTARTBLOCKS` | Restart interval (MCU blocks) | `Encoder::restart_blocks()`; `tj3Compress12` / `tj3Compress16` drop it ([P4-252](last_mile/phase4.md#p4-252-12--and-16-bit-turbojpeg-compression-drops-the-restart-interval--open)) | 🔶 |
| `RESTARTROWS` | Restart interval (MCU rows) | `Encoder::restart_rows()`; `tj3Compress12` / `tj3Compress16` drop it ([P4-252](last_mile/phase4.md#p4-252-12--and-16-bit-turbojpeg-compression-drops-the-restart-interval--open)) | 🔶 |
| `XDENSITY` | Horizontal pixel density | `Encoder::density()` + `TjHandle` compress/decompress wiring | ✅ |
| `YDENSITY` | Vertical pixel density | `Encoder::density()` + `TjHandle` compress/decompress wiring | ✅ |
| `DENSITYUNITS` | 0=unknown, 1=ppi, 2=ppcm | `Encoder::density()` + `TjHandle` compress/decompress wiring | ✅ |
| `MAXMEMORY` | Memory limit | `DecodeLimits::max_memory` / `Decoder::set_max_memory()`; `TjHandle::decompress` / `decompress_12bit` / `decompress_16bit` (P4-199, #620) and `decompress_to_yuv_planes`, which the YUV decompress entry points decode through (P4-225, #652). A header-time *estimate* that counts the output buffer — upstream's bounds only its whole-image arrays — so the two refuse different frames; `tj3Transform`'s estimate (P4-227, #655) counts what stock's memory manager does and refuses the same sources at the measured boundaries. What each path counts is in docs/STABILITY.md "What the memory budget covers" | 🔶 |
| `MAXPIXELS` | Image size limit | `DecodeLimits::max_pixels` / `Decoder::set_max_pixels()`; every `TjHandle` decompress entry point, against the SOF, after publishing, as `turbojpeg-mp.c:195-198` (P4-199, #620) | ✅ |
| `SAVEMARKERS` | Marker preservation level 0-4 | `TjHandle` `TJPARAM_SAVEMARKERS` wired through `decompress()` → `Decoder::save_markers()` | ✅ |

### Memory

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3Alloc(bytes)` | Allocate buffer | `Vec::with_capacity()` / owned buffers | 🔶 |
| `tj3Free(buffer)` | Free buffer | `drop()` / RAII | 🔶 |

### Buffer Size Calculation

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3JPEGBufSize(w, h, subsamp)` | Worst-case JPEG output size | `jpeg_buf_size()` | ✅ |
| `tj3YUVBufSize(w, align, h, subsamp)` | Total YUV buffer size | `yuv_buf_size()` | ✅ |
| `tj3YUVPlaneSize(comp, w, stride, h, subsamp)` | Single YUV plane size | `yuv_plane_size()` | ✅ |
| `tj3YUVPlaneWidth(comp, w, subsamp)` | YUV plane width | capi-local `plane_width()`; the root-crate `yuv_plane_width()` is the nearest Rust equivalent but takes a `Subsampling` with no grayscale variant, so it cannot apply C's `componentID >= nc` bound (P4-126) | ✅ |
| `tj3YUVPlaneHeight(comp, h, subsamp)` | YUV plane height | capi-local `plane_height()`; same relationship to `yuv_plane_height()` | ✅ |

### ICC Profile

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3SetICCProfile(handle, buf, size)` | Set ICC for encoding | `TjHandle::set_icc_profile()` / `Encoder::icc_profile()` — upstream keeps the compress-side profile in a separate buffer a decode cannot touch; ours is one field a decode overwrites (P4-198, #619) | 🔶 |
| `tj3GetICCProfile(handle, &buf, &size)` | Get ICC after decode | `TjHandle::icc_profile()` populated by `decompress()` + symmetric with `Image.icc_profile()` — upstream 3.2 also allows repeated calls and retrieval from a *compression* instance, neither verified here (P4-172); and it answers from the same field `tj3SetICCProfile` writes rather than from a decompress-side buffer (P4-198, #619) | 🔶 |

### Compression (8-bit)

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3Compress8(handle, src, w, pitch, h, pf, &dst, &size)` | Compress 8-bit pixels to JPEG | `compress()`, `compress_optimized()`, etc. | ✅ |
| `tj3Compress12(handle, src, w, pitch, h, pf, &dst, &size)` | Compress 12-bit pixels; drops `TJPARAM_RESTARTBLOCKS` / `RESTARTROWS` ([P4-252](last_mile/phase4.md#p4-252-12--and-16-bit-turbojpeg-compression-drops-the-restart-interval--open)) | `TjHandle::compress_12bit()` / `compress_12bit()` | 🔶 |
| `tj3Compress16(handle, src, w, pitch, h, pf, &dst, &size)` | Compress 16-bit pixels — lossless only: fails with `JERR_BAD_PRECISION` unless `TJPARAM_LOSSLESS` is set, as upstream does (P4-150); drops `TJPARAM_RESTARTBLOCKS` / `RESTARTROWS` ([P4-252](last_mile/phase4.md#p4-252-12--and-16-bit-turbojpeg-compression-drops-the-restart-interval--open)) | `TjHandle::compress_16bit()` / `compress_16bit()` | 🔶 |

### Compression from YUV

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3CompressFromYUV8(handle, src, w, align, h, &dst, &size)` | Compress packed YUV to JPEG | `yuv::compress_from_yuv_planes()` — the entry point splits the packed buffer itself; `compress_from_yuv()` infers the plane count from the buffer *length*, which cannot tell `TJSAMP_GRAY` from one plane of 4:4:4 (P4-165) | ✅ |
| `tj3CompressFromYUVPlanes8(handle, planes, w, strides, h, &dst, &size)` | Compress planar YUV to JPEG | `yuv::compress_from_yuv_planes()` | ✅ |

### Color Encode (RGB → YUV, no JPEG)

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3EncodeYUV8(handle, src, w, pitch, h, pf, dst, align)` | RGB → packed YUV | `yuv::encode_yuv_planes()` + packing | ✅ |
| `tj3EncodeYUVPlanes8(handle, src, w, pitch, h, pf, planes, strides)` | RGB → planar YUV | `yuv::encode_yuv_planes()` | ✅ |

### Decompression Header

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3DecompressHeader(handle, jpeg, size)` | Parse JPEG headers, populate params | `TjHandle::decompress_header()` / `Decoder::new()` — header only, no entropy decode (P4-142); publishes the 13 parameters `setDecompParameters` writes, cross-validated against stock 3.2.0 (P4-199, #620) | ✅ |

### Scaling & Cropping

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3GetScalingFactors(&count)` | Get list of supported scaling factors | `TjHandle::scaling_factors()` / `ScalingFactor::SUPPORTED` | ✅ |
| `tj3SetScalingFactor(handle, sf)` | Set output scaling | `Decoder::set_scale(ScalingFactor::try_new(num, denom)?)` / `TjHandle::set_scaling_factor()`. `tj3Decompress12` / `TjHandle::decompress_12bit()` refuse a factor other than 1/1 for a lossy frame of more than one pixel, which stock scales (P4-219); `Decoder` returns a 12-bit frame unscaled | ✅ |
| `tj3SetCroppingRegion(handle, region)` | Set crop region | `TjHandle::set_cropping_region()` + `TjHandle::resolve_cropping_region()` (upstream's set-time checks and messages except the "not initialized for decompression" guard, `turbojpeg.c:2074-2075` — P4-220 —, cross-validated against stock 3.2.0 by `cabi_misuse_harness`'s `cropping_region` case); `Decoder::set_crop_region()` refuses a region past the scaled output and aligns `x` down like `jpeg_crop_scanline` (P4-197, #618). The 12-bit decode paths do not yet honour the region (P4-219) | 🔶 |

### Decompression (8-bit)

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3Decompress8(handle, jpeg, size, dst, pitch, pf)` | Decompress JPEG to 8-bit pixels | `decompress()`, `decompress_to()`, `decompress_into()` (caller buffer, #354); `TjHandle::decompress()` publishes the 13 parameters `setDecompParameters` writes (P4-199, #620); refuses, after publishing, a frame above 8 bits ("Unsupported JPEG data precision N") and a two-component `JCS_UNKNOWN` frame, as stock does (P4-226, #653) — `Decoder` / `decompress()` still downscale a one- or three-component 12-bit frame and refuse any other with `Unsupported` (P4-264); `TJPF_GRAY` from a colour frame is P4-167 | ✅ |
| `tj3Decompress12(handle, jpeg, size, dst, pitch, pf)` | Decompress to 12-bit (single-scan sequential Huffman) | `TjHandle::decompress_12bit()` / `decompress_12bit()` — **12-bit sources only**: upstream 3.2 also decompresses an 8-bit lossy JPEG to 12-bit output, which we refuse (P4-171); refuses progressive, multi-scan and arithmetic frames (P4-223) and, for want of the decode, a stored cropping region or a scaling factor other than 1/1 (P4-219, P4-352) and a lossless 12-bit frame. Publishes the 13 parameters and applies the handle's limits (P4-199, #620) | 🔶 |
| `tj3Decompress16(handle, jpeg, size, dst, pitch, pf)` | Decompress to 16-bit | `TjHandle::decompress_16bit()` / `decompress_16bit()` / `decompress_16bit_with_limits()` — publishes the 13 parameters and applies the handle's limits (P4-199, #620). Refuses a stored cropping region, which upstream ignores (P4-219). Uses fallible output allocation (P4-216). | 🔶 |

### Decompression to YUV

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3DecompressToYUV8(handle, jpeg, size, dst, align)` | JPEG → packed YUV | `TjHandle::decompress_to_yuv_planes()` publishes the thirteen and applies the handle's limits (P4-225, #652); `yuv::decompress_to_yuv()` is the handle-free form and not interchangeable: the C entry point rejects 4-component CMYK/YCCK frames (P4-125), the Rust function packs all four planes. Honours `tj3SetScalingFactor`: the scaled planes, byte-identical to stock at all sixteen factors (P4-234, #667) | ✅ |
| `tj3DecompressToYUVPlanes8(handle, jpeg, size, planes, strides)` | JPEG → planar YUV | `TjHandle::decompress_to_yuv_planes()` (P4-225, #652); `yuv::decompress_to_yuv_planes()` — same divergence (`yuv::decompress_to_yuv_planes_into()` writes the same samples into caller planes at caller strides, P4-268); the Rust function returns one plane per SOF component, so four for CMYK/YCCK. Scaled planes as stock writes them (P4-234); a stride shorter than its plane is refused as upstream does | ✅ |

### Color Decode (YUV → RGB, no JPEG)

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3DecodeYUV8(handle, src, align, dst, w, pitch, h, pf)` | Packed YUV → RGB | `yuv::decode_yuv_planes()` — same reroute as `tj3CompressFromYUV8`: `decode_yuv()`'s length-based plane count cannot express `TJSAMP_GRAY` (P4-165) | ✅ |
| `tj3DecodeYUVPlanes8(handle, planes, strides, dst, w, pitch, h, pf)` | Planar YUV → RGB | `yuv::decode_yuv_planes()` | ✅ |

### Lossless Transform

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3Transform(handle, jpeg, size, n, &dstBufs, &dstSizes, transforms)` | Lossless transform with options | `transform_jpeg()` / `transform_jpeg_with_options()` (all ops + all TJXOPT flags, including arithmetic/progressive output, + custom filter). The C entry point applies the handle's `TJPARAM_MAXPIXELS` / `SCANLIMIT` / `MAXMEMORY` to the source and its `PROGRESSIVE` / `ARITHMETIC` / `OPTIMIZE` / `RESTARTBLOCKS` / `RESTARTROWS` to the output, byte-exact vs stock (P4-227, #655); the handle's `SAVEMARKERS` level and ICC profile are not applied (P4-235, #668). Crop regions follow `jtransform_request_workspace`'s rules — a zero `r.w` / `r.h` runs to the edge, an out-of-range region is "Invalid crop request" (P4-240, #675) | 🔶 |
| `tj3TransformBufSize(handle, transform)` | Estimate output buffer size | `transform_buf_size()` | ✅ |

### Error Handling

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3GetErrorStr(handle)` | Get error message string | `JpegError` Display impl (no per-handle getter) | 🔶 |
| `tj3GetErrorCode(handle)` | Get TJERR_WARNING or TJERR_FATAL | `Result<T, JpegError>` / no C-style getter | 🔶 |

### Image File I/O

| C Function | Description | Rust | Status |
|---|---|---|---|
| `tj3LoadImage8(handle, filename, &w, align, &h, &pf)` | Load 8-bit BMP/PPM/PGM subset | `load_image()` / `load_image_from_bytes()` | 🔶 |
| `tj3SaveImage8(handle, filename, buf, w, pitch, h, pf)` | Save 8-bit BMP/PPM/PGM subset | `save_bmp()` / `save_ppm()` | 🔶 |
| `tj3LoadImage12(...)` / `tj3SaveImage12(...)` | 12-bit file I/O | `load_ppm_12bit()` / `save_ppm_12bit()` (PPM, matching C scope) | ✅ |
| `tj3LoadImage16(...)` / `tj3SaveImage16(...)` | 16-bit file I/O | `load_ppm_16bit()` / `save_ppm_16bit()` (PPM, matching C scope) | ✅ |

---

## libjpeg API (`jpeglib.h`)

### Initialization & Destruction

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_std_error(err)` | Create default error manager | `JpegError` enum | ✅ |
| `jpeg_create_compress(cinfo)` | Create compression struct | `Encoder` / `ScanlineEncoder`; version/size guards enforced as upstream (P4-110 closed 2026-08-11) | 🔶 |
| `jpeg_create_decompress(cinfo)` | Create decompression struct | `Decoder::new()` / `ScanlineDecoder::new()`; version/size guards enforced as upstream (P4-110 closed 2026-08-11); private state boxed behind `master`, so the struct may change threads between calls (P4-132 closed 2026-09-08) | 🔶 |
| `jpeg_destroy_compress(cinfo)` | Destroy compressor | RAII / `Drop` | ✅ |
| `jpeg_destroy_decompress(cinfo)` | Destroy decompressor | RAII / `Drop` | ✅ |
| `jpeg_abort_compress(cinfo)` | Abort compression | N/A (RAII) | N/A |
| `jpeg_abort_decompress(cinfo)` | Abort decompression | N/A (RAII) | N/A |
| `jpeg_abort(cinfo)` | Abort any operation | N/A (RAII) | N/A |
| `jpeg_destroy(cinfo)` | Destroy any handle | N/A (RAII) | N/A |

### Data Source / Destination

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_stdio_dest(cinfo, file)` | Output to FILE* | Full classic contract: `OUTPUT_BUF_SIZE` staging, short-write/`fflush`/`ferror` → `JERR_FILE_WRITE`, foreign-manager reuse → `JERR_BUFFER_SIZE` (P4-108) | ✅ |
| `jpeg_stdio_src(cinfo, file)` | Input from FILE* | Chunked C-ABI `fread` through the caller's `FILE *`, position/buffer/trailing-bytes and error semantics trace-compared vs stock (P4-109 closed 2026-08-14, `capi_classic_source_mgr`); the window after finish (and an abort after it) and a tables-only header, and a fill served before the first header, trace-compared too (P4-164 gaps 1–2, 2026-12-04, `capi_p4_164_source_window`). Before finish the drain is ahead of stock's reader, so a mid-image abort leaves a different window and `FILE` position (P4-164 gap 4, #752) | ✅ |
| `jpeg_mem_dest(cinfo, &outbuf, &outsize)` | Output to memory buffer | Full classic contract: `*outsize` is caller capacity, caller buffers are filled in place and never freed, growth doubles into library memory (P4-108) | ✅ |
| `jpeg_mem_src(cinfo, inbuf, insize)` | Input from memory buffer | Null/empty `JERR_INPUT_EMPTY`, foreign-manager `JERR_BUFFER_SIZE`, reuse — trace-compared vs stock (P4-109 closed 2026-08-14) | ✅ |

### Compression Setup

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_set_defaults(cinfo)` | Set default compression params | Automatic in `compress()`; classic public-table setup remains P4-85 | 🔶 |
| `jpeg_set_colorspace(cinfo, cs)` | Set JPEG colorspace | `Encoder::colorspace()`; classic scanline forwarding remains P4-93 | 🔶 |
| `jpeg_default_colorspace(cinfo)` | Reset to default colorspace | `Encoder::reset_colorspace()`; classic scanline forwarding remains P4-93 | 🔶 |
| `jpeg_set_quality(cinfo, quality, force_baseline)` | Set quality factor | `quality: u8` parameter + `Encoder::force_baseline()`; classic public-table/16-bit DQT semantics remain P4-85 | 🔶 |
| `jpeg_set_linear_quality(cinfo, scale, force_baseline)` | Set linear quality scaling | `Encoder::linear_quality()`; classic scanline table wiring is P4-85 | 🔶 |
| `jpeg_default_qtables(cinfo, force_baseline)` | Reset quant tables | `Encoder::reset_quant_tables(force_baseline)`; classic per-slot scales/table setup remain P4-85 | 🔶 |
| `jpeg_add_quant_table(cinfo, which, table, scale, force_baseline)` | Add custom quant table | `Encoder::quant_table()`; classic scanline table wiring/`force_baseline` semantics are P4-85 | 🔶 |
| `jpeg_quality_scaling(quality)` | Convert quality to scale factor | `quality_scaling()` | ✅ |
| `jpeg_enable_lossless(cinfo, psv, pt)` | Enable lossless mode | Native builder exists; classic validation/public-state semantics remain P4-107 | 🔶 |
| `jpeg_simple_progression(cinfo)` | Set standard progressive scan script | Native progressive script exists; classic public-script setup remains P4-91 | 🔶 |
| `jpeg_suppress_tables(cinfo, suppress)` | Control table output | `Encoder::suppress_tables(bool)`; classic cinfo sent/suppression state remains P4-87 | 🔶 |
| `jpeg_alloc_quant_table(cinfo)` | Allocate quant table | N/A (Rust arrays) | N/A |
| `jpeg_alloc_huff_table(cinfo)` | Allocate Huffman table | N/A (Rust structs) | N/A |

### Compression Processing

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_start_compress(cinfo, write_all_tables)` | Begin compression | `ScanlineEncoder::new()`; classic `write_all_tables` remains P4-87 | 🔶 |
| `jpeg_write_scanlines(cinfo, scanlines, num_lines)` | Write scanline rows | `ScanlineEncoder::write_scanlines()`; residual option gaps are P4-84..P4-93 | 🔶 |
| `jpeg12_write_scanlines(...)` | Write 12-bit scanlines | Native 12-bit encode exists; classic finish dispatch remains P4-94 | 🔶 |
| `jpeg16_write_scanlines(...)` | Write 16-bit scanlines | Native 16-bit lossless encode exists; classic finish dispatch remains P4-94 | 🔶 |
| `jpeg_finish_compress(cinfo)` | Finalize compression | Incomplete-input/state contract matches stock (P4-106 closed 2026-08-14, oracle-compared); classic error-reporting semantics remain P4-100 | 🔶 |
| `jpeg_calc_jpeg_dimensions(cinfo)` | Compute compression-side JPEG dimensions; no compression scaling | `calc_jpeg_dimensions()` | ✅ |
| `jpeg_write_raw_data(cinfo, data, num_lines)` | Write raw downsampled data | Default `compress_raw()` path works; full classic options remain P4-95 | 🔶 |
| `jpeg12_write_raw_data(...)` | Write 12-bit raw data | Default `compress_raw_12()` path works; full classic options remain P4-95 | 🔶 |

### Marker Writing

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_write_marker(cinfo, marker, data, len)` | Write arbitrary marker | Native writer exists; classic timing/state validation remains P4-105 | 🔶 |
| `jpeg_write_m_header(cinfo, marker, len)` | Begin streaming marker write | Native writer exists; classic declared-length/state semantics remain P4-105 | 🔶 |
| `jpeg_write_m_byte(cinfo, val)` | Write one byte of marker data | Native writer exists; classic declared-length/state semantics remain P4-105 | 🔶 |
| `jpeg_write_tables(cinfo)` | Write tables-only datastream | Native tables-only output exists; classic installed-table/sent-state semantics remain P4-87 | 🔶 |
| `jpeg_write_icc_profile(cinfo, data, len)` | Write ICC profile | `marker_writer::write_app2_icc()` | 🔶 |

### Decompression

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_read_header(cinfo, require_image)` | Parse headers | Native parser works; entry guard and post-parse state match stock (P4-104 closed 2026-08-14); frame geometry (`jdinput.c` `initial_setup`: sampling maxima, block counts, downsampled sizes, `total_iMCU_rows`) matches stock since P4-303 (2026-12-04); classic metadata/tables remain P4-99/P4-101, `natural_order` stays NULL (P4-310); every decompression parameter is set to its default at the first scan, as stock does (P4-299 closed 2026-12-30); data that is no JPEG raises `JERR_NO_SOI` as in stock (P4-379 closed 2026-12-31), and a cut or damaged header `JERR_BAD_LENGTH` whatever is wrong with it (P4-164) | 🔶 |
| `jpeg_start_decompress(cinfo)` | Begin decompression | Honours every libjpeg scale, the RGB family, `JCS_GRAYSCALE`, `JCS_CMYK`, `JCS_RGB565`, and `JCS_UNKNOWN` for both colour spaces (libtiff's default); decodes exactly the row that `jpeg_calc_output_dimensions` published, or refuses the request through `error_exit` before a row is written; raises `JERR_BAD_STATE` out of order (P4-353, P4-298). Quantization (P4-96) and raw data at another scale (P4-307) are refused; DCT, upsampling and smoothing options remain P4-99, and the dithered `JCS_RGB565` pixels of gray and RGB-coded files P4-290 | 🔶 |
| `jpeg_read_scanlines(cinfo, scanlines, max_lines)` | Read scanline rows | Copies exactly the published row, two bytes a pixel for `JCS_RGB565`, and refuses with `JERR_BUFFER_SIZE` if the published fields were changed since the start; `JERR_BAD_PRECISION` and `JERR_BAD_STATE` as upstream, also after a start for raw data (P4-353). Quantization and the other options remain P4-96/P4-99 | 🔶 |
| `jpeg12_read_scanlines(...)` | Read 12-bit scanlines | Native precision decode exists; `jpeg_start_decompress` refuses a request whose row differs from it (colour space, quantization, scaling), a read of other-precision data is `JERR_BAD_PRECISION` and one before a successful start or after a start for raw data `JERR_BAD_STATE`, and no copy exceeds the published `output_width × output_components` (P4-267); honouring those options and the rest of the classic lifecycle remain P4-98. A 9-12-bit lossless frame, and a 12-bit frame that is progressive, arithmetic-coded or in several scans, starts, but its first read raises `error_exit`, because it is not decoded here yet (P4-300) | 🔶 |
| `jpeg16_read_scanlines(...)` | Read 16-bit scanlines | Native precision decode exists; as upstream does for lossless, `jpeg_start_decompress` refuses quantization, grayscale from a colour frame, and a colour space other than the frame's own (YCbCr from an RGB-coded frame, YCCK from a CMYK-coded one), serves a YCbCr- or YCCK-coded frame's stored samples for that colour space, switches `raw_data_out` off and ignores scaling, and reads have the 12-bit read's precision, start and published-row checks (P4-267). It also refuses the RGB layouts other than `JCS_RGB`/`JCS_EXT_RGB` that upstream reorders into (P4-98); a YCbCr- or YCCK-coded lossless frame's default request returns its stored samples where upstream refuses it (P4-64); a 13-15-bit lossless frame starts, but its first read raises `error_exit`, because it is not decoded here yet (P4-300); the rest of the classic lifecycle remains P4-98 | 🔶 |
| `jpeg_skip_scanlines(cinfo, num_lines)` | Skip rows during decode | `ScanlineDecoder::skip_scanlines()`, `StreamingDecoder::skip_scanlines()` (C-matching clamp, issue #383) | ✅ |
| `jpeg12_skip_scanlines(...)` | Skip 12-bit scanlines | Private offset support exists; immediate-after-start behavior remains P4-98 | 🔶 |
| `jpeg_crop_scanline(cinfo, &xoffset, &width)` | Scanline-level crop | Upstream's guards in its order (`JERR_BAD_PRECISION`, `JERR_NOTIMPL` for lossless/raw, `JERR_BAD_STATE` outside start-to-first-read, `JERR_BAD_CROP_SPEC`, `JERR_WIDTH_OVERFLOW`), and the window's width is published as `output_width` (P4-353). The window is cut exactly as asked; iMCU alignment and widening, and the chroma of the edge columns, remain P4-103 | 🔶 |
| `jpeg12_crop_scanline(...)` | 12-bit crop | Upstream's guards in its order (`JERR_BAD_PRECISION`, `JERR_NOTIMPL` for lossless/raw, `JERR_BAD_STATE` outside start-to-first-read, `JERR_BAD_CROP_SPEC`, `JERR_WIDTH_OVERFLOW`); the window is honoured from the next read and published as `output_width`, and a second crop is checked against the first (P4-267). Interior columns match `djpeg -crop`; iMCU widening and the edge columns remain P4-98 | 🔶 |
| `jpeg_finish_decompress(cinfo)` | Finalize decompression | Lifecycle (state guard, EOI drain/suspend, exactly-once `term_source`, abort-reset) matches stock (P4-104 closed 2026-08-14, oracle-compared); classic error-reporting semantics remain P4-100 | 🔶 |
| `jpeg_read_raw_data(cinfo, data, max_lines)` | Read raw downsampled data | Native raw decode exists (`decompress_raw`; one iMCU row per call: `Decoder::into_raw_strips` → `RawStripReader::next_strip`, P4-268); refuses a lossless frame (`JERR_NOTIMPL`), needs a started raw-data output (`JERR_BAD_STATE`) at full size, and never copies more than the header's block counts (P4-353); a decode that fails raises `error_exit` (P4-300); other options and error semantics remain P4-102 | 🔶 |
| `jpeg12_read_raw_data(...)` | Read 12-bit raw data | Native raw decode exists; the same frame, state, scale and size checks as the 8-bit read (P4-353), and a decode that fails raises `error_exit` (P4-300); other options and error semantics remain P4-102 | 🔶 |

### Buffered Image Mode (Progressive Output)

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_has_multiple_scans(cinfo)` | Check if progressive/multi-scan | Reports upstream's bit (progressive ∨ non-interleaved sequential, 2026-08-13); P4-114 state semantics remain | 🔶 |
| `jpeg_start_output(cinfo, scan_number)` | Begin output for specific scan | State guard matches stock (P4-104 closed 2026-08-14); classic input-pull and `DSTATE_BUFIMAGE` pass-walking remain P4-26/P4-13 | 🔶 |
| `jpeg_finish_output(cinfo)` | Finish scan output | State guard matches stock (P4-104 closed 2026-08-14); classic input-pull and multi-scan pass-walking remain P4-26/P4-13 | 🔶 |
| `jpeg_input_complete(cinfo)` | Check if all input consumed | Answers `eoi_seen` with upstream's `eoi_reached` semantics (P4-104 closed 2026-08-14); deeper streaming fidelity remains P4-26 | 🔶 |
| `jpeg_consume_input(cinfo)` | Process more input data | Suspension core works and the state dispatch matches stock (P4-104 closed 2026-08-14); deeper streaming fidelity remains P4-13/P4-26 | 🔶 |
| `jpeg_new_colormap(cinfo)` | Update colormap after quant change | Native `requantize()` exists; classic color quantization remains P4-96 | 🔶 |

### Output Dimensions

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_calc_output_dimensions(cinfo)` | Compute scaled output size | Upstream's choice among sixteen IDCT sizes for any fraction, which the decode then delivers; `JERR_BAD_STATE` outside `DSTATE_READY` (P4-353). Unscaled per-component sizes match stock (P4-303); scaled DCT and downsampled sizes do not (P4-307) | 🔶 |
| `jpeg_core_output_dimensions(cinfo)` | Core dimension calculation | Publishes the output size in any state and leaves the output components alone, as upstream (P4-353); scaled DCT sizes remain P4-307 | 🔶 |

### Marker Management

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_save_markers(cinfo, marker_code, length_limit)` | Enable marker saving | Native saving works; classic incremental marker-list pointer stability remains P4-26 | 🔶 |
| `jpeg_set_marker_processor(cinfo, marker_code, routine)` | Custom marker parser | Native callback API exists; classic callback invocation remains P4-112 | 🔶 |

### Coefficient Access

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_read_coefficients(cinfo)` | Read DCT coefficient arrays | `read_coefficients()`. Refuses a lossless frame with `JERR_NOTIMPL` like stock (P4-303); refuses a source swapped behind the header with `JERR_SOI_DUPLICATE` when its arrays would be smaller than `comp_info` says (P4-353); a read that fails raises `error_exit`, but not always with stock's code (P4-311), and multi-scan sequential streams are refused (P4-159) | 🔶 |
| `jpeg_write_coefficients(cinfo, coef_arrays)` | Write coefficient arrays to JPEG | `write_coefficients()` | ✅ |
| `jpeg_copy_critical_parameters(src, dst)` | Copy quant/Huffman/colorspace between sessions | Native copy exists; classic source public-table publication remains P4-101 | 🔶 |

### Error / Sync

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_resync_to_restart(cinfo, desired)` | Resync to restart marker after error | `jdmarker.c` decision table + `next_marker` scan-forward, shared with the default source-manager callback; suspending-source trace vs stock incl. `discarded_bytes` across suspension (P4-97 closed 2026-08-14, `capi_resync_suspend`) | ✅ |

### ICC Profile

| C Function | Description | Rust | Status |
|---|---|---|---|
| `jpeg_read_icc_profile(cinfo, &data, &len)` | Read ICC profile from decoded image | Native ICC reassembly exists; classic saved-marker/header semantics remain P4-113 | 🔶 |

---

## TurboJPEG Legacy API (`turbojpeg.h` — backward compatibility)

> These are older API versions (1.0–2.0). We don't need to port them 1:1 since the TJ3 API
> supersedes them, but they're listed for completeness. Our Rust API covers the same functionality
> through the TJ3-equivalent functions above.

### Legacy Init / Destroy

| C Function | TJ3 Equivalent | Description |
|---|---|---|
| `tjInitCompress()` | `tj3Init(TJINIT_COMPRESS)` | Create compressor |
| `tjInitDecompress()` | `tj3Init(TJINIT_DECOMPRESS)` | Create decompressor |
| `tjInitTransform()` | `tj3Init(TJINIT_TRANSFORM)` | Create transformer |
| `tjDestroy(handle)` | `tj3Destroy(handle)` | Destroy handle |

### Legacy Compress

| C Function | TJ3 Equivalent | Description |
|---|---|---|
| `tjCompress(handle, src, w, pitch, h, pixelSize, dst, &size, subsamp, qual, flags)` | `tj3Compress8` | TJ 1.0 compress |
| `tjCompress2(handle, src, w, pitch, h, pf, &dst, &size, subsamp, qual, flags)` | `tj3Compress8` | TJ 1.2 compress. `flags` set and clear the handle's parameters, as those of every legacy function do (P4-361) |
| `tjCompressFromYUV(handle, src, w, align, h, subsamp, &dst, &size, qual, flags)` | `tj3CompressFromYUV8` | TJ 1.4 YUV compress |
| `tjCompressFromYUVPlanes(handle, planes, w, strides, h, subsamp, &dst, &size, qual, flags)` | `tj3CompressFromYUVPlanes8` | TJ 1.4 planar compress |

### Legacy Decompress

| C Function | TJ3 Equivalent | Description |
|---|---|---|
| `tjDecompress(handle, jpeg, size, dst, w, pitch, h, pixelSize, flags)` | `tj3Decompress8` | TJ 1.0 decompress |
| `tjDecompress2(handle, jpeg, size, dst, w, pitch, h, pf, flags)` | `tj3SetScalingFactor` + `tj3Decompress8` | TJ 1.2 decompress. Scales the image to fit `w` x `h` (0: the image's own size) with the first `tj3GetScalingFactors` entry that fits, refuses when none does, and honours `flags`, as stock 3.2.0 does (P4-351) |
| `tjDecompressHeader(handle, jpeg, size, &w, &h)` | `tj3DecompressHeader` | TJ 1.0 header |
| `tjDecompressHeader2(handle, jpeg, size, &w, &h, &subsamp)` | `tj3DecompressHeader` | TJ 1.1 header |
| `tjDecompressHeader3(handle, jpeg, size, &w, &h, &subsamp, &cs)` | `tj3DecompressHeader` | TJ 1.4 header |
| `tjDecompressToYUV(handle, jpeg, size, dst, flags)` | `tj3DecompressToYUV8` | TJ 1.1 to YUV |
| `tjDecompressToYUV2(handle, jpeg, size, dst, w, align, h, flags)` | `tj3DecompressToYUV8` | TJ 1.4 to YUV |
| `tjDecompressToYUVPlanes(handle, jpeg, size, planes, w, strides, h, flags)` | `tj3DecompressToYUVPlanes8` | TJ 1.4 to planar |

### Legacy Encode YUV

| C Function | TJ3 Equivalent | Description |
|---|---|---|
| `tjEncodeYUV(handle, src, w, pitch, h, pixelSize, dst, subsamp, flags)` | `tj3EncodeYUV8` | TJ 1.1 encode YUV |
| `tjEncodeYUV2(handle, src, w, pitch, h, pf, dst, subsamp, flags)` | `tj3EncodeYUV8` | TJ 1.2 encode YUV |
| `tjEncodeYUV3(handle, src, w, pitch, h, pf, dst, align, subsamp, flags)` | `tj3EncodeYUV8` | TJ 1.4 encode YUV |
| `tjEncodeYUVPlanes(handle, src, w, pitch, h, pf, planes, strides, subsamp, flags)` | `tj3EncodeYUVPlanes8` | TJ 1.4 encode planar |

### Legacy Decode YUV

| C Function | TJ3 Equivalent | Description |
|---|---|---|
| `tjDecodeYUV(handle, src, align, subsamp, dst, w, pitch, h, pf, flags)` | `tj3DecodeYUV8` | TJ 1.4 decode YUV |
| `tjDecodeYUVPlanes(handle, planes, strides, subsamp, dst, w, pitch, h, pf, flags)` | `tj3DecodeYUVPlanes8` | TJ 1.4 decode planar |

### Legacy Transform

| C Function | TJ3 Equivalent | Description |
|---|---|---|
| `tjTransform(handle, jpeg, size, n, &dstBufs, &dstSizes, transforms, flags)` | `tj3Transform` | TJ 1.2 lossless transform. `dstSizes` are *outputs*: under `TJFLAG_NOREALLOC` every slot's capacity comes from the transformed geometry — the value passed in is never read, as upstream — and is overwritten with the produced size (P4-151). On a handle that has not yet registered marker processors, that same flag also drops **every** marker, ICC included: upstream's capacity pre-read parses the header before `jcopy_markers_setup` can register anything, and this port reproduces the quirk by forcing `TJXOPT_COPYNONE` there (P4-156). A warm handle, `flags=0` and `tj3Transform` copy markers |

### Legacy Buffer Size

| C Function | TJ3 Equivalent | Description |
|---|---|---|
| `TJBUFSIZE(w, h)` | `tj3JPEGBufSize` | TJ 1.0 macro |
| `TJBUFSIZEYUV(w, h, subsamp)` | `tj3YUVBufSize` | TJ 1.1 macro |
| `TJBUFSIZEYUV2(w, align, h, subsamp)` | `tj3YUVBufSize` | TJ 1.4 macro |
| `tjBufSize(w, h, subsamp)` | `tj3JPEGBufSize` | TJ 1.2 |
| `tjBufSizeYUV(w, h, subsamp)` | `tj3YUVBufSize` | TJ 1.2 |
| `tjBufSizeYUV2(w, align, h, subsamp)` | `tj3YUVBufSize` | TJ 1.4 |
| `tjPlaneSizeYUV(comp, w, stride, h, subsamp)` | `tj3YUVPlaneSize` | TJ 1.4 |
| `tjPlaneWidth(comp, w, subsamp)` | `tj3YUVPlaneWidth` | TJ 1.4 |
| `tjPlaneHeight(comp, h, subsamp)` | `tj3YUVPlaneHeight` | TJ 1.4 |

### Legacy Memory

| C Function | TJ3 Equivalent | Description |
|---|---|---|
| `tjAlloc(bytes)` | `tj3Alloc` | TJ 1.2 allocate |
| `tjFree(buffer)` | `tj3Free` | TJ 1.2 free |

### Legacy Error

| C Function | TJ3 Equivalent | Description |
|---|---|---|
| `tjGetErrorStr()` | `tj3GetErrorStr` | TJ 1.0 global error string |
| `tjGetErrorStr2(handle)` | `tj3GetErrorStr` | TJ 2.0 per-handle error |
| `tjGetErrorCode(handle)` | `tj3GetErrorCode` | TJ 2.0 error code |
| `tjGetScalingFactors(&count)` | `tj3GetScalingFactors` | TJ 1.2 scaling factors |

### Legacy Image I/O

| C Function | TJ3 Equivalent | Description |
|---|---|---|
| `tjLoadImage(filename, &w, align, &h, &pf, flags)` | `tj3LoadImage8` | TJ 2.0 load BMP/PPM |
| `tjSaveImage(filename, buf, w, pitch, h, pf, flags)` | `tj3SaveImage8` | TJ 2.0 save BMP/PPM |

### Legacy Flags (#define)

| Flag | TJ3 Equivalent | Value |
|---|---|---|
| `TJFLAG_BOTTOMUP` | `TJPARAM_BOTTOMUP` | 2 |
| `TJFLAG_FASTUPSAMPLE` | `TJPARAM_FASTUPSAMPLE` | 256 |
| `TJFLAG_NOREALLOC` | `TJPARAM_NOREALLOC` | 1024 |
| `TJFLAG_FASTDCT` | `TJPARAM_FASTDCT` | 2048 |
| `TJFLAG_ACCURATEDCT` | Default (ISLOW) | 4096 |
| `TJFLAG_STOPONWARNING` | `TJPARAM_STOPONWARNING` | 8192 |
| `TJFLAG_PROGRESSIVE` | `TJPARAM_PROGRESSIVE` | 16384 |
| `TJFLAG_LIMITSCANS` | `TJPARAM_SCANLIMIT` | 32768 |
| `TJFLAG_FORCEMMX` | Removed | 8 |
| `TJFLAG_FORCESSE` | Removed | 16 |
| `TJFLAG_FORCESSE2` | Removed | 32 |
| `TJFLAG_FORCESSE3` | Removed | 128 |

---

## Static Data (`turbojpeg.h`)

| Constant | Description | Rust | Status |
|---|---|---|---|
| `tjMCUWidth[7]` | iMCU width per subsampling | `Subsampling::mcu_width_blocks() * 8` | ✅ |
| `tjMCUHeight[7]` | iMCU height per subsampling | `Subsampling::mcu_height_blocks() * 8` | ✅ |
| `tjPixelSize[12]` | Bytes per pixel per format | `PixelFormat::bytes_per_pixel()` | ✅ |
| `tjRedOffset[12]` | Red channel offset per format | `PixelFormat::red_offset()` | ✅ |
| `tjGreenOffset[12]` | Green channel offset per format | `PixelFormat::green_offset()` | ✅ |
| `tjBlueOffset[12]` | Blue channel offset per format | `PixelFormat::blue_offset()` | ✅ |
| `tjAlphaOffset[12]` | Alpha channel offset per format | `PixelFormat::alpha_offset()` | ✅ |

---

## Structs (`turbojpeg.h`)

| Struct | Description | Rust | Status |
|---|---|---|---|
| `tjscalingfactor` | {num, denom} scaling ratio | `ScalingFactor` (private fields; `try_new`, `num()`, `denom()`; only upstream's 16 factors are representable) | ✅ |
| `tjregion` | {x, y, w, h} crop region | `CropRegion` | ✅ |
| `tjtransform` | {region, op, options, data, customFilter} | `TransformOptions` | 🔶 — `region`, `op` and `options` map; `data` and `customFilter` do not. `tj3Transform` returns -1 for a non-NULL callback, so both are unreachable across the C ABI, even though `TransformOptions::custom_filter` gives Rust callers the callback (a closure captures what `data` carries) (P4-204) |

---

## Constants & Enums (`jpeglib.h`)

### DCT Method (`J_DCT_METHOD`)
| Value | Description | Rust | Status |
|---|---|---|---|
| `JDCT_ISLOW` | Accurate integer DCT | `DctMethod::IsLow` (default) | ✅ |
| `JDCT_IFAST` | Fast integer DCT (less accurate) | `DctMethod::IsFast`; classic scanline forwarding is P4-86 | 🔶 |
| `JDCT_FLOAT` | Floating-point DCT | `DctMethod::Float`; classic scanline forwarding is P4-86 | 🔶 |

### Dithering (`J_DITHER_MODE`)
| Value | Description | Rust | Status |
|---|---|---|---|
| `JDITHER_NONE` | No dithering | `DitherMode::None` | ✅ |
| `JDITHER_ORDERED` | Ordered dither | `DitherMode::Ordered` | ✅ |
| `JDITHER_FS` | Floyd-Steinberg error diffusion | `DitherMode::FloydSteinberg` | ✅ |

### Return Codes
| Value | Description | Rust | Status |
|---|---|---|---|
| `JPEG_SUSPENDED` (0) | Suspended, need more input | N/A (full-buffer + streaming API) | N/A |
| `JPEG_HEADER_OK` (1) | Valid image found | `Decoder::new()` / `ScanlineDecoder::new()` success | ✅ |
| `JPEG_HEADER_TABLES_ONLY` (2) | Tables-only datastream | `api::abbreviated::HeaderResult::TablesOnly(Box<TablesOnlyState>)` from `read_header()` | ✅ |
| `JPEG_REACHED_SOS` (1) | Start of new scan | Internal | ✅ |
| `JPEG_REACHED_EOI` (2) | End of image | Internal | ✅ |
| `JPEG_ROW_COMPLETED` (3) | Completed one iMCU row | Internal (scanline API) | ✅ |
| `JPEG_SCAN_COMPLETED` (4) | Completed last row of scan | Internal (progressive API) | ✅ |

### Marker Codes
| Value | Description | Rust | Status |
|---|---|---|---|
| `JPEG_RST0` (0xD0) | Restart marker base | Handled in decode + encode | ✅ |
| `JPEG_EOI` (0xD9) | End of image | Handled | ✅ |
| `JPEG_APP0` (0xE0) | APP0 (JFIF) | Read + write | ✅ |
| `JPEG_COM` (0xFE) | Comment marker | Read + write | ✅ |

### Size Constants
| Value | Description | Rust | Status |
|---|---|---|---|
| `DCTSIZE` (8) | Block size | Hardcoded | ✅ |
| `DCTSIZE2` (64) | Block size squared | Hardcoded | ✅ |
| `NUM_QUANT_TBLS` (4) | Max quant tables | 4 in `JpegMetadata` | ✅ |
| `NUM_HUFF_TBLS` (4) | Max Huffman tables | 4 in `JpegMetadata` | ✅ |
| `NUM_ARITH_TBLS` (16) | Max arithmetic tables | 16 in `ArithDecoder` / `ArithEncoder` / DAC writer/parser per spec F.2.4.3 | ✅ |
| `MAX_COMPS_IN_SCAN` (4) | Max components per scan | Handled | ✅ |
| `MAX_SAMP_FACTOR` (4) | Max sampling factor | Handled | ✅ |
| `C_MAX_BLOCKS_IN_MCU` (10) | Max blocks in compressor MCU | Handled | ✅ |
| `D_MAX_BLOCKS_IN_MCU` (10) | Max blocks in decompressor MCU | Handled | ✅ |
| `JPOOL_PERMANENT` (0) | Permanent memory pool | N/A (Rust allocator) | N/A |
| `JPOOL_IMAGE` (1) | Image-scoped memory pool | N/A (Rust allocator) | N/A |

---

## Structs (`jpeglib.h`)

| Struct | Description | Rust | Status |
|---|---|---|---|
| `JQUANT_TBL` | Quantization table (64 values + sent_table) | Internal `[u16; 64]` arrays | ✅ |
| `JHUFF_TBL` | Huffman table (bits[17] + huffval[256]) | `HuffmanTable` / `HuffTable` | ✅ |
| `jpeg_component_info` | Per-component metadata | `ComponentInfo` | ✅ |
| `jpeg_scan_info` | Scan script entry (components, Ss/Se/Ah/Al) | `ScanScript` / `ScanInfo`; `Encoder::scan_script` is honoured by every progressive encode, including explicit sampling factors, Huffman/arithmetic and four-component CMYK (P4-210/P4-237, #636/#673); sequential and lossless requests remain refused; classic scanline wiring remains P4-91 | 🔶 |
| `jpeg_marker_struct` | Saved marker (code, length, data, next) | Native markers exist; classic incremental pointer stability remains P4-26 | 🔶 |
| `jpeg_common_struct` | Common fields (err, mem, progress) | Native equivalents exist; decompressor `global_state` matches stock (P4-104 closed 2026-08-14) except `DSTATE_BUFIMAGE`/`BUFPOST` (P4-13); classic error/progress contracts remain P4-100/P4-111 | 🔶 |
| `jpeg_compress_struct` | Full compression state (~50 fields) | `Encoder` / `ScanlineEncoder`; residual classic option/state gaps are P4-84..P4-111 | 🔶 |
| `jpeg_decompress_struct` | Full decompression state (~60 fields) | `Decoder` / `ScanlineDecoder`; residual classic state/options gaps are P4-96..P4-114 | 🔶 |
| `jpeg_error_mgr` | Error handler (5 callbacks + state) | `ErrorHandler` trait (3 callbacks) | 🔶 |
| `jpeg_progress_mgr` | Progress callback + counters | Native `ProgressListener` exists; classic callback/counters remain P4-111 | 🔶 |
| `jpeg_destination_mgr` | Output stream (buffer + 3 callbacks) | Built-in mem/stdio managers are full-contract (P4-108 closed); an application-supplied manager returning `FALSE` from `empty_output_buffer` still gets `JERR_CANT_SUSPEND` instead of suspending (deferred-encode shim, P3-5) | 🔶 |
| `jpeg_source_mgr` | Input stream (buffer + 5 callbacks) | Built-in mem/stdio managers are full-contract (P4-109 closed 2026-08-14); an application-supplied suspending manager reaches SOS/EOI/SUSPENDED lock-step but decode stays buffered, and the deeper streaming contracts remain P4-13/P4-26 | 🔶 |
| `jpeg_memory_mgr` | Memory allocator (12 methods) | N/A (Rust allocator) | N/A |

---

## Remaining Gaps / Partial Mappings

These are the highest-signal C API surfaces that still lack end-to-end public parity, even when adjacent Rust APIs exist:

| C Function / Surface | Status | Notes |
|---|---|---|
| `tj3LoadImage8()` / `tj3SaveImage8()` PNG | ✅ | BMP/PPM/PGM implemented; PNG added behind `--features png` (default off). Dispatch by 8-byte magic on load, by `.png` extension on save. 8-bit RGB/RGBA/Grayscale only; 16-bit and indexed-colour return `Unsupported`. |
| `tj3GetErrorStr()` / `tj3GetErrorCode()` | 🔶 | Rust uses `Result` / `JpegError`, not C-style per-handle getters (C ABI shim in `libjpeg-turbo-rs-capi` exposes both for FFI callers) |
| `tj3Alloc()` / `tj3Free()` | 🔶 | N/A — Rust ownership replaces C allocator API (FFI-facing aliases exist in `libjpeg-turbo-rs-capi`) |
| `jpeg_write_icc_profile()` | 🔶 | Native helper and classic export exist; marker state/error contracts remain P4-105/P4-100. |
| `jpeg_create_(de)compress()` + full `jpeg_*` state-machine ABI | 🔶 | The v8 export/layout surface is broad; create-time version/size guards match upstream since 2026-08-11 (P4-110), but ownership, public state/options, lifecycle, callbacks, and error propagation remain P4-84..P4-114. See `docs/LAST_MILE.md`; symbol presence is not behavioral parity. |
| B9-4 / B9-5 — stock-tool/tjunittest link and behavior gates | ✅ | B9-4 covers the reference image corpus for the operations it runs; B9-5 reaches completion. These are selected consumer gates, not a v6b/v8 general drop-in claim. |
