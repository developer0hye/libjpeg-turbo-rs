# Changelog

All notable changes to the `libjpeg-turbo-rs` workspace are documented
here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [SemVer](https://semver.org/). Entries before v0.6.0 predate
this file — see the [GitHub releases](https://github.com/developer0hye/libjpeg-turbo-rs/releases)
and `git log` between tags.

## [Unreleased]

## [0.10.3] - 2026-12-31

A release for speed and safety. On an Intel i5-10400 `libjpeg-turbo-rs` 0.10.3
decodes the sequential files of the README's table in 43 to 66% less time than
0.10.2, and it encodes in 7 to 80% less. Pixels and files are the same but for
the fixes below.

`libjpeg-turbo-rs-capi` 0.3.3 fixes heap overflows, a double free and uses of
freed memory that C programs reach with documented calls in every earlier
version, 0.1.0 to 0.3.2. A JPEG file alone could crash `jpegtran` or keep
`djpeg` busy without end, and since 0.2.0 each cut-off file cost a program that
goes on after the error as much memory as the file is long. Programs that load
it as `libturbojpeg` or `libjpeg` should update. `libjpeg-turbo-rs` 0.10.3 fixes
an abort of the process on short BMP and PNG files. The image adapter (0.3.1)
and the npm package (0.3.2) use the new core, and their own API is unchanged. So
is the layout of the C structs.

Photographs that an earlier version rotated or flipped with the `trim` option can
lack their last blocks (P4-256). `djpeg -strict` refuses such a file. It has to be
made again from its original.

Changes in what a call does are marked **Behaviour change** in each entry. Two
reach many C programs: `jpeg_read_header` sets the decompression options back
to their defaults for each image, and `tjCompress2` uses the fast DCT below
quality 96 unless `TJFLAG_ACCURATEDCT` is given. For RGB pixels it writes the
bytes that libjpeg-turbo writes.

### Security

- **Double free in `tj3Transform` / `tjTransform` when two transforms name one
  destination buffer** (P4-354; every published capi, 0.1.0-0.3.2, reproduced
  on builds of four of the seven release tags; the others were read). Each
  output is delivered by freeing the slot's previous buffer, so the second of
  two slots that held the same pointer freed it again. Under `TJPARAM_NOREALLOC` /
  `TJFLAG_NOREALLOC` the second output silently replaced the first instead.
  Such a batch is now refused before the first transform with "Duplicate
  destination buffer", as libjpeg-turbo does since 3.2.1. **Behaviour
  change:** the NOREALLOC form returned 0 before. Repeated NULL slots and
  slots of `TJXOPT_NOOUTPUT` transforms are not affected.
- **Use after free in `tj3Transform` / `tjTransform` when an output buffer is
  also the source** (P4-354, its second case; every published capi,
  0.1.0-0.3.2, reproduced on builds of the same four tags). libjpeg-turbo reads
  the source once, before it delivers the first output. This library read it
  again for every transform of the batch, after an earlier delivery had freed
  it, or overwritten it under `TJPARAM_NOREALLOC`. The later transforms now
  read a copy.
- **Heap overflow in `tjDecompress2`, which ignored `width` and `height`**
  (P4-351; every published capi, 0.1.0-0.3.2). The two arguments are the size
  of the caller's buffer. The function always wrote the whole image, so any
  JPEG larger than the buffer overran it, with a success code. It now does
  what TurboJPEG documents: it decodes with the first of the
  `tj3GetScalingFactors` factors whose result fits both, 0 stands for the
  image's own size, and when nothing fits it returns -1 with "Could not scale
  down to desired image dimensions". The size is checked again right before
  the first write. The flags are honoured as well: `TJFLAG_BOTTOMUP`,
  `FASTUPSAMPLE`, `FASTDCT`, `NOREALLOC`, `STOPONWARNING`, `PROGRESSIVE` and
  `LIMITSCANS` were ignored. **Behaviour change:** as in libjpeg-turbo, a size
  larger than the image enlarges it, up to twice its size; the call leaves its
  scaling factor and flags on the handle and removes the cropping region; and
  a lossless JPEG is refused unless the size selects its own dimensions.
- **Heap overflow in `tj3Decompress12` with a scaling factor below 1/1**
  (P4-352; every published capi, 0.1.0-0.3.2). The 12-bit decoder ignored the
  factor of `tj3SetScalingFactor` and always wrote the whole image, so a
  buffer of the documented scaled size was overrun, with a success code. A
  factor above 1/1 left the buffer partly filled. The library has no scaled
  12-bit decode yet (P4-219), so a lossy 12-bit JPEG at any factor but 1/1 is
  now refused before the first write, unless it is a single pixel and the
  factor does not enlarge it. `tj3Decompress8`, `tj3Decompress12` and
  `tj3Decompress16` also compare the size they decoded with the size the
  handle asks for right before they write. **Behaviour change:** the safe
  `TjHandle::decompress_12bit` refuses such a factor too; it returned the
  whole image. The new `TjHandle::cropping_region` reads the stored region.
- **Heap overflow in the classic API when rows are sized from
  `jpeg_calc_output_dimensions`** (P4-353; every published capi, 0.1.0-0.3.2).
  `jpeg_start_decompress` decoded 8-bit files at full size whatever `scale_num`
  / `scale_denom` said, and answered `JCS_RGB565`, `JCS_UNKNOWN` and
  `quantize_colors` with three-byte RGB pixels. It answered `JCS_GRAYSCALE`
  from a CMYK, YCCK or lossless colour file, which libjpeg-turbo refuses, with
  the three or four bytes a pixel of that file. Rows allocated from the
  published size, as `libjpeg.txt` documents it, were overrun. This includes
  every program that reads a grayscale JPEG-compressed TIFF through a libtiff
  using this library as its libjpeg: libtiff asks for `JCS_UNKNOWN`. All
  sixteen libjpeg scales, `JCS_RGB565` and `JCS_UNKNOWN` are now decoded. With
  the default decompression options the rows equal libjpeg-turbo's, except for
  some colours of dithered `JCS_RGB565` (P4-290), the chroma at the edges of a
  cropped window (P4-103), and progressive files whose low-frequency
  coefficients are incomplete, which libjpeg-turbo smooths (P4-99). Still
  different are the options that the decode ignores, `dct_method`,
  `do_fancy_upsampling` and `do_block_smoothing`, and two outputs of a
  YCbCr-coded file that return RGB samples: `JCS_YCbCr`, and `JCS_UNKNOWN` for
  both colour spaces (P4-99). A libtiff on this library therefore reads wrong
  colours from a 4:4:4 YCbCr TIFF that another libjpeg wrote. A request that the
  decoder cannot deliver is refused through `error_exit` before a row is written,
  and each read compares its row with the published one. The raw-data reads no
  longer copy planes larger than the
  header's block counts, and they refuse a lossless frame and a scaled start
  even if `raw_data_out` was switched on later. A start for raw data leaves no
  rows to read, in buffered-image mode either. `jpeg_read_coefficients` raises
  `JERR_SOI_DUPLICATE`, as libjpeg-turbo, for a source installed behind the
  header if its image has fewer blocks than `comp_info` says; it returned the
  smaller arrays (capi 0.3.1, 0.3.2). **Behaviour change**, each as in
  libjpeg-turbo: the scaled size is the one libjpeg chooses (9/16 of 64 columns
  is 40, not 36); an output colour space with no conversion raises
  `JERR_CONVERSION_NOTIMPL` instead of returning RGB; `jpeg_start_decompress`,
  `jpeg_calc_output_dimensions`, the reads and `jpeg_crop_scanline` raise
  `JERR_BAD_STATE` out of order (P4-298, #731); and `jpeg_crop_scanline`
  refuses a window outside the row instead of clamping it, and narrows
  `output_width`. Four requests that libjpeg-turbo supports are refused:
  `quantize_colors` (P4-96), raw data at another scale (P4-307), and `JCS_YCCK`
  or `JCS_UNKNOWN` output of a YCCK-coded file (P4-99). A file of two
  components is refused as before. ImageMagick sets
  `quantize_colors` for `-define jpeg:colors=N`, so that option now ends in an
  error where the image was read without the reduction before.
- Not recorded as a security fix when it was released: until capi 0.1.2,
  `tj3Decompress8` wrote a 12-bit JPEG without the scaling factor and with the
  cropping region's rows at their full width, and `tj3Decompress12` ignored
  the region, so both wrote past a buffer of the documented size. Capi 0.2.0
  refuses such calls (P4-226, P4-197).
- **Heap overflow in a compressor's component array** (P4-364; every published
  capi, 0.1.0-0.3.2). `jpeg_set_defaults` allocated `cinfo->comp_info` with
  room for four components. libjpeg-turbo allocates `MAX_COMPONENTS`, ten, and
  applications may write to all of them. ImageMagick does so when it writes a
  JPEG, and `cjpeg` for `-sample`, up to 576 bytes past the array here. The
  process aborted, or the file had another image in it. The array now has ten
  entries and stays in place for the life of the compressor. **Behaviour change:**
  `jpeg_start_compress`, `jpeg_write_coefficients` and
  `jpeg_copy_critical_parameters` raise `JERR_COMPONENT_COUNT` for more
  components than they can take, `JCS_UNKNOWN` has as many components as
  `input_components` says, and a `comp_info` array of the application's own is
  used, all as in libjpeg-turbo. One case differs: a scan script lets
  libjpeg-turbo write five to ten components of `JCS_UNKNOWN`. This library does
  not read scan scripts yet and refuses them (P4-91).
- **The compressing TurboJPEG functions freed a caller's buffer that was large
  enough** (P4-366; `tj3Compress12`, `tj3Compress16`, `tj3CompressFromYUV8`,
  `tj3CompressFromYUVPlanes8` and `tj3Transform` / `tjTransform` in every
  published capi, 0.1.0-0.3.2, `tj3Compress8` / `tjCompress2` since 0.2.0).
  Without `TJPARAM_NOREALLOC` each output replaced the buffer, so a program that
  kept its own pointer to a buffer of `tj3JPEGBufSize` bytes used freed memory.
  An output that fits is now written into the buffer, as in libjpeg-turbo. A
  program that checks `*jpegBuf` after each call, as `turbojpeg.h` asks for, was
  not affected. **Behaviour change:** `*jpegSize` has to be the size of the
  buffer when the call is made, as `turbojpeg.h` says; it was ignored without
  `TJPARAM_NOREALLOC` before. If it is 0, a buffer that this handle did not
  deliver last is neither written nor freed, as in libjpeg-turbo, so a program
  that relied on the function to free it leaks it now.
- **On 64-bit Windows the TurboJPEG functions before version 3 wrote past the
  caller's size variables** (P4-368; every published capi, 0.1.0-0.3.2).
  `unsigned long` has 32 bits there. `tjCompress2` wrote eight bytes to
  `*jpegSize`, and `tjTransform` eight for each entry of `dstSizes`, so the
  variable or the memory behind it was set to zero. `tjDecompress2`,
  `tjDecompressHeader3` and `tjTransform` read a length of 64 bits where a
  caller passes 32. All sizes of these functions have C's type now, and
  `tjBufSize` and the other size functions return -1 for a size that 32 bits
  cannot hold. In Rust, the types of these functions change on Windows only.
- **A failed compression could look successful and hand out memory that the
  process had freed** (P4-374; capi 0.1.1-0.3.2). The functions of the classic
  API caught a panic and returned. A function without a return value reports
  nothing that way, and 0 says that the source or destination is suspended. Raw
  data (`raw_data_in`) with sampling factors that the encoder does not have,
  for example 3x1, made `jpeg_finish_compress` panic, and what the application
  got as its file were the 4,096 bytes that `jpeg_mem_dest` had allocated, with
  their old contents. capi 0.1.0 has no such guard and aborted. Factors outside
  1 to 4 were accepted as well, and with a negative one the library read row
  pointers that the application had not set. A caught panic now raises
  `error_exit`, and a compressor refuses the factors that libjpeg-turbo
  refuses, with its codes. **Behaviour change:** raw data in a layout that
  libjpeg-turbo writes and this library does not (P4-95) raises `JERR_NOTIMPL`
  in `jpeg_start_compress`.
- **A file that a classic read cannot decode crashed the application or kept it
  busy without end** (P4-311, #748, and P4-300, #733; every published capi,
  0.1.0-0.3.2). Where libjpeg-turbo calls `error_exit`, the read returned the
  value that stands for a suspended source. `jpeg_read_coefficients` returned
  NULL, so `jpegtran -rotate 90` crashed on a file that names an undefined
  Huffman table, that has damaged codes, or that has several sequential scans.
  `jpeg12_read_scanlines`, `jpeg16_read_scanlines`, `jpeg_read_raw_data` and
  `jpeg12_read_raw_data` returned 0, so `djpeg` never came to an end with a
  12-bit file that is progressive or arithmetic-coded, nor with a 10-bit
  lossless one. They raise the error now. libjpeg-turbo decodes the files with
  several scans, the progressive and arithmetic-coded ones and the lossless
  ones; these reads still do not (P4-159, P4-300).
- **Each damaged file could cost a C program as much memory as the file is long**
  (P4-390; capi 0.2.0-0.3.2). An application's `error_exit` usually leaves with
  `longjmp`, and `jpeg_start_decompress` held a copy of the datastream when it
  raised. A photograph that ended after 627 KB cost 639 KB for each attempt.
  `jpeg_read_header` lost a copy of the tables with `JERR_NO_IMAGE`. If an
  application's own source or destination raised, what had been read or the finished
  file was lost. The object owns these bytes now, and `jpeg_destroy` frees them. A
  program whose source raised has to call `jpeg_abort_decompress` before it reads
  from another one, as `libjpeg.txt` demands.
- **Data without an SOS marker cost time that grows with the square of its length**
  (P4-386; capi 0.2.0-0.3.2 with `jpeg_stdio_src`, core 0.8.0-0.10.2 with
  `decompress_from_reader_incremental`). Both began again at the SOI for each piece
  that arrived, so `djpeg` with this library spent 45.7 s on 32 MB of zeros, which
  are no JPEG. It takes 0.003 s now. A header is walked through once, and
  `jpeg_read_header` reads no further in a stream without an SOI, as in
  libjpeg-turbo. Stray bytes between two segments no longer stop that walk, and the
  decoder skips RSTn and TEM markers there. It took the bytes behind them for the
  length of a segment.
- **A short image file could end the process in the BMP and PNG loaders**
  (P4-355; every published core, 0.1.0-0.10.2, and capi, 0.1.0-0.3.2). The BMP
  loader took its pixel buffer from the header before it compared the size
  with the file, so 54 bytes that claim 10^9 x 10^9 pixels aborted the process
  through `load_image`, `load_image_from_bytes`, `tj3LoadImage8` and
  `tjLoadImage`; 68 bytes did the same through the PNG loader (`png` feature).
  The size product of the PPM loader wrapped, so a file that says
  `P6 4294967296 4294967296 255` loaded as an image of that size without a
  pixel in it. The loaders now check the size against the file first, with
  checked arithmetic, and a refused allocation is an error. The savers check
  the same product, and refuse a size their format cannot hold before they
  create the file. **Behaviour change:** a PPM or PGM without rows or columns
  is an error, as in libjpeg-turbo; it was an empty image before.
- Not recorded as a security fix when it was released: until capi 0.1.2, a
  build with the `png` feature returned a buffer smaller than the image for an
  animated PNG whose first frame is smaller than the image, and a C caller of
  `tj3LoadImage8` read past it. The update to `png` 0.18 in 0.2.0 refuses such
  files; the loader now checks the frame size itself (P4-355).

### Fixed

- `jpeg_read_header` sets every decompression option to its default, as
  libjpeg-turbo does (P4-299, #730). On a decompressor that is used for more
  than one image, `scale_num` / `scale_denom`, `quantize_colors`,
  `raw_data_out`, `buffered_image`, `dct_method` and the other options of the
  last image stayed in effect for the next. **Behaviour change:** an option
  has to be set again for each image, between `jpeg_read_header` and
  `jpeg_start_decompress`, as `libjpeg.txt` says.
- Sequential files that leave out Huffman tables, as Motion-JPEG frames do,
  decode with the standard tables whatever is asked of their markers (P4-360).
  `Decoder::save_markers` and `Decoder::set_marker_processor` lost those
  tables, and so `tj3Decompress8`, `tjDecompress2` and
  `tj3::TjHandle::decompress` failed with "missing DC Huffman table" unless
  `TJPARAM_SAVEMARKERS` was 0. `read_coefficients`, the lossless transforms and
  `tj3Transform` never supplied them, and `Decoder::new_with_tables` did not for
  a slot that neither datastream defines. A second marker processor no longer
  drops the segments of the first.
- `tjCompress2`, `tjTransform`, `tjEncodeYUV3` and `tjLoadImage` honour all
  their flags, and clear the parameters of the flags that are not given
  (P4-361; `TJFLAG_LIMITSCANS` only ever sets its limit, as in libjpeg-turbo).
  They read some only, so the flags of an earlier call on the same
  handle took effect: after a `tjDecompress2` with `TJFLAG_BOTTOMUP`,
  `tjCompress2` wrote the image upside down. **Behaviour change:** the bytes
  that `tjCompress2` writes change, and for RGB pixels they equal libjpeg-turbo's
  now. That holds for `TJFLAG_BOTTOMUP` and `TJFLAG_PROGRESSIVE`, and for every
  quality below 96 unless `TJFLAG_ACCURATEDCT` is given, because TurboJPEG 2.x
  uses the fast DCT there. `TJFLAG_ACCURATEDCT` selects the one used so far. CMYK
  pixels still become another kind of file than with libjpeg-turbo (P4-382).
- `tj3Compress8`, `tjCompress2` and `tj3::TjHandle::compress` write baseline
  tables at qualities 1 to 23, as libjpeg-turbo does (P4-378). Their quantization
  steps went above 255, which takes 16-bit tables and a file that is not baseline.
  **Behaviour change:** the files at these qualities change, and for RGB and gray
  pixels they equal libjpeg-turbo's.
- `jpeg_set_defaults` and `jpeg_simple_progression` leave lossless mode, as
  libjpeg-turbo's do (P4-362). A compressor that had written a lossless image
  wrote every later one lossless too.
- Three more blocks that a C program reaches are as large as libjpeg-turbo's
  (P4-365): the list that `jpeg_read_coefficients` returns has ten slots, NULL
  behind the components of the image; a saved marker has zeros behind its data,
  also when it has no data; and `jpeg_message_table` ends with a NULL.
- `jpeg_start_compress` fills in the sizes of the components in
  `cinfo->comp_info`, as libjpeg-turbo does (P4-371). They were 0, so libtiff
  could not write a strip of subsampled YCbCr with JPEG compression through this
  library.
- The classic API writes three components in 4:1:0 (4x2) and 2x4 as it is asked
  to (P4-92). They became 4:4:4. Other layouts than TurboJPEG's eight still
  become one of these.
- `jpeg_read_header` raises `error_exit` for data without a readable JPEG
  header, as libjpeg-turbo does (P4-379): `JERR_NO_SOI` with the first two bytes
  if it is no JPEG, `JERR_INPUT_EMPTY` if there is no data, and `JERR_BAD_LENGTH`
  if the header is cut off or damaged. It returned `JPEG_SUSPENDED`, which asks
  for more data, unless the data ended with an EOI marker. **Behaviour change:**
  an application that keeps the default `error_exit` ends there.
- `jpeg_read_header` reads the header of a file of several scans, a progressive one
  for example, as soon as the first SOS segment is there (P4-379). From memory or
  from a stream it took the whole file before. **Behaviour change:** if scans are
  missing, the call that decodes them raises `JERR_INPUT_EOF`. libjpeg-turbo
  shows what it has (P4-164).
- An application's own source manager may end a piece behind the EOI marker of an
  Exif thumbnail (P4-385). The library took that marker for the end of the file, and
  `jpeg_read_header` refused the photograph with `JERR_BAD_LENGTH`. Whether it
  happened depended on the size of the pieces.
- The lossless transforms write every block of a picture with `trim`
  (`TransformOptions::trim`, `TJXOPT_TRIM`; P4-256, #718). If the chroma was
  subsampled and a side that remains was no multiple of the MCU, they left out the
  blocks that fill up the last MCU. Such a file ends too early: `djpeg` warns of a
  "premature end of data segment" and makes up the end of the picture, and
  `djpeg -strict` refuses it. Builds of 0.6.1, 0.8.0, 0.9.0 and 0.10.2 write such
  files. **Behaviour change:** `progressive` takes effect together with `trim`. The
  files equal those of `jpegtran -trim`, but for a sampling factor of 3: with it a
  transform still writes a sequential file (P4-391).
- The pointers that `request_virt_sarray` and `request_virt_barray` return keep
  their permission under Rust's aliasing rules when further arrays are requested
  and when they are realized (P4-380). Miri found it. No other effect is known.
- The default `error_exit` prints the message through `output_message` and ends
  the program with exit status 1, as libjpeg-turbo's does (P4-160). It printed
  the number of the error and called `abort`, so what the program had buffered
  for its output was lost.
- The sampling factors of a raw image are those that it started with. What an
  application wrote to `cinfo->comp_info` before `jpeg_finish_compress` changed
  the file (P4-374).
- Lossless mode turns off raw data, smoothing and subsampling, as
  libjpeg-turbo's does, and `jpeg_write_raw_data` raises `JERR_NOTIMPL` in it
  (P4-374).
- `compress_raw_12` and `jpeg12_write_raw_data` repeat the last DC value in
  blocks outside the picture, as libjpeg-turbo does. The files are smaller and
  decode to the same picture.
- `jpeg_finish_compress` drops the markers and the ICC profile it has written
  (P4-363). They were written again into every later image of the same
  compressor, unless `jpeg_abort_compress` was called in between, so the
  comment, the Exif data or the profile of one photograph could end up in the
  file of another.
- The raw-data and coefficient readers of the Rust API (`decompress_raw`,
  `Decoder::decode_raw`, `Decoder::into_raw_strips`, `read_coefficients`), and
  with them the YUV decoders, the transforms and `tj3Transform`, refuse a
  lossless JPEG, as libjpeg-turbo does. If the file also held DCT tables, they
  could read its scan as DCT data and return noise (P4-353).
- `tj3EncodeYUVPlanes8`, `tj3CompressFromYUVPlanes8` and `tj3DecodeYUVPlanes8`
  refuse a stride that is shorter than its plane, as libjpeg-turbo does since
  3.2.0 (P4-184, #590). They took a negative stride for the plane's width, so
  an encode could write past a plane that was sized for the stride, and a
  short one made the rows overlap. **Behaviour change:** such calls return -1.
- `cinfo->src` and `cinfo->dest`, as `jpeg_mem_src` / `jpeg_stdio_src` and
  `jpeg_mem_dest` / `jpeg_stdio_dest` publish them, stay usable for as long
  as upstream's do (P4-335): the library now writes those managers only
  through the pointer it published, so a caller may read the manager at any
  point, and a copy of the pointer taken before a second install still names
  it afterwards, as with upstream's permanent-pool managers.
- Reduced per-block work on large, smooth baseline JPEGs, particularly
  when decoding RGB thumbnails with `StreamingDecoder` (#793).
- On 32-bit targets, baseline decode now rejects scaled component planes
  whose byte count overflows `usize` before attempting to allocate them, and
  packed output checks its byte count before allocating or slicing the
  caller's buffer (#801).
- Packed decodes of CMYK and YCCK JPEGs whose components are sampled
  independently no longer panic: each component is upsampled on its own grid,
  and the output matches libjpeg-turbo (#795, #725, P4-161). A four-component
  image that needs a fractional expansion is refused for packed output, as
  libjpeg-turbo refuses it, and its raw samples still decode (P4-294, still
  open for the other entry points). The offset of a scaled horizontal crop no
  longer overflows beyond column 65535.
- Cropped decodes of CMYK and YCCK JPEGs return the window that was asked for,
  as libjpeg-turbo does (#795). Since at least 0.6.1 they took the rows of the
  window but began each row at the left edge of the picture. That concerned
  `Decoder::set_crop` and `set_crop_region`, `decompress_cropped`,
  `StreamingDecoder::crop_scanline`, and `tj3SetCroppingRegion` with
  `tj3Decompress8`, wherever the window did not start at column 0.
- `compress_lossless_arithmetic` (SOF11) coded a wrong difference where its
  running sum left the 16-bit range, so the round trip of a 640x480 RGB photo
  changed 583,778 channel values. The encoder now codes each difference
  directly, and the decoder also reads the files that earlier releases wrote
  (#798, P4-341). Decoding SOF11 resets prediction and statistics at every
  restart marker, which it ignored before (P4-253).
- Lossless decoding with predictors 5 to 7 used a neighbour that had already
  been cut to the output precision, which changed single samples (#798).
- 12-bit grayscale frames with a sampling factor other than 1x1 decoded their
  blocks in the wrong order (#798, P4-345). Progressive, multi-scan and
  arithmetic 12-bit DCT frames, which this port does not decode, are refused.
  Before, they were read as one sequential Huffman scan and returned wrong
  samples with `Ok` (#650, P4-223).
- Encoding refuses a width or height above 65,535 in the 12-bit, 16-bit and
  arbitrary-precision APIs, which wrote a wrapped frame size before (#798,
  P4-342, P4-344).
- Optimized Huffman tables keep symbols whose code would be longer than 32
  bits before the length limit and count beyond one billion samples (#798,
  P4-343).
- `yuv::decode_yuv` and `yuv::decode_yuv_planes` returned zeros for a single
  grayscale plane decoded to RGB565 or CMYK. RGB565 is now converted, and
  CMYK is refused with `JpegError::CorruptData`, as it already was for three
  planes (#796).
- Decodes to `PixelFormat::Rgb565` store the low byte of a pixel first on
  every host, as libjpeg-turbo does. They used the host's byte order before,
  which is different on big-endian hosts (#714).
- The floating-point IDCT no longer overflows in builds with overflow checks
  when a sample saturates (#800, P4-74a). Its output is unchanged.
- Where a damaged file ends without a restart marker that was due, all bytes
  behind the last interval are skipped, as `djpeg` skips them. The last one
  could be read as image data before (P4-356).
- A scan whose DC Huffman table has a symbol above 15, in lossless files above
  16, is refused with `CorruptData`, as `djpeg` refuses it. Such files were
  decoded before, to garbage if the scan used the symbol (P4-277).
- On x86-64 with AVX2, blocks whose coefficients lie in the first row alone
  and are far out of range, as in damaged files, decode to the same samples as
  with libjpeg-turbo's AVX2 code (P4-20, still open for SSE2).
- At 1/2 and 1/4 size, blocks far out of range decode to the same samples as
  with libjpeg-turbo's vector code (P4-71, #803). Only damaged files have such
  blocks.
- `DctMethod::IsFast` decodes blocks whose values do not fit into 16 bits, as
  in damaged files, to the same samples as `djpeg -dct fast` on the same x86-64
  or 64-bit Arm processor, with and without vector code (P4-358). For such
  blocks `decode::idct::idct_ifast_8x8` returns other values than before.
- Progressive encodes with 4:2:2 or 4:2:0 chroma gave other files on
  WebAssembly with `simd128` than on every other target, because the average of
  two or four chroma samples was not rounded as libjpeg-turbo rounds it. Every
  decoder reads those files, the difference is in single coefficients. All
  targets now write the same file (P4-367).
- Quantization steps of 8,192, 16,384 and other multiples of 8,192 give a sound
  file in every coding mode with the default transform: all coefficients with
  such a step are 0. Before, builds without vector code wrote a broken file, as
  `cjpeg` does. With `DctMethod::Float` a step of 0 has the same effect now; it
  made arbitrary coefficients before, and a panic in builds with overflow
  checks. Only tables that a caller makes by hand have such steps (P4-349).
- Files with optimized Huffman tables or with input smoothing that have a
  quantization step above 255 declare an extended frame (SOF1), as `cjpeg`
  writes them and as the other sequential modes already did. They declared a
  baseline frame (SOF0) before, which has no room for such steps (P4-370).
- `Encoder::smoothing_factor` writes the files of `cjpeg -smooth` for YCbCr
  pictures of every sampling and size. On x86-64 that holds for the default DCT;
  C's vector code for `-dct float` rounds in its own way there, and that for
  `-dct fast` overflows in rare blocks (P4-369). Before, the chroma of 4:4:4 was
  not smoothed at all. With 4:2:0, 4:4:0, 4:4:1, 4:1:0 (4x2) and 2x4 the lines
  below the picture that fill the last MCU row were chosen as without smoothing,
  which gave other chroma there at many heights, for example at 1080 lines. Files
  without smoothing are the same as before (P4-372).
- `quality_scaling` takes a quality above 100 for 100, as C's
  `jpeg_quality_scaling` does. `Encoder` calls it, so such a quality ended in a
  panic in builds with overflow checks, which debug builds have. The files of
  other builds are the same as before (P4-373).
- `Encoder::linear_quality` gives the coarsest tables for every large factor.
  From 17,747,799 on the products of the standard tables did not fit in 32 bits,
  and in `scale_quant_table_linear` with a step of 255 from 8,421,505 on. That
  was a panic in builds with overflow checks and arbitrary steps in others
  (P4-376).
- `read_coefficients` and the lossless transforms refuse a lossless JPEG with
  `JpegError::Unsupported`, as `jpegtran` refuses it. The error was
  `CorruptData` with the text "missing AC Huffman table 0" before.

### Changed

- Full-size decodes of 8-bit baseline grayscale and YCbCr images (one Huffman
  scan, whole-number sampling ratios) work through one row of MCUs at a time
  instead of whole component planes (#714, P4-218). For a 39-megapixel 4:2:0
  image `decompress_into` allocates at most 287 kB at a time instead of
  58.8 MB (209 kB if the image has the standard Huffman tables and is not the
  first of the process), and a decode into a new buffer peaks at 117 MB
  instead of 176 MB.
  The pixels are the same. On eleven images the decode took 25% less to 1%
  more time than with whole planes on an Intel i5-10400, and 2% less to 0.4%
  more on Apple M2. A caller's buffer that is too short is now reported
  before the entropy-coded data is read.
- Several paths are faster than in 0.10.2 with unchanged output, apart from
  the fixes above. The times are for a 1920x1080 photo on Apple M2, and each
  pull request also reports a Linux x86-64 run:
  - standalone YUV conversion (`yuv::encode_yuv`, `yuv::decode_yuv` and their
    `_planes` variants): RGB to 4:2:0 11.5 to 2.6 ms, 4:2:0 to RGB 12.6 to
    0.9 ms (#796);
  - encoding with 4:4:0 and 4:1:1 chroma or optimized Huffman tables: 4:4:0
    at quality 75 36.3 to 17.4 ms, optimized 4:2:0 at quality 85 34.7 to
    24.6 ms (#797);
  - lossless and 12-bit coding, which now work row by row: 8-bit lossless RGB
    encoding 35.5 to 19.3 ms and decoding 66.4 to 29.8 ms, 12-bit 4:2:0
    encoding 34.6 to 17.8 ms and decoding 34.1 to 16.2 ms (#798);
  - arithmetic coding: sequential encoding 157.8 to 99.7 ms and decoding
    157.2 to 110.7 ms (#799);
  - decoding with the fast and floating-point IDCT: 15.5 to 12.5 ms and 13.5
    to 11.4 ms (#800);
  - nearest-neighbour upsampling: 4:2:0 to RGB 18.4 to 15.9 ms, 4:2:2 to
    RGB565 31.5 to 20.9 ms (#801);
  - decoding at 1/2 and 1/4 size, whose 4x4 and 2x2 transforms now run vector
    kernels on NEON, SSE2, AVX2 and simd128 (P4-71, #803). For a 1920x1200
    photo the time at 1/2 fell by 20% and at 1/4 by 19%; on an Intel i5-10400
    by 18% and 20%;
  - on 64-bit Arm, encoding RGB, RGBA, BGR and BGRA with one Huffman pass:
    4:2:0 at quality 75 5.8 to 3.2 ms, 4:4:4 9.2 to 5.0 ms, where
    libjpeg-turbo 3.2.0 takes 5.1 and 8.3 ms (#804).
- Decoding on x86-64 with AVX2 is faster: new kernels for the accurate integer
  IDCT, for YCbCr to every packed 8-bit format, for 4:2:0 and 4:2:2 chroma
  (upsampled and converted in one pass) and for gray to the same formats. On an
  Intel i5-10400 the 25 files of the README's decode table take 2.5 to 33.1%
  less time than with the old kernels when built with Rust 1.101.0, and 2.6 to
  40.0% less with 1.98.0. The structure of the IDCT and the fused chroma pass
  follow ideas from
  [lamelle-jpeg](https://github.com/AzAvalon/lamelle-jpeg) and
  [Bun](https://github.com/oven-sh/bun/pull/49024).
- Decoding 8-bit sequential JPEGs with Huffman codes is faster on 64-bit targets
  and WebAssembly. One table lookup gives up to two symbols, the scan is read
  from a window without its stuffed bytes, and blocks that only repeat the DC
  values before them are filled together. Anything unusual in a scan goes to the
  decoder used before, so errors, warnings and recovery are the same. On an
  Intel i5-10400, with the kernels above, the 17 sequential files of the
  README's decode table take 43 to 66% less time than in 0.10.2 (56% in the
  geometric mean) and the 8 progressive ones 2 to 22% less, built with Rust
  1.101.0. A decode uses 5.5 KB more working memory, and 21 KB for each pair of
  Huffman tables, at most four; those for the two standard pairs are made once
  per process and kept. The method follows ideas from lamelle-jpeg and Bun;
  [`docs/PROVENANCE.md`](docs/PROVENANCE.md) names all sources. Of the
  pictures measured, only very narrow ones of thousands of lines take longer than
  in 0.10.2: by up to 8.2% at 4:4:0 and 1 to 7 pixels, by up to 4.0% in gray and
  1 to 4 pixels, and as WebAssembly by up to 27.2% in strips of 2 to 28 pixels
  (P4-381).
- Decoding with `DctMethod::IsFast` is faster on 64-bit Arm and x86-64, where its
  inverse DCT now has vector kernels, ports of libjpeg-turbo's with a shorter way
  for blocks whose coefficients lie in the first four rows and columns. On an
  Intel i5-10400 the 25 files of the README's decode table take 15 to 84% less
  time than in 0.10.2 (60% in the geometric mean), with all changes above, built
  with Rust 1.101.0. The default method, `DctMethod::IsLow`, is more accurate and
  there not slower: the fast one takes 6% more time in the mean. `tjDecompress2`
  honours `TJFLAG_FASTDCT` now, which it ignored before, and a 1920x1080 photo
  takes 6.5 ms with it instead of 13.2. Of the pictures measured, only strips of
  thousands of lines take longer with the fast method than with the accurate one
  of 0.10.2, by up to 15.2%: gray ones of 1 to 20 pixels and 4:4:0 ones of 1 to 7.
- Encoding is faster on x86-64 with AVX2, and `DctMethod::IsFast` is now fast on
  64-bit Arm too. The forward DCT, the quantizer and the zigzag order have new
  kernels that read blocks straight from the planes, for the accurate, the fast
  and (AVX2 with FMA) the float transform, and all coding modes but the
  progressive ones share one loop over the MCUs. On an Intel i5-10400, 25
  combinations of subsampling, quality, coding mode and transform for six
  pictures take 5 to 80% less time than in 0.10.2, those of the next entry
  included: a 1920x1080 photo at 4:2:0 and quality 75 6.7 to 5.8 ms, with
  optimized Huffman tables 14.3 to 8.7 ms, at 4:4:0 24.2 to 7.6 ms, and with
  `DctMethod::IsFast` 21.8 to 5.7 ms, where libjpeg-turbo 3.2.0 takes 6.7, 17.7,
  25.2 and 6.7 ms. Of 832 cases with very narrow or very small pictures 816 take
  less time than before, by up to 81%, and the others at most 2.9% more. The
  files are the same (#603).
- Progressive encoding is faster on every target. An AC scan is now read once,
  and its codes are kept in a list between counting and writing. On an Intel
  i5-10400 60 cases, ten settings of six pictures, take 68.0 to 82.7% less time
  than in 0.10.2 and 64.8 to 80.4% less than with libjpeg-turbo 3.2.0: a
  1920x1080 photo at 4:2:0 and quality 75 52.5 to 11.8 ms, where C takes 44.2 ms.
  For that photo
  the encoder needs at most 20.8 MB beside the pixels, 34.9 MB before. The files
  are the same. The method follows ideas from fastlibjpeg, jpegli and Bun, named
  in [`docs/PROVENANCE.md`](docs/PROVENANCE.md).
- With `JSIMD_FORCENONE=1` the encoder transforms its blocks with scalar code in
  every coding mode, as libjpeg-turbo does. The files are the same, the encode
  takes longer (#603, P4-272).

## [0.10.2] - 2026-12-11

Adds the bounded-heap packed RGB row decode API to `libjpeg-turbo-rs` 0.10.2
(`for_each_rgb_row` / `for_each_rgb_row_with_limits`, #785) and ships a
security release of the C API crate, `libjpeg-turbo-rs-capi` 0.3.2. Seven
security fixes below resolve use-after-free reads, aliasing UB on destroying
`error_exit` handlers, and 32-bit type-confusion and undersized-array defects
in earlier capi releases (through 0.3.1). The image adapter (0.3.0) and the
npm package (0.3.1) are unchanged, and so is the C ABI struct layout.
Behaviour changes that align with upstream libjpeg-turbo are marked
**Behaviour change** in each entry.

### Security

- **The memory manager's array slots returned undersized arrays** (#613, #773,
  P4-194; capi 0.2.0-0.3.1 on 32-bit targets by reading the tag trees, and
  reproduced under Miri for `armv7-unknown-linux-gnueabihf` on `main`; on
  64-bit targets only through direct arguments no frame produces).
  `alloc_sarray` and `alloc_barray` sized each array as one block of
  `row_bytes * rows` with plain `*` over their `JDIMENSION` arguments. When
  the product wrapped, the slot allocated a small block and handed back row
  pointers past its end. They now follow `jmemmgr.c`: a row wider than
  `MAX_ALLOC_CHUNK` samples raises `JERR_OUT_OF_MEMORY` (case 9), a row that
  cannot fit one `MAX_ALLOC_CHUNK` allocation raises `JERR_WIDTH_OVERFLOW`,
  an oversized row-pointer array raises `JERR_OUT_OF_MEMORY` (case 7 or 1),
  and an unknown pool raises `JERR_BAD_POOL_ID`, each through the caller's
  `error_exit` with upstream's code; stock libjpeg was compared case by
  case. Every other array is allocated in chunks of at most
  `MAX_ALLOC_CHUNK` bytes, as upstream does, so rows are contiguous within a
  chunk but not across chunks.
- **32-bit targets tore objects down as the wrong kind** (#616, #769, P4-196;
  capi 0.2.0-0.3.1 on 32-bit targets only, by reading the tag trees, and
  reproduced under Miri for `armv7-unknown-linux-gnueabihf` on `main`).
  `jpeg_abort`, `jpeg_destroy` and the memory manager's `alloc_sarray` read
  the `is_decompressor` flag at byte 32, its offset on 64-bit targets. On a
  32-bit target the flag is at byte 16 and byte 32 is `image_height`. So a
  compressor whose image size was set was aborted or destroyed as a
  decompressor, and a decompressor that had not read a frame header yet
  (its source suspended, or an error handler called `jpeg_destroy` after a
  failed `jpeg_read_header`) as a compressor. `alloc_sarray` took
  `data_precision` from an unrelated field and sized 12- and 16-bit rows at
  one byte per sample. The flag is now read at its offset for the target.
  64-bit targets were not affected, and capi 0.1.0-0.1.2 do not build for a
  32-bit target.
- **32-bit table allocators read `cinfo->progress` as `cinfo->mem`** (#780,
  P4-333; capi 0.2.0-0.3.1 on 32-bit targets only, by reading the tag trees,
  and reproduced under Miri for `armv7-unknown-linux-gnueabihf` on `main`).
  `jpeg_alloc_quant_table`, `jpeg_alloc_huff_table` and
  `jpeg_copy_critical_parameters` (which calls the first) read `cinfo->mem` at
  byte 8, its offset on 64-bit targets. On a 32-bit target byte 8 is
  `cinfo->progress`: with no progress monitor installed the tables fell back
  to the global heap and leaked; with a progress monitor installed the
  allocator treated `cinfo->progress` as a `JpegMemoryMgr` vtable and called
  its `progress_monitor` callback with `alloc_small`'s signature. They now
  read `cinfo->mem` at its real offset at every pointer width, so tables come
  from the object's permanent pool and `jpeg_destroy` frees them. 64-bit
  targets were not affected, and capi 0.1.0-0.1.2 do not build for a 32-bit
  target.
- **Use-after-free read of the classic stdio source window** (#742, #754,
  P4-164 gap 1; every published capi, 0.1.0-0.3.1, by reading the tag trees,
  and reproduced under ASan on code unchanged since 0.3.0; capi 0.3.1 was
  tagged at `3b674a92`, before the fix merged). After
  `jpeg_finish_decompress` or `jpeg_abort_decompress`, and since 0.1.1 after
  a tables-only `jpeg_read_header`, `cinfo->src->next_input_byte` and
  `bytes_in_buffer` still described the shim's copy of the datastream, which
  that call had just freed. A reader of several images from one `FILE *`
  that checks `bytes_in_buffer == 0` before calling `fill_input_buffer` read
  freed memory instead of refilling. The window now lives in the stdio
  source's permanent buffer. After finish it holds what libjpeg's does, the
  unconsumed rest of the chunk that held the EOI (the start of a following
  image), and the next `jpeg_read_header` parses from it, so a
  `fill_input_buffer` served before the first header is no longer skipped
  either (P4-164 gap 2). **Behaviour change:** a `fill_input_buffer` call
  right after finish now reads the stream, as libjpeg's does; the trailing
  bytes it used to return first are in the window.
- **Use-after-free read of the no-handle error string** (#734, #761, P4-301;
  every published capi, 0.1.0-0.3.1, by reading the tag trees, and reproduced
  under Miri on `main`). `tj3GetErrorStr(NULL)` and `tjGetErrorStr2(NULL)`
  returned a pointer into one process-global string, which the next failing
  no-handle call on any thread freed. A caller that read the string after a
  later failing `tj3YUVBufSize`, `tj3JPEGBufSize`, `tjLoadImage` or similar
  call, or while another thread failed one, read freed memory, and one thread
  could see another thread's message. The string is now a fixed per-thread
  buffer, as upstream's `errStr` is. The pointer stays valid until the thread
  exits, and each thread sees only its own errors. **Behaviour change:** a
  message longer than 199 bytes is cut, as upstream cuts it, and a thread
  that has not failed a no-handle call reads "No error" even when another
  thread has.
- **Use-after-free read of the per-handle error string** (#778, P4-331; every
  published capi, 0.1.0-0.3.1, by reading the tag trees).
  `tj3GetErrorStr(handle)` and `tjGetErrorStr2(handle)` returned a pointer
  into a `CString` replaced and freed on the next call on that handle,
  including `tj3Get`. A caller that retained the pointer across a query — as
  stock `tjbench`'s `THROW_TJ` does across `tj3Get(handle,
  TJPARAM_STOPONWARNING)` — read freed memory. The handle's message now lives
  in a fixed 200-byte array, as upstream's `errStr`: the pointer keeps its
  address until `tj3Destroy`, a later error rewrites the text in place, and a
  successful call leaves the text intact. With no current error they return
  "No error" from a writable per-thread array, as upstream's `char *` result
  is, which `tjDestroy` resets as upstream's does. **Behaviour change:**
  `tj3Get` no longer resets the handle's error state and returns -1 for an
  unknown parameter without recording an error, and a handle message longer
  than 199 bytes is cut on a UTF-8 character boundary, as upstream and the
  no-handle string do.
- **Freed memory under a live reference when `error_exit` destroys the
  object** (#735, #763, P4-302; capi 0.1.1-0.3.1, by reading the tag trees,
  and reproduced under Miri on `main`). Sometimes the classic shim raises an
  error itself: a call in the wrong state, a failed decode, a refused
  destination, or a destination that suspends. It used to call `error_exit`
  while one of its own functions still held a Rust reference into the
  object's private state. If `error_exit` destroys the object before it
  leaves, as libjpeg's default `jerror.c` handler does before `exit`, that
  memory was freed under the live reference. This is undefined behaviour
  under Rust's aliasing rules. A handler that leaves by `longjmp` or `exit`,
  as libjpeg.txt requires, never let the shim touch the memory again. A
  handler that destroys the object and *returns* also made capi 0.2.0-0.3.1
  read the freed private state in three places. Two were observed:
  `jpeg_finish_compress` after a failed flush, and `jpeg_read_coefficients`
  after `max_memory_to_use` refused the coefficient arrays. The third is by
  reading: `jpeg_read_header` after its 256 MiB no-EOI cap. capi 0.1.1 and
  0.1.2 have only the suspending-destination path, with no read afterwards.
  Every such raise now runs with no reference live, and the entry point
  returns without touching the freed private state. It may still read the
  caller-owned `cinfo` struct, as `jpeg_read_coefficients` does to see
  whether the object was destroyed. For a handler that does not return, the
  error codes, parameters and messages are unchanged.

### Added
- `for_each_rgb_row` and `for_each_rgb_row_with_limits` decode packed RGB rows
  for 8-bit single-scan Huffman YCbCr 4:2:0 and 4:4:4 JPEGs without allocating
  a full decoded pixel buffer (scratch scales with image width, reusing the
  raw-strip backend and existing SIMD upsampling and YCbCr-to-RGB kernels).
  Unsupported modes return `JpegError::Unsupported` before invoking the
  callback rather than falling back to a whole-frame allocation (#785).
- Every GitHub Actions step runs an action pinned to a full commit SHA,
  with a `# vX.Y.Z` comment naming the release (`# master` for
  `dtolnay/rust-toolchain`, which pins its toolchain explicitly). A tag or
  branch can be moved to other code; a SHA cannot. The
  `workflow_action_pins` test fails CI on any unpinned `uses:`, and on any
  workflow line written outside the YAML subset its reader follows.
  `release.yml` defaults to read-only `permissions` (#756).

## [0.10.1] - 2026-12-04

A security release of the C API crate, `libjpeg-turbo-rs-capi` 0.3.1: three
of the fixes below stop writes past caller-allocated rows, and every
published capi version (0.1.0-0.3.0) is affected. Root crate 0.10.1 fixes a
panic, and `ProgressiveDecoder::new` now refuses precisions other than 8.
The image adapter (0.3.0) and the npm package are unchanged, and so is the C
ABI layout. Requests that are now refused are named in each entry. Most are
refusals libjpeg makes too (for example 12-bit CMYK to RGB). The 12-bit
quantization and scaling refusals, and the 12-bit colour conversions stock
honours, are this port's own gaps (P4-98). Before, those returned the wrong
samples, and most of them wrote past the caller's rows. One request that
worked is refused now: a lossy 12-bit read that declares a null conversion
(`jpeg_color_space` and `out_color_space` both `JCS_UNKNOWN`) on a CMYK-,
RGB- or grayscale-coded frame, which 0.3.0 served with the stored samples,
as stock does (#751, P4-312).

### Security

- **Heap overflow in `jpeg_read_raw_data` / `jpeg12_read_raw_data`**
  (#615, P4-195; every published capi, 0.1.0-0.3.0; `jpeg12_read_raw_data`
  from 0.1.1, a stub that returned 0 rows in 0.1.0). Both wrote past the
  rows `libjpeg.txt` tells a raw-data caller to allocate. They copied
  the MCU-aligned plane width into rows sized to `width_in_blocks * DCTSIZE`,
  and filled the rows of entirely dummy block rows that the caller need not
  provide. For the manual's own 101x101 4:2:0 example that was 8 bytes past
  every Y row (16 at 12 bits) and eight extra Y rows. Both reads now write
  exactly the block-aligned extent, as libjpeg does, and the samples inside it
  are unchanged. The block counts the manual sizes those rows from were
  published as 0 until this release: see the P4-303 entry below.
- **Heap overflow in the 12- and 16-bit classic scanline reads**
  (#717, P4-267; every published capi, 0.1.0-0.3.0).
  `jpeg12_read_scanlines` and `jpeg16_read_scanlines` copied
  the native decode's row (full width, the frame's component count) into rows
  callers size from `output_width × output_components`. That overran the rows
  for a `JCS_GRAYSCALE` or other non-default `out_color_space`, for
  `quantize_colors`, for IDCT scaling and for a `jpeg12_crop_scanline` made
  before start or before the first read, and a reused handle served the
  previous image's rows.
  - `jpeg_start_decompress` now refuses a request it cannot deliver through
    `error_exit`. The 16-bit lossless refusals of grayscale, quantization
    and a colour space other than the frame's own (YCbCr from an RGB-coded
    frame, YCCK from a CMYK-coded one) are the ones libjpeg makes, and a
    YCbCr- or YCCK-coded frame's stored samples are served for that colour
    space, as libjpeg serves them. The RGB layouts other than
    `JCS_RGB`/`JCS_EXT_RGB`, which libjpeg reorders lossless RGB into, are
    refused too (P4-98).
  - A lossless start switches `raw_data_out` and scaling off, as libjpeg
    does, so it serves scanlines; lossless output is no longer scaled.
  - A read of the other precision is refused with `JERR_BAD_PRECISION`, and
    one before a successful start with `JERR_BAD_STATE`.
  - No read copies more than the published row.
  - `jpeg12_crop_scanline` has libjpeg's guards: `JERR_BAD_STATE` outside
    start-to-first-read, `JERR_BAD_CROP_SPEC` for a NULL out-parameter,
    `JERR_WIDTH_OVERFLOW` instead of a clamp. A window chosen before the
    first read is honoured (not yet widened to an iMCU boundary, P4-98).
    `jpeg12_crop_scanline` and `jpeg_crop_scanline` refuse a decompressor of
    the other precision.

  At 12 bits the shim delivers only the native colour space (grayscale,
  `JCS_RGB`/`JCS_EXT_RGB` or CMYK, by component count). Stock refuses some of
  the other requests too, such as CMYK to RGB. It honours quantization,
  scaling, grayscale from a YCbCr or RGB frame, RGB from a grayscale frame,
  the other RGB layouts and null conversions, which this port refuses for now
  (P4-98). The null conversion of a lossy CMYK-, RGB- or grayscale-coded
  frame worked in 0.3.0 and no longer does (#751, P4-312).
  Lossless frames below 16 bits still start and then return no rows, without
  `error_exit` (#733, P4-300).
- **Zero-sized raw-data rows from the classic C ABI's published geometry**
  (#736, P4-303; every published capi, 0.1.0-0.3.0, by reading the tag
  trees). The decompressor left `comp_info[].width_in_blocks` /
  `height_in_blocks`, `max_h_samp_factor` / `max_v_samp_factor`,
  `min_DCT_*_scaled_size` and `total_iMCU_rows` at 0 after
  `jpeg_read_header` (and `block_size` at 8 on a lossless frame, where
  libjpeg sets 1), and the 8-bit `jpeg_start_decompress` set the maxima
  only on its buffered-image path. `libjpeg.txt` tells a raw-data caller to size each row as
  `width_in_blocks * DCTSIZE` samples, so a caller that allocated its own
  rows got zero-sample rows that `jpeg_read_raw_data` then wrote past.
  libtiff, which allocates them with `alloc_sarray`, failed to decode
  subsampled JPEG-in-TIFF instead. `jpeg_read_header` now publishes every
  field `jdinput.c`'s `initial_setup` does except `natural_order` (#747,
  P4-310); every geometry field is compared with libjpeg-turbo 3.2's.
- **`jpegtran` crash on a lossless JPEG** (#736, P4-303; every published
  capi, 0.1.0-0.3.0, by reading the tag trees; the crash reproduced on the
  unfixed shim). Through the shim,
  stock `jpegtran` dereferenced NULL (SIGSEGV) on most transforms of a
  lossless file, because `jpeg_read_coefficients` returned NULL without
  calling `error_exit`. It now raises `JERR_NOTIMPL` as libjpeg does. Other
  failed coefficient reads still return NULL, so a crafted file can still
  crash `jpegtran` that way, in 0.3.1 too (#748, P4-311).
- **Over-long slice over the `tj3Decompress8` destination**
  (#612, P4-193; every published capi, 0.1.0-0.3.0). `tj3Decompress8` (and
  `tjDecompress2`, which calls it) formed its Rust slice over
  `pitch * height` bytes of the caller's destination, while upstream
  addresses only `pitch * (height - 1) + width * pixelSize`: the last row's
  padding is never written. A caller that allocated exactly that much, which
  stock TurboJPEG accepts, got a reference over memory it had not allocated.
  That is undefined behaviour even though no byte past the buffer was read or
  written. The slice now covers exactly the pitched extent, as the 12- and
  16-bit entry points already did.

### Fixed

- `ProgressiveDecoder::output()` panicked (index out of bounds) on a
  four-component frame with a component sampled below the frame maximum,
  including stock-shaped CMYK with 2x2 luma. It now returns `Unsupported`.
  `ProgressiveDecoder::new` now refuses any precision other than 8 instead of
  decoding it through the 8-bit pipeline: libjpeg refuses DCT precisions other
  than 8 and 12, and 12-bit frames came back `Ok` with wrong samples (#716,
  P4-291). Decoding the frames libjpeg accepts is tracked as #724.
- `jpeg_calc_output_dimensions` published `downsampled_width` /
  `downsampled_height` rounded up to whole blocks (104 and 56 for the
  manual's 101x101 4:2:0 example, where libjpeg gives 101 and 51), and 8 for
  a lossless frame's DCT sizes, where libjpeg keeps 1 (#736, P4-303).

## [0.10.0] - 2026-11-30

### Added

- **`Decoder::into_raw_strips`** (P4-268): a `RawStripReader` that lends the raw
  component planes one iMCU row at a time (`next_strip`, `for_each_strip`,
  `finish`), so callers collect them into buffers they own. Single-scan
  Huffman streams are decoded row by row, so the working set is one iMCU row
  (68 KB against `decode_raw`'s 6.3 MB on a 2048x2048 4:2:0 frame), at
  `decode_raw`'s speed on aarch64 (P4-271). Active rows match libjpeg's
  `jpeg_read_raw_data`.
- **`yuv::decompress_to_yuv_planes_into`** and `yuv::YuvPlaneMut`: the
  `decompress_to_yuv_planes` samples written into caller planes at caller
  strides. Every destination is checked before decoding.
  **`Decoder::decode_yuv_planes_into`** does the same with a configured
  decoder, so limits, leniency, the `stop_on_warning` marker check and a
  resync strategy apply (the strategy where `decode_raw` consults it:
  sequential Huffman scans, not lenient interleaved ones, P4-270), and
  **`Decoder::decode_yuv_planes_into_with_warnings`** also returns the
  warnings a lenient decode recovered from (P4-273). A decode error can
  leave the planes partly written: the iMCU rows decoded before it hold
  their samples.

### Changed

- Baseline grayscale JPEG encoding reads the input pixels directly and reuses
  the encoded zero difference for repeated solid blocks within a restart
  interval (#700, #711). At quality 85 on Apple M2, 115 predecoded grayscale
  inputs from repository and reference fixtures took 69.60 ms versus 90.12 ms
  in 0.9.0 (1.29×). The 1080p graphic
  was 4.16× faster and the detailed 4K photo was 1.05× faster. All 115 JPEGs
  matched the bytes from 0.9.0 and C libjpeg-turbo 3.2.0.
- The image adapter 0.3.0 takes `PixelFormat` and `Subsampling` from core
  0.10. **Breaking for the adapter:** callers passing those types directly
  should update their `libjpeg-turbo-rs` dependency to 0.10 as well.
- The C API crate 0.3.0 re-exports core 0.10 as `inner`. Rust callers using
  removed low-level functions through that module can use the safe kernels
  listed below. The C ABI is unchanged by this version bump.
- The decoder's IDCT writes are bounds-checked: the scan drivers (baseline,
  arithmetic, progressive, incremental, raw strips) and
  `ProgressiveDecoder::output` pass a plane slice instead of a raw pointer, and
  a block outside its plane is a `CorruptData` error rather than an
  out-of-bounds write. Only 8x8 ISLOW blocks still reach a raw-pointer
  (strided SIMD) kernel, through one crate-internal function that checks the
  destination length itself; every other size and DCT method runs the safe
  kernels. Decode speed is unchanged within measurement noise on every path
  and scale on Apple aarch64. On x86_64, 1/4-scale decodes are about 2%
  slower and grayscale and 8K 1-1.5% at the default profile (P4-275); on a
  Cortex-A53 the change shifted the Huffman loop's codegen by 4-5% until
  P4-282.
- 8-bit sequential Huffman decodes are faster on in-order ARM cores
  (P4-282): each block's Huffman decode now runs out of line with the bit
  cursor in registers, so its codegen no longer depends on the surrounding
  decode loop. On a Cortex-A53 with Rust 1.100, baseline `decode_raw` was
  then 5-8.5% faster than 0.8.0 (4.7-7.1% with LTO), where the unreleased
  tree before this change was 4-6% slower, and `decompress` 7-12% faster
  than that tree; baseline decodes on Apple M-series were 1.4-3.2% faster.
  The refill change below sets the current figures. On native x86_64
  (i5-10400) this change, the refill change and the strip reader's
  register cursor (P4-271) together leave grayscale and progressive within
  0.3% of the tree before them in a default-profile dependent build, and 8K
  and 1/4-scale baseline decodes 1.7-3.6% faster (P4-280); with thin LTO,
  grayscale is 1.0-1.1% slower, as much as the same-code `zune-jpeg`
  control moved. Progressive decodes on the A53 are
  unchanged (their gap there is P4-283).
- The bit reader's refill takes the bytes it needs with one 8-byte load
  when none of them is `0xFF` (P4-284), which keeps the Huffman loop's
  codegen the same across compilers: with Rust 1.99 the change above had
  left the A53 strip decode 4% slower than before it. Pinned on a
  Cortex-A53 with Rust 1.99 and 1.100, `decode_raw` is 4-7% faster than
  0.8.0 and the strips within 0.8% of their speed before the change above
  or faster; Apple M-series decodes gain another 2-4%.
- aarch64 4:2:0 RGB decodes use the NEON fancy upsample, which the row
  dispatch lacked, and the grayscale expansion to RGB, RGBA and RGB565
  walks whole pixels instead of matching the format per pixel (P4-285): on
  a Cortex-A53 grayscale `decompress_into` RGB is 19% faster and 4:2:0
  3-4% faster; on Apple M-series 20% and 4% (only RGB output was timed).

### Removed

- **Breaking for low-level callers:** the `pub unsafe fn` strided IDCT wrappers in the low-level
  `decode::idct_extended` (`idct_{3,5..7,9..16}x*_strided`) and
  `decode::idct_scaled` (`idct_{4x4,2x2,1x1}_strided`) modules. Those module
  paths are outside the supported API (`docs/STABILITY.md`); the safe
  fixed-size kernels next to them remain.

### Fixed

- `yuv::decompress_to_yuv_planes` / `decompress_to_yuv` panicked (divide by
  zero) on a three- or four-component frame whose SOF height is 0. They now
  return `CorruptData`, as libjpeg refuses such a frame (`JERR_EMPTY_IMAGE`).
  A grayscale one still returns an empty plane (P4-269).

## [0.9.0] - 2026-11-01

### Added

- **Lenient 12-bit and lossless decodes** (P4-254):
  `precision::decompress_12bit_lenient`, `raw_data_12::decompress_raw_12_lenient`
  and `precision::decompress_lossless_arbitrary_lenient` decode a stream whose
  entropy-coded data ends before the last MCU as djpeg does, and return the
  warnings with the image. Other corruption is still an error.
- **`Decoder::decode_raw_with_warnings`** returns `decode_raw`'s component
  planes together with the warnings `decode_image` reports for the same
  stream: the blocks a lenient decode concealed (`HuffmanError`, capped by
  `WarningsSuppressed`) and stray bytes between markers (`ExtraneousData`).
  `decode_raw` drops them, so a caller decoding planes leniently could not
  tell recovered output from clean output.
- **`TjHandle::scaling_factor`** returns the factor `set_scaling_factor`
  set; `TjHandle::decompress_to_yuv_planes` now applies it (P4-234, #667).
- **Supported root paths for module-only APIs** (P4-222): `libjpeg_turbo_rs::yuv`
  (`encode_yuv`, `compress_from_yuv`, `decompress_to_yuv`, `decode_yuv` and
  their `*_planes` forms), `StreamingDecoder`, `CompressParams` and
  `compress_with_params`. Import these from the root; the `api`, `common`,
  `decode`, `encode`, `simd` and `transform` module paths are outside the
  supported API and will be narrowed (`docs/PUBLIC_API_REVIEW.md`).

- **`precision::decompress_12bit_with_limits` and
  `decompress_16bit_with_limits`** decode under a caller's `DecodeLimits`
  (P4-199, #620). `max_scans` bounds the header walk; the width, height and
  pixel caps are checked against the SOF; `max_memory` is checked against the
  path's own planes and output before the first is allocated. Until now a
  Rust caller had no way to give a 12- or 16-bit decode a budget.
  `decompress_12bit` / `decompress_16bit` keep `DecodeLimits::default()`.
- **`docs/STABILITY.md` "Limits and how they are applied" / "What the memory
  budget covers"** document every limit and exactly which allocations the
  `max_memory` / `TJPARAM_MAXMEMORY` estimate counts on each decode path and
  which it does not; README "Resource limits" points there (#635).

- **`Decoder::icc_profile`, `exif_data`, `xmp_data` and `iptc_data`** read
  metadata from the parsed header without decoding pixels, returning the same
  bytes a decode reports (#637).
- **`SECURITY.md`, `docs/STABILITY.md`, `docs/RELEASE.md` and
  `docs/security/AFFECTED_VERSIONS.md`** (P4-217, #638): supported versions and
  private reporting, the SemVer/MSRV/feature/deprecation/error/thread policy
  and what counts as public API, the release procedure, and which published
  versions each known memory-safety or abort finding affects.
- **API compatibility gate before every crates.io publish** (P4-217):
  `release.yml`'s `semver-check` job runs `scripts/semver_check_release.sh`,
  which compares each crate with the previous release tag on `cargo rustdoc
  --locked` output and fails a version bump that does not allow the change.
- **Prebuilt native bundles on every tagged release** (P4-131, #462).
  `libjpeg-turbo-rs-capi-<version>-<target>.tar.gz` for
  `x86_64`/`aarch64-unknown-linux-gnu` and `x86_64`/`aarch64-apple-darwin`,
  each carrying the libraries with their SONAME chains, the five public
  headers, both `.pc` files and `JPEGConfig.cmake`, with a single `SHA256SUMS`
  manifest attached beside them. Replacing a system `libjpeg.so.8` no longer
  requires cloning the repository and installing a Rust toolchain. The bundle
  is `scripts/install_capi.sh`'s output archived unchanged — one staging path,
  which is what P4-124 needs before the downstream harnesses can test the tree
  you download; today they still stage the raw cargo cdylib. See
  [`docs/RELEASE_ARTIFACTS.md`](docs/RELEASE_ARTIFACTS.md) for verification and
  install steps, and for what is still missing: no first-party deb/rpm.
- **Every native bundle is attested** (P4-131, #462). The job that builds a
  bundle signs it through Sigstore with its own identity: SLSA build
  provenance from `actions/attest-build-provenance`, and a CycloneDX SBOM of
  the capi crate for the bundle's target — `<bundle>.cdx.json`, written by
  `scripts/package_capi_release.sh --sbom` and attached with its checksum —
  from `actions/attest`. `gh attestation verify <bundle> --repo
  developer0hye/libjpeg-turbo-rs` checks where a download came from, which a
  checksum beside the file never could; the Sigstore bundles are attached as
  `<bundle>.tar.gz.{provenance,sbom}.sigstore.json` for offline use, and
  `SHA256SUMS` now covers the SBOMs as well as the archives.
- **A Windows bundle** (P4-131, #462).
  `libjpeg-turbo-rs-capi-<version>-x86_64-pc-windows-msvc.tar.gz` ships
  upstream's Visual C++ layout: `bin/jpeg8.dll` and `bin/turbojpeg.dll` (one
  DLL under both names) with import libraries `lib/jpeg.lib` and
  `lib/turbojpeg.lib` regenerated from the DLL's export table so that they
  bind to the shipped names rather than to cargo's `libjpeg_turbo_rs_capi.dll`,
  plus the same headers, `.pc` files, CMake config and licence texts as the
  Unix bundles. It is staged by the same `scripts/install_capi.sh` (now run
  under Git for Windows' bash; `--soname jpeg62.dll` is the v6b opt-in there),
  checksummed and attested like the others, and the `install_layout` and
  `release_bundle` suites now run for real on the Windows CI leg instead of
  skipping. MSVC only — no MinGW bundle — and the DLL links the dynamic
  Visual C++ runtime, as upstream's does.

### Security

- **Heap overflow in `tj3DecompressToYUV8` / `tj3DecompressToYUVPlanes8`**
  (P4-234, #667; every published capi, 0.1.0-0.1.2). Both ignored the
  handle's scaling factor and wrote full-size planes into a buffer the caller
  had sized, as `turbojpeg.h` documents, for the scaled image — 6144 bytes
  into a 1536-byte buffer for a 64x64 4:2:0 frame at 1/2. The legacy
  `tjDecompressToYUV2` / `tjDecompressToYUVPlanes` shim recipe in
  `docs/ABI_COMPATIBILITY.md` reaches the same call. `tj3DecompressToYUVPlanes8`
  also honoured a stride shorter than its plane, running the last row past
  a buffer sized `stride * height`, and `tj3DecompressToYUV8` grew its packed
  planes infallibly from the caller's `align`, so an alignment of 2^30 aborted
  the process. Both now decode the planes of the *scaled* frame, writing
  exactly the `tj3YUVBufSize(TJSCALED(w), align, TJSCALED(h), subsamp)`
  bytes, byte-identical to stock 3.2.0 at all sixteen scaling factors.
  **Breaking (behaviour):** a stride shorter than its plane's width, or
  negative, is
  refused with "Invalid argument" as upstream refuses it, and padded planes
  past `INT_MAX` are refused with "Image or row alignment is too large", as
  upstream refuses them. The overruns are pinned in the C-boundary misuse
  harness (`yuv_overrun`), which the sanitizer workflow runs under ASan with
  every buffer flush against a guard page.

### Changed

- **Breaking (behaviour): non-standard `Encoder::sampling_factors` compose
  with every mode** (P4-236, #664).
  - Factors that map to no standard `Subsampling` (3x2, 1x4, a component 0
    that is not the largest, …) used to take a baseline-only encoder.
    `progressive`, `arithmetic`, `lossless`, restart intervals, optimized
    Huffman, the DCT method and custom or 16-bit quantisation tables were
    dropped, and `encode` returned an SOF0 stream.
  - These now code as requested, byte-identical to `cjpeg -sample`.
  - `lossless(true)` ignores the factors, as C does. A grayscale lossless
    encode with an explicit sampling request no longer has its SOF patched to
    that factor.
  - Factor sets C refuses (more than 10 blocks per MCU) return `CorruptData`.
  - Custom progressive scripts, smoothing, RGB-direct, four-factor CMYK,
    grayscale conversion and installed Huffman tables now compose too
    (P4-237, #673). The Rust-only `fancy_downsampling` prefilter remains refused.
    Smoothing follows C's full-size/h2v2-only kernel selection and context-row
    padding; single-component DC scans traverse their component's block grid.
    The 10-block MCU limit is checked per scan, allowing larger factors when
    the script uses only non-interleaved scans.
  - Stock 3.2.0 ARM NEON mis-selects input rows for h2v2 components with
    vertical factor > 1; Rust follows scalar C. This byte-parity exception is
    tracked separately as P4-241 (#679).

- **Breaking (behaviour): `Encoder::scan_script` is honoured on every
  progressive path, and refused where none can follow it** (P4-210, #636).
  The arithmetic-coded progressive encode (YCbCr, grayscale and RGB-direct)
  and the Huffman RGB-direct one used to write C's default script and return
  `Ok`; they now follow and validate the caller's script, byte-identical to
  stock `cjpeg -scans` with `-arithmetic` / `-rgb`, and an invalid one returns
  `JpegError::InvalidScanScript`. A script with `progressive(false)`, with
  `lossless(true)` returns `JpegError::Unsupported` instead of being ignored.
  Non-interleaved DC scans on the arithmetic path walk the component's own
  block grid, as the Huffman path does since P4-211.

- **Breaking (Rust API): a lenient decode's warning list is bounded, and
  `DecodeWarning` is `#[non_exhaustive]`** (P4-215, #641). A stream corrupt in
  every MCU used to return one `DecodeWarning::HuffmanError` (with its own
  heap string) per MCU — about 67 M for a 65500x65500 4:4:4 frame. A decode
  now records the first `MAX_DECODE_WARNINGS` (64, exported at the root) and
  follows them with one new `DecodeWarning::WarningsSuppressed { count }` for
  the rest, as C prints only the first warning and counts the others.
  `TruncatedData` and `UnsupportedRecovered` are never suppressed. Exhaustive
  `match`es on `DecodeWarning` need a wildcard arm. The list is also moved
  into the `Image` instead of cloned.

- **Zero-filled `u8` decode buffers are allocated with `alloc_zeroed` again**
  (P4-228, #659). P4-209 made the owned decode output and the decoder planes
  fallible, but by reserving and then filling them, which wrote every byte
  once more than 0.8.0's `vec![0u8; n]` did. Fresh decodes of large images
  were 2–5 % slower; on the Zen 3 reference runners they are back at 0.8.0's
  speed, and allocator refusal still returns `AllocationFailed`.

- **Breaking (Rust API): low-level modules and two exhaustively constructible
  structs changed since 0.8.0** — the evidence for the next root release being
  0.9.0 (`cargo-semver-checks` on `cargo rustdoc --locked` output,
  `docs/RELEASE.md`). Covered API: `JpegCoefficients` (re-exported at the root)
  gained the public field `saw_jfif_marker`, so a struct literal needs it.
  Outside the covered API (`docs/STABILITY.md#what-is-public-api`): about
  forty `simd::aarch64::*` / `simd::scalar::*` kernel entry points and
  `encode::huffman_encode::BitWriter` are no longer public, `SimdRoutines` and
  `EncoderSimdRoutines` lost or gained function-pointer fields, and
  `decode::marker::JpegMetadata` gained fields. Use the root-level `Decoder`,
  `Encoder` and `decompress*`/`compress*` APIs instead of these internals.

- **`libjpeg-turbo-rs-image`: the `image` adapter decodes lazily, honours
  `image::Limits`, and reports metadata** (P4-212, #637, under #635).
  `JpegDecoder::new` now parses headers only and `read_image` decodes into
  the caller's buffer; for 8-bit grayscale and YCbCr/RGB streams no second
  decoded image exists (measured at 2048x1536 4:2:0: construction 37 KB, read
  working set 4.7 MB against a 9.4 MB image — CMYK, 12-bit and lossless are
  still staged, P4-213). `set_limits` applies `max_image_width`,
  `max_image_height` and `max_alloc` before any pixel allocation.
  `exif_metadata`, `xmp_metadata`, `iptc_metadata` and `orientation` return
  what `image`'s built-in JPEG decoder returns for the same file. New:
  `JpegDecoder::from_vec` (no input copy), `set_lenient`, and
  `original_color_type()` (`Cmyk8` for four-component streams).
  **Breaking for the adapter (next version 0.2.0):** `new`/`from_vec` no
  longer validate entropy data, so a corrupt stream constructs and fails in
  `read_image`; `read_image` and `JpegEncoder::write_image` require buffers of
  exactly the image's size (both accepted longer ones); error categories moved
  from `Decoding` (`Encoding` for the encoder) to `Limits` (limits,
  allocation refusal), `Unsupported`, `Parameter` (buffer sizes) and
  `IoError`, and the format hint is now
  `ImageFormatHint::Exact(ImageFormat::Jpeg)`; asking `new_with_format` for
  `Grayscale` from a CMYK/YCCK stream is refused at construction.
- **Portable x86_64 builds reach the BMI2 Huffman tier and the FMA float
  FDCT by runtime detection** (P4-133, #464). The 2026-09-08 portable-vs-native
  A/B found only two wins a `target-cpu=native` build had over a stock
  `cargo build --release`: BMI2's `SHLX`-family shifts in the Huffman bit
  packer (1.3–2.9 % of a 1080p encode) and FMA in the `-dct float` FDCT
  (18–23 %, because `f32::mul_add` is a libm call on a baseline build). Both
  are now compiled as `target_feature` twins of the same bodies and selected
  with the crate's `cpu_has!` pattern — the FMA twin once per encode in
  `EncoderSimdRoutines::fdct_float_quantize`, the Huffman tier once per
  encode on the operation's `BitWriter` — so a packaged library gets them
  on the CPUs that have them. Output is unchanged: `mul_add` rounds once either way, and
  the three Huffman tiers are one body, both asserted by new tests.
  `EncoderSimdRoutines` gained a public `fdct_float_quantize` field; the type
  has a private field and cannot be constructed outside the crate, so this is
  additive. `HuffmanEncoder::encode_block_hoisted` is now `pub(crate)`: it
  gained the writer's `AcTier`, which is crate-private. It took raw hoisted
  `BitWriter` state that only the in-crate MCU loops can produce, so nothing
  downstream could call it, but it was nameable, so this is a removal from
  the public surface.
- **The C reference submodule is libjpeg-turbo 3.2.0** (P4-130, #461).
  `references/libjpeg-turbo` moved from 3.1.90 (3.2 beta1) to the 3.2.0 tag,
  so the classic-ABI trace oracle built from it and every `j*.c:NNN` citation
  in this repository now quote current upstream stable; the 207 citations the
  tag's diff moved were remapped with it, and `docs/oracle_versions.tsv`
  records the new row. One behaviour delta came with the sources: the classic
  memory destination now reports a failed buffer doubling as
  `JERR_OUT_OF_MEMORY` case 12 (3.2.0's number; it was 10) and a doubling that
  would overflow `size_t` as case 13, matching `jdatadst.c` in the tree the
  shim cites.
- **Transcode header markers follow the colorspace classification, not the
  source's Adobe byte** (P4-181, #581). `write_coefficients` and its
  progressive/arithmetic/optimized siblings, and therefore
  `transform_jpeg_with_options`, now classify the coefficient set the way
  libjpeg's `default_decompress_parms` does — from the JFIF/Adobe state at
  the *first* SOS — and emit the header `jpeg_set_colorspace` +
  `write_file_header` would: JFIF for grayscale/YCbCr, Adobe APP14 with
  transform 0 for RGB/CMYK and 2 for YCCK. A source Adobe transform byte is
  no longer re-emitted verbatim (a bogus 255 made stock `djpeg` warn on our
  output where `jpegtran`'s decoded cleanly), a JFIF+Adobe source no longer
  gets a second, synthesized Adobe segment under `MarkerCopyMode::All`, that
  mode now keeps non-JFIF APP0 segments (only a `JFIF\0` duplicate of the
  written header is dropped, as `jcopy_markers_execute` does), and saved
  markers — on the `Encoder` path too — are inserted after the writer's own
  JFIF/Adobe header rather than before an Adobe segment. The `Decoder`
  classifies from the same first-SOS state, so an Adobe marker that only
  appears between scans no longer changes the decoded colorspace. The capi's
  `jpeg_write_coefficients` no longer prepends its own Adobe APP14 on top of
  the writer's.

- **Breaking (C ABI, argument validation):** `tj3SaveImage8` now refuses a
  negative `pitch` instead of reading it as "tightly packed", and
  `tj3LoadImage8` now requires `align` to be a positive power of two instead
  of clamping it with `align.max(1)` (P4-139, #478). Both match upstream,
  which rejects the same values (`turbojpeg-mp.c:515-517` and `:321-325`);
  `pitch == 0` still means dense and `align == 1` still means no padding.
  A caller passing `-1` or `0` previously got a success return and a buffer
  whose row stride they could not have predicted.
- `tj3Compress12` / `tj3Compress16` now bound their source span in **bytes**
  rather than samples (P4-139, #478). `slice::from_raw_parts` requires
  `len * size_of::<T>() <= isize::MAX`, and the guards multiplied
  `pitch * height` over two-byte elements without the x2, so a geometry whose
  sample count fit `usize` while its byte span did not was accepted and built
  an out-of-contract slice. Such a call is now refused; no geometry that was
  accepted before and is representable is refused now.
- The public buffer-sizing helpers (`jpeg_buf_size`, `transform_buf_size`,
  `yuv_plane_size`, `yuv_buf_size`, `yuv_plane_width`/`_height`,
  `calc_jpeg_dimensions`, `calc_output_dimensions`) return **0** for geometry
  whose size is not representable, where they previously returned a wrapped
  product (P4-139, #478). Their signatures are infallible `usize`, so 0 is the refusal — the
  same answer the C entry points give, and one a caller cannot mistake for a
  usable capacity. Every size a caller could previously use is unchanged.
- `wasm32` with `+simd128` but **without** the Cargo `simd` feature now uses
  the scalar path, honoring the feature exactly as aarch64/x86_64 always did
  (P4-135 criterion 5, #474). Previously the hand-written SIMD kernels were
  selected on the target feature alone. The published wasm wrapper crate
  enables `simd` and is unaffected; a consumer depending on the core crate
  with `default-features = false` who wants the hand-written kernels must
  enable the `simd` feature (the scalar path still autovectorizes under
  `+simd128`).
- **Breaking (Rust API):** `TjHandle::new()` now initialises `TJPARAM_QUALITY`
  to `-1` and `TJPARAM_SUBSAMP` to `TJSAMP_UNKNOWN` (unset), exactly as
  upstream TurboJPEG does, and every lossy compress path — native and C ABI —
  refuses with upstream's "must be specified" error until the caller supplies
  them (P4-155, #539). Code that relied on the old silent 75 / 4:2:0 defaults
  must set both explicitly; a lossless compress consults neither. `tj3Get` on
  a fresh handle reports the unset values.
- **Breaking (Rust API):** `ScalingFactor`'s fields are private and its only
  constructor is the fallible `ScalingFactor::try_new(num, denom) ->
  Result<ScalingFactor>` (P4-139 criterion 4, #478). It accepts exactly the
  sixteen factors upstream's `tj3SetScalingFactor` accepts — the entries of
  the new `ScalingFactor::SUPPORTED` table, matched field by field, so `4/8`
  is refused although it equals `1/2` — and refuses everything else, zero
  denominators included, with `JpegError::Unsupported`. `block_size()` and
  `scale_dim()` therefore no longer panic on any value a caller can build: a
  `{ num: 1, denom: 0 }` used to reach an `assert!`, and `scale_dim` now
  reports 0 instead of wrapping when the scaled size does not fit `usize`.
  `ScalingFactor::new` is removed rather than deprecated — it could not be
  both infallible and correct. Migration:
  - `ScalingFactor::new(n, d)` / `ScalingFactor { num: n, denom: d }` →
    `ScalingFactor::try_new(n, d)?` (or an entry of `ScalingFactor::SUPPORTED`);
  - `sf.num` / `sf.denom` → `sf.num()` / `sf.denom()`;
  - a factor not in lowest terms (`4/8`, `2/8`, `16/8`) → the supported factor
    of equal value, found the way `tjdecomp -scale` finds it
    (`tjdecomp.c:233-241`): refuse a zero `num` or `denom` first — otherwise
    `0/0` matches every entry — then compare
    `u64::from(num) * u64::from(sf.denom()) == u64::from(sf.num()) * u64::from(denom)`
    over `ScalingFactor::SUPPORTED`. Such factors used to decode like their reduced form; anything else outside
    the table (`1/3`) used to produce an output size that disagreed with the
    IDCT block size and with C.

  `TjHandle::set_scaling_factor` now returns `try_new`'s
  `JpegError::Unsupported` instead of `JpegError::CorruptData`.
- **C ABI, error text:** `tj3SetScalingFactor` refuses every unsupported
  factor — non-positive values included — with upstream's message under
  this crate's `function:` prefix, `tj3SetScalingFactor: Unsupported scaling
  factor` (upstream prints `tj3SetScalingFactor(): …`) (P4-139, #478). It used to
  report `... corrupt data: unsupported scaling factor N/D`, or a
  `non-positive ratio` message upstream has no equivalent of. The accepted set
  is unchanged and is now checked against real TurboJPEG
  (`capi_scaling_factor`).
- `calc_output_dimensions(width, height, scale_num, scale_denom)` follows
  `jpeg_core_output_dimensions` (`jdmaster.c`): it picks the smallest IDCT
  block size `N` with `scale_num * 8 <= scale_denom * N` (16 if none) and
  returns `ceil(dim * N / 8)` (P4-139, #478). It used to panic on
  `scale_denom == 0` and to apply an unsupported ratio literally — `1/3` of
  320 gave 107 where `djpeg -scale 1/3` gives 120. Every one of the sixteen
  supported factors gives the same answer as before.

### Added
- `Decoder::output_width()`, the horizontal twin of the existing
  `output_height()`: the column count a decode will actually emit, and the
  space `set_crop`'s coordinates live in (P4-139, #478).
- A pinned Ubuntu 24.04/OpenCV 4.6 replacement harness that proves OpenCV's
  JPEG compression/decompression symbols bind to the Rust `libjpeg.so.8` and
  runs system/Rust bidirectional cross-decodes.

### Fixed
- **Progressive scans keep their AC table selector** (#696): an AC scan whose
  band ended below coefficient 63 declared `Ta = 0` whatever table coded it.
  A custom `scan_script` that splits chroma bands, and a default progressive
  transcode of a YCCK frame, produced streams this crate rejected and djpeg
  decoded with damaged chroma. Arithmetic streams decoded correctly but
  differed from cjpeg in that byte. Files written before this fix stay damaged.
- **12-bit decode matches libjpeg at the image edge and in colour**
  (`precision::decompress_12bit` and everything built on it: `TjHandle` and
  `tj3Decompress12`, `jpeg12_read_scanlines`, `Decoder` on a 12-bit frame).
  - The last chroma column or row of a subsampled frame whose width or height
    is even but not a whole number of MCUs was blended with MCU padding
    (P4-263, #693); 4:2:0 frames four pixels wide or narrower and 4:2:2
    frames three or four pixels wide were filtered where libjpeg replicates.
  - The source colour space is classified as libjpeg does (P4-264, #694): an
    RGB-coded frame (`cjpeg -rgb`) is returned unconverted, where it used to
    be colour-converted a second time, and a YCCK frame is converted to CMYK,
    where it used to come back as YCCK.
  - **Behaviour:** `Decoder` / `decompress`, and so the `image` adapter,
    refuse a 12-bit frame of other than one or three components with
    `Unsupported`; a CMYK or YCCK frame
    used to come back as `Ok` with its pixels misread as RGB. Its samples are
    available through `precision::decompress_12bit`.
- `JpegCoefficients::quant_tables` and `EncoderConfig::quant_tables` were
  documented as zigzag order; they have always been in natural (row-major)
  order. Only the documentation changed.
- **Breaking (behaviour): a short entropy-coded segment is refused, or decoded
  as djpeg decodes it** (P4-254). When the data ended before the last MCU —
  the stream stopped, or an EOI came early — the sequential Huffman decoders
  read the missing bits as zeros.
  - Strict decoding returned `Ok` with wrong samples (`Decoder`,
    `decompress_12bit`, `decompress_raw_12`, `decompress_16bit`,
    `decompress_lossless_arbitrary`, `read_coefficients`); only the 8-bit
    fast path refused a stream with no EOI. It now returns
    `JpegError::UnexpectedEof`.
  - The entry points with no lenient form follow: `read_coefficients` and the
    transforms on it, `TjHandle::decompress*` (so `tj3Decompress*`), and the
    classic C ABI's `jpeg_start_decompress` (`JERR_INPUT_EOF`). Stock decodes
    these with a warning instead (P4-258).
  - Lenient decoding gave no warning when an EOI followed the cut, and left
    zero samples where djpeg greys. It now reports
    `DecodeWarning::TruncatedData` once and leaves the rest of the segment
    mid-grey, byte-identical to djpeg; a restart marker resumes decoding.
  - Complete streams decode `Ok` with no warning, with or without an EOI. The
    old fast path could refuse one with no EOI whose last MCUs fit in its
    final bytes.
  - The fractional-chroma-sampling refusal (P4-36) now runs before entropy
    decoding, as C's does, so it still wins over a short segment.
- **Breaking (behaviour): a short segment in a progressive scan is refused,
  or decoded as djpeg decodes it** (P4-255). P4-254's check now covers the
  progressive Huffman decoders: `Decoder` (`decode_image` and `decode_raw`),
  `ProgressiveDecoder` and `read_coefficients`. A progressive stream cut short
  with an EOI after the cut used to decode `Ok` with no warning.
  - Strict decoding returns `JpegError::UnexpectedEof`. `ProgressiveDecoder`
    and `read_coefficients` are strict.
  - Lenient decoding reports `DecodeWarning::TruncatedData` once and leaves
    the rest of the segment as the earlier scans left it, up to the next
    restart marker. With block smoothing on, as djpeg decodes, the output is
    byte-identical to djpeg's: smoothing uses the coefficient bits from
    before the final scan for the rows that scan never reached
    (`last_good_iMCU_row`).
- **`ProgressiveDecoder` misplaced blocks in subsampled images with partial
  MCUs** (P4-259). Its non-interleaved scans walked the MCU-padded block grid
  rather than the component's own blocks, so a 227×149 4:2:0 progressive
  image decoded with 89% of its samples wrong. It now matches `Decoder` and
  djpeg.
- **YCbCr output** (`Decoder::set_output_colorspace(ColorSpace::YCbCr)`, also
  `ScanlineDecoder`) of an 8-bit DCT frame is now libjpeg's `JCS_YCbCr` output
  byte for byte, crops included: each component goes through the same
  upsampler as RGB output, then the planes are interleaved unchanged (P4-244,
  #683). It used to replicate chroma (4:2:2, 4:2:0 and 4:4:0 differed on most
  chroma samples), panicked when chroma out-samples luma or Cr is sampled more
  coarsely than Cb, returned wrong Cr for other Cb ≠ Cr layouts, and returned
  RGB and CMYK/YCCK sources unconverted. Those sources are now refused with
  `Unsupported`, as libjpeg refuses them (`JERR_CONVERSION_NOTIMPL`). The
  output keeps the 3-byte `PixelFormat::Rgb` label; its samples are Y, Cb,
  Cr. A `max_memory` budget now counts the upsampled chroma planes. 12-bit and
  lossless frames still ignore the request (P4-246). The low-level
  `decode::toggles::decode_with_colorspace_override` keeps its replicating
  behaviour but returns `Unsupported` instead of panicking, and now also
  refuses layouts whose luma is not a whole multiple of chroma.
- The marker reader skips bytes that are not 0xFF before a marker, as
  `next_marker` (`jdmarker.c`) does with its `JWRN_EXTRANEOUS_DATA` warning.
  A JPEG with stray bytes between two segments decoded with `djpeg` and failed
  here with `InvalidMarker` or `UnexpectedEof`; it now decodes pixel-identical
  to `djpeg` (`tests/marker_stray_bytes.rs`). Recovery reports an aggregate
  `DecodeWarning::ExtraneousData`; STOPONWARNING rejects it on native decode,
  raw decode, and TurboJPEG header/full-image paths. **Source compatibility:**
  exhaustive matches on `DecodeWarning` need an `ExtraneousData` arm; callers
  constructing low-level `JpegMetadata` literals must initialize `extraneous_bytes`.
- `precision::decompress_12bit` and `raw_data_12::decompress_raw_12` counted
  MCUs in a `u16` (P4-251). A frame of more than 65,535 MCUs (2048×2048
  12-bit greyscale) panicked with an overflow in debug builds; release builds
  wrapped the count and misplaced restarts whose interval does not divide
  65,536, decoding wrong samples with `Ok`. Both counters are now `u32`.
- The crate-private AVX2 merged H2V2 colour-conversion wrapper now checks
  both rows of each pair (it checked only the first) and falls back to the
  scalar path otherwise (P4-191). Its only caller passes valid rows, it was
  never public API, and the gap never shipped: published 0.8.0 exposed the
  unchecked kernel more broadly, which the P4-135 row of
  `docs/security/AFFECTED_VERSIONS.md` already covers.
- **Breaking (behaviour): lossless restart intervals follow T.81 and
  libjpeg** (P4-247 part 1, P4-121).
  `precision::decompress_lossless_arbitrary` and `precision::decompress_16bit`
  ignored them: they neither consumed the RSTn markers nor restarted
  prediction, so a stream with restarts (`cjpeg -lossless 1 -restart 1`)
  decoded wrong samples with `Ok`, or failed with an invalid Huffman code.
  T.81 H.1.1 requires a lossless interval to be a whole number of MCU rows.
  These decoders and `Decoder` now refuse any other with libjpeg's
  `JERR_BAD_RESTART` text (`Decoder` returned `Ok` with wrong samples), and
  the lossless encoder now returns that error instead of writing a stream
  `djpeg` refuses, as `cjpeg` does. `tj3Compress8` at lossless precisions
  2–7 passed `TJPARAM_RESTARTROWS` on as an MCU count; it now converts rows
  to MCUs as `jcmaster.c` does.

- **Breaking (behaviour): every TurboJPEG decompress publishes what
  `setDecompParameters` publishes** (P4-199 #620, P4-200 #621, P4-203 #625).
  `TjHandle::decompress` / `tj3Decompress8` published eight parameters and the
  12/16-bit entry points three; all of them, and `decompress_header` /
  `tj3DecompressHeader`, now publish the thirteen upstream writes
  (`turbojpeg.c:514-536`) with the frame's values (the YUV decompressors
  followed under P4-225, below), cross-validated against
  stock TurboJPEG 3.2.0 (`crates/libjpeg-turbo-rs-capi/tests/capi_decomp_parameters.rs`).
  Callers see: `TJPARAM_PROGRESSIVE`, `ARITHMETIC`, `LOSSLESS`, `LOSSLESSPSV`
  and `LOSSLESSPT` set from the stream — `LOSSLESSPT` is the first scan's
  `Al`, 1 for a default progressive script — so a compress that follows on the
  same handle inherits them, as upstream's does; `JPEGWIDTH` / `JPEGHEIGHT`
  are the SOF's, not the scaled or cropped output's; `PRECISION` is the SOF's
  (12 for a 12-bit frame decoded to 8 bits, so routing on it picks
  `tj3Decompress12`); `SUBSAMP` follows upstream's `getSubsamp`; an
  unclassifiable colour space publishes `TJCS_DEFAULT` (-1) instead of YCbCr;
  a fresh handle reports `JPEGWIDTH` = `JPEGHEIGHT` = -1 instead of 0. The
  parameters and the ICC profile are published right after the header parse,
  so a decode refused afterwards — by `TJPARAM_MAXPIXELS`, a crop, or corrupt
  data — has published them, as upstream's has. `tj3Decompress8` no longer
  overwrites the published `TJPARAM_COLORSPACE` with the caller's previous
  value.
- **Breaking (behaviour): `tj3Decompress12` / `tj3Decompress16` honour the
  handle's limits** (P4-199, #620). `TJPARAM_MAXPIXELS`, `TJPARAM_MAXMEMORY`
  and `TJPARAM_SCANLIMIT` did not reach `TjHandle::decompress_12bit` /
  `decompress_16bit`, which decoded under `DecodeLimits::default()`; a 16-bit
  lossless SOF of 65500 x 32000 was a 4 GB allocation any sane
  `TJPARAM_MAXPIXELS` was meant to exclude. Both now refuse with
  `JpegError::LimitExceeded`, as upstream's shared decompress body does.
- **Breaking (behaviour): `tj3DecompressHeader` reads only the header**
  (P4-142). `TjHandle::decompress_header` decoded the whole image and threw it
  away. It now parses markers up to the first SOS and no further, like
  `jpeg_read_header`: it succeeds on a stream whose entropy data is corrupt
  or whose later scans are missing, reads a 16-bit lossless header (which the
  8-bit decode it used to run refused), applies neither `TJPARAM_MAXPIXELS`
  nor `TJPARAM_SCANLIMIT` (upstream's applies neither; the decompress that
  follows does), and refuses — publishing nothing — a frame libjpeg refuses
  inside `jpeg_read_header` (a dimension above 65,500, a lossy precision
  other than 8 or 12), and, after publishing, one whose colour space
  TurboJPEG cannot name, as upstream's does. Every decompress entry point
  reads the header the same way first, so a stream over `TJPARAM_SCANLIMIT`
  is now refused after publishing, as upstream's is.
- **Breaking (behaviour): `tj3Decompress8` refuses a frame above 8 bits and a
  two-component frame** (P4-226, #653). `TjHandle::decompress` /
  `tj3Decompress8` downscaled a 12-bit frame and returned 0 where stock
  TurboJPEG returns -1 ("Unsupported JPEG data precision 12"); it now refuses
  every frame above 8 bits, lossy or lossless, after publishing, so a caller
  reading `TJPARAM_PRECISION` routes to `tj3Decompress12` / `16`. A
  two-component frame (libjpeg's `JCS_UNKNOWN`) now publishes `TJCS_DEFAULT`
  as the P4-199 entry above said it did — it published YCbCr — so
  `tj3DecompressHeader` refuses it ("Could not determine colorspace of JPEG
  image") and every pixel decompress refuses it with "Unsupported color
  conversion request", as stock 3.2.0 does. `Decoder` and `decompress()`
  still downscale a 12-bit frame; only the TurboJPEG-shaped entry point
  changed.
- **Breaking (behaviour): `tj3DecompressToYUV8` / `tj3DecompressToYUVPlanes8`
  publish the thirteen parameters and honour the handle's limits** (P4-225,
  #652). They published nothing, so `tj3Get` after a YUV decompress returned
  whatever the previous call left, and they decoded under the default limits,
  ignoring `TJPARAM_SCANLIMIT` and `TJPARAM_MAXMEMORY`. Both now publish what
  `setDecompParameters` writes (and the ICC profile) right after the header
  read, then apply `TJPARAM_MAXPIXELS` ("Image is too large"), then decode
  under `TJPARAM_SCANLIMIT` and `TJPARAM_MAXMEMORY`, cross-validated against
  stock 3.2.0. A frame stock's YUV path cannot describe is refused with
  stock's message: an unknown subsampling ("Could not determine subsampling
  level of JPEG image"), a lossless frame ("Requested features are
  incompatible"). `tj3DecompressToYUVPlanes8` now refuses a NULL
  `dstPlanes[0]` at entry, before the header read, as upstream does. New
  Rust API: `TjHandle::decompress_header_info` and
  `TjHandle::decompress_to_yuv_planes`, which also applies
  `TJPARAM_FASTDCT` (byte-exact against stock) and
  `TJPARAM_STOPONWARNING`, which refuses a frame of more than
  three components where the handle-free `yuv::decompress_to_yuv_planes`
  returns four planes.
- **Breaking (behaviour): `tj3Transform` applies the handle's limits and
  output parameters** (P4-227, #655). It read none of them. It now refuses a
  source over `TJPARAM_MAXPIXELS` ("tj3Transform(): Image is too large"),
  over `TJPARAM_MAXMEMORY` ("Memory limit exceeded": the source's
  coefficient arrays plus each transform's workspace, as stock counts them)
  or with more scans than `TJPARAM_SCANLIMIT` ("Progressive JPEG image has
  more than N scans") — the memory estimate also counts the markers
  upstream saves for copying — and its output takes the handle's
  `TJPARAM_PROGRESSIVE`, `TJPARAM_ARITHMETIC`, `TJPARAM_OPTIMIZE`,
  `TJPARAM_RESTARTBLOCKS` and `TJPARAM_RESTARTROWS`, so a decompress that
  published `PROGRESSIVE` = 1 on the same handle now makes the transform's
  output progressive, as upstream's does. Byte-exact against stock 3.2.0.
  Every transform's arguments are now validated before any output is
  produced. `TransformOptions::perfect` follows
  `jtransform_perfect_transform`: a 90- or 270-degree rotation needs only the
  edge it moves to be whole iMCUs, and a grayscale output of a YCbCr source
  uses an 8x8 iMCU; a one-component source whose SOF declares 2x2 (or any)
  sampling is transformed and written as 1x1, as jpegtran does — it used to
  keep the SOF's iMCU, so a non-perfect flip left a ragged block column
  unmirrored and the output differed from jpegtran's; `-trim` on a grayscale
  output of a YCbCr source uses the one-block iMCU too (it trimmed a 72-wide
  4:2:0 frame to 64 where jpegtran keeps 72), so `-perfect` transforms jpegtran accepts are no longer
  refused. `transform_jpeg_with_options` with `restart_interval` 0 no longer
  copies the source's DRI into the output — its own documentation said 0
  disables restart markers, and `jpegtran` (without `-restart`) and
  `tj3Transform` both drop it, because `jpeg_copy_critical_parameters` does not
  copy `restart_interval`. A crop region upstream refuses is reported as
  "Invalid crop request" before any limit, and a crop whose `x` / `y` is not
  a multiple of the destination iMCU is refused with upstream's "To crop this
  JPEG image, x must be a multiple of …" — it used to be aligned down
  silently. `TJPARAM_RESTARTBLOCKS` and `TJPARAM_RESTARTROWS` now clear each
  other when set nonzero and refuse values outside 0-65535, as upstream's
  `tj3Set` does, so `tj3Get` and every compress or transform see the
  interval set last.
- **Breaking (behaviour): crop regions follow jpegtran's rules** (P4-240,
  #675). `TransformOptions::crop` with a `width` or `height` of 0 now runs to
  the edge of the transformed image, as jpegtran's omitted `W` / `H` does; it
  used to produce an empty or remainder-wide image. A region jpegtran refuses
  — an origin outside the transformed image, or a region running past it —
  is now `JpegError::InvalidCropRegion("Invalid crop request")` instead of
  being clamped to the image; crop *expansion* (legal in jpegtran 3.2 for an
  untransformed image) is still clamped, or refused with
  `JpegError::Unsupported` when its origin lies outside the image (P4-173).
  `tj3Transform` accepts a
  zero `r.w` / `r.h` as "to the edge" (it returned -1), and
  `tj3TransformBufSize` sizes that region as upstream does (it sized the
  whole frame) and, like upstream's `getTransformedSpecs`, returns 0 with
  upstream's message for a region it refuses. Byte-exact against `jpegtran -crop` and stock `tj3Transform`.
- An allocator refusal during a decode is reported as
  `JpegError::AllocationFailed` instead of aborting the process (P4-209,
  #632). `decompress` / `Decoder::decode_image` allocated their destination
  with `vec![0u8; size]`, sized by the SOF, so a large or hostile file on a
  memory-constrained host ended in an uncatchable `SIGABRT`. That buffer and
  every other full-plane or destination allocation under `src/decode/` —
  component planes, the merged-upsample, 12-bit, lossless, CMYK/YCCK and
  colourspace-override outputs, full-plane chroma upsampling, crop copies and
  the block-smoothing DC snapshot — now go through the crate's fallible
  allocator helpers. A successful decode is byte-identical. A 12-bit source
  still decodes its samples through `api::precision`, which this change does
  not cover. `tests/decode_alloc_gate.rs` with
  `docs/decode_alloc_inventory.tsv` fails CI when a new infallible allocation
  under `src/decode/` is not classified as bounded by something other than the
  input.

- **Breaking (behaviour): a cropping region past the scaled output decoded to a
  degenerate image** (P4-197, #618). A region that used to decode (to zero or
  clamped columns) now returns `JpegError::InvalidCropRegion`. `Decoder::set_crop_region(10, 1, 16, 2)` on an 8x8 image
  tripped a `debug_assert!` in debug builds and in release returned `Ok` with
  zero columns and the requested crop height silently dropped; any region
  ending past the right or bottom edge was clamped. `Decoder::decode_image`,
  `decode_image_into` and `output_buffer_size` now refuse a region with
  `x + width` past `output_width()` or `y + height` past `output_height()`,
  as `djpeg -crop` does, with the new
  `JpegError::InvalidCropRegion { reason }` carrying upstream's message. The
  left boundary still aligns down to the iMCU boundary, as
  `jpeg_crop_scanline` does; a zero width is now refused as it refuses it
  (it used to widen into the columns left of `x`), while a zero height stays
  accepted; `decompress_cropped` still clamps, as documented.
- **Breaking (behaviour): `TjHandle` and `tj3SetCroppingRegion` follow
  TurboJPEG's cropping rules** (P4-197, #618). C callers see three return-code
  changes: setting a region before a header is read now fails (-1), `w`/`h` = 0
  now means "to the edge" (0, was -1), and `tj3Decompress12` with a stored
  region now fails instead of ignoring it. `TjHandle::decompress` refuses a left boundary not divisible
  by the scaled iMCU width (it was aligned down) and a region past the scaled
  image (it was clamped), and a `width`/`height` of 0 now means "to the edge"
  instead of an empty crop, and the subsampling a crop is checked against is
  classified exactly as upstream's `getSubsamp` does. The new
  `TjHandle::resolve_cropping_region` runs
  upstream's set-time checks against the last header read; the C ABI's
  `tj3SetCroppingRegion` uses it, so it now refuses before a header has been
  read, for a lossless frame, off the iMCU grid and past the scaled image —
  each with stock TurboJPEG's `tj3GetErrorStr` text — and accepts the zero
  width/height it used to refuse. `TjHandle::decompress` also refuses a
  decode that would not match the region — upstream's "Unexplained mismatch"
  errors — where it used to return a wider image than a C caller's buffer;
  `decompress_12bit` / `decompress_16bit`, which cannot crop yet (P4-219),
  refuse a stored region instead of ignoring it. `TjHandle::decompress_header`
  ignores the cropping region, as `tj3DecompressHeader` does.
- **Security — a custom scan script could write past the stack from safe
  Rust on x86_64** (P4-192, #610). `Encoder::scan_script` stored the script
  verbatim; an AC band with `se > 63` reached an unchecked SSE2 kernel that
  wrote past two `[u16; 64]` stack arrays and the encode returned `Ok` (other
  architectures panicked instead). Scripts are now checked before any
  encoding work by the rules C's `validate_script` applies to a progressive
  script, and a refused script returns the new
  `JpegError::InvalidScanScript { entry, reason }` on every architecture.
  Affects 0.4.0 through 0.8.0 on x86_64 with the default `simd` feature
  (the SSE2 kernel first shipped in 0.4.0).
- **Custom scan scripts with single-component DC scans encoded blocks in the
  wrong order** (P4-211). A non-interleaved DC scan walked the frame's MCU grid
  instead of the component's own block grid, and every DC scan wrote both DC
  table slots even when one was unused. Output from such a script now matches
  `cjpeg -scans` byte for byte; the built-in scripts are unaffected.
- **Packaging:** `libjpeg-turbo-rs-capi` and `libjpeg-turbo-rs-image` now
  ship their licence files and IJG attribution; the root crate no longer ships
  repository tooling or the reference submodule's READMEs (P4-217).
- `Encoder::encode` validates the caller's pixel buffer against
  `width x height x bytes_per_pixel` **before** it rearranges it (P4-139,
  #478). `bottom_up`, `fancy_downsampling` and `grayscale_from_color` each
  walk every row of the input, and they ran ahead of the per-mode size check —
  so a short buffer panicked with a slice-range error where the encoder's own
  `BufferTooSmall` was the documented answer. The check lives inside those
  three steps rather than at the top of `encode`, so an encode that rearranges
  nothing never reaches it and every error it used to report still comes first:
  a zero or over-65535 dimension reports `CorruptData`, an out-of-range
  `lossless_predictor` or an unsupported `smoothing_factor` combination reports
  `Unsupported`. On the three rearranging paths a short buffer now reports
  `BufferTooSmall` instead of one of those, because there it previously
  reported nothing — the step panicked.
- The YUV conversion entry points refuse a source geometry whose pixel span is
  not representable (P4-139, #478). `validate_pixel_buffer` sized
  `width x height x bytes_per_pixel` unchecked and used it as the sole bound on
  the caller's buffer, so a wrapped expectation compared *below* the caller's
  length: at `(usize::MAX / 4 + 1)` by `4` it wraps to exactly 0 and an empty
  buffer passed the check that exists to reject it. The packed-plane totals in
  `decode_yuv` and `compress_from_yuv` are summed with checked addition for the
  same reason.
- `yuv_plane_width` / `yuv_plane_height` compute a chroma plane as
  `padded / factor` instead of `padded * 8 / (factor * 8)` (P4-139, #478). The
  `* 8` was an algebraic no-op whose only effect was that it could wrap, and
  wrap downward: at 4:2:0 a width of `2^62 + 2` reported a chroma width of 1
  instead of `2^60 + 1`.
- `StreamingDecoder::crop_scanline` measures its bounds and its iMCU alignment
  in **output** (post-scale) space, which is what the crop it sets consumes
  (P4-139, #478). It used the unscaled `header.width` and a hard-coded block
  size of 8; at 1/1 the two agree, but an upscaled decode aligned the crop to
  the wrong grid and compared the origin against the wrong edge.
- `StreamingDecoder::crop_scanline` refuses a crop origin past the right edge
  and an `xoffset + width` that is not representable, instead of computing
  `image_width - aligned_xoffset` on values it had not checked (P4-139, #478).
  Both wrapped in release; in debug they panicked. A window that merely *ends*
  past the right edge is still clamped to the image, unchanged.
- `ScanlineDecoder`'s horizontal crop performs its `x + width <= image_width`
  bounds check with checked addition (P4-139, #478). The unchecked sum wrapped,
  and a wrapped sum compares *below* the image width — so a crop origin near
  the top of the address space passed the guard that exists to reject it and
  was then turned into an out-of-bounds row offset.
- `compress_raw` and `compress_raw_12` refuse plane dimensions whose product is
  not representable (P4-139, #478). Nothing caps caller-supplied plane
  geometry, and the size check multiplied the two unchecked:
  `(usize::MAX / 4 + 1) x 4` wraps to exactly 0, so an **empty** plane passed
  the buffer check. A short-but-representable plane still reports
  `BufferTooSmall` with the same numbers.
- The TurboJPEG YUV entry points now size **one** plane for `TJSAMP_GRAY`,
  matching `tj3YUVBufSize` and stock (P4-165). They sized three, because
  `TJSAMP_GRAY` was mapped onto the 4:4:4 geometry — right for the luma plane's
  dimensions, wrong for the plane count. A caller who allocated the documented
  `tj3YUVBufSize(w, align, h, TJSAMP_GRAY)` bytes therefore had that buffer
  overrun: `tj3EncodeYUV8` **wrote** a three-plane packed length into it, while
  `tj3CompressFromYUV8` and `tj3DecodeYUV8` **read** roughly three times its
  length; the `…Planes8` spellings of all three walked slots 1 and 2 of a plane
  array upstream lets the caller size at one element. `tj3CompressFromYUV*8`
  also emitted a three-component JPEG for a grayscale request, with the chroma
  invented from whatever followed the caller's buffer. The decompress
  direction (`tj3DecompressToYUV*8`) was already correct and is now pinned.
  Cross-validated line for line against real TurboJPEG over five geometries
  including odd dimensions and `align > 1`.
- Classic source-manager setup and stdio semantics now match stock libjpeg
  (P4-109, #469), trace-compared verbatim: `jpeg_mem_src` refuses NULL/empty
  input with `JERR_INPUT_EMPTY` and a manager it did not install with
  `JERR_BUFFER_SIZE` (including stdio↔mem cross-installs); `jpeg_stdio_src`
  reads through the caller's `FILE *` with chunked C-ABI `fread` instead of
  slurping a duplicated fd, so pre-positioned streams (fseek or fgetc),
  post-decode resting position with trailing bytes (djpeg-style concatenated
  streams), empty-file `JERR_INPUT_EMPTY`, the `JWRN_JPEG_EOF`-then-fake-EOI
  dry-read path, and handle reuse across back-to-back JPEGs all behave as
  stock's `jdatasrc.c` reader. The reader is platform-neutral C-ABI `fread`
  (the old implementation's Unix-only fd handling is gone); the stock-trace
  comparison itself runs on Unix, where a stock install is provisioned.
- `jpeg_resync_to_restart` now survives suspension exactly as stock
  (P4-97, #469): a genuinely suspending source manager is cross-validated
  against stock over the whole decision table, and the extraneous-byte count
  behind `JWRN_EXTRANEOUS_DATA` lives in per-decompressor state (upstream's
  `cinfo->marker->discarded_bytes`), so a scan split by suspension reports
  the full discarded span instead of only the bytes after the last refill.
- The classic decompressor's state machine and finish lifecycle now match
  stock libjpeg (P4-104/P4-106, #468), trace-compared verbatim: a direct
  `jpeg_read_header` lands on `DSTATE_READY`; `jpeg_finish_decompress`
  raises `JERR_TOO_LITTLE_DATA` on unread rows and `JERR_BAD_STATE` from a
  non-started state or on a second finish, calls the source manager's
  `term_source` exactly once, and resets to `DSTATE_START`; and
  `jpeg_input_complete` answers from an EOI flag with upstream's
  `eoi_reached` semantics — FALSE after a bare header parse or single-scan
  startup, TRUE after a multi-scan startup, a tables-only parse, a
  full-height `jpeg_skip_scanlines`, `jpeg_read_coefficients`,
  `jpeg_finish_output`, or a successful finish, surviving finish/abort and
  cleared at the next datastream's parse. `jpeg_read_header` now refuses
  out-of-order calls (`JERR_BAD_STATE`, upstream's entry guard), and
  `jpeg_start_output`/`jpeg_finish_output` refuse non-buffered states.
  Pre-start `jpeg_consume_input` polls report `JPEG_REACHED_SOS`
  indefinitely as upstream does; a bare pre-start drain loop no longer
  terminates (the documented buffered idiom — start decompression first —
  does). One recorded divergence: on multi-scan buffered-image streams the
  eager decode reports input-complete after the first output pass where
  stock walks the passes. `jpeg_finish_compress`'s missing-rows/bad-state
  contract is differentially proven against stock in the same trace.
- Nine SIMD wrapper functions whose safety contracts were comment-only now
  enforce them in code (P4-135, #474): `avx2_idct_islow`, `sse2_idct_islow`
  and the AVX2 FDCT+quantize composite check the CPU feature themselves and
  fall back to the scalar reference instead of assuming "verified at
  dispatch time"; the four `wasm_*_to_ycbcr_row` encode wrappers and
  `neon_fancy_h2v2_row` validate slice lengths (`checked_mul`) instead of
  documenting "Caller guarantees…"; and `wasm_fancy_upsample_h2v1` asserts
  its bounds explicitly. A new unguarded parity test asserts that whichever
  arm the executing host takes equals scalar, and the CPUID-masked no-AVX2
  CI leg now runs the lib suite (`--lib`) so the fallback arms execute on a
  CPU that genuinely lacks AVX2, not only the SIMD arms on one that has it.
- Baseline `wasm32` builds (no `+simd128`) no longer emit SIMD128
  instructions (P4-135 criterion 5 / P4-143, #474). Previously the wasm
  backend compiled unconditionally and 13 pipeline call sites dispatched
  to it regardless of the target feature, so a baseline module
  carried 889 SIMD instructions and was rejected at validation by engines
  without WebAssembly SIMD ("SIMD support is not enabled") — the scalar
  fallback documented in the wasm crate's README never ran. Now the arch
  backend modules are gated on the Cargo `simd` feature — wasm32
  additionally on the `simd128` target feature — every call site states the
  same predicate, and a new CI leg builds both wasm targets without the
  repo's forced `+simd128` (denying warnings), covering the configuration
  downstream consumers actually get. Consumers building baseline `wasm32`
  from crates.io are affected; in-repo builds always forced `+simd128` and
  are not.
- The classic decode sequence (`jpeg_read_header` → `jpeg_start_decompress` →
  `jpeg_read_scanlines`) now honors `cinfo->mem->max_memory_to_use` exactly as
  upstream does (P4-14, #467): the budget applies to multi-scan streams
  (progressive or non-interleaved sequential) and buffered-image mode, weighs
  only the whole-image coefficient-array bytes, and refuses at
  `jpeg_start_decompress` with `JERR_NO_BACKING_STORE` (51). Baseline
  single-scan decodes outside buffered-image mode remain unbounded, matching
  stock, and budgets above the coefficient bytes accept even where a
  whole-pipeline estimate would not (`djpeg -maxmemory` parity,
  cross-validated against stock libjpeg-turbo).
- `jpeg_has_multiple_scans()` now reports upstream's definition —
  `(comps_in_scan < num_components) || progressive_mode` — so non-interleaved
  *sequential* streams (the `cjpeg -scans` shape) return TRUE; it previously
  mirrored `progressive_mode` alone.
- `jpeg_mem_dest`'s allocation-failure paths (initial buffer and mid-encode
  growth) are now provably reachable and raise upstream's
  `JERR_OUT_OF_MEMORY` case 10 (P4-120, #467), exercised by a test-only
  fault-injection hook in the shim's allocation funnel.
- The P4-13 progressive-suspension C oracle now discovers `cjpeg`/`djpeg` on
  `PATH`, fails closed on tool/compile errors in CI, and runs as an explicit
  provisioned Linux CI gate instead of reporting a soft-skipped pass.
- Classic C-ABI documentation now distinguishes selected OpenCV/stock-tool
  evidence from general drop-in readiness and tracks the newly audited
  ABI/ownership/state/error/test-integrity gaps through P4-116.
- Classic `jpeg_*` scanline compression now honors the public
  `restart_interval` and `restart_in_rows` fields in baseline, optimized,
  progressive, arithmetic, and lossless modes. The OpenCV replacement
  harness structurally checks DRI/RST markers and produces a byte-identical
  progressive JPEG to Ubuntu's libjpeg-turbo baseline.
- Baseline classic scanline compression also honors `smoothing_factor`
  without implicitly enabling optimized Huffman coding, matching
  `cjpeg -smooth`.
- `Decoder` grayscale output requests now match libjpeg-turbo for JCS_RGB
  input and for legal streams whose component 0 requires upsampling, rather
  than treating red as luma or rejecting the conversion.

## [0.8.0] - 2026-07-28

### Added
- `decompress_from_reader_incremental`: bounded-input-memory decode
  from any `Read` source — interleaved baseline JPEGs decode from a
  sliding window (measured peak input storage: 195,985 bytes of
  allocation capacity — window + header + 64 KiB staging buffer — on a
  1.25 MB 1080p stream, independent of compressed size). Progressive,
  non-interleaved and single-component/grayscale, arithmetic, lossless
  and 12/16-bit streams fall back to buffering. The companion
  `decompress_from_reader_incremental_instrumented` also returns the
  measured peak. The C-ABI suspension core and the new reader now
  share one marker-boundary scanner (`decode::boundary`) (#357).
- One-call header probe `probe(&[u8]) -> Result<JpegInfo>` — dimensions,
  coding mode, subsampling, colorspace, metadata presence, EXIF
  orientation without decoding pixels (#386).
- Chainable decoder configuration: 21 `with_*` counterparts of the
  `Decoder` mutators — the 20 `set_*` methods plus `save_markers`
  (#386).
- `Image::as_bytes()` / `Image::into_vec()`; `Image` and the new
  `JpegInfo` derive `Clone`/`PartialEq`/`Eq` (`SavedMarker` gains
  `PartialEq`/`Eq`); `FrameHeader::width()/height()/dimensions()`
  `usize` accessors (#386).
- Crate-doc "Canonical API map" naming the entry point per task; the
  legacy `compress_*` variants grouped as specialised entry points with
  a stated deprecation intent (next semver-major) (#386).
- EXIF orientation surface (#391): `Decoder::exif_orientation()` /
  `ImageInfo::exif_orientation()` header probes,
  `TransformOp::from_exif_orientation`, and pixel-domain
  `Image::apply_orientation[_value]`.
- `StreamingDecoder::skip_scanlines` now actually skips, C-clamp
  semantics, byte-identical to `djpeg -skip` (#383).
- User-facing `examples/` set with a curated index, plus an
  `image`-bridge example (#388); `cargo check --examples` in CI.
- docs.rs metadata + crate-level quickstart with asserting doctests
  (#387); user-first README with badges and measured zune/C comparisons
  (#385); `CONTRIBUTING.md`.
- `fuzz_decompress_precision` target covering the 12/16-bit and
  arbitrary-precision decoders (#382).
- Windows CI leg building every workspace test target + the two
  C-tool-free suites (#378); Miri CI job over the non-SIMD unit tests
  (#389 phase 1); `publish-check` CI job (#380).
- Regression test for #362 (duplicate report of #314, filed against
  v0.6.3 after the v0.7.0 fix shipped; PR #379 confirmed no further
  product change was needed).
- This changelog; MSRV CI job (rustc 1.87 for the root and capi crates);
  `cargo-deny` supply-chain gate (advisories/bans/licenses/sources) with
  `deny.toml` policy; Dependabot for cargo + GitHub Actions; a README
  for the capi crate (#390).

### Changed
- `Decoder` (and the wrappers embedding it) are now `Send`; the
  `set_marker_processor` / `set_resync_strategy` callbacks require
  `Send` (technically breaking for non-`Send` closures) (#384).
- Crate-level `#![deny(unsafe_op_in_unsafe_fn)]`; encoder NEON/SSE2/
  WASM-SIMD fast paths now honour the `simd` feature being disabled
  (#389 phase 1).
- Bridge crates are publishable (`version` + `path` deps); the `image`
  bridge builds the codec with default features, restoring runtime
  AVX2/NEON dispatch (#380, #381).
- `bench_zune_matrix` calibration stabilized (median-of-3 estimate,
  iteration floor, visible medians) (#376).
- Clippy CI widened from `--lib` to `--workspace` (zero allowances) plus
  `--workspace --all-targets` (three structural lints allowed in test
  code only, tracked as P4-70); the `image`-bridge crate declares
  `rust-version = "1.88"` (inherited from `image@0.25`) (#390).
- The `image` bridge now depends on `image` with
  `default-features = false` — it only uses the codec traits, and the
  defaults pulled the whole format-codec set (including
  `ravif`→`rav1e`, whose pinned `core2`/`paste` carry RUSTSEC
  advisories) into every consumer's build graph. Consumers who relied
  on the bridge transitively enabling image's default formats should
  enable those features on their own `image` dependency (#390).

### Security
- Bumped `crossbeam-epoch` 0.9.18 → 0.9.20 in the dev/bench dependency
  tree (RUSTSEC-2026-0204, invalid pointer dereference in a
  `fmt::Pointer` impl), caught by the new `cargo-deny` gate (#390).

### Fixed
- `set_output_format(Grayscale)` on a colour (YCbCr) JPEG errored while
  the equivalent `set_output_colorspace` route worked; it now decodes,
  byte-identical to `djpeg -grayscale` (#386). The WASM bindings'
  `decode_to(.., Grayscale)` inherits this: previously an error on
  colour sources, now a 1-byte-per-pixel luma image. The override's gray arm
  also panicked on legal streams whose component 0 is subsampled below
  max — now a clean `Unsupported` (full conversion tracked as P4-72) —
  and no longer doubles plane memory past a `set_max_memory` cap when
  no crop shift is needed.
- `examples/pillow_smoke/run.sh` ignored `CARGO_TARGET_DIR` and could
  validate a stale in-repo shim (#386; the wider capi-test variant is
  P4-73).
- Grayscale decode to `Argb`/`Abgr` wrote the alpha byte in the wrong
  slot (#369); 12-bit grayscale decode ignored the requested output
  format (#394); `decompress_to(.., Cmyk)` panicked on non-CMYK sources
  (P4-68).
- 12/16-bit lossless point-transform validation: crafted `Al >=
  precision` streams panicked in debug and mis-decoded in release; a
  corrupt DHT DC category > 16 overflowed a shift (#382).
- The `C Interop` CI job ran zero tests (substring filter) (#377); the
  MSVC UCRT `snprintf` link failure blocked `cargo test --workspace` on
  Windows (#378).

## [0.7.0] - 2026-07-26

### Added
- RGB-direct (`JCS_RGB`) encode modes incl. progressive + arithmetic
  combinations (#345, #346, #348).
- Cross-platform golden tests pinning encoder output byte-stability
  (#319, #337).

### Fixed
- 4:2:0 AVX2 encoder emitted non-dummy trailing-MCU column blocks for
  `width % 16 in 1..=8` (#314); aarch64 DCT parity (#342).
- CMYK encode dropped options and wrote a spurious JFIF marker (#313,
  #339); progressive+arithmetic option combinations (#322).

## [0.6.3] - 2026-07-25

Fuzz-driven robustness batch spanning two months of scheduled
fuzz-smoke findings.

### Added
- Real-world corpus decode/encode gates vs C libjpeg-turbo in CI
  (P4-31, #307).
- Arithmetic multi-scan support (SOF9, interleaved or not) (P4-24);
  streaming `jpeg_consume_input` suspension core (P4-13 partial).

### Fixed
- Multi-scan non-interleaved baseline divergence (P4-22);
  lenient-recovery parity with djpeg on invalid Huffman codes (P4-23);
  IDCT i16-overflow parity with C SIMD (P4-19).
- Scheduled fuzz findings: sparse-DQT-slot remap, category-16
  coefficient rejection, fractional-chroma-ratio reject, SOS
  component-id binding, lossless undifference wrap + `<< Al` scaling
  (P4-34..38); 12-bit sampling-layout overflow (P4-30); block smoothing
  read dummy padding blocks (P4-29); single-component h1v4 block order +
  progressive AC-refine placement (P4-27/28); transform perf + marker
  preservation (#308).

## [0.6.2] - 2026-05-24

C-ABI replacement-tier hardening: P4-2..P4-12 closed (default SONAME
flip to `libjpeg.so.8` with staged loader symlinks, panic guards on all
C entry points, pathological-lifecycle harness, x86_64 dispatch audit),
thread-affinity contract (P4-16) and legacy-TJ migration matrix (P4-18)
documented, cold-review gaps P4-13/14/17 filed, and the scheduled
fuzz-smoke pipeline's repro-artifact workflow with C tools pinned to
libjpeg-turbo 3.x.

## [0.6.1] - 2026-05-06

C-ABI hardening: classic `jpeglib.h` lifecycle/suspension harness
(P3-5), ABI offset cross-checks extended to all six structs (P3-1),
12-bit raw-data backend (P3-2), non-standard sampling + RGB565
merged-upsample fixtures (P3-6). WASM crate v0.2.0 split out.

## [0.6.0] - 2026-05-03

First release with the full T1 (Rust crate) + T2 (TurboJPEG 3 cdylib)
+ T3 (classic libjpeg v8 cdylib) replacement surface: byte-exact stock
djpeg/cjpeg/jpegtran parity, Pillow/libtiff integration, panic guards
on all C entry points.

[Unreleased]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.10.3...HEAD
[0.10.3]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.10.2...v0.10.3
[0.10.2]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/developer0hye/libjpeg-turbo-rs/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/developer0hye/libjpeg-turbo-rs/releases/tag/v0.6.0
