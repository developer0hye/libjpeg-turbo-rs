/*
 * P4-195 (#615) C oracle: how much of a caller's raw-data buffer stock
 * `jpeg_read_raw_data` / `jpeg12_read_raw_data` writes.
 *
 * `libjpeg.txt` ("Raw data" section) tells the caller to size each component
 * row to `width_in_blocks * DCTSIZE` samples and says entirely dummy DCT
 * blocks "are not processed so you need not allocate space for them". This
 * program measures that contract on the stock library instead of quoting it:
 * every row it hands over is exactly `width_in_blocks * DCT_h_scaled_size`
 * samples followed by a guard strip, and the whole slab is refilled with a
 * position-dependent canary before each call. After the call it reports
 * whether the guard strips, and the rows of entirely dummy block rows in the
 * last iMCU row, still hold their canary.
 *
 * usage: raw_data_extent_oracle <infile> <8|12>
 *
 * Exit 3 means "12" was asked of a libjpeg without the 12-bit API, which
 * libjpeg-turbo added in 3.0; the 8-bit half still runs there.
 *
 * Output on stdout:
 *   RAWEXT <precision> <num_components> <lines_per_imcu>
 *   then per component:
 *     <width_in_blocks> <height_in_blocks> <h_samp> <v_samp>
 *       <guard_intact 0|1> <dummy_rows_intact 0|1>
 *   then per component the block-aligned extent, row by row:
 *     (width_in_blocks * 8) x (height_in_blocks * 8) samples, one byte each
 *     at 8-bit, two bytes little-endian each at 12-bit.
 *
 * Block smoothing is turned off so the samples are the plain IDCT output the
 * shim's raw path produces (it never smooths, P4-249); the fixtures this
 * oracle is run on are sequential, where smoothing does not apply anyway.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "jpeglib.h"

/* `LIBJPEG_TURBO_VERSION_NUMBER` comes from jconfig.h; an install without it
 * (or before 3.0) has no `J12SAMPLE` and no `jpeg12_read_raw_data`. The
 * stand-in types only let the 8-bit path compile there. */
#if defined(LIBJPEG_TURBO_VERSION_NUMBER) && LIBJPEG_TURBO_VERSION_NUMBER >= 3000000
#define HAVE_12BIT_API 1
#else
#define HAVE_12BIT_API 0
typedef short J12SAMPLE;
typedef J12SAMPLE *J12SAMPROW;
typedef J12SAMPROW *J12SAMPARRAY;
#endif

/* Samples past the documented row end that must stay untouched. */
#define GUARD 32

static int canary8(int ci, JDIMENSION row, JDIMENSION col)
{
  return (int)((0xA5u ^ (row * 31u + col * 7u + (unsigned)ci * 13u)) & 0xFFu);
}

/* Negative, so no 12-bit sample (0..4095) can ever equal it. */
static int canary12(int ci, JDIMENSION row, JDIMENSION col)
{
  return -1 - (int)((row * 31u + col * 7u + (unsigned)ci * 13u) & 0x7FFu);
}

int main(int argc, char **argv)
{
  struct jpeg_decompress_struct cinfo;
  struct jpeg_error_mgr jerr;
  FILE *in;
  int precision, ci;
  JDIMENSION lines_per_imcu, imcu_row = 0;
  JDIMENSION stride[MAX_COMPONENTS], row_samples[MAX_COMPONENTS];
  JDIMENSION rows_per_call[MAX_COMPONENTS], plane_rows[MAX_COMPONENTS];
  int guard_intact[MAX_COMPONENTS], dummy_intact[MAX_COMPONENTS];
  /* One slab per component: rows_per_call rows of `stride` samples. */
  JSAMPLE *slab8[MAX_COMPONENTS];
  J12SAMPLE *slab12[MAX_COMPONENTS];
  JSAMPROW rows8[MAX_COMPONENTS][4 * DCTSIZE];
  J12SAMPROW rows12[MAX_COMPONENTS][4 * DCTSIZE];
  JSAMPARRAY image8[MAX_COMPONENTS];
  J12SAMPARRAY image12[MAX_COMPONENTS];
  /* The block-aligned extent, accumulated across calls. */
  int *planes[MAX_COMPONENTS];

  if (argc != 3 || (strcmp(argv[2], "8") != 0 && strcmp(argv[2], "12") != 0)) {
    fprintf(stderr, "usage: %s <infile> <8|12>\n", argv[0]);
    return 2;
  }
  precision = atoi(argv[2]);
  if (precision == 12 && !HAVE_12BIT_API) {
    fprintf(stderr, "this libjpeg has no 12-bit API (libjpeg-turbo >= 3.0)\n");
    return 3;
  }
  in = fopen(argv[1], "rb");
  if (in == NULL) {
    perror("fopen");
    return 1;
  }

  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_decompress(&cinfo);
  jpeg_stdio_src(&cinfo, in);
  jpeg_read_header(&cinfo, TRUE);
  if (cinfo.data_precision != precision) {
    fprintf(stderr, "data_precision %d, asked for %d\n", cinfo.data_precision,
            precision);
    return 1;
  }
  cinfo.raw_data_out = TRUE;
  cinfo.do_block_smoothing = FALSE;
  jpeg_start_decompress(&cinfo);

  lines_per_imcu =
    (JDIMENSION)(cinfo.max_v_samp_factor * cinfo.min_DCT_v_scaled_size);
  for (ci = 0; ci < cinfo.num_components; ci++) {
    jpeg_component_info *comp = &cinfo.comp_info[ci];
    JDIMENSION r;
    row_samples[ci] = comp->width_in_blocks * (JDIMENSION)comp->DCT_h_scaled_size;
    stride[ci] = row_samples[ci] + GUARD;
    rows_per_call[ci] = (JDIMENSION)(comp->v_samp_factor * comp->DCT_v_scaled_size);
    plane_rows[ci] = comp->height_in_blocks * (JDIMENSION)comp->DCT_v_scaled_size;
    if (rows_per_call[ci] > 4 * DCTSIZE) {
      fprintf(stderr, "v_samp_factor %d is out of range\n", comp->v_samp_factor);
      return 1;
    }
    guard_intact[ci] = 1;
    dummy_intact[ci] = 1;
    planes[ci] = (int *)calloc((size_t)row_samples[ci] * plane_rows[ci], sizeof(int));
    slab8[ci] = NULL;
    slab12[ci] = NULL;
    if (precision == 8)
      slab8[ci] = (JSAMPLE *)malloc((size_t)stride[ci] * rows_per_call[ci]);
    else
      slab12[ci] = (J12SAMPLE *)malloc((size_t)stride[ci] * rows_per_call[ci] *
                                       sizeof(J12SAMPLE));
    if (planes[ci] == NULL || (slab8[ci] == NULL && slab12[ci] == NULL)) {
      perror("malloc");
      return 1;
    }
    for (r = 0; r < rows_per_call[ci]; r++) {
      if (precision == 8)
        rows8[ci][r] = slab8[ci] + (size_t)r * stride[ci];
      else
        rows12[ci][r] = slab12[ci] + (size_t)r * stride[ci];
    }
    image8[ci] = rows8[ci];
    image12[ci] = rows12[ci];
  }

  while (cinfo.output_scanline < cinfo.output_height) {
    JDIMENSION got;
    for (ci = 0; ci < cinfo.num_components; ci++) {
      JDIMENSION r, x;
      for (r = 0; r < rows_per_call[ci]; r++)
        for (x = 0; x < stride[ci]; x++) {
          if (precision == 8)
            rows8[ci][r][x] = (JSAMPLE)canary8(ci, r, x);
          else
            rows12[ci][r][x] = (J12SAMPLE)canary12(ci, r, x);
        }
    }
    if (precision == 8)
      got = jpeg_read_raw_data(&cinfo, image8, lines_per_imcu);
    else {
#if HAVE_12BIT_API
      got = jpeg12_read_raw_data(&cinfo, image12, lines_per_imcu);
#else
      got = 0; /* unreachable: refused above */
#endif
    }
    if (got != lines_per_imcu) {
      fprintf(stderr, "read returned %u, expected %u\n", got, lines_per_imcu);
      return 1;
    }
    for (ci = 0; ci < cinfo.num_components; ci++) {
      JDIMENSION r, x;
      JDIMENSION first = imcu_row * rows_per_call[ci];
      for (r = 0; r < rows_per_call[ci]; r++) {
        int real = first + r < plane_rows[ci];
        /* Real rows: only the guard strip must be untouched. Dummy rows:
         * the whole row must be. */
        for (x = real ? row_samples[ci] : 0; x < stride[ci]; x++) {
          int value = precision == 8 ? (int)rows8[ci][r][x] : (int)rows12[ci][r][x];
          int expected = precision == 8 ? canary8(ci, r, x) : canary12(ci, r, x);
          if (value != expected) {
            if (real)
              guard_intact[ci] = 0;
            else
              dummy_intact[ci] = 0;
          }
        }
        if (real)
          for (x = 0; x < row_samples[ci]; x++)
            planes[ci][(size_t)(first + r) * row_samples[ci] + x] =
              precision == 8 ? (int)rows8[ci][r][x] : (int)rows12[ci][r][x];
      }
    }
    imcu_row++;
  }

#ifdef _WIN32
  /* The samples are binary; text mode would turn every 0x0A into 0x0D 0x0A
   * and shift the report the caller compares byte for byte. */
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  printf("RAWEXT %d %d %u\n", precision, cinfo.num_components, lines_per_imcu);
  for (ci = 0; ci < cinfo.num_components; ci++) {
    jpeg_component_info *comp = &cinfo.comp_info[ci];
    printf("%u %u %d %d %d %d\n", comp->width_in_blocks, comp->height_in_blocks,
           comp->h_samp_factor, comp->v_samp_factor, guard_intact[ci],
           dummy_intact[ci]);
  }
  for (ci = 0; ci < cinfo.num_components; ci++) {
    size_t i, n = (size_t)row_samples[ci] * plane_rows[ci];
    for (i = 0; i < n; i++) {
      int value = planes[ci][i];
      if (precision == 8) {
        putchar(value & 0xFF);
      } else {
        putchar(value & 0xFF);
        putchar((value >> 8) & 0xFF);
      }
    }
  }

  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  fclose(in);
  /* A short write must fail the oracle, not hand the caller a truncated
   * reference that it would then compare against. */
  if (fflush(stdout) != 0 || ferror(stdout)) {
    perror("stdout");
    return 1;
  }
  return 0;
}
