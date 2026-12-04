/*
 * P4-303 (#736) C oracle: the frame geometry stock libjpeg publishes on the
 * decompress side, and a raw-data read shaped like libtiff's.
 *
 * `jdinput.c` `initial_setup` (run by `jpeg_read_header` at the first SOS)
 * publishes `max_h_samp_factor` / `max_v_samp_factor`, `block_size`,
 * `min_DCT_h_scaled_size` / `min_DCT_v_scaled_size`, `total_iMCU_rows` and,
 * per component, `DCT_h_scaled_size` / `DCT_v_scaled_size`,
 * `width_in_blocks` / `height_in_blocks` and `downsampled_width` /
 * `downsampled_height`. `libjpeg.txt` ("Raw (downsampled) image data") tells a raw-data
 * caller to size its rows from those block counts. This program prints every
 * one of those fields at each step of a decode sequence, so the shim's values
 * can be compared with stock's rather than with a formula.
 *
 * usage: header_geometry_oracle <infile> <mode>
 *
 * Modes (every one starts with `jpeg_read_header(&cinfo, TRUE)`):
 *   raw        header; raw_data_out = TRUE; jpeg_calc_output_dimensions;
 *              jpeg_start_decompress
 *   rawnocalc  header; raw_data_out = TRUE; jpeg_start_decompress
 *   scan       header; jpeg_calc_output_dimensions; jpeg_start_decompress
 *   scannocalc header; jpeg_start_decompress
 *   libtiff    header; raw_data_out = TRUE; jpeg_start_decompress, then the
 *              read libtiff's JPEGCOLORMODE_RAW path does (`tif_jpeg.c`
 *              `alloc_downsampled_buffers` and `JPEGDecodeRaw`): each
 *              component's rows come from `cinfo->mem->alloc_sarray` sized
 *              `width_in_blocks * DCTSIZE` by `v_samp_factor * DCTSIZE`, read
 *              from the published fields, and every call asks for
 *              `max_v_samp_factor * DCTSIZE` lines. No
 *              `jpeg_calc_output_dimensions` call, as in libtiff.
 *   coefs      header; jpeg_read_coefficients, as jpegtran does. Stock
 *              refuses a lossless frame here (`jdtrans.c:51-52`); the
 *              error handler records the code and longjmps back.
 *
 * Output on stdout, one block per step that ran (`header`, `calc`, `start`):
 *   GEOM <step> <precision> <num_components> <max_h> <max_v> <block_size>
 *        <min_DCT_h> <min_DCT_v> <total_iMCU_rows>
 *   COMP <ci> <h> <v> <width_in_blocks> <height_in_blocks>
 *        <downsampled_width> <downsampled_height> <DCT_h> <DCT_v>
 *     (one per component)
 * then, in coefs mode only:
 *   COEFS OK            (a coefficient array came back)
 *   COEFS NULL          (NULL came back without error_exit)
 *   COEFS ERROR <code>  (error_exit ran with that msg_code)
 * or, in libtiff mode only:
 *   LIBTIFF <lines_per_call> <calls> <finish_returned>
 *   and per component the `width_in_blocks * 8` by `height_in_blocks * 8`
 *   samples the reads delivered, row by row: one byte each at 8-bit, two
 *   bytes little-endian each at 12-bit.
 *
 * Exit 3 means the libjpeg found predates libjpeg-turbo 3.0 and could not
 * run the case: it refused the header (a 12-bit or lossless frame), or a
 * 12-bit libtiff read was asked of it without the 12-bit API.
 */
#include <setjmp.h>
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
typedef J12SAMPARRAY *J12SAMPIMAGE;
#endif

/* An error manager whose error_exit records the code and longjmps back. */
struct recording_error_mgr {
  struct jpeg_error_mgr pub;
  jmp_buf setjmp_buffer;
};

/* Kept outside `main`'s frame, so the value read after `longjmp` is the one
 * stored before it. */
static volatile int recorded_msg_code = -1;

static void recording_error_exit(j_common_ptr cinfo)
{
  struct recording_error_mgr *err = (struct recording_error_mgr *)cinfo->err;
  recorded_msg_code = err->pub.msg_code;
  longjmp(err->setjmp_buffer, 1);
}

static void print_geometry(const char *step, j_decompress_ptr cinfo)
{
  int ci;

  printf("GEOM %s %d %d %d %d %d %d %d %u\n", step, cinfo->data_precision,
         cinfo->num_components, cinfo->max_h_samp_factor,
         cinfo->max_v_samp_factor, cinfo->block_size,
         cinfo->min_DCT_h_scaled_size, cinfo->min_DCT_v_scaled_size,
         cinfo->total_iMCU_rows);
  for (ci = 0; ci < cinfo->num_components; ci++) {
    jpeg_component_info *comp = &cinfo->comp_info[ci];
    printf("COMP %d %d %d %u %u %u %u %d %d\n", ci, comp->h_samp_factor,
           comp->v_samp_factor, comp->width_in_blocks, comp->height_in_blocks,
           comp->downsampled_width, comp->downsampled_height,
           comp->DCT_h_scaled_size, comp->DCT_v_scaled_size);
  }
}

/* libtiff's raw read. The block counts and `max_v_samp_factor` are read
 * from the decompressor after `jpeg_start_decompress`, exactly as libtiff
 * reads them; nothing is recomputed here. */
static int libtiff_read(j_decompress_ptr cinfo, int precision)
{
  int ci;
  JDIMENSION lines_per_call =
    (JDIMENSION)(cinfo->max_v_samp_factor * DCTSIZE);
  JDIMENSION calls = 0;
  JSAMPARRAY rows[MAX_COMPONENTS];
  JSAMPARRAY image[MAX_COMPONENTS];
  JDIMENSION row_samples[MAX_COMPONENTS], plane_rows[MAX_COMPONENTS];
  JDIMENSION rows_per_call[MAX_COMPONENTS];
  int *planes[MAX_COMPONENTS];
  boolean finished;

  for (ci = 0; ci < cinfo->num_components; ci++) {
    jpeg_component_info *comp = &cinfo->comp_info[ci];
    row_samples[ci] = comp->width_in_blocks * DCTSIZE;
    plane_rows[ci] = comp->height_in_blocks * DCTSIZE;
    rows_per_call[ci] = (JDIMENSION)(comp->v_samp_factor * DCTSIZE);
    rows[ci] = (*cinfo->mem->alloc_sarray)((j_common_ptr)cinfo, JPOOL_IMAGE,
                                           row_samples[ci], rows_per_call[ci]);
    if (rows[ci] == NULL) {
      fprintf(stderr, "alloc_sarray(%u, %u) returned NULL for component %d\n",
              row_samples[ci], rows_per_call[ci], ci);
      return 1;
    }
    image[ci] = rows[ci];
    planes[ci] = (int *)calloc((size_t)row_samples[ci] * plane_rows[ci] + 1,
                               sizeof(int));
    if (planes[ci] == NULL) {
      perror("calloc");
      return 1;
    }
  }

  while (cinfo->output_scanline < cinfo->output_height) {
    JDIMENSION got;
    if (precision == 8) {
      got = jpeg_read_raw_data(cinfo, image, lines_per_call);
    } else {
#if HAVE_12BIT_API
      got = jpeg12_read_raw_data(cinfo, (J12SAMPIMAGE)image, lines_per_call);
#else
      got = 0; /* unreachable: refused in main */
#endif
    }
    if (got != lines_per_call) {
      fprintf(stderr, "read %u returned %u, expected %u\n", calls, got,
              lines_per_call);
      return 1;
    }
    for (ci = 0; ci < cinfo->num_components; ci++) {
      JDIMENSION r, x, first = calls * rows_per_call[ci];
      for (r = 0; r < rows_per_call[ci] && first + r < plane_rows[ci]; r++)
        for (x = 0; x < row_samples[ci]; x++)
          planes[ci][(size_t)(first + r) * row_samples[ci] + x] =
            precision == 8 ? (int)rows[ci][r][x] :
                             (int)((J12SAMPROW)rows[ci][r])[x];
    }
    calls++;
  }
  finished = jpeg_finish_decompress(cinfo);

  printf("LIBTIFF %u %u %d\n", lines_per_call, calls, finished ? 1 : 0);
  for (ci = 0; ci < cinfo->num_components; ci++) {
    size_t i, n = (size_t)row_samples[ci] * plane_rows[ci];
    for (i = 0; i < n; i++) {
      putchar(planes[ci][i] & 0xFF);
      if (precision != 8)
        putchar((planes[ci][i] >> 8) & 0xFF);
    }
    free(planes[ci]);
  }
  return 0;
}

int main(int argc, char **argv)
{
  struct jpeg_decompress_struct cinfo;
  struct recording_error_mgr jerr;
  FILE *in;
  const char *mode;
  void (*default_error_exit)(j_common_ptr);
  int status = 0;

  if (argc != 3 ||
      (strcmp(argv[2], "raw") != 0 && strcmp(argv[2], "rawnocalc") != 0 &&
       strcmp(argv[2], "scan") != 0 && strcmp(argv[2], "scannocalc") != 0 &&
       strcmp(argv[2], "libtiff") != 0 && strcmp(argv[2], "coefs") != 0)) {
    fprintf(stderr,
            "usage: %s <infile> <raw|rawnocalc|scan|scannocalc|libtiff|coefs>\n",
            argv[0]);
    return 2;
  }
  mode = argv[2];
  in = fopen(argv[1], "rb");
  if (in == NULL) {
    perror("fopen");
    return 1;
  }

#ifdef _WIN32
  /* The libtiff samples are binary, and the text lines are compared byte for
   * byte: text mode would turn every 0x0A into 0x0D 0x0A. */
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  cinfo.err = jpeg_std_error(&jerr.pub);
  default_error_exit = jerr.pub.error_exit;
  jpeg_create_decompress(&cinfo);
  jpeg_stdio_src(&cinfo, in);
#if !HAVE_12BIT_API
  /* Before 3.0, libjpeg-turbo refuses 12-bit and lossless frames in
   * jpeg_read_header; report that as "cannot run" rather than a failure. */
  jerr.pub.error_exit = recording_error_exit;
  if (setjmp(jerr.setjmp_buffer)) {
    fprintf(stderr,
            "this libjpeg (before libjpeg-turbo 3.0) refused the header: msg %d\n",
            recorded_msg_code);
    return 3;
  }
#endif
  jpeg_read_header(&cinfo, TRUE);
  jerr.pub.error_exit = default_error_exit;
  if (strcmp(mode, "libtiff") == 0 && cinfo.data_precision != 8 &&
      !HAVE_12BIT_API) {
    fprintf(stderr, "this libjpeg has no 12-bit API (libjpeg-turbo >= 3.0)\n");
    return 3;
  }
  print_geometry("header", &cinfo);

  if (strcmp(mode, "coefs") == 0) {
    /* Only this call runs under the recording handler, so any other failure
     * still exits through the default one. */
    jerr.pub.error_exit = recording_error_exit;
    if (setjmp(jerr.setjmp_buffer)) {
      printf("COEFS ERROR %d\n", recorded_msg_code);
    } else {
      jvirt_barray_ptr *coefs = jpeg_read_coefficients(&cinfo);
      printf(coefs != NULL ? "COEFS OK\n" : "COEFS NULL\n");
    }
    jpeg_destroy_decompress(&cinfo);
    fclose(in);
    if (fflush(stdout) != 0 || ferror(stdout)) {
      perror("stdout");
      return 1;
    }
    return 0;
  }

  if (strncmp(mode, "scan", 4) != 0)
    cinfo.raw_data_out = TRUE;
  if (strcmp(mode, "raw") == 0 || strcmp(mode, "scan") == 0) {
    jpeg_calc_output_dimensions(&cinfo);
    print_geometry("calc", &cinfo);
  }
  jpeg_start_decompress(&cinfo);
  print_geometry("start", &cinfo);

  if (strcmp(mode, "libtiff") == 0)
    status = libtiff_read(&cinfo, cinfo.data_precision);
  else
    jpeg_abort_decompress(&cinfo);

  jpeg_destroy_decompress(&cinfo);
  fclose(in);
  /* A short write must fail the oracle, not hand the caller a truncated
   * reference that it would then compare against. */
  if (fflush(stdout) != 0 || ferror(stdout)) {
    perror("stdout");
    return 1;
  }
  return status;
}
