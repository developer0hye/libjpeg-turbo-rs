/*
 * P4-362, P4-363: what the first image of a `jpeg_compress_struct` leaves for
 * the second one.
 *
 * The first image is written with one setting or one marker, as scanlines, as
 * raw data or as coefficients, and is finished or aborted. The second image
 * has another size and no setting of its own. It is written after a new
 * `jpeg_set_defaults` and, where `leftover` says so, without one. A line is
 * printed for each trial: the size of the second file, a digest of it, and its
 * markers up to the first scan.
 *
 * The program is built against stock libjpeg-turbo and against this crate's
 * library. `tests/capi_p4_362_compressor_reuse.rs` compares the two outputs.
 *
 * Usage: compressor_reuse_oracle <settings|markers>
 */

#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>

#define SIDE 48

enum how { SCANLINES, RAW_DATA, COEFFICIENTS, HOWS };
static const char *const how_name[HOWS] = { "scanlines", "raw data",
                                            "coefficients" };

enum { FINISH, ABORT_COMPRESS, ABORT, ENDS };
static const char *const end_name[ENDS] = { "finished", "aborted",
                                            "jpeg_abort" };

/* The kinds of first image that can have the leftover, and those after which
 * the second image is also written without a new `jpeg_set_defaults`. The
 * second set is empty for a setting that this crate's library does not serve
 * at all yet (P4-85, P4-86, P4-88, P4-93), and without raw data for one that
 * it does not serve there (P4-95). A new `jpeg_set_defaults` has to take all
 * of them back. */
#define S (1 << SCANLINES)
#define R (1 << RAW_DATA)
#define C (1 << COEFFICIENTS)
static const struct {
  const char *name;
  int marker, first, kept;
} leftover[] = {
  { "nothing", 0, S | R | C, S | R },
  { "jpeg_enable_lossless", 0, S, S },
  { "jpeg_simple_progression", 0, S | R | C, S },
  { "lossless, then simple progression", 0, S | R | C, S },
  { "simple progression, then lossless", 0, S, 0 },
  { "arith_code", 0, S | R | C, S },
  { "optimize_coding", 0, S | R | C, S },
  { "restart_interval", 0, S | R | C, S },
  { "restart_in_rows", 0, S | R | C, S },
  { "smoothing_factor", 0, S | R | C, S },
  { "quality 20", 0, S | R | C, S | R },
  { "dct_method", 0, S | R | C, 0 },
  { "density", 0, S | R | C, 0 },
  { "no JFIF marker", 0, S | R | C, 0 },
  { "Adobe marker", 0, S | R | C, 0 },
  { "JCS_GRAYSCALE", 0, S, 0 },
  { "JCS_RGB", 0, S, 0 },
  { "a quantization table", 0, S | R | C, 0 },
  { "a Huffman table", 0, S | R | C, 0 },
  { "4:4:4", 0, S, 0 },
  { "jpeg_suppress_tables", 0, S | R | C, S | R },
  { "jpeg_write_tables", 0, S | R | C, S | R },
  { "CMYK pixels", 0, S, 0 },
  { "jpeg_write_marker", 1, S | R | C, S | R },
  { "jpeg_write_m_header", 1, S | R | C, S | R },
  { "jpeg_write_icc_profile", 1, S | R | C, S | R }
};
#define LEFTOVERS ((int)(sizeof(leftover) / sizeof(leftover[0])))

static jmp_buf failed;
static unsigned char pixels[SIDE * SIDE * 4];

static void on_error(j_common_ptr cinfo)
{
  printf("error %d", cinfo->err->msg_code);
  longjmp(failed, 1);
}

static int is(int which, const char *name)
{
  return !strcmp(leftover[which].name, name);
}

/* Before `jpeg_start_compress`. */
static void set(j_compress_ptr cinfo, int which)
{
  unsigned int table[DCTSIZE2];
  int i;

  if (is(which, "jpeg_enable_lossless"))
    jpeg_enable_lossless(cinfo, 1, 0);
  if (is(which, "jpeg_simple_progression"))
    jpeg_simple_progression(cinfo);
  if (is(which, "lossless, then simple progression")) {
    jpeg_enable_lossless(cinfo, 4, 2);
    jpeg_simple_progression(cinfo);
  }
  if (is(which, "simple progression, then lossless")) {
    jpeg_simple_progression(cinfo);
    jpeg_enable_lossless(cinfo, 4, 2);
    cinfo->progressive_mode = FALSE;
    cinfo->scan_info = NULL;
    cinfo->num_scans = 0;
  }
  if (is(which, "arith_code"))
    cinfo->arith_code = TRUE;
  if (is(which, "optimize_coding"))
    cinfo->optimize_coding = TRUE;
  if (is(which, "restart_interval"))
    cinfo->restart_interval = 3;
  if (is(which, "restart_in_rows"))
    cinfo->restart_in_rows = 1;
  if (is(which, "smoothing_factor"))
    cinfo->smoothing_factor = 40;
  if (is(which, "quality 20"))
    jpeg_set_quality(cinfo, 20, TRUE);
  if (is(which, "dct_method"))
    cinfo->dct_method = JDCT_IFAST;
  if (is(which, "density")) {
    cinfo->density_unit = 1;
    cinfo->X_density = cinfo->Y_density = 300;
  }
  if (is(which, "no JFIF marker"))
    cinfo->write_JFIF_header = FALSE;
  if (is(which, "Adobe marker"))
    cinfo->write_Adobe_marker = TRUE;
  if (is(which, "JCS_GRAYSCALE"))
    jpeg_set_colorspace(cinfo, JCS_GRAYSCALE);
  if (is(which, "JCS_RGB"))
    jpeg_set_colorspace(cinfo, JCS_RGB);
  if (is(which, "a quantization table")) {
    for (i = 0; i < DCTSIZE2; i++)
      table[i] = 10 + i;
    jpeg_add_quant_table(cinfo, 0, table, 100, TRUE);
  }
  if (is(which, "a Huffman table") && cinfo->dc_huff_tbl_ptrs[0]) {
    UINT8 *value = cinfo->dc_huff_tbl_ptrs[0]->huffval, first = value[2];
    value[2] = value[3];
    value[3] = first;
  }
  if (is(which, "4:4:4"))
    cinfo->comp_info[0].h_samp_factor = cinfo->comp_info[0].v_samp_factor = 1;
  if (is(which, "jpeg_suppress_tables"))
    jpeg_suppress_tables(cinfo, TRUE);
}

/* After `jpeg_start_compress` or `jpeg_write_coefficients`. */
static void mark(j_compress_ptr cinfo, int which)
{
  static const JOCTET text[] = "of the first image";
  size_t i;

  if (is(which, "jpeg_write_marker"))
    jpeg_write_marker(cinfo, JPEG_COM, text, sizeof(text));
  if (is(which, "jpeg_write_m_header")) {
    jpeg_write_m_header(cinfo, JPEG_APP0 + 5, sizeof(text));
    for (i = 0; i < sizeof(text); i++)
      jpeg_write_m_byte(cinfo, text[i]);
  }
  if (is(which, "jpeg_write_icc_profile"))
    jpeg_write_icc_profile(cinfo, text, sizeof(text));
}

/* The rows of an image that was started, up to `rows`. */
static void write_rows(j_compress_ptr cinfo, JDIMENSION rows)
{
  static JSAMPLE sample[3][DCTSIZE * 2][SIDE * 2];
  JSAMPROW row[3][DCTSIZE * 2], scanline;
  JSAMPARRAY plane[3];
  int component, y, x;

  while (cinfo->next_scanline < rows) {
    if (!cinfo->raw_data_in) {
      scanline = pixels + cinfo->next_scanline * SIDE * 4;
      jpeg_write_scanlines(cinfo, &scanline, 1);
      continue;
    }
    for (component = 0; component < 3; component++) {
      plane[component] = row[component];
      for (y = 0; y < DCTSIZE * 2; y++) {
        row[component][y] = sample[component][y];
        for (x = 0; x < SIDE * 2; x++)
          sample[component][y][x] =
            (JSAMPLE)(60 * component + 3 * x + 5 * y + cinfo->next_scanline);
      }
    }
    jpeg_write_raw_data(cinfo, plane, DCTSIZE * 2);
  }
}

static void describe(j_compress_ptr cinfo, JDIMENSION width, JDIMENSION height)
{
  cinfo->image_width = width;
  cinfo->image_height = height;
  cinfo->input_components = 3;
  cinfo->in_color_space = JCS_RGB;
}

/* A file whose coefficients can be copied. */
static unsigned long source_file(unsigned char **file)
{
  struct jpeg_compress_struct cinfo;
  struct jpeg_error_mgr jerr;
  unsigned long size = 0;

  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_compress(&cinfo);
  jpeg_mem_dest(&cinfo, file, &size);
  describe(&cinfo, SIDE, SIDE);
  jpeg_set_defaults(&cinfo);
  jpeg_start_compress(&cinfo, TRUE);
  write_rows(&cinfo, SIDE);
  jpeg_finish_compress(&cinfo);
  jpeg_destroy_compress(&cinfo);
  return size;
}

static void trial(int which, enum how how, int end, int defaults,
                  unsigned char *source, unsigned long source_size)
{
  struct jpeg_compress_struct cinfo;
  struct jpeg_decompress_struct from;
  struct jpeg_error_mgr jerr;
  unsigned char *volatile files[3] = { NULL, NULL, NULL };
  unsigned char *tables = NULL, *first = NULL, *second = NULL;
  unsigned long tables_size = 0, first_size = 0, second_size = 0, i;
  unsigned long long digest = 14695981039346656037ULL;

  printf("%s, %s, %s, %s: ", leftover[which].name, how_name[how],
         end_name[end], defaults ? "jpeg_set_defaults" : "kept");
  cinfo.err = from.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  jpeg_create_compress(&cinfo);
  jpeg_create_decompress(&from);
  if (setjmp(failed))
    goto done;

  describe(&cinfo, SIDE, SIDE);
  if (is(which, "CMYK pixels")) {
    cinfo.input_components = 4;
    cinfo.in_color_space = JCS_CMYK;
  }
  jpeg_set_defaults(&cinfo);
  if (is(which, "jpeg_write_tables")) {
    jpeg_mem_dest(&cinfo, &tables, &tables_size);
    jpeg_write_tables(&cinfo);
  }
  jpeg_mem_dest(&cinfo, &first, &first_size);
  if (how == COEFFICIENTS) {
    jvirt_barray_ptr *arrays;

    jpeg_mem_src(&from, source, source_size);
    jpeg_read_header(&from, TRUE);
    arrays = jpeg_read_coefficients(&from);
    jpeg_copy_critical_parameters(&from, &cinfo);
    set(&cinfo, which);
    jpeg_write_coefficients(&cinfo, arrays);
    mark(&cinfo, which);
  } else {
    set(&cinfo, which);
    cinfo.raw_data_in = how == RAW_DATA;
    jpeg_start_compress(&cinfo, TRUE);
    mark(&cinfo, which);
    write_rows(&cinfo, end == FINISH ? SIDE : SIDE / 3);
  }
  if (end == FINISH)
    jpeg_finish_compress(&cinfo);
  else if (end == ABORT_COMPRESS)
    jpeg_abort_compress(&cinfo);
  else
    jpeg_abort((j_common_ptr)&cinfo);

  jpeg_mem_dest(&cinfo, &second, &second_size);
  /* Whole blocks for raw data, whose padding is the application's. */
  describe(&cinfo, defaults ? 33 : 32, 32);
  if (defaults)
    jpeg_set_defaults(&cinfo);
  jpeg_start_compress(&cinfo, TRUE);
  write_rows(&cinfo, 32);
  jpeg_finish_compress(&cinfo);

  for (i = 0; i < second_size; i++)
    digest = (digest ^ second[i]) * 1099511628211ULL;
  printf("%lu %016llx", second_size, digest);
  for (i = 2; i + 3 < second_size && second[i + 1] != 0xDA;
       i += 2 + (second[i + 2] << 8 | second[i + 3]))
    printf(" %02X", second[i + 1]);

done:
  printf("\n");
  jpeg_destroy_compress(&cinfo);
  jpeg_destroy_decompress(&from);
  files[0] = tables;
  files[1] = first;
  files[2] = second;
  for (i = 0; i < 3; i++)
    free(files[i]);
}

int main(int argc, char **argv)
{
  unsigned char *source = NULL;
  unsigned long source_size;
  int which, how, end, i, markers = argc == 2 && !strcmp(argv[1], "markers");

  for (i = 0; i < (int)sizeof(pixels); i++)
    pixels[i] = (unsigned char)(7 * (i % (SIDE * 4)) + 13 * (i / (SIDE * 4)) +
                                i % 17);
  source_size = source_file(&source);
  for (which = 0; which < LEFTOVERS; which++)
    for (how = 0; how < HOWS; how++)
      for (end = 0; end < ENDS; end++) {
        if (leftover[which].marker != markers)
          continue;
        if (leftover[which].first & 1 << how)
          trial(which, how, end, 1, source, source_size);
        if (leftover[which].kept & 1 << how)
          trial(which, how, end, 0, source, source_size);
      }
  free(source);
  return 0;
}
