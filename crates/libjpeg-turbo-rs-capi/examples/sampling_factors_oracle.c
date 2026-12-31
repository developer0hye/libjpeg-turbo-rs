/*
 * P4-374: the sampling factors that an application may give a compressor.
 *
 * One line for each image: the error, or the size, the digest and the factors
 * of the file. "no file" stands for a call that returned as if it had written
 * one. The program is built against stock libjpeg-turbo and against this
 * crate's library, and `tests/capi_p4_374_sampling_factors.rs` compares the
 * two outputs.
 */

#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>
#include <jerror.h>

#define WIDTH 100
#define HEIGHT 40
#define MAX_ROWS (MAX_SAMP_FACTOR * DCTSIZE)

enum input { ROWS, RAW, RAW12, COEFFICIENTS };

/* What an application may do beside choosing the factors. */
enum twist {
  NOTHING, LOSSLESS, OTHER_FACTORS_BEFORE_FINISH, SCAN_FOR_EACH_COMPONENT
};

struct image {
  enum input input;
  int components;
  int factors[4][2];
  enum twist twist;
};

static const char *const input_names[] = { "rows", "raw", "raw12", "copy" };
static const char *const twist_names[] = {
  "", ", lossless", ", other factors before the finish",
  ", a scan for each component"
};

static jmp_buf failed;
static JSAMPLE samples[4][MAX_ROWS][WIDTH + MAX_ROWS];
static J12SAMPLE samples12[4][MAX_ROWS][WIDTH + MAX_ROWS];

static void on_error(j_common_ptr cinfo)
{
  printf("error %d\n", cinfo->err->msg_code);
  longjmp(failed, 1);
}

static int sample(int component, int x, int y)
{
  return (x * 5 + y * 3 + component * 40 + (x * y >> 3)) & 255;
}

static void write_rows(j_compress_ptr cinfo)
{
  JSAMPLE row[WIDTH * 4];
  JSAMPROW rows[1] = { row };
  int i;

  while (cinfo->next_scanline < HEIGHT) {
    for (i = 0; i < WIDTH * cinfo->input_components; i++)
      row[i] = (JSAMPLE)sample(i % cinfo->input_components,
                               i / cinfo->input_components,
                               (int)cinfo->next_scanline);
    jpeg_write_scanlines(cinfo, rows, 1);
  }
}

/* The samples behind the last column and row repeat it, which is what an
 * encoder does that has to make them up. */
static void write_raw(j_compress_ptr cinfo, int is_12_bit)
{
  JSAMPROW rows[4][MAX_ROWS];
  J12SAMPROW rows12[4][MAX_ROWS];
  JSAMPARRAY planes[4];
  J12SAMPARRAY planes12[4];
  JDIMENSION lines = (JDIMENSION)(cinfo->max_v_samp_factor * DCTSIZE), taken;
  int i, line, x, y, last_x, last_y;

  while (cinfo->next_scanline < HEIGHT) {
    for (i = 0; i < cinfo->num_components; i++) {
      jpeg_component_info *component = &cinfo->comp_info[i];

      planes[i] = rows[i];
      planes12[i] = rows12[i];
      last_x = (int)component->downsampled_width - 1;
      last_y = (int)component->downsampled_height - 1;
      for (line = 0; line < component->v_samp_factor * DCTSIZE; line++) {
        rows[i][line] = samples[i][line];
        rows12[i][line] = samples12[i][line];
        y = (int)(cinfo->next_scanline / lines) * component->v_samp_factor *
            DCTSIZE + line;
        for (x = 0; x < (int)component->width_in_blocks * DCTSIZE; x++) {
          int value = sample(i, x < last_x ? x : last_x, y < last_y ? y : last_y);

          samples[i][line][x] = (JSAMPLE)value;
          samples12[i][line][x] = (J12SAMPLE)(value * 16);
        }
      }
    }
    taken = is_12_bit ? jpeg12_write_raw_data(cinfo, planes12, lines) :
                        jpeg_write_raw_data(cinfo, planes, lines);
    if (!taken) {
      printf("no lines taken\n");
      longjmp(failed, 1);
    }
  }
}

static void report(const unsigned char *file, unsigned long size)
{
  unsigned long long digest = 14695981039346656037ULL;
  unsigned long i, at;

  if (size < 4 || file[0] != 0xFF || file[1] != 0xD8 ||
      file[size - 2] != 0xFF || file[size - 1] != 0xD9) {
    printf("no file\n");
    return;
  }
  for (i = 0; i < size; i++)
    digest = (digest ^ file[i]) * 1099511628211ULL;
  printf("%lu bytes %016llx", size, digest);
  for (at = 2; at + 4 < size && file[at + 1] != 0xDA;
       at += 2 + (unsigned long)(file[at + 2] << 8 | file[at + 3])) {
    if ((file[at + 1] & 0xF0) != 0xC0 || (file[at + 1] & 3) == 0 &&
        file[at + 1] != 0xC0)
      continue;
    for (i = 0; i < file[at + 9]; i++)
      printf(" %dx%d", file[at + 11 + 3 * i] >> 4, file[at + 11 + 3 * i] & 15);
  }
  printf("\n");
}

static void set_factors(j_compress_ptr cinfo, const struct image *image)
{
  int i;

  for (i = 0; i < cinfo->num_components; i++) {
    cinfo->comp_info[i].h_samp_factor = image->factors[i][0];
    cinfo->comp_info[i].v_samp_factor = image->factors[i][1];
  }
}

static void compress(j_compress_ptr cinfo, const struct image *image)
{
  static const J_COLOR_SPACE spaces[5] = {
    JCS_UNKNOWN, JCS_GRAYSCALE, JCS_UNKNOWN, JCS_YCbCr, JCS_CMYK
  };
  static const jpeg_scan_info scans[4] = {
    { 1, { 0 }, 0, 63, 0, 0 }, { 1, { 1 }, 0, 63, 0, 0 },
    { 1, { 2 }, 0, 63, 0, 0 }, { 1, { 3 }, 0, 63, 0, 0 }
  };
  int i;

  cinfo->image_width = WIDTH;
  cinfo->image_height = HEIGHT;
  cinfo->input_components = image->components;
  cinfo->in_color_space = spaces[image->components];
  if (image->input == ROWS && image->components == 3)
    cinfo->in_color_space = JCS_RGB;
  cinfo->data_precision = image->input == RAW12 ? 12 : 8;
  jpeg_set_defaults(cinfo);
  if (image->input == RAW12)
    cinfo->data_precision = 12;
  cinfo->raw_data_in = image->input != ROWS;
  if (image->twist == LOSSLESS) {
    jpeg_enable_lossless(cinfo, 1, 0);
    /* The library has to turn these off. */
    cinfo->raw_data_in = TRUE;
    cinfo->smoothing_factor = 50;
  }
  if (image->twist == SCAN_FOR_EACH_COMPONENT) {
    cinfo->scan_info = scans;
    cinfo->num_scans = image->components;
  }
  set_factors(cinfo, image);
  jpeg_start_compress(cinfo, TRUE);
  if (image->input == ROWS)
    write_rows(cinfo);
  else
    write_raw(cinfo, image->input == RAW12);
  if (image->twist == OTHER_FACTORS_BEFORE_FINISH)
    for (i = 0; i < cinfo->num_components; i++)
      cinfo->comp_info[i].h_samp_factor = cinfo->comp_info[i].v_samp_factor = 1;
}

/* Copies the coefficients of a 4:2:0 file into one with the given factors. */
static void copy(j_compress_ptr cinfo, j_decompress_ptr from,
                 const struct image *image)
{
  static const struct image source = {
    ROWS, 3, { { 2, 2 }, { 1, 1 }, { 1, 1 } }, NOTHING
  };
  static unsigned char *file = NULL;
  static unsigned long size = 0;
  unsigned char *output = NULL;
  unsigned long output_size = 0;
  jvirt_barray_ptr *arrays;

  jpeg_mem_dest(cinfo, &file, &size);
  compress(cinfo, &source);
  jpeg_finish_compress(cinfo);
  jpeg_create_decompress(from);
  jpeg_mem_src(from, file, size);
  jpeg_read_header(from, TRUE);
  arrays = jpeg_read_coefficients(from);
  jpeg_mem_dest(cinfo, &output, &output_size);
  jpeg_copy_critical_parameters(from, cinfo);
  set_factors(cinfo, image);
  jpeg_write_coefficients(cinfo, arrays);
  jpeg_finish_compress(cinfo);
  report(output, output_size);
}

static void one(const struct image *image)
{
  struct jpeg_compress_struct cinfo;
  struct jpeg_decompress_struct from;
  struct jpeg_error_mgr jerr;
  unsigned char *file = NULL;
  unsigned long size = 0;
  int i;

  printf("%s", input_names[image->input]);
  for (i = 0; i < image->components; i++)
    printf("%c%dx%d", i ? ',' : ' ', image->factors[i][0],
           image->factors[i][1]);
  printf("%s: ", twist_names[image->twist]);
  fflush(stdout);
  memset(&from, 0, sizeof(from));
  cinfo.err = from.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  jpeg_create_compress(&cinfo);
  if (!setjmp(failed)) {
    if (image->input == COEFFICIENTS) {
      copy(&cinfo, &from, image);
    } else {
      jpeg_mem_dest(&cinfo, &file, &size);
      compress(&cinfo, image);
      jpeg_finish_compress(&cinfo);
      report(file, size);
    }
  }
  if (from.mem)
    jpeg_destroy_decompress(&from);
  jpeg_destroy_compress(&cinfo);
  free(file);
}

int main(void)
{
  static const int bad[] = { 0, -1, MAX_SAMP_FACTOR + 1, 1000 };
  static const struct image others[] = {
    { ROWS, 1, { { 1, 1 } }, NOTHING },
    { ROWS, 1, { { 2, 2 } }, NOTHING },
    { ROWS, 1, { { 4, 4 } }, NOTHING },
    { ROWS, 4, { { 1, 1 }, { 1, 1 }, { 1, 1 }, { 1, 1 } }, NOTHING },
    { ROWS, 4, { { 4, 4 }, { 1, 1 }, { 1, 1 }, { 4, 4 } }, NOTHING },
    { RAW, 1, { { 1, 1 } }, NOTHING },
    { RAW, 1, { { 2, 2 } }, NOTHING },
    { RAW, 1, { { 3, 4 } }, NOTHING },
    { RAW, 2, { { 1, 1 }, { 1, 1 } }, NOTHING },
    { RAW, 4, { { 1, 1 }, { 1, 1 }, { 1, 1 }, { 1, 1 } }, NOTHING },
    { RAW, 4, { { 2, 1 }, { 1, 1 }, { 1, 1 }, { 2, 1 } }, NOTHING },
    { RAW12, 1, { { 1, 1 } }, NOTHING },
    { ROWS, 3, { { 2, 2 }, { 1, 1 }, { 1, 1 } }, LOSSLESS },
    { ROWS, 3, { { 4, 4 }, { 1, 1 }, { 1, 1 } }, LOSSLESS },
    { RAW, 3, { { 1, 1 }, { 1, 1 }, { 1, 1 } }, LOSSLESS },
    { RAW, 3, { { 2, 2 }, { 1, 1 }, { 1, 1 } }, OTHER_FACTORS_BEFORE_FINISH },
    { ROWS, 3, { { 4, 4 }, { 1, 1 }, { 1, 1 } }, SCAN_FOR_EACH_COMPONENT },
    { ROWS, 4, { { 4, 2 }, { 1, 1 }, { 1, 1 }, { 1, 1 } },
      SCAN_FOR_EACH_COMPONENT },
    { ROWS, 4, { { 2, 4 }, { 1, 1 }, { 1, 1 }, { 1, 1 } },
      SCAN_FOR_EACH_COMPONENT },
    { COEFFICIENTS, 3, { { 2, 2 }, { 1, 1 }, { 1, 1 } }, NOTHING }
  };
  struct image image;
  int input, h, v, chroma_h, chroma_v, i, j;

  memset(&image, 0, sizeof(image));
  image.components = 3;
  for (input = ROWS; input <= RAW12; input++)
    for (h = 1; h <= MAX_SAMP_FACTOR; h++)
      for (v = 1; v <= MAX_SAMP_FACTOR; v++)
        for (chroma_h = 1; chroma_h <= 2; chroma_h++)
          for (chroma_v = 1; chroma_v <= 2; chroma_v++) {
            image.input = (enum input)input;
            image.factors[0][0] = h;
            image.factors[0][1] = v;
            image.factors[1][0] = image.factors[2][0] = chroma_h;
            image.factors[1][1] = image.factors[2][1] = chroma_v;
            one(&image);
          }
  for (input = ROWS; input <= COEFFICIENTS; input++)
    for (i = 0; i < 4; i++)
      for (j = 0; j < 4; j++) {
        image.input = (enum input)input;
        image.factors[0][0] = image.factors[0][1] = 2;
        image.factors[1][0] = image.factors[1][1] = 1;
        image.factors[2][0] = image.factors[2][1] = 1;
        image.factors[i / 2 * 2][i % 2] = bad[j];
        one(&image);
      }
  for (i = 0; i < (int)(sizeof(others) / sizeof(others[0])); i++)
    one(&others[i]);
  return 0;
}
