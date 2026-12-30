/*
 * P4-299 C oracle: what a decompressor keeps from one image to the next.
 *
 * `default_decompress_parms` (`jdapimin.c`) sets every decompression option
 * once for each datastream, when `jpeg_consume_input` meets its first SOS.
 * This program leaves each option set after a first image, reads the header of
 * a second one in every way there is, prints the options it finds, and
 * decompresses with them into rows that are sized for the defaults:
 * `image_width` pixels of the default colour space.
 *
 * It is built twice, against stock libjpeg and against this crate's library
 * (`tests/capi_p4_299_header_defaults.rs`), and both have to print the same.
 *
 * Usage: header_defaults_oracle <first.jpg> <tables.jpg> <second.jpg>...
 */

#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>
#include <jerror.h>

#define STEP  100
#define GUARD  8192
#define UNTOUCHED  0xA5

struct error_mgr {
  struct jpeg_error_mgr pub;
  jmp_buf jump;
};

static void error_exit(j_common_ptr cinfo)
{
  longjmp(((struct error_mgr *)cinfo->err)->jump, 1);
}

static void output_message(j_common_ptr cinfo)
{
  (void)cinfo;
}

struct file {
  unsigned char *bytes;
  size_t size;
};

static struct file read_file(const char *path)
{
  struct file result = { NULL, 0 };
  FILE *file = fopen(path, "rb");
  long length;

  if (!file || fseek(file, 0, SEEK_END) != 0 || (length = ftell(file)) <= 0 ||
      fseek(file, 0, SEEK_SET) != 0) {
    fprintf(stderr, "cannot read %s\n", path);
    exit(1);
  }
  result.size = (size_t)length;
  result.bytes = (unsigned char *)malloc(result.size);
  if (!result.bytes ||
      fread(result.bytes, 1, result.size, file) != result.size) exit(1);
  fclose(file);
  return result;
}

/* A source that hands out STEP bytes at a time and suspends in between. */
struct slow_source {
  struct jpeg_source_mgr pub;
  const unsigned char *end;
  size_t skip;
};

static void init_source(j_decompress_ptr cinfo)
{
  (void)cinfo;
}

static boolean fill_input_buffer(j_decompress_ptr cinfo)
{
  (void)cinfo;
  return FALSE;
}

static void take(struct slow_source *src)
{
  size_t now = src->skip < src->pub.bytes_in_buffer ?
               src->skip : src->pub.bytes_in_buffer;

  src->pub.next_input_byte += now;
  src->pub.bytes_in_buffer -= now;
  src->skip -= now;
}

static void skip_input_data(j_decompress_ptr cinfo, long num_bytes)
{
  struct slow_source *src = (struct slow_source *)cinfo->src;

  if (num_bytes <= 0) return;
  src->skip += (size_t)num_bytes;
  take(src);
}

static void term_source(j_decompress_ptr cinfo)
{
  (void)cinfo;
}

static struct jpeg_decompress_struct cinfo;
static struct error_mgr jerr;
static struct slow_source slow;

static void slow_src(struct file file)
{
  memset(&slow, 0, sizeof(slow));
  slow.pub.init_source = init_source;
  slow.pub.fill_input_buffer = fill_input_buffer;
  slow.pub.skip_input_data = skip_input_data;
  slow.pub.resync_to_restart = jpeg_resync_to_restart;
  slow.pub.term_source = term_source;
  slow.pub.next_input_byte = file.bytes;
  slow.end = file.bytes + file.size;
  cinfo.src = &slow.pub;
}

/* STEP more bytes arrive. Returns 0 if there are none left, or if the source
 * is one that had them all from the start. */
static int more(void)
{
  size_t left;

  if (cinfo.src != &slow.pub) return 0;
  left = (size_t)(slow.end - slow.pub.next_input_byte) -
         slow.pub.bytes_in_buffer;
  if (left == 0) return 0;
  slow.pub.bytes_in_buffer += left < STEP ? left : STEP;
  take(&slow);
  return 1;
}

static void feed(void)
{
  if (more()) return;
  fprintf(stderr, "the source ran dry\n");
  exit(1);
}

/* One option each, and then all of them. */
static const char *const options[] = {
  "nothing", "scale 2/1", "scale 1/2", "output_gamma", "buffered_image",
  "raw_data_out", "dct_method", "do_fancy_upsampling", "do_block_smoothing",
  "quantize_colors", "dither_mode", "two_pass_quantize",
  "desired_number_of_colors", "colormap", "enable_1pass_quant",
  "enable_external_quant", "enable_2pass_quant", "out_color_space",
  "everything"
};

#define EVERYTHING  18

static void set_option(int option)
{
  static JSAMPROW colormap[3];
  int all = option == EVERYTHING;

  if (all || option == 1) {
    cinfo.scale_num = 2;
    cinfo.scale_denom = 1;
  }
  if (option == 2) {
    cinfo.scale_num = 1;
    cinfo.scale_denom = 2;
  }
  if (all || option == 3) cinfo.output_gamma = 2.2;
  if (all || option == 4) cinfo.buffered_image = TRUE;
  if (all || option == 5) cinfo.raw_data_out = TRUE;
  if (all || option == 6) cinfo.dct_method = JDCT_IFAST;
  if (all || option == 7) cinfo.do_fancy_upsampling = FALSE;
  if (all || option == 8) cinfo.do_block_smoothing = FALSE;
  if (all || option == 9) cinfo.quantize_colors = TRUE;
  if (all || option == 10) cinfo.dither_mode = JDITHER_NONE;
  if (all || option == 11) cinfo.two_pass_quantize = FALSE;
  if (all || option == 12) cinfo.desired_number_of_colors = 16;
  if (all || option == 13) cinfo.colormap = colormap;
  if (all || option == 14) cinfo.enable_1pass_quant = TRUE;
  if (all || option == 15) cinfo.enable_external_quant = TRUE;
  if (all || option == 16) cinfo.enable_2pass_quant = TRUE;
  if (all || option == 17) cinfo.out_color_space = JCS_GRAYSCALE;
}

static void print_options(void)
{
  printf(" out %d scale %u/%u gamma %.1f buffered %d raw %d dct %d"
         " fancy %d smooth %d quantize %d dither %d two %d colors %d map %d"
         " enable %d%d%d",
         cinfo.out_color_space, cinfo.scale_num, cinfo.scale_denom,
         cinfo.output_gamma, cinfo.buffered_image,
         cinfo.raw_data_out, cinfo.dct_method, cinfo.do_fancy_upsampling,
         cinfo.do_block_smoothing, cinfo.quantize_colors, cinfo.dither_mode,
         cinfo.two_pass_quantize, cinfo.desired_number_of_colors,
         cinfo.colormap != NULL, cinfo.enable_1pass_quant,
         cinfo.enable_external_quant, cinfo.enable_2pass_quant);
}

static void read_header(void)
{
  while (jpeg_read_header(&cinfo, TRUE) == JPEG_SUSPENDED) feed();
}

/* The first image: its option is set where an application sets it, and used
 * where the ending allows that. An option that the library refuses, or that
 * leaves no rows to read, ends the image with an abort. */
static void first_image(struct file file, int option, const char *ending)
{
  unsigned char *rows;
  JSAMPROW row;

  jpeg_mem_src(&cinfo, file.bytes, (unsigned long)file.size);
  if (setjmp(jerr.jump)) {
    jpeg_abort_decompress(&cinfo);
    return;
  }
  read_header();
  set_option(option);
  if (!strcmp(ending, "header")) {
    jpeg_abort_decompress(&cinfo);
    return;
  }
  rows = (unsigned char *)calloc(1, 1 << 20);
  row = rows;
  jpeg_start_decompress(&cinfo);
  while (cinfo.output_scanline < cinfo.output_height &&
         (!strcmp(ending, "finish") || cinfo.output_scanline < 3))
    jpeg_read_scanlines(&cinfo, &row, 1);
  if (!strcmp(ending, "finish"))
    jpeg_finish_decompress(&cinfo);
  else
    jpeg_abort_decompress(&cinfo);
  free(rows);
}

/* The rest of an image whose header was read. Its row is sized for the
 * defaults, or from the published fields if this image has options. */
static void rest(int has_options)
{
  int components = cinfo.jpeg_color_space == JCS_GRAYSCALE ? 1 : 3;
  size_t size = (size_t)cinfo.image_width * components, i, past = 0;
  size_t block = size * 2 + GUARD;
  unsigned long long hash = 14695981039346656037ULL;
  unsigned char *image = (unsigned char *)malloc(block);
  JSAMPROW row = image;
  unsigned int lines = 0;

  memset(image, UNTOUCHED, block);
  if (setjmp(jerr.jump)) {
    printf(" error %d", jerr.pub.msg_code);
  } else {
    while (!jpeg_start_decompress(&cinfo)) feed();
    printf(" size %ux%ux%d", cinfo.output_width, cinfo.output_height,
           cinfo.output_components);
    if (has_options)
      size = (size_t)cinfo.output_width * cinfo.output_components;
    while (cinfo.output_scanline < cinfo.output_height) {
      if (jpeg_read_scanlines(&cinfo, &row, 1) == 0) {
        if (more()) continue;
        printf(" no row");
        break;
      }
      lines++;
      for (i = 0; i < size; i++) {
        hash ^= image[i];
        hash *= 1099511628211ULL;
      }
    }
    printf(" rows %u %016llx", lines, hash);
  }
  for (i = size; i < block; i++)
    if (image[i] != UNTOUCHED) past = i - size + 1;
  if (past > 0) printf(" %lu BYTES PAST THE ROW", (unsigned long)past);
  free(image);
}

static void trial(const char *name, struct file first, struct file tables,
                  struct file second, int option, const char *ending,
                  const char *way)
{
  printf("%s, %s left by %s, %s:", name, options[option], ending, way);
  memset(&cinfo, 0, sizeof(cinfo));
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = error_exit;
  jerr.pub.output_message = output_message;
  if (setjmp(jerr.jump)) {
    printf(" error %d before the header\n", jerr.pub.msg_code);
    jpeg_destroy_decompress(&cinfo);
    return;
  }
  jpeg_create_decompress(&cinfo);
  if (strcmp(ending, "nobody")) first_image(first, option, ending);
  if (setjmp(jerr.jump)) {
    printf(" error %d in the header\n", jerr.pub.msg_code);
    jpeg_destroy_decompress(&cinfo);
    return;
  }

  if (!strncmp(way, "tables", 6)) {
    /* No image, no SOS: the options stay as they are. */
    jpeg_mem_src(&cinfo, tables.bytes, (unsigned long)tables.size);
    if (!strcmp(way, "tables consumed")) {
      printf(" consume %d", jpeg_consume_input(&cinfo));
      jpeg_abort_decompress(&cinfo);
    } else {
      printf(" header %d", jpeg_read_header(&cinfo, FALSE));
    }
    print_options();
    printf(" then");
  }
  if (!strncmp(way, "slow", 4)) {
    slow_src(second);
    if (!strcmp(way, "slow consumed")) {
      while (jpeg_consume_input(&cinfo) != JPEG_REACHED_SOS) feed();
    } else {
      /* What is set while the header waits for input is overwritten. */
      while (jpeg_read_header(&cinfo, TRUE) == JPEG_SUSPENDED) {
        set_option(EVERYTHING);
        feed();
      }
    }
  } else {
    jpeg_mem_src(&cinfo, second.bytes, (unsigned long)second.size);
    if (!strcmp(way, "consumed")) {
      while (jpeg_consume_input(&cinfo) != JPEG_REACHED_SOS);
    } else {
      read_header();
    }
  }
  if (!strcmp(way, "set again")) {
    /* An option set for this image counts, also after another poll. */
    set_option(option);
    printf(" poll %d", jpeg_consume_input(&cinfo));
  }
  print_options();
  rest(!strcmp(way, "set again"));
  printf("\n");
  jpeg_destroy_decompress(&cinfo);
}

int main(int argc, char **argv)
{
  static const char *const endings[] = { "header", "rows", "finish" };
  static const char *const ways[] = {
    "read", "consumed", "slow", "slow consumed"
  };
  struct file first, tables, second;
  int i, option;
  size_t ending, way;

  if (argc < 4) {
    fprintf(stderr, "usage: %s <first.jpg> <tables.jpg> <second.jpg>...\n",
            argv[0]);
    return 1;
  }
  first = read_file(argv[1]);
  tables = read_file(argv[2]);
  for (i = 3; i < argc; i++) {
    const char *name = strrchr(argv[i], '/');

    name = name ? name + 1 : argv[i];
    second = read_file(argv[i]);
    for (option = 0; option <= EVERYTHING; option++) {
      for (ending = 0; ending < 3; ending++)
        for (way = 0; way < 4; way++)
          trial(name, first, tables, second, option, endings[ending],
                ways[way]);
      /* Stock libjpeg changes the quantization fields itself at the start, so
       * what is left over is compared for an image that was not started. */
      trial(name, first, tables, second, option, "header", "tables");
      trial(name, first, tables, second, option, "header", "tables consumed");
      trial(name, first, tables, second, option, "nobody", "set again");
      trial(name, first, tables, second, option, "header", "set again");
    }
    free(second.bytes);
  }
  free(first.bytes);
  free(tables.bytes);
  return 0;
}
