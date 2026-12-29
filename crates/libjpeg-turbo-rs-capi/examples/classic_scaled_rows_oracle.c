/*
 * P4-353 C oracle: the size stock libjpeg publishes for a scaled, converted,
 * cropped or partly skipped decompression, and the rows it then serves.
 *
 * Each `<workdir>/<label>.jpg` is decompressed once for every request listed
 * in `<workdir>/requests`, one request to a line:
 *
 *   <mode> <out_color_space> <scale_num> <scale_denom>
 *
 * `out_color_space` is a J_COLOR_SPACE value, or -1 to keep the default. The
 * modes are:
 *
 *   rows       jpeg_calc_output_dimensions, start, one row to a call
 *   all        start, then every remaining row in one call
 *   skip       as `rows`, but rows 2 to 6 are skipped
 *   buffered   buffered-image mode, one output pass at the end of the input
 *   slow       as `rows`, from a source that suspends every 100 bytes
 *   slowbuf    as `buffered`, from that source
 *   raw        as `rows`, with raw_data_out set
 *   quantize   as `rows`, with quantize_colors set
 *   dither     as `rows`, with dither_mode as jpeg_read_header leaves it
 *   declared   as `rows`, with jpeg_color_space set to out_color_space too,
 *              as libtiff does to switch the colour conversion off
 *   crop       as `rows`, from the second iMCU column to the middle of the
 *              rest (nothing is cropped if the image has one iMCU column)
 *   cropwhole, cropnone, cropwide, cropnull, cropearly, croplate
 *              as `rows`, with a window of the whole width, of width 0, one
 *              column past the right edge, or without an address for its
 *              column; and one before the start or after the first row
 *   tables     as `all`, from a header that may hold tables only
 *   readfirst  as `rows`, but the first row is asked for before the start
 *   startfirst, startagain, startended, startpass
 *              as `rows`, with a start before the header, after the first row
 *              or after the finish; and, in buffered-image mode, inside the
 *              output pass
 *   calcfirst, calclate, calcended, calcpass
 *              the same with the dimensions calculated there once more
 *   calcwait   as `slow`, with the dimensions calculated while the start of a
 *              file with several scans waits for the rest of it
 *
 * A row holds `output_width * output_components` samples, or two bytes to a
 * pixel for JCS_RGB565, whose dithering is switched off in every mode but
 * `dither`. A line is printed for each request:
 *
 *   <label> <request>: size <w>x<h>x<c> [window <x>+<w> of <output_width> ]
 *                      rows <n> <digest>
 *   <label> <request>: [size ... ][window ... ]error <msg_code> at <call>
 *
 * The size is the one published before the first row is read, and
 * JERR_BAD_STATE is followed by the state it names. The Rust mirror
 * (`tests/capi_p4_353_classic_scaled_rows.rs`) prints the same lines from
 * this crate's exports.
 *
 * Usage: classic_scaled_rows_oracle <workdir> <label>...
 */

#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>
#include <jerror.h>

#define STEP  100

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

/* A source over a complete stream that hands out STEP bytes at a time and
 * suspends in between: `fill_input_buffer` says there is nothing yet, and the
 * application makes more bytes available before it tries again. */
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

static void skip_input_data(j_decompress_ptr cinfo, long num_bytes)
{
  struct slow_source *src = (struct slow_source *)cinfo->src;
  size_t now;

  if (num_bytes <= 0) return;
  now = (size_t)num_bytes < src->pub.bytes_in_buffer ?
        (size_t)num_bytes : src->pub.bytes_in_buffer;
  src->pub.next_input_byte += now;
  src->pub.bytes_in_buffer -= now;
  src->skip += (size_t)num_bytes - now;
}

static void term_source(j_decompress_ptr cinfo)
{
  (void)cinfo;
}

/* More bytes arrive. Returns 0 when there are none left. */
static int feed(struct slow_source *src)
{
  size_t left = (size_t)(src->end - src->pub.next_input_byte) -
                src->pub.bytes_in_buffer;
  size_t more = left < STEP ? left : STEP, now;

  if (more == 0) return 0;
  src->pub.bytes_in_buffer += more;
  now = src->skip < src->pub.bytes_in_buffer ? src->skip :
                                              src->pub.bytes_in_buffer;
  src->pub.next_input_byte += now;
  src->pub.bytes_in_buffer -= now;
  src->skip -= now;
  return 1;
}

static unsigned char *read_file(const char *path, size_t *size)
{
  FILE *file = fopen(path, "rb");
  unsigned char *bytes;
  long length;

  if (!file) return NULL;
  if (fseek(file, 0, SEEK_END) != 0 || (length = ftell(file)) <= 0 ||
      fseek(file, 0, SEEK_SET) != 0) {
    fclose(file);
    return NULL;
  }
  bytes = (unsigned char *)malloc((size_t)length + 1);
  if (!bytes || fread(bytes, 1, (size_t)length, file) != (size_t)length) {
    free(bytes);
    fclose(file);
    return NULL;
  }
  fclose(file);
  bytes[length] = 0;
  *size = (size_t)length;
  return bytes;
}

#define FNV1A_START  14695981039346656037ULL

static unsigned long long fnv1a(unsigned long long hash,
                                const unsigned char *bytes, size_t size)
{
  size_t i;

  for (i = 0; i < size; i++) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

/* The state of one request that has to survive the longjmp. */
static struct jpeg_decompress_struct cinfo;
static struct error_mgr jerr;
static struct slow_source slow;
static const char *volatile call;
static volatile int published;
static unsigned char *volatile image;
static JSAMPROW *volatile rows;

/* A call that suspended: feed the source before the next try. */
static void again(void)
{
  if (feed(&slow)) return;
  printf("the source ran dry at %s\n", call);
  exit(1);
}

/* The window of the `crop` modes, if this is the mode's place for it. */
static void crop(const char *mode, const char *place)
{
  const char *kind = mode + 4;
  JDIMENSION x, width, whole = cinfo.output_width;

  if (strncmp(mode, "crop", 4)) return;
  if (strcmp(strcmp(kind, "early") && strcmp(kind, "late") ? "" : kind, place))
    return;
  /* `whole * 8 / image_width` is the scaled block size; the last column of
   * a small image may be the only one. */
  x = whole * 8 / cinfo.image_width * (JDIMENSION)cinfo.max_h_samp_factor;
  if (x >= whole) x = 0;
  width = x ? (whole - x + 1) / 2 : whole;
  if (!strcmp(kind, "whole")) {
    x = 0;
    width = whole;
  } else if (!strcmp(kind, "none"))
    width = 0;
  else if (!strcmp(kind, "wide"))
    width = whole - x + 1;
  call = "jpeg_crop_scanline";
  jpeg_crop_scanline(&cinfo, strcmp(kind, "null") ? &x : NULL, &width);
  printf("window %u+%u of %u ", x, width, cinfo.output_width);
}

/* The application's rows, sized from the published fields. Each starts at a
 * multiple of four, because the dither pattern depends on the address: in a
 * row that starts between two, the first pixel is converted on its own and
 * the pattern does not advance (PACK_NEED_ALIGNMENT, jdcol565.c). */
static size_t allocate_rows(void)
{
  size_t row_bytes = (size_t)cinfo.output_width *
                     (cinfo.out_color_space == JCS_RGB565 ?
                      2 : (size_t)cinfo.output_components);
  size_t pitch = (row_bytes + 3) / 4 * 4;
  JDIMENSION y;

  image = (unsigned char *)malloc(pitch * cinfo.output_height + 1);
  rows = (JSAMPROW *)malloc(sizeof(JSAMPROW) * (cinfo.output_height + 1));
  if (!image || !rows) exit(1);
  for (y = 0; y < cinfo.output_height; y++)
    rows[y] = image + pitch * y;
  return row_bytes;
}

static void calc(void)
{
  call = "jpeg_calc_output_dimensions";
  jpeg_calc_output_dimensions(&cinfo);
}

/* In mode `calcwait`. */
static int calculates_waiting;

static void start(void)
{
  call = "jpeg_start_decompress";
  while (!jpeg_start_decompress(&cinfo)) {
    if (calculates_waiting && jpeg_has_multiple_scans(&cinfo)) calc();
    again();
  }
}

static void decompress(const unsigned char *jpeg, size_t size,
                       const char *mode, int color_space, unsigned int num,
                       unsigned int denom)
{
  int is_slow = !strncmp(mode, "slow", 4) || !strcmp(mode, "calcwait");
  int buffered = !strcmp(mode, "buffered") || !strcmp(mode, "slowbuf") ||
                 !strcmp(mode, "startpass") || !strcmp(mode, "calcpass");
  int at_once = !strcmp(mode, "all") || !strcmp(mode, "tables");
  size_t row_bytes, row, served = 0;
  unsigned long long hash = FNV1A_START;
  JDIMENSION lines;

  calculates_waiting = !strcmp(mode, "calcwait");
  if (is_slow) {
    memset(&slow, 0, sizeof(slow));
    slow.pub.init_source = init_source;
    slow.pub.fill_input_buffer = fill_input_buffer;
    slow.pub.skip_input_data = skip_input_data;
    slow.pub.resync_to_restart = jpeg_resync_to_restart;
    slow.pub.term_source = term_source;
    slow.pub.next_input_byte = jpeg;
    slow.end = jpeg + size;
    cinfo.src = &slow.pub;
  } else {
    jpeg_mem_src(&cinfo, jpeg, (unsigned long)size);
  }
  if (!strcmp(mode, "startfirst")) start();
  if (!strcmp(mode, "calcfirst")) calc();
  call = "jpeg_read_header";
  while (jpeg_read_header(&cinfo, strcmp(mode, "tables") != 0) ==
         JPEG_SUSPENDED) again();
  if (color_space >= 0) cinfo.out_color_space = (J_COLOR_SPACE)color_space;
  if (!strcmp(mode, "declared")) cinfo.jpeg_color_space = cinfo.out_color_space;
  cinfo.scale_num = num;
  cinfo.scale_denom = denom;
  if (strcmp(mode, "dither")) cinfo.dither_mode = JDITHER_NONE;
  cinfo.buffered_image = buffered;
  cinfo.raw_data_out = !strcmp(mode, "raw");
  cinfo.quantize_colors = !strcmp(mode, "quantize");
  if (!at_once) {
    calc();
    printf("size %ux%ux%d ", cinfo.output_width, cinfo.output_height,
           cinfo.output_components);
    published = 1;
  }
  crop(mode, "early");
  if (!strcmp(mode, "readfirst")) {
    allocate_rows();
    call = "jpeg_read_scanlines";
    jpeg_read_scanlines(&cinfo, rows, 1);
  }
  start();
  if (!published)
    printf("size %ux%ux%d ", cinfo.output_width, cinfo.output_height,
           cinfo.output_components);
  published = 1;
  crop(mode, "");
  row_bytes = allocate_rows();
  if (buffered) {
    int result;

    call = "jpeg_consume_input";
    while ((result = jpeg_consume_input(&cinfo)) != JPEG_REACHED_EOI)
      if (result == JPEG_SUSPENDED) again();
    call = "jpeg_start_output";
    while (!jpeg_start_output(&cinfo, cinfo.input_scan_number)) again();
    if (!strcmp(mode, "startpass")) start();
    if (!strcmp(mode, "calcpass")) calc();
  }
  while (cinfo.output_scanline < cinfo.output_height) {
    if (!strcmp(mode, "skip") && cinfo.output_scanline == 2) {
      call = "jpeg_skip_scanlines";
      jpeg_skip_scanlines(&cinfo, 5);
      if (cinfo.output_scanline >= cinfo.output_height) break;
    }
    if (cinfo.output_scanline == 1) crop(mode, "late");
    if (cinfo.output_scanline == 1 && !strcmp(mode, "startagain")) start();
    if (cinfo.output_scanline == 1 && !strcmp(mode, "calclate")) calc();
    call = "jpeg_read_scanlines";
    lines = jpeg_read_scanlines(&cinfo, rows + served, at_once ?
                                cinfo.output_height - cinfo.output_scanline :
                                1);
    if (lines == 0) again();
    served += lines;
  }
  if (buffered) {
    call = "jpeg_finish_output";
    while (!jpeg_finish_output(&cinfo)) again();
  }
  call = "jpeg_finish_decompress";
  while (!jpeg_finish_decompress(&cinfo)) again();
  if (!strcmp(mode, "startended")) start();
  if (!strcmp(mode, "calcended")) calc();
  for (row = 0; row < served; row++)
    hash = fnv1a(hash, rows[row], row_bytes);
  printf("rows %lu %016llx\n", (unsigned long)served, hash);
}

int main(int argc, char **argv)
{
  char path[4096], *requests, *line;
  size_t size;
  int arg;

  if (argc < 3) {
    fprintf(stderr, "usage: %s <workdir> <label>...\n", argv[0]);
    return 2;
  }
  snprintf(path, sizeof(path), "%s/requests", argv[1]);
  requests = (char *)read_file(path, &size);
  if (!requests) {
    fprintf(stderr, "cannot read %s\n", path);
    return 1;
  }
  for (arg = 2; arg < argc; arg++) {
    unsigned char *jpeg;

    snprintf(path, sizeof(path), "%s/%s.jpg", argv[1], argv[arg]);
    jpeg = read_file(path, &size);
    if (!jpeg) {
      fprintf(stderr, "cannot read %s\n", path);
      return 1;
    }
    for (line = requests; *line; line = strchr(line, '\n') + 1) {
      char mode[16];
      int color_space;
      unsigned int num, denom;

      if (sscanf(line, "%15s %d %u %u", mode, &color_space, &num,
                 &denom) != 4) {
        fprintf(stderr, "bad request: %s\n", line);
        return 1;
      }
      printf("%s %s %d %u %u: ", argv[arg], mode, color_space, num, denom);
      published = 0;
      image = NULL;
      rows = NULL;
      memset(&cinfo, 0, sizeof(cinfo));
      cinfo.err = jpeg_std_error(&jerr.pub);
      jerr.pub.error_exit = error_exit;
      jerr.pub.output_message = output_message;
      jpeg_create_decompress(&cinfo);
      if (setjmp(jerr.jump) == 0)
        decompress(jpeg, size, mode, color_space, num, denom);
      else if (jerr.pub.msg_code == JERR_BAD_STATE)
        printf("error %d (%d) at %s\n", jerr.pub.msg_code,
               jerr.pub.msg_parm.i[0], call);
      else
        printf("error %d at %s\n", jerr.pub.msg_code, call);
      jpeg_destroy_decompress(&cinfo);
      free(image);
      free((void *)rows);
    }
    free(jpeg);
  }
  free(requests);
  return 0;
}
