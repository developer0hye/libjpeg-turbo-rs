/*
 * P4-390: what a call that ends in longjmp leaves in the heap.
 *
 * An application's error_exit usually leaves with longjmp, and so may the functions
 * of its source or destination, for example when the disk is full. What the library
 * holds at that moment is lost, unless it belongs to the object.
 *
 * The program does each thing again and again and prints the cases after which more
 * of the heap is in use than before. `tests/capi_p4_390_longjmp_leak.rs` builds it
 * against this crate's library, and against stock libjpeg-turbo to show that the
 * program itself loses nothing. With an argument it writes one file to a destination
 * that aborts the compressor and goes on instead.
 */

#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__APPLE__)
#include <malloc/malloc.h>
#else
#include <malloc.h>
#endif

#include <jpeglib.h>
#include <jerror.h>

#define WIDTH 100
#define HEIGHT 75
#define MOST_BYTES 40000

#define REPETITIONS 10

/* The last two deliver pieces. At the end of the data one adds an EOI, and the
 * other one raises an error. */
enum source { MEMORY, STREAM, PIECES, RAISING };
enum way { ROWS, RAW, BUFFERED, COEFFICIENTS };
enum coding { BASELINE, OPTIMIZED, PROGRESSIVE, RAW_DATA, TRANSCODED, TABLES };

static const char *const source_names[] = { "memory", "stream", "pieces", "raising" };
static const char *const way_names[] = { "rows", "raw", "buffered", "coefficients" };
static const char *const coding_names[] = {
  "baseline", "optimized", "progressive", "raw data", "transcoded", "tables"
};

static jmp_buf failed;
static const unsigned char *next_byte, *end_of_data;
static JOCTET staging[100];
static long room;
static unsigned long checksum;
static int cases, failures;

static size_t heap_in_use(void)
{
#if defined(__APPLE__)
  malloc_statistics_t heap;

  malloc_zone_statistics(NULL, &heap);
  return heap.size_in_use;
#else
  struct mallinfo2 heap = mallinfo2();

  return heap.uordblks + heap.hblkhd;
#endif
}

static void on_error(j_common_ptr cinfo)
{
  (void)cinfo;
  longjmp(failed, 1);
}

static void no_message(j_common_ptr cinfo)
{
  (void)cinfo;
}

static void nothing(j_decompress_ptr cinfo)
{
  (void)cinfo;
}

/* The next 100 bytes, and an EOI behind the last ones. */
static boolean next_piece(j_decompress_ptr cinfo)
{
  static const JOCTET eoi[] = { 0xFF, JPEG_EOI };
  size_t left = (size_t)(end_of_data - next_byte);
  size_t piece = left < 100 ? left : 100;

  if (left == 0 && cinfo->client_data != NULL)
    ERREXIT(cinfo, JERR_INPUT_EOF);
  cinfo->src->next_input_byte = left > 0 ? next_byte : eoi;
  cinfo->src->bytes_in_buffer = left > 0 ? piece : sizeof(eoi);
  next_byte += piece;
  return TRUE;
}

static void skip(j_decompress_ptr cinfo, long bytes)
{
  while (bytes > (long)cinfo->src->bytes_in_buffer) {
    bytes -= (long)cinfo->src->bytes_in_buffer;
    next_piece(cinfo);
  }
  if (bytes > 0) {
    cinfo->src->next_input_byte += bytes;
    cinfo->src->bytes_in_buffer -= bytes;
  }
}

static void read_rows(j_decompress_ptr cinfo)
{
  static JSAMPLE row[WIDTH * 4];
  JSAMPROW rows[1] = { row };

  while (cinfo->output_scanline < cinfo->output_height)
    if (jpeg_read_scanlines(cinfo, rows, 1) == 0)
      return;
}

static void read_raw_rows(j_decompress_ptr cinfo)
{
  static JSAMPLE samples[2 * WIDTH];
  JSAMPROW rows[4 * DCTSIZE];
  JSAMPARRAY planes[4] = { rows, rows, rows, rows };
  int i;

  for (i = 0; i < 4 * DCTSIZE; i++)
    rows[i] = samples;
  while (cinfo->output_scanline < cinfo->output_height)
    if (jpeg_read_raw_data(cinfo, planes, 4 * DCTSIZE) == 0)
      return;
}

static void read_all(j_decompress_ptr cinfo, enum way way)
{
  if (jpeg_read_header(cinfo, TRUE) != JPEG_HEADER_OK)
    return;
  if (way == COEFFICIENTS) {
    if (jpeg_read_coefficients(cinfo) == NULL)
      return;
  } else {
    cinfo->raw_data_out = way == RAW;
    cinfo->buffered_image = way == BUFFERED;
    if (!jpeg_start_decompress(cinfo))
      return;
    if (way == BUFFERED)
      jpeg_start_output(cinfo, cinfo->input_scan_number);
    if (way == RAW)
      read_raw_rows(cinfo);
    else
      read_rows(cinfo);
    if (way == BUFFERED)
      jpeg_finish_output(cinfo);
  }
  jpeg_finish_decompress(cinfo);
}

/* Returns whether the read failed. */
static int read_file(enum source source, enum way way,
                     const unsigned char *data, unsigned long size)
{
  struct jpeg_decompress_struct cinfo;
  struct jpeg_error_mgr jerr;
  struct jpeg_source_mgr pieces;
  FILE *volatile stream = NULL;
  volatile int has_failed = 1;

  cinfo.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  jerr.output_message = no_message;
  jpeg_create_decompress(&cinfo);
  if (!setjmp(failed)) {
    if (source == MEMORY) {
      jpeg_mem_src(&cinfo, data, size);
    } else if (source == STREAM) {
      stream = tmpfile();
      fwrite(data, 1, size, stream);
      rewind(stream);
      jpeg_stdio_src(&cinfo, stream);
    } else {
      pieces.init_source = nothing;
      pieces.fill_input_buffer = next_piece;
      pieces.skip_input_data = skip;
      pieces.resync_to_restart = jpeg_resync_to_restart;
      pieces.term_source = nothing;
      pieces.next_input_byte = NULL;
      pieces.bytes_in_buffer = 0;
      next_byte = data;
      end_of_data = data + size;
      cinfo.src = &pieces;
      cinfo.client_data = source == RAISING ? &pieces : NULL;
    }
    read_all(&cinfo, way);
    has_failed = 0;
  }
  jpeg_destroy_decompress(&cinfo);
  if (stream != NULL)
    fclose(stream);
  return has_failed;
}

static void check_reads(const char *name, const unsigned char *data,
                        unsigned long size)
{
  enum source source;
  enum way way;
  size_t before, after;
  int i;

  for (source = MEMORY; source <= RAISING; source++) {
    for (way = ROWS; way <= COEFFICIENTS; way++) {
      /* What the first reads allocate once stays. */
      for (i = 0; i < 2; i++)
        read_file(source, way, data, size);
      before = heap_in_use();
      for (i = 0; i < REPETITIONS; i++)
        failures += read_file(source, way, data, size);
      after = heap_in_use();
      cases++;
      if (after > before)
        printf("LEAK %s of %lu bytes, %s, %s: %lu bytes\n", name, size,
               source_names[source], way_names[way], (unsigned long)(after - before));
    }
  }
}

static void more_room(j_compress_ptr cinfo)
{
  if (room <= 0)
    ERREXIT(cinfo, JERR_FILE_WRITE);
  room -= (long)sizeof(staging);
  cinfo->dest->next_output_byte = staging;
  cinfo->dest->free_in_buffer = sizeof(staging);
}

static boolean next_buffer(j_compress_ptr cinfo)
{
  more_room(cinfo);
  return TRUE;
}

static void write_all_rows(j_compress_ptr cinfo)
{
  static JSAMPLE samples[WIDTH * 3];
  JSAMPROW rows[2 * DCTSIZE];
  JSAMPARRAY planes[3] = { rows, rows, rows };
  int i;

  for (i = 0; i < 2 * DCTSIZE; i++)
    rows[i] = samples;
  while (cinfo->next_scanline < cinfo->image_height) {
    if (cinfo->raw_data_in)
      jpeg_write_raw_data(cinfo, planes, 2 * DCTSIZE);
    else
      jpeg_write_scanlines(cinfo, rows, 1);
  }
}

static boolean add_and_abort(j_compress_ptr cinfo)
{
  size_t i;

  for (i = 0; i < sizeof(staging) - cinfo->dest->free_in_buffer; i++)
    checksum = checksum * 31 + staging[i];
  cinfo->dest->next_output_byte = staging;
  cinfo->dest->free_in_buffer = sizeof(staging);
  if (cinfo->client_data != NULL)
    jpeg_abort_compress(cinfo);
  return TRUE;
}

static void start_or_end(j_compress_ptr cinfo)
{
  add_and_abort(cinfo);
}

static unsigned long checksum_of_file(int aborting)
{
  struct jpeg_compress_struct cinfo;
  struct jpeg_error_mgr jerr;
  struct jpeg_destination_mgr destination;

  checksum = 0;
  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_compress(&cinfo);
  destination.init_destination = start_or_end;
  destination.empty_output_buffer = add_and_abort;
  destination.term_destination = start_or_end;
  destination.free_in_buffer = sizeof(staging);
  cinfo.dest = &destination;
  cinfo.image_width = 96;
  cinfo.image_height = 64;
  cinfo.input_components = 3;
  cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&cinfo);
  cinfo.client_data = NULL;
  jpeg_start_compress(&cinfo, TRUE);
  write_all_rows(&cinfo);
  cinfo.client_data = aborting ? &cinfo : NULL;
  jpeg_finish_compress(&cinfo);
  jpeg_destroy_compress(&cinfo);
  return checksum;
}

/* Write a file, or the tables or coefficients of one, to a destination that has
 * room for so many bytes. Returns whether that failed. */
static int write_to(long bytes, enum coding coding, const unsigned char *file,
                    unsigned long size)
{
  struct jpeg_decompress_struct source;
  struct jpeg_compress_struct cinfo;
  struct jpeg_error_mgr jerr;
  struct jpeg_destination_mgr destination;
  jvirt_barray_ptr *coefficients;
  volatile int has_failed = 1;

  room = bytes;
  source.err = cinfo.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  jerr.output_message = no_message;
  jpeg_create_decompress(&source);
  jpeg_create_compress(&cinfo);
  destination.init_destination = more_room;
  destination.empty_output_buffer = next_buffer;
  destination.term_destination = more_room;
  destination.next_output_byte = NULL;
  destination.free_in_buffer = 0;
  cinfo.dest = &destination;
  if (!setjmp(failed)) {
    cinfo.image_width = 96;
    cinfo.image_height = 64;
    cinfo.input_components = 3;
    cinfo.in_color_space = JCS_RGB;
    jpeg_set_defaults(&cinfo);
    cinfo.optimize_coding = coding == OPTIMIZED;
    cinfo.raw_data_in = coding == RAW_DATA;
    if (coding == PROGRESSIVE)
      jpeg_simple_progression(&cinfo);
    if (coding == TRANSCODED) {
      jpeg_mem_src(&source, file, size);
      jpeg_read_header(&source, TRUE);
      coefficients = jpeg_read_coefficients(&source);
      jpeg_copy_critical_parameters(&source, &cinfo);
      jpeg_write_coefficients(&cinfo, coefficients);
      jpeg_write_marker(&cinfo, JPEG_COM, (const JOCTET *)"text", 4);
      jpeg_finish_compress(&cinfo);
    } else if (coding == TABLES) {
      jpeg_write_tables(&cinfo);
    } else {
      jpeg_start_compress(&cinfo, TRUE);
      write_all_rows(&cinfo);
      jpeg_finish_compress(&cinfo);
    }
    has_failed = 0;
  }
  jpeg_destroy_compress(&cinfo);
  jpeg_destroy_decompress(&source);
  return has_failed;
}

static void check_writes(const unsigned char *file, unsigned long size)
{
  static const long rooms[] = { 0, 100, 300, 1000000 };
  enum coding coding;
  size_t before, after;
  int i, k;

  for (coding = BASELINE; coding <= TABLES; coding++) {
    for (k = 0; k < (int)(sizeof(rooms) / sizeof(rooms[0])); k++) {
      for (i = 0; i < 2; i++)
        write_to(rooms[k], coding, file, size);
      before = heap_in_use();
      for (i = 0; i < REPETITIONS; i++)
        failures += write_to(rooms[k], coding, file, size);
      after = heap_in_use();
      cases++;
      if (after > before)
        printf("LEAK %s with room for %ld bytes: %lu bytes\n", coding_names[coding],
               rooms[k], (unsigned long)(after - before));
    }
  }
}

static unsigned long write_file(int progressive, unsigned char *file)
{
  JSAMPLE row[WIDTH * 3];
  JSAMPROW rows[1] = { row };
  struct jpeg_compress_struct cinfo;
  struct jpeg_error_mgr jerr;
  unsigned long size = MOST_BYTES;
  unsigned int noise = 1;
  int i;

  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_compress(&cinfo);
  jpeg_mem_dest(&cinfo, &file, &size);
  cinfo.image_width = WIDTH;
  cinfo.image_height = HEIGHT;
  cinfo.input_components = 3;
  cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&cinfo);
  if (progressive)
    jpeg_simple_progression(&cinfo);
  jpeg_start_compress(&cinfo, TRUE);
  while (cinfo.next_scanline < HEIGHT) {
    for (i = 0; i < WIDTH * 3; i++) {
      noise = noise * 1103515245 + 12345;
      row[i] = (JSAMPLE)(noise >> 16);
    }
    jpeg_write_scanlines(&cinfo, rows, 1);
  }
  jpeg_finish_compress(&cinfo);
  jpeg_destroy_compress(&cinfo);
  return size;
}

/* The segments of the header with the marker, or the others with what follows
 * them, between an SOI and an EOI. */
static unsigned long take(const unsigned char *file, unsigned long size,
                          int marker, int others, unsigned char *out)
{
  unsigned long at = 2, next, length = 2;

  memcpy(out, file, 2);
  for (; file[at + 1] != 0xDA; at = next) {
    next = at + 2 + file[at + 2] * 256UL + file[at + 3];
    if ((file[at + 1] == marker) != others) {
      memcpy(out + length, file + at, next - at);
      length += next - at;
    }
  }
  if (others) {
    memcpy(out + length, file + at, size - at);
    return length + size - at;
  }
  memcpy(out + length, file + size - 2, 2);
  return length + 2;
}

int main(int argc, char **argv)
{
  static unsigned char file[MOST_BYTES], other[MOST_BYTES];
  unsigned long size;
  int progressive, part;

  (void)argv;
  if (argc > 1) {
    puts(checksum_of_file(0) == checksum_of_file(1) ? "the same file" : "another file");
    return 0;
  }
  for (progressive = 0; progressive <= 1; progressive++) {
    size = write_file(progressive, file);
    for (part = 1; part <= 16; part++)
      check_reads(progressive ? "progressive" : "sequential", file, size * part / 16);
    check_reads("tables", other, take(file, size, 0xDB, 0, other));
    check_reads("no-tables", other, take(file, size, 0xDB, 1, other));
    check_writes(file, size);
  }
  printf("%d cases, %d of %d calls failed\n", cases, failures, REPETITIONS * cases);
  return 0;
}
