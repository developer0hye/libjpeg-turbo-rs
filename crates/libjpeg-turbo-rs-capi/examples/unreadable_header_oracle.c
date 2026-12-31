/*
 * P4-379: what jpeg_read_header says to data that has no JPEG header or ends
 * early.
 *
 * One line for each case: the source, the data, how many bytes of it there are,
 * and the error or the return value with what the header says. The program is
 * built against stock libjpeg-turbo and against this crate's library, and
 * `tests/capi_p4_379_unreadable_header.rs` compares the two outputs. The JPEG
 * files are in the folder of the first argument. A second one writes them there,
 * for which stock is used.
 */

#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>
#include <jerror.h>

/* Three sources whose data ends, and one that waits for more. */
enum source { WHOLE, STREAM, BYTES, ARRIVING };

static const char *const source_names[] = { "whole", "stream", "bytes", "arriving" };

static jmp_buf failed;
static FILE *stream;
static struct jpeg_source_mgr own_source;
static const unsigned char *first_byte, *next_byte, *end_of_data;

static void on_error(j_common_ptr cinfo)
{
  printf("error %d", cinfo->err->msg_code);
  if (cinfo->err->msg_code == JERR_NO_SOI)
    printf(" 0x%02x 0x%02x after %ld bytes", cinfo->err->msg_parm.i[0],
           cinfo->err->msg_parm.i[1],
           stream != NULL ? ftell(stream) : (long)(next_byte - first_byte));
  printf("\n");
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

static boolean wait_for_more(j_decompress_ptr cinfo)
{
  (void)cinfo;
  return FALSE;
}

/* A buffer of one byte, so that every byte is the last one of a buffer. */
static boolean one_more_byte(j_decompress_ptr cinfo)
{
  static const JOCTET eoi[] = { 0xFF, JPEG_EOI };
  int left = next_byte < end_of_data;

  cinfo->src->next_input_byte = left ? next_byte++ : eoi;
  cinfo->src->bytes_in_buffer = left ? 1 : 2;
  return TRUE;
}

static void skip(j_decompress_ptr cinfo, long bytes)
{
  while (bytes > (long)cinfo->src->bytes_in_buffer) {
    bytes -= (long)cinfo->src->bytes_in_buffer;
    cinfo->src->bytes_in_buffer = 0;
    if (!cinfo->src->fill_input_buffer(cinfo))
      return;
  }
  if (bytes > 0) {
    cinfo->src->next_input_byte += bytes;
    cinfo->src->bytes_in_buffer -= bytes;
  }
}

static void read_header(enum source source, const char *name,
                        const unsigned char *data, unsigned long size)
{
  struct jpeg_decompress_struct cinfo;
  struct jpeg_error_mgr jerr;
  jpeg_saved_marker_ptr marker;
  int result;

  printf("%s %s %lu: ", source_names[source], name, size);
  first_byte = next_byte = data;
  end_of_data = data + size;
  cinfo.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  jerr.output_message = no_message;
  jpeg_create_decompress(&cinfo);
  jpeg_save_markers(&cinfo, JPEG_APP0 + 1, 0xFFFF);
  jpeg_save_markers(&cinfo, JPEG_COM, 0xFFFF);
  if (!setjmp(failed)) {
    if (source == WHOLE) {
      jpeg_mem_src(&cinfo, data, size);
    } else if (source == STREAM) {
      stream = tmpfile();
      fwrite(data, 1, size, stream);
      rewind(stream);
      jpeg_stdio_src(&cinfo, stream);
    } else {
      own_source.init_source = nothing;
      own_source.fill_input_buffer = source == BYTES ? one_more_byte : wait_for_more;
      own_source.skip_input_data = skip;
      own_source.resync_to_restart = jpeg_resync_to_restart;
      own_source.term_source = nothing;
      own_source.next_input_byte = data;
      own_source.bytes_in_buffer = source == BYTES ? 0 : size;
      cinfo.src = &own_source;
    }
    result = jpeg_read_header(&cinfo, TRUE);
    printf("returned %d", result);
    if (result == JPEG_HEADER_OK) {
      printf(" %ux%u %d %d", cinfo.image_width, cinfo.image_height,
             cinfo.progressive_mode, jpeg_has_multiple_scans(&cinfo));
      for (marker = cinfo.marker_list; marker != NULL; marker = marker->next)
        printf(" 0x%02x:%u", marker->marker, marker->data_length);
    }
    printf("\n");
  }
  jpeg_destroy_decompress(&cinfo);
  if (stream != NULL)
    fclose(stream);
  stream = NULL;
}

/* An 8x8 picture in one scan, in three, or in progressive ones. */
enum scans { ONE, THREE, PROGRESSIVE };

static const char *const scans_names[] = { "jpeg", "three-scans", "progressive" };

static FILE *open_file(const char *folder, enum scans scans, const char *mode)
{
  char path[1024];
  FILE *file;

  snprintf(path, sizeof(path), "%s/%s.jpg", folder, scans_names[scans]);
  file = fopen(path, mode);
  if (file == NULL) {
    perror(path);
    exit(1);
  }
  return file;
}

static void write_file(const char *folder, enum scans scans)
{
  static const jpeg_scan_info three[] = {
    { 1, { 0 }, 0, 63, 0, 0 }, { 1, { 1 }, 0, 63, 0, 0 }, { 1, { 2 }, 0, 63, 0, 0 }
  };
  static const JOCTET thumbnail[] = "Exif\0\0\377\330\377\331";
  JSAMPLE row[8 * 3] = { 0 };
  JSAMPROW rows[1] = { row };
  struct jpeg_compress_struct cinfo;
  struct jpeg_error_mgr jerr;
  FILE *file = open_file(folder, scans, "wb");

  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_compress(&cinfo);
  jpeg_stdio_dest(&cinfo, file);
  cinfo.image_width = cinfo.image_height = 8;
  cinfo.input_components = 3;
  cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&cinfo);
  if (scans == THREE) {
    cinfo.scan_info = three;
    cinfo.num_scans = 3;
  } else if (scans == PROGRESSIVE) {
    jpeg_simple_progression(&cinfo);
  }
  jpeg_start_compress(&cinfo, TRUE);
  jpeg_write_marker(&cinfo, JPEG_APP0 + 1, thumbnail, sizeof(thumbnail) - 1);
  jpeg_write_marker(&cinfo, JPEG_COM, (const JOCTET *)"text", 4);
  while (cinfo.next_scanline < 8)
    jpeg_write_scanlines(&cinfo, rows, 1);
  jpeg_finish_compress(&cinfo);
  jpeg_destroy_compress(&cinfo);
  fclose(file);
}

/* The file with bytes in front of each segment of its header that belong to
 * none: a stuffed 0xFF, RST0 and TEM among them. */
static unsigned long add_garbage(const unsigned char *file, unsigned long size,
                                 unsigned char *out)
{
  static const unsigned char garbage[] = { 0, 0xFF, 0, 7, 0xFF, 0xD0, 0xFF, 1 };
  unsigned long at = 2, next, length = 2;
  int in_header = 1;

  memcpy(out, file, 2);
  while (in_header) {
    in_header = file[at + 1] != 0xDA;
    next = in_header ? at + 2 + file[at + 2] * 256UL + file[at + 3] : size;
    memcpy(out + length, garbage, sizeof(garbage));
    length += sizeof(garbage);
    memcpy(out + length, file + at, next - at);
    length += next - at;
    at = next;
  }
  return length;
}

/* Give the first DQT segment a length that reaches past the end of the file. */
static void damage_dqt_length(unsigned char *file)
{
  unsigned long at = 2;

  while (file[at + 1] != 0xDB)
    at += 2 + file[at + 2] * 256UL + file[at + 3];
  file[at + 2] = 8;
}

int main(int argc, char **argv)
{
  static const struct { const char *name, *data; unsigned long size; } starts[] = {
    { "gif", "GIF89a\001\0\001\0\200", 11 },
    { "png", "\211PNG\r\n\032\n\0\0\0\rIHDR", 16 },
    { "zeros", "\0\0\0\0\0\0", 6 },
    { "0xff", "\377\377\330\377\340", 5 },
    { "other-marker", "\377\340\0\020JFIF", 8 },
    { "soi", "\377\330", 2 },
    { "soi-and-text", "\377\330 no JPEG", 10 },
  };
  static unsigned char text[10000];
  unsigned char files[PROGRESSIVE + 1][1024], garbled[PROGRESSIVE + 1][2048];
  unsigned char damaged[2 + 1024] = { 0xFF, 0xD8 };
  unsigned long sizes[PROGRESSIVE + 1], garbled_sizes[PROGRESSIVE + 1], length;
  char name[64];
  enum source source;
  enum scans scans;
  FILE *file;
  int i;

  if (argc < 2)
    return 1;
  for (scans = ONE; scans <= PROGRESSIVE; scans++) {
    if (argc > 2)
      write_file(argv[1], scans);
    file = open_file(argv[1], scans, "rb");
    sizes[scans] = (unsigned long)fread(files[scans], 1, sizeof(files[scans]), file);
    fclose(file);
    garbled_sizes[scans] = add_garbage(files[scans], sizes[scans], garbled[scans]);
  }

  memset(text, 'x', sizeof(text));
  for (source = WHOLE; source <= ARRIVING; source++) {
    read_header(source, "text", text, sizeof(text));
    for (i = 0; i < (int)(sizeof(starts) / sizeof(starts[0])); i++)
      for (length = 1; length <= starts[i].size; length++)
        read_header(source, starts[i].name,
                    (const unsigned char *)starts[i].data, length);
    for (scans = ONE; scans <= PROGRESSIVE; scans++) {
      for (length = 1; length <= sizes[scans]; length++)
        read_header(source, scans_names[scans], files[scans], length);
      snprintf(name, sizeof(name), "%s-with-garbage", scans_names[scans]);
      for (length = 1; length <= garbled_sizes[scans]; length++)
        read_header(source, name, garbled[scans], length);
      snprintf(name, sizeof(name), "%s-with-two-sois", scans_names[scans]);
      memcpy(damaged + 2, files[scans], sizes[scans]);
      read_header(source, name, damaged, 2 + sizes[scans]);
      snprintf(name, sizeof(name), "%s-with-a-long-dqt", scans_names[scans]);
      damage_dqt_length(damaged + 2);
      read_header(source, name, damaged + 2, sizes[scans]);
    }
  }
  return 0;
}
