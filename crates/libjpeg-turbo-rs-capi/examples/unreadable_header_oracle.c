/*
 * P4-379: what jpeg_read_header says to data that has no JPEG header or ends
 * early.
 *
 * One line for each case: the source, the data, how many bytes of it there are,
 * and the error or the return value with what the header says. The program is built against stock
 * libjpeg-turbo and against this crate's library, and
 * `tests/capi_p4_379_unreadable_header.rs` compares the two outputs. The JPEG
 * files are in the folder of the first argument. A second one writes them there,
 * for which stock is used.
 */

#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>

/* Two sources whose data ends at once, and one that waits for more. */
enum source { WHOLE, STREAM, ARRIVING };

static const char *const source_names[] = { "whole", "stream", "arriving" };

static jmp_buf failed;
static struct jpeg_source_mgr arriving;

static void on_error(j_common_ptr cinfo)
{
  printf("error %d 0x%02x 0x%02x\n", cinfo->err->msg_code,
         cinfo->err->msg_parm.i[0], cinfo->err->msg_parm.i[1]);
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

static void skip(j_decompress_ptr cinfo, long bytes)
{
  if (bytes > (long)cinfo->src->bytes_in_buffer)
    bytes = (long)cinfo->src->bytes_in_buffer;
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
  FILE *volatile stream = NULL;
  int result;

  printf("%s %s %lu: ", source_names[source], name, size);
  cinfo.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  jerr.output_message = no_message;
  jpeg_create_decompress(&cinfo);
  if (!setjmp(failed)) {
    if (source == WHOLE) {
      jpeg_mem_src(&cinfo, data, size);
    } else if (source == STREAM) {
      stream = tmpfile();
      fwrite(data, 1, size, stream);
      rewind(stream);
      jpeg_stdio_src(&cinfo, stream);
    } else {
      arriving.init_source = nothing;
      arriving.fill_input_buffer = wait_for_more;
      arriving.skip_input_data = skip;
      arriving.resync_to_restart = jpeg_resync_to_restart;
      arriving.term_source = nothing;
      arriving.next_input_byte = data;
      arriving.bytes_in_buffer = size;
      cinfo.src = &arriving;
    }
    result = jpeg_read_header(&cinfo, TRUE);
    printf("returned %d", result);
    if (result == JPEG_HEADER_OK)
      printf(" %ux%u %d %d", cinfo.image_width, cinfo.image_height,
             cinfo.progressive_mode, jpeg_has_multiple_scans(&cinfo));
    printf("\n");
  }
  jpeg_destroy_decompress(&cinfo);
  if (stream != NULL)
    fclose(stream);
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
  while (cinfo.next_scanline < 8)
    jpeg_write_scanlines(&cinfo, rows, 1);
  jpeg_finish_compress(&cinfo);
  jpeg_destroy_compress(&cinfo);
  fclose(file);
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
  unsigned char files[PROGRESSIVE + 1][1024];
  unsigned long sizes[PROGRESSIVE + 1], length;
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
  }

  for (source = WHOLE; source <= ARRIVING; source++) {
    for (i = 0; i < (int)(sizeof(starts) / sizeof(starts[0])); i++)
      for (length = 1; length <= starts[i].size; length++)
        read_header(source, starts[i].name,
                    (const unsigned char *)starts[i].data, length);
    for (scans = ONE; scans <= PROGRESSIVE; scans++)
      for (length = 1; length <= sizes[scans]; length++)
        read_header(source, scans_names[scans], files[scans], length);
  }
  return 0;
}
