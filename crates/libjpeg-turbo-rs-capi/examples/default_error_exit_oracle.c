/*
 * P4-160: how a program ends that leaves every error to the library.
 *
 * Usage: default_error_exit_oracle CASE. Each case ends in a fatal error with
 * the error manager of jpeg_std_error. The program is built against stock
 * libjpeg-turbo and against this crate's library, and
 * `tests/capi_p4_160_default_error_exit.rs` compares both outputs and the exit
 * status.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>

static struct jpeg_error_mgr jerr;
static struct jpeg_compress_struct compressor;
static struct jpeg_decompress_struct decompressor;
static unsigned char *file;
static unsigned long size;

/* The text stays in the buffer of stdout until exit() writes it. */
static void at_exit(void)
{
  printf("the exit handlers have run\n");
}

static void own_output_message(j_common_ptr cinfo)
{
  char text[JMSG_LENGTH_MAX];

  cinfo->err->format_message(cinfo, text);
  printf("own output: %s\n", text);
}

static void own_format_message(j_common_ptr cinfo, char *text)
{
  sprintf(text, "own text for code %d", cinfo->err->msg_code);
}

static void write_file(void)
{
  JSAMPLE row[48];
  JSAMPROW rows[1] = { row };

  jpeg_create_compress(&compressor);
  jpeg_mem_dest(&compressor, &file, &size);
  compressor.image_width = compressor.image_height = 16;
  compressor.input_components = 3;
  compressor.in_color_space = JCS_RGB;
  jpeg_set_defaults(&compressor);
  jpeg_start_compress(&compressor, TRUE);
  while (compressor.next_scanline < 16) {
    memset(row, 10 * (int)compressor.next_scanline, sizeof(row));
    jpeg_write_scanlines(&compressor, rows, 1);
  }
  jpeg_finish_compress(&compressor);
}

static void read_header(const unsigned char *data, unsigned long length)
{
  jpeg_create_decompress(&decompressor);
  jpeg_mem_src(&decompressor, data, length);
  jpeg_read_header(&decompressor, TRUE);
}

int main(int argc, char **argv)
{
  const char *name = argc > 1 ? argv[1] : "";

  atexit(at_exit);
  printf("%s\n", name);
  compressor.err = decompressor.err = jpeg_std_error(&jerr);
  if (!strcmp(name, "own output"))
    jerr.output_message = own_output_message;
  if (!strcmp(name, "own text"))
    jerr.format_message = own_format_message;
  write_file();
  if (!strcmp(name, "version")) {
    jpeg_CreateDecompress(&decompressor, JPEG_LIB_VERSION - 10,
                          sizeof(decompressor));
  } else if (!strcmp(name, "size of the object")) {
    jpeg_CreateCompress(&compressor, JPEG_LIB_VERSION, 100);
  } else if (!strcmp(name, "no picture")) {
    read_header(file, 0);
  } else if (!strcmp(name, "another format")) {
    read_header((const unsigned char *)"GIF89a", 6);
  } else if (!strcmp(name, "state")) {
    jpeg_create_decompress(&decompressor);
    jpeg_start_decompress(&decompressor);
  } else if (!strcmp(name, "colour space")) {
    read_header(file, size);
    decompressor.out_color_space = JCS_CMYK;
    jpeg_start_decompress(&decompressor);
  } else {
    /* "sampling factors", "own output", "own text" */
    compressor.comp_info[0].h_samp_factor = 5;
    jpeg_start_compress(&compressor, TRUE);
  }
  printf("%s: no error\n", name);
  return 0;
}
