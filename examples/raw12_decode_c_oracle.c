/*
 * Test oracle for 12-bit raw output. Report sampling factors and active
 * samples in the order returned by jpeg12_read_raw_data(). Blank space
 * beyond the last real row or column is not part of the image.
 */
#include <stdio.h>
#include <stdlib.h>
#include "jpeglib.h"

int main(int argc, char **argv)
{
  struct jpeg_decompress_struct cinfo;
  struct jpeg_error_mgr jerr;
  J12SAMPARRAY strip[MAX_COMPONENTS];
  JDIMENSION first_row[MAX_COMPONENTS] = { 0 };
  JDIMENSION lines;
  FILE *input;
  int ci;

  if (argc != 2 || (input = fopen(argv[1], "rb")) == NULL)
    return 1;
  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_decompress(&cinfo);
  jpeg_stdio_src(&cinfo, input);
  jpeg_read_header(&cinfo, TRUE);
  if (cinfo.data_precision != 12 || cinfo.num_components > MAX_COMPONENTS)
    return 1;
  cinfo.raw_data_out = TRUE;
  jpeg_start_decompress(&cinfo);
  lines = cinfo.max_v_samp_factor * DCTSIZE;
  printf("%d\n", cinfo.num_components);
  for (ci = 0; ci < cinfo.num_components; ci++) {
    jpeg_component_info *c = cinfo.comp_info + ci;
    printf("%d %d %u %u\n", c->h_samp_factor, c->v_samp_factor,
           c->downsampled_width, c->downsampled_height);
    strip[ci] = (J12SAMPARRAY)(*cinfo.mem->alloc_sarray)(
      (j_common_ptr)&cinfo, JPOOL_IMAGE, c->width_in_blocks * DCTSIZE,
      c->v_samp_factor * DCTSIZE);
  }
  while (cinfo.output_scanline < cinfo.output_height) {
    if (jpeg12_read_raw_data(&cinfo, strip, lines) != lines)
      return 1;
    for (ci = 0; ci < cinfo.num_components; ci++) {
      jpeg_component_info *c = cinfo.comp_info + ci;
      JDIMENSION x;
      int r;
      for (r = 0; r < c->v_samp_factor * DCTSIZE &&
           first_row[ci] < c->downsampled_height; r++, first_row[ci]++)
        for (x = 0; x < c->downsampled_width; x++)
          printf("%d\n", strip[ci][r][x]);
    }
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  fclose(input);
  return fflush(stdout) != 0 || ferror(stdout) || jerr.num_warnings != 0;
}
