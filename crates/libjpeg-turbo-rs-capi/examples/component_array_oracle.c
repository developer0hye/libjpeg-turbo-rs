/*
 * P4-364, P4-371: the component array of a compressor.
 *
 * `jpeg_set_defaults` allocates `comp_info` with `MAX_COMPONENTS` entries, and
 * an application may write to all of them or bring an array of its own. This
 * program does both, and asks for more components than there can be. Then it
 * prints the sizes that the start of an image leaves in the array. It is
 * built against stock libjpeg-turbo and against this crate's library, and
 * `tests/capi_p4_364_component_array.rs` compares the two outputs.
 *
 * It says nothing about the room behind the array: a write past the end of a
 * heap block may go unnoticed. The Rust test measures the room.
 */

#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>
#include <jerror.h>

#define SIDE 40
#define CANARY 0x5A

static jmp_buf failed;
static unsigned char pixels[SIDE * SIDE * 3];

static void on_error(j_common_ptr cinfo)
{
  printf("error %d (%d, %d)\n", cinfo->err->msg_code,
         cinfo->err->msg_parm.i[0], cinfo->err->msg_parm.i[1]);
  longjmp(failed, 1);
}

static void describe(j_compress_ptr cinfo, int components, J_COLOR_SPACE space)
{
  cinfo->image_width = cinfo->image_height = SIDE;
  cinfo->input_components = components;
  cinfo->in_color_space = space;
}

/* What ImageMagick does before it sets the factors of the components it has,
 * with other factors than 1x1 behind them. */
static void write_every_entry(j_compress_ptr cinfo)
{
  int i;

  for (i = 0; i < MAX_COMPONENTS; i++) {
    cinfo->comp_info[i].h_samp_factor = i < cinfo->num_components ? 1 : 4;
    cinfo->comp_info[i].v_samp_factor = i < cinfo->num_components ? 1 : 4;
  }
}

static void write_rows(j_compress_ptr cinfo, JDIMENSION rows)
{
  JSAMPROW row;

  while (cinfo->next_scanline < rows) {
    row = pixels + cinfo->next_scanline * SIDE * 3;
    jpeg_write_scanlines(cinfo, &row, 1);
  }
}

static void report(unsigned char *file, unsigned long size)
{
  unsigned long long digest = 14695981039346656037ULL;
  unsigned long i;

  for (i = 0; i < size; i++)
    digest = (digest ^ file[i]) * 1099511628211ULL;
  printf("%lu bytes %016llx\n", size, digest);
}

/* Two images, with the writes before and after `jpeg_set_colorspace`. */
static void every_entry(int after, int abort_first)
{
  struct jpeg_compress_struct cinfo;
  struct jpeg_error_mgr jerr;
  unsigned char *file[2] = { NULL, NULL };
  unsigned long size[2] = { 0, 0 };
  jpeg_component_info *array = NULL;
  int image;

  cinfo.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  if (setjmp(failed))
    return;
  jpeg_create_compress(&cinfo);
  for (image = 0; image < 2; image++) {
    jpeg_mem_dest(&cinfo, &file[image], &size[image]);
    describe(&cinfo, 3, JCS_RGB);
    jpeg_set_defaults(&cinfo);
    if (!after)
      write_every_entry(&cinfo);
    jpeg_set_colorspace(&cinfo, JCS_YCbCr);
    if (after)
      write_every_entry(&cinfo);
    if (!array)
      array = cinfo.comp_info;
    jpeg_start_compress(&cinfo, TRUE);
    if (abort_first && !image) {
      write_rows(&cinfo, SIDE / 2);
      jpeg_abort_compress(&cinfo);
      continue;
    }
    write_rows(&cinfo, SIDE);
    jpeg_finish_compress(&cinfo);
    printf("every entry, %s jpeg_set_colorspace, image %d%s, %s: ",
           after ? "after" : "before", image + 1,
           abort_first ? " after an aborted one" : "",
           cinfo.comp_info == array ? "same array" : "moved");
    report(file[image], size[image]);
  }
  jpeg_destroy_compress(&cinfo);
  free(file[0]);
  free(file[1]);
}

/* The application's own array, with room for the components it has and a
 * canary behind them, set before or after `jpeg_set_defaults`. */
static void own_array(int before, int h, int v)
{
  struct jpeg_compress_struct cinfo;
  struct jpeg_error_mgr jerr;
  struct {
    jpeg_component_info entry[3];
    unsigned char canary[sizeof(jpeg_component_info) * MAX_COMPONENTS];
  } own[1];
  unsigned char *file = NULL;
  unsigned long size = 0;
  size_t i, damage = 0;

  memset(own, 0, sizeof(own));
  memset(own->canary, CANARY, sizeof(own->canary));
  cinfo.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  if (setjmp(failed))
    return;
  jpeg_create_compress(&cinfo);
  jpeg_mem_dest(&cinfo, &file, &size);
  describe(&cinfo, 3, JCS_RGB);
  if (before)
    cinfo.comp_info = own->entry;
  jpeg_set_defaults(&cinfo);
  if (!before) {
    memcpy(own->entry, cinfo.comp_info, sizeof(own->entry));
    cinfo.comp_info = own->entry;
  }
  own->entry[0].h_samp_factor = h;
  own->entry[0].v_samp_factor = v;
  jpeg_start_compress(&cinfo, TRUE);
  write_rows(&cinfo, SIDE);
  jpeg_finish_compress(&cinfo);
  for (i = 0; i < sizeof(own->canary); i++)
    damage += own->canary[i] != CANARY;
  printf("own array %s jpeg_set_defaults, luma %dx%d, %s, %lu bytes written "
         "behind it: ", before ? "before" : "after", h, v,
         cinfo.comp_info == own->entry ? "kept" : "replaced",
         (unsigned long)damage);
  report(file, size);
  jpeg_destroy_compress(&cinfo);
  free(file);
}

/* The components of a colour space that libjpeg does not know. */
static void unknown_space(int components)
{
  struct jpeg_compress_struct cinfo;
  struct jpeg_error_mgr jerr;
  int i;

  cinfo.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  printf("JCS_UNKNOWN with %d: ", components);
  if (setjmp(failed))
    return;
  jpeg_create_compress(&cinfo);
  describe(&cinfo, components, JCS_UNKNOWN);
  jpeg_set_defaults(&cinfo);
  printf("%d components,", cinfo.num_components);
  for (i = 0; i < cinfo.num_components; i++)
    printf(" %d/%dx%d", cinfo.comp_info[i].component_id,
           cinfo.comp_info[i].h_samp_factor, cinfo.comp_info[i].v_samp_factor);
  printf("\n");
  jpeg_destroy_compress(&cinfo);
}

/* More components than a scan, or than the array, has room for. */
static void too_many(const char *call, int components)
{
  struct jpeg_compress_struct cinfo;
  struct jpeg_decompress_struct from;
  struct jpeg_error_mgr jerr;
  unsigned char *file = NULL, *copy = NULL;
  unsigned long size = 0, copy_size = 0;
  jvirt_barray_ptr *arrays;

  cinfo.err = from.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  printf("%s with %d components: ", call, components);
  if (setjmp(failed))
    return;
  jpeg_create_compress(&cinfo);
  jpeg_mem_dest(&cinfo, &file, &size);
  if (!strcmp(call, "jpeg_start_compress")) {
    describe(&cinfo, components < MAX_COMPONENTS ? components : 3,
             JCS_UNKNOWN);
    jpeg_set_defaults(&cinfo);
    cinfo.num_components = components;
    jpeg_start_compress(&cinfo, TRUE);
    printf("no error\n");
    return;
  }
  describe(&cinfo, 3, JCS_RGB);
  jpeg_set_defaults(&cinfo);
  jpeg_start_compress(&cinfo, TRUE);
  write_rows(&cinfo, SIDE);
  jpeg_finish_compress(&cinfo);
  jpeg_create_decompress(&from);
  jpeg_mem_src(&from, file, size);
  jpeg_read_header(&from, TRUE);
  arrays = jpeg_read_coefficients(&from);
  jpeg_mem_dest(&cinfo, &copy, &copy_size);
  if (!strcmp(call, "jpeg_copy_critical_parameters")) {
    from.num_components = components;
    jpeg_copy_critical_parameters(&from, &cinfo);
  } else {
    jpeg_copy_critical_parameters(&from, &cinfo);
    cinfo.num_components = components;
    jpeg_write_coefficients(&cinfo, arrays);
  }
  printf("no error\n");
}

static void print_sizes(j_compress_ptr cinfo, const char *image)
{
  jpeg_component_info *entry;
  int i;

  printf("%s: up to %dx%d, %u iMCU rows", image, cinfo->max_h_samp_factor,
         cinfo->max_v_samp_factor, cinfo->total_iMCU_rows);
  for (i = 0; i < cinfo->num_components; i++) {
    entry = &cinfo->comp_info[i];
    printf("; %d: %ux%u blocks of %dx%d, %ux%u samples%s",
           entry->component_index, entry->width_in_blocks,
           entry->height_in_blocks, entry->DCT_h_scaled_size,
           entry->DCT_v_scaled_size, entry->downsampled_width,
           entry->downsampled_height, entry->component_needed ? "" : ", unused");
  }
  printf("\n");
}

/* The sizes after the start of each image of one compressor. An application
 * that brings raw data sizes its rows by them. */
static void component_sizes(void)
{
  static const struct {
    const char *name;
    int raw, lossless, components;
    J_COLOR_SPACE space;
    int factors[3][2];
  } images[] = {
    { "raw 4:2:0", 1, 0, 3, JCS_YCbCr, { { 2, 2 }, { 1, 1 }, { 1, 1 } } },
    { "raw 4:1:1", 1, 0, 3, JCS_YCbCr, { { 4, 1 }, { 1, 1 }, { 1, 1 } } },
    { "largest behind the first", 0, 0, 3, JCS_RGB,
      { { 1, 1 }, { 2, 1 }, { 1, 2 } } },
    { "gray 2x2", 0, 0, 1, JCS_GRAYSCALE, { { 2, 2 } } },
    { "lossless", 0, 1, 3, JCS_RGB, { { 1, 1 }, { 1, 1 }, { 1, 1 } } }
  };
  struct jpeg_compress_struct cinfo;
  struct jpeg_decompress_struct from;
  struct jpeg_error_mgr jerr;
  unsigned char *file = NULL, *copy = NULL;
  unsigned long size = 0, copy_size = 0;
  jvirt_barray_ptr *arrays;
  int round, i, j;

  cinfo.err = from.err = jpeg_std_error(&jerr);
  jerr.error_exit = on_error;
  if (setjmp(failed))
    return;
  jpeg_create_compress(&cinfo);
  jpeg_create_decompress(&from);
  jpeg_mem_dest(&cinfo, &file, &size);
  describe(&cinfo, 3, JCS_RGB);
  jpeg_set_defaults(&cinfo);
  jpeg_start_compress(&cinfo, TRUE);
  write_rows(&cinfo, SIDE);
  jpeg_finish_compress(&cinfo);

  for (round = 0; round < 2; round++) {
    for (i = 0; i < (int)(sizeof(images) / sizeof(images[0])); i++) {
      jpeg_mem_dest(&cinfo, &copy, &copy_size);
      describe(&cinfo, images[i].components, images[i].space);
      cinfo.image_width = round ? 33 : 201;
      cinfo.image_height = round ? 75 : 50;
      jpeg_set_defaults(&cinfo);
      cinfo.raw_data_in = images[i].raw;
      for (j = 0; j < images[i].components; j++) {
        cinfo.comp_info[j].h_samp_factor = images[i].factors[j][0];
        cinfo.comp_info[j].v_samp_factor = images[i].factors[j][1];
      }
      if (images[i].lossless)
        jpeg_enable_lossless(&cinfo, 1, 0);
      jpeg_start_compress(&cinfo, TRUE);
      print_sizes(&cinfo, images[i].name);
      jpeg_abort_compress(&cinfo);
    }
    jpeg_mem_src(&from, file, size);
    jpeg_read_header(&from, TRUE);
    arrays = jpeg_read_coefficients(&from);
    jpeg_mem_dest(&cinfo, &copy, &copy_size);
    jpeg_copy_critical_parameters(&from, &cinfo);
    jpeg_write_coefficients(&cinfo, arrays);
    print_sizes(&cinfo, "transcode");
    jpeg_finish_compress(&cinfo);
    jpeg_finish_decompress(&from);
  }
  jpeg_destroy_decompress(&from);
  jpeg_destroy_compress(&cinfo);
  free(file);
  free(copy);
}

int main(void)
{
  int i;

  for (i = 0; i < (int)sizeof(pixels); i++)
    pixels[i] = (unsigned char)(7 * i + 13 * (i / (SIDE * 3)) + i % 17);
  for (i = 0; i < 4; i++)
    every_entry(i & 1, i >> 1);
  for (i = 0; i < 2; i++) {
    own_array(i, 1, 1);
    own_array(i, 2, 1);
    own_array(i, 2, 2);
  }
  for (i = 0; i <= MAX_COMPONENTS + 1; i++)
    unknown_space(i);
  too_many("jpeg_start_compress", 5);
  too_many("jpeg_start_compress", MAX_COMPONENTS + 1);
  too_many("jpeg_copy_critical_parameters", MAX_COMPONENTS + 1);
  too_many("jpeg_write_coefficients", MAX_COMPONENTS + 1);
  component_sizes();
  return 0;
}
