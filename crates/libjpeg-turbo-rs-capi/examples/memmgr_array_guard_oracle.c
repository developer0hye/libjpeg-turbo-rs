/*
 * P4-194 (#613) C oracle: what stock libjpeg's memory manager does with one
 * `alloc_sarray` / `alloc_barray` request, or with one virtual array
 * requested and realized, so the shim's refusals can be compared with
 * stock's rather than with a reading of `jmemmgr.c`.
 *
 * usage: memmgr_array_guard_oracle <decompress|compress> <precision>
 *            <sarray|barray|virt_sarray|virt_barray> <pool_id> <width> <rows>
 *
 * It creates one object of the given kind, sets `data_precision` (which
 * libjpeg-turbo 3.x's `alloc_sarray` reads to size its samples), writes
 * PARM_SENTINEL into `msg_parm.i[0]`, and calls the slot through
 * `cinfo->mem`: `virt_*` is `request_virt_*(pool_id, FALSE, width, rows, 1)`
 * followed by `realize_virt_arrays`. Its error handler records the code and
 * longjmps back.
 *
 * Output, one line:
 *   RAISED <msg_code> <msg_parm.i[0]>
 *   RETURNED NULL | RETURNED NONNULL   (for virt_*: the control block)
 *
 * Exit 3 means a precision above 8 was asked of a libjpeg that predates
 * libjpeg-turbo 3.0, whose `alloc_sarray` sizes every sample as one byte.
 *
 * Only call it with requests stock refuses before allocating, or with small
 * ones: a geometry stock accepts is really allocated.
 */
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "jpeglib.h"

/* Must match PARM_SENTINEL in tests/support/array_slot.rs. */
#define PARM_SENTINEL (-0x5EED)

struct recording_error_mgr {
  struct jpeg_error_mgr pub;
  jmp_buf jump;
  int code;
  int parm;
};

static void recording_error_exit(j_common_ptr cinfo)
{
  struct recording_error_mgr *err = (struct recording_error_mgr *)cinfo->err;

  err->code = err->pub.msg_code;
  err->parm = err->pub.msg_parm.i[0];
  longjmp(err->jump, 1);
}

int main(int argc, char **argv)
{
  struct jpeg_decompress_struct dinfo;
  struct jpeg_compress_struct cinfo;
  struct recording_error_mgr err;
  j_common_ptr common;
  int is_decompress, precision, pool_id;
  const char *slot;
  JDIMENSION width, rows;
  void *volatile result = NULL;

  if (argc != 7) {
    fprintf(stderr, "usage: %s <decompress|compress> <precision> "
            "<sarray|barray|virt_sarray|virt_barray> <pool_id> <width> "
            "<rows>\n", argv[0]);
    return 2;
  }
  is_decompress = strcmp(argv[1], "decompress") == 0;
  precision = atoi(argv[2]);
  slot = argv[3];
  pool_id = atoi(argv[4]);
  width = (JDIMENSION)strtoul(argv[5], NULL, 10);
  rows = (JDIMENSION)strtoul(argv[6], NULL, 10);

#if !defined(LIBJPEG_TURBO_VERSION_NUMBER) || \
    LIBJPEG_TURBO_VERSION_NUMBER < 3000000
  if (precision > 8)
    return 3;
#endif

  memset(&err, 0, sizeof(err));
  memset(&dinfo, 0, sizeof(dinfo));
  memset(&cinfo, 0, sizeof(cinfo));
  if (is_decompress) {
    dinfo.err = jpeg_std_error(&err.pub);
    jpeg_create_decompress(&dinfo);
    dinfo.data_precision = precision;
    common = (j_common_ptr)&dinfo;
  } else {
    cinfo.err = jpeg_std_error(&err.pub);
    jpeg_create_compress(&cinfo);
    cinfo.image_width = 227;
    cinfo.image_height = 149;
    cinfo.input_components = 3;
    cinfo.data_precision = precision;
    common = (j_common_ptr)&cinfo;
  }
  err.pub.error_exit = recording_error_exit;
  err.pub.msg_parm.i[0] = PARM_SENTINEL;

  if (setjmp(err.jump)) {
    printf("RAISED %d %d\n", err.code, err.parm);
  } else {
    if (strcmp(slot, "sarray") == 0) {
      result = (void *)(*common->mem->alloc_sarray)(common, pool_id, width,
                                                    rows);
    } else if (strcmp(slot, "barray") == 0) {
      result = (void *)(*common->mem->alloc_barray)(common, pool_id, width,
                                                    rows);
    } else if (strcmp(slot, "virt_sarray") == 0) {
      result = (void *)(*common->mem->request_virt_sarray)
        (common, pool_id, FALSE, width, rows, (JDIMENSION)1);
      (*common->mem->realize_virt_arrays) (common);
    } else if (strcmp(slot, "virt_barray") == 0) {
      result = (void *)(*common->mem->request_virt_barray)
        (common, pool_id, FALSE, width, rows, (JDIMENSION)1);
      (*common->mem->realize_virt_arrays) (common);
    } else {
      fprintf(stderr, "unknown slot %s\n", slot);
      jpeg_destroy(common);
      return 2;
    }
    printf("RETURNED %s\n", result ? "NONNULL" : "NULL");
  }
  jpeg_destroy(common);
  return 0;
}
