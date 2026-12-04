/*
 * P4-164 (#742) C oracle: the stdio source window after a decode ends.
 *
 * Upstream's stdio source (jdatasrc.c) keeps one permanent INPUT_BUF_SIZE
 * buffer and never discards it between images ("If we discarded the buffer
 * at the end of one image, we'd likely lose the start of the next one").
 * After jpeg_finish_decompress the published window
 * (next_input_byte/bytes_in_buffer) is therefore the unconsumed tail of the
 * chunk holding the EOI, and a multi-image consumer either reads that window
 * or, when bytes_in_buffer is 0, calls fill_input_buffer. jpeg_abort and the
 * tables-only return of jpeg_read_header leave the window where the parse
 * stopped, and the next jpeg_read_header parses from it.
 *
 * Rows (argv: single, double, trailer64, trailer8k, tables):
 *   - `<case> <stage> bib N hash H`: the window, FNV-1a over its bytes;
 *   - `<case> rest len N hash H`: everything the consumer idiom
 *     `bytes_in_buffer == 0 ? fill : take the window` returns before the
 *     first dry fill (the one that warns JWRN_JPEG_EOF);
 *   - `<case> rows N`: a decode on the same object, through the window.
 *
 * Line format: `case token...`, deterministic.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <setjmp.h>

#include <jpeglib.h>

struct trap_error_mgr {
  struct jpeg_error_mgr pub;
  jmp_buf escape;
  int msg_code;
  int warned;
};

static void trap_error_exit(j_common_ptr cinfo)
{
  struct trap_error_mgr *e = (struct trap_error_mgr *)cinfo->err;
  e->msg_code = cinfo->err->msg_code;
  longjmp(e->escape, 1);
}

static void trap_emit_message(j_common_ptr cinfo, int msg_level)
{
  struct trap_error_mgr *e = (struct trap_error_mgr *)cinfo->err;
  if (msg_level < 0) e->warned = 1;
}

static void quiet_output_message(j_common_ptr cinfo) { (void)cinfo; }

static unsigned long fnv1a(const unsigned char *p, size_t n, unsigned long h)
{
  size_t i;
  for (i = 0; i < n; i++) {
    h ^= p[i];
    h = (h * 16777619UL) & 0xFFFFFFFFUL;
  }
  return h;
}

#define FNV_BASIS 2166136261UL

static void print_window(const char *tag, const char *stage,
                         j_decompress_ptr cinfo)
{
  size_t n = cinfo->src->bytes_in_buffer;
  unsigned long h = n ? fnv1a(cinfo->src->next_input_byte, n, FNV_BASIS)
                      : FNV_BASIS;
  printf("%s %s bib %lu hash %08lx\n", tag, stage, (unsigned long)n, h);
}

/* The consumer idiom, until the first dry fill. */
static void print_rest(const char *tag, j_decompress_ptr cinfo,
                       struct trap_error_mgr *jerr)
{
  unsigned long h = FNV_BASIS, len = 0;
  int guard;

  jerr->warned = 0;
  for (guard = 0; guard < 64; guard++) {
    if (cinfo->src->bytes_in_buffer == 0) {
      (void)(*cinfo->src->fill_input_buffer)(cinfo);
      if (jerr->warned) break;
    }
    h = fnv1a(cinfo->src->next_input_byte, cinfo->src->bytes_in_buffer, h);
    len += (unsigned long)cinfo->src->bytes_in_buffer;
    cinfo->src->next_input_byte += cinfo->src->bytes_in_buffer;
    cinfo->src->bytes_in_buffer = 0;
  }
  printf("%s rest len %lu hash %08lx\n", tag, len, h);
}

static unsigned decode_rows(j_decompress_ptr cinfo, int finish)
{
  JSAMPARRAY buf;
  unsigned rows;

  (void)jpeg_start_decompress(cinfo);
  buf = (*cinfo->mem->alloc_sarray)((j_common_ptr)cinfo, JPOOL_IMAGE,
                                    cinfo->output_width *
                                    cinfo->output_components, 1);
  while (cinfo->output_scanline < cinfo->output_height)
    (void)jpeg_read_scanlines(cinfo, buf, 1);
  rows = cinfo->output_scanline;
  if (finish) (void)jpeg_finish_decompress(cinfo);
  return rows;
}

/* One case: a fresh object over `path`, `body` run under the trap. */
#define CASE_BEGIN(tag, path) \
  { \
    struct jpeg_decompress_struct cinfo; \
    struct trap_error_mgr jerr; \
    FILE *f = fopen(path, "rb"); \
    if (!f) { printf("%s fopen failed\n", tag); return 1; } \
    memset(&jerr, 0, sizeof(jerr)); \
    cinfo.err = jpeg_std_error(&jerr.pub); \
    jerr.pub.error_exit = trap_error_exit; \
    jerr.pub.emit_message = trap_emit_message; \
    jerr.pub.output_message = quiet_output_message; \
    jpeg_create_decompress(&cinfo); \
    if (setjmp(jerr.escape) != 0) { \
      printf("%s err %d\n", tag, jerr.msg_code); \
    } else { \
      jpeg_stdio_src(&cinfo, f);

#define CASE_END \
    } \
    jpeg_destroy_decompress(&cinfo); \
    fclose(f); \
  }

int main(int argc, char **argv)
{
  const char *single, *dbl, *trailer64, *trailer8k, *tables;

  if (argc != 6) {
    fprintf(stderr, "usage: %s single double trailer64 trailer8k tables\n",
            argv[0]);
    return 2;
  }
  single = argv[1];
  dbl = argv[2];
  trailer64 = argv[3];
  trailer8k = argv[4];
  tables = argv[5];

  /* s1: one image, EOI at end of file. */
  CASE_BEGIN("s1", single)
    (void)jpeg_read_header(&cinfo, TRUE);
    printf("s1 rows %u\n", decode_rows(&cinfo, 1));
    print_window("s1", "finish", &cinfo);
    print_rest("s1", &cinfo, &jerr);
  CASE_END

  /* d1: two images; the second decodes through the window finish left. */
  CASE_BEGIN("d1", dbl)
    (void)jpeg_read_header(&cinfo, TRUE);
    printf("d1 rows %u\n", decode_rows(&cinfo, 1));
    print_window("d1", "finish", &cinfo);
    (void)jpeg_read_header(&cinfo, TRUE);
    printf("d1 rows %u\n", decode_rows(&cinfo, 1));
    print_window("d1", "finish2", &cinfo);
    print_rest("d1", &cinfo, &jerr);
  CASE_END

  /* d2: two images; the consumer idiom reads the second one's bytes. */
  CASE_BEGIN("d2", dbl)
    (void)jpeg_read_header(&cinfo, TRUE);
    printf("d2 rows %u\n", decode_rows(&cinfo, 1));
    print_rest("d2", &cinfo, &jerr);
  CASE_END

  /* t1: 64 trailing bytes, inside the EOI's chunk. */
  CASE_BEGIN("t1", trailer64)
    (void)jpeg_read_header(&cinfo, TRUE);
    printf("t1 rows %u\n", decode_rows(&cinfo, 1));
    print_window("t1", "finish", &cinfo);
    print_rest("t1", &cinfo, &jerr);
  CASE_END

  /* t2: 8 KiB trailer, spanning chunks past the EOI's. */
  CASE_BEGIN("t2", trailer8k)
    (void)jpeg_read_header(&cinfo, TRUE);
    printf("t2 rows %u\n", decode_rows(&cinfo, 1));
    print_window("t2", "finish", &cinfo);
    print_rest("t2", &cinfo, &jerr);
  CASE_END

  /* a1: jpeg_abort_decompress after finish leaves the window alone. */
  CASE_BEGIN("a1", dbl)
    (void)jpeg_read_header(&cinfo, TRUE);
    printf("a1 rows %u\n", decode_rows(&cinfo, 1));
    jpeg_abort_decompress(&cinfo);
    print_window("a1", "abort", &cinfo);
    (void)jpeg_read_header(&cinfo, TRUE);
    printf("a1 rows %u\n", decode_rows(&cinfo, 1));
  CASE_END

  /* a2: jpeg_abort (common) after finish, then the consumer idiom. */
  CASE_BEGIN("a2", trailer8k)
    (void)jpeg_read_header(&cinfo, TRUE);
    printf("a2 rows %u\n", decode_rows(&cinfo, 1));
    jpeg_abort((j_common_ptr)&cinfo);
    print_window("a2", "abort", &cinfo);
    print_rest("a2", &cinfo, &jerr);
  CASE_END

  /* h1: tables-only datastream, then an abbreviated image after it. */
  CASE_BEGIN("h1", tables)
    printf("h1 header %d\n", jpeg_read_header(&cinfo, FALSE));
    print_window("h1", "tables", &cinfo);
    printf("h1 header %d\n", jpeg_read_header(&cinfo, TRUE));
    printf("h1 rows %u\n", decode_rows(&cinfo, 1));
    print_window("h1", "finish", &cinfo);
    print_rest("h1", &cinfo, &jerr);
  CASE_END

  /* g1: a fill served through the ABI before jpeg_read_header is part of
   * the parse (stock parses from the published window). */
  CASE_BEGIN("g1", single)
    (void)(*cinfo.src->fill_input_buffer)(&cinfo);
    print_window("g1", "fill", &cinfo);
    printf("g1 header %d\n", jpeg_read_header(&cinfo, TRUE));
    printf("g1 rows %u\n", decode_rows(&cinfo, 1));
    print_window("g1", "finish", &cinfo);
  CASE_END

  return 0;
}
