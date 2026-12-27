// Timing reference for the fixed, locally produced inputs in probe.py.
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <turbojpeg.h>

#include <jpeglib.h>
static double now_us(void) {
  struct timespec tm;
  if (clock_gettime(CLOCK_MONOTONIC, &tm))
    exit(1);
  return tm.tv_sec * 1e6 + tm.tv_nsec / 1e3;
}
static int cmp(const void *l, const void *r) {
  double a = *(const double *)l, b = *(const double *)r;
  return (a > b) - (a < b);
}
#define CASE(x) (!strcmp(test, (x)))
#define CHECK(x)                                                               \
  do {                                                                         \
    if ((x) < 0) {                                                             \
      fprintf(stderr, "%s failed %s\n", test, tj3GetErrorStr(h));              \
      exit(2);                                                                 \
    }                                                                          \
  } while (0)
// The classic API also exposes the floating-point IDCT and RGB565.
static void classic_decode(const char *test, const unsigned char *data,
                           size_t len, unsigned char *dest, size_t size) {
  struct jpeg_decompress_struct dec;
  struct jpeg_error_mgr err;
  dec.err = jpeg_std_error(&err);
  jpeg_create_decompress(&dec);
  jpeg_mem_src(&dec, data, len);
  if (jpeg_read_header(&dec, TRUE) != JPEG_HEADER_OK)
    exit(12);
  int packed = strstr(test, "_565") != NULL;
  dec.out_color_space =
      packed ? JCS_RGB565 : (strstr(test, "_rgba") ? JCS_EXT_RGBA : JCS_RGB);
  dec.dither_mode = JDITHER_NONE;
  dec.do_fancy_upsampling = CASE("decfloat") || CASE("decproghalf");
  if (CASE("decfast"))
    dec.dct_method = JDCT_IFAST;
  if (CASE("decfloat"))
    dec.dct_method = JDCT_FLOAT;
  if (CASE("decproghalf")) {
    dec.scale_num = 1;
    dec.scale_denom = 2;
  }
  if (!jpeg_start_decompress(&dec))
    exit(12);
  size_t stride =
      (size_t)dec.output_width * (packed ? 2 : dec.output_components);
  if (stride * dec.output_height != size)
    exit(12);
  while (dec.output_scanline < dec.output_height) {
    // Offer row pairs so merged H2V2 never has to copy its spare row.
    JSAMPROW row = dest + dec.output_scanline * stride;
    JDIMENSION available = dec.output_height - dec.output_scanline > 1 ? 2 : 1;
    JSAMPROW rows[2] = {row, available == 2 ? row + stride : NULL};
    if (!jpeg_read_scanlines(&dec, rows, available))
      exit(12);
  }
  if (!jpeg_finish_decompress(&dec) || err.num_warnings)
    exit(12);
  jpeg_destroy_decompress(&dec);
}
static void run(const char *test, int w, int ht, int iterations, int save) {
  if (strlen(test) > 50 ||
      strspn(test, "_abcdefghijklmnopqrstuvwxyz0123456789") != strlen(test))
    exit(1);
  int enc = !strncmp(test, "enc", 3), from = !strncmp(test, "from_yuv", 8),
      to = !strncmp(test, "to_yuv", 6);
  int sub = TJSAMP_420, pf = TJPF_RGB, bits = 8, quality = 85;
  if (enc && test[3] >= '4' && test[3] <= '9')
    quality = 75;
  if (CASE("enc24"))
    quality = 75;
  if (strstr(test, "444"))
    sub = TJSAMP_444;
  if (strstr(test, "422"))
    sub = TJSAMP_422;
  if (strstr(test, "440"))
    sub = TJSAMP_440;
  if (strstr(test, "411"))
    sub = TJSAMP_411;
  if (strstr(test, "441"))
    sub = TJSAMP_441;
  if (strstr(test, "410"))
    sub = TJSAMP_410;
  if (strstr(test, "24"))
    sub = TJSAMP_24;
  if (strstr(test, "q100"))
    quality = 100;
  if (strstr(test, "rgba"))
    pf = TJPF_RGBA;
  if (strstr(test, "bgr"))
    pf = TJPF_BGR;
  if (strstr(test, "abgr"))
    pf = TJPF_ABGR;
  if (!strncmp(test, "enc12", 5) || !strncmp(test, "dec12", 5))
    bits = 12;
  if (strstr(test, "_gray")) {
    sub = TJSAMP_GRAY;
    pf = TJPF_GRAY;
  }
  if (CASE("enc16") || CASE("dec16"))
    bits = 16;
  char file[80];
  snprintf(file, sizeof(file), "%s.in", enc && bits == 8 ? "rgb" : test);
  FILE *in = fopen(file, "rb");
  if (!in) {
    perror(file);
    exit(3);
  }
  if (fseek(in, 0, SEEK_END))
    exit(4);
  long length = ftell(in);
  if (length <= 0)
    exit(4);
  size_t len = (size_t)length;
  rewind(in);
  unsigned char *data = malloc(len);
  if (!data || fread(data, 1, len, in) != len)
    exit(4);
  fclose(in);
  size_t pixels = (size_t)w * ht * tjPixelSize[pf] * (bits == 8 ? 1 : 2);
  int classic = !strncmp(test, "decnear", 7) || CASE("decfast") ||
                CASE("decfloat") || CASE("decproghalf");
  if (strstr(test, "_565"))
    pixels = (size_t)w * ht * 2;
  if (CASE("decproghalf"))
    pixels /= 4;
  size_t planar = tj3YUVBufSize(w, 1, ht, sub);
  if ((enc || to) && len != pixels)
    exit(10);
  if (from && len != planar)
    exit(10);
  if (!enc && !to && !from) {
    tjhandle h = tj3Init(TJINIT_DECOMPRESS);
    if (!h)
      exit(5);
    CHECK(tj3DecompressHeader(h, data, len));
    if (tj3Get(h, TJPARAM_JPEGWIDTH) != w ||
        tj3Get(h, TJPARAM_JPEGHEIGHT) != ht ||
        tj3Get(h, TJPARAM_PRECISION) != bits)
      exit(11);
    tj3Destroy(h);
  }
  double *times = calloc(iterations, sizeof(double));
  if (!times)
    exit(6);
  for (int i = -1; i < iterations; i++) {
    double start = now_us();
    unsigned char *dest = NULL;
    size_t size = 0;
    tjhandle h = classic
                     ? NULL
                     : tj3Init(enc || to ? TJINIT_COMPRESS : TJINIT_DECOMPRESS);
    if (!classic && !h)
      exit(5);
    if (enc || to || from) {
      CHECK(tj3Set(h, TJPARAM_SUBSAMP, sub));
    }
    if (enc) {
      CHECK(tj3Set(h, TJPARAM_QUALITY, quality));
    }
    if (CASE("encfast") || CASE("encopt420fast")) {
      CHECK(tj3Set(h, TJPARAM_FASTDCT, 1));
    }
    if (from) {
      CHECK(tj3Set(h, TJPARAM_FASTUPSAMPLE, 1));
    }
    if (!strncmp(test, "encopt", 6)) {
      CHECK(tj3Set(h, TJPARAM_OPTIMIZE, 1));
    }
    if (!strncmp(test, "encprog", 7) || CASE("encarithprog")) {
      CHECK(tj3Set(h, TJPARAM_PROGRESSIVE, 1));
    }
    if (!strncmp(test, "encar", 5)) {
      CHECK(tj3Set(h, TJPARAM_ARITHMETIC, 1));
    }
    if (CASE("encloss") || CASE("enc16")) {
      CHECK(tj3Set(h, TJPARAM_LOSSLESS, 1));
    }
    if (enc) {
      if (bits == 8) {
        CHECK(tj3Compress8(h, data, w, 0, ht, pf, &dest, &size));
      } else if (bits == 12) {
        CHECK(tj3Compress12(h, (short *)data, w, 0, ht, pf, &dest, &size));
      } else {
        CHECK(tj3Compress16(h, (unsigned short *)data, w, 0, ht, pf, &dest,
                            &size));
      }
    } else {
      size = to ? planar : pixels;
      dest = tj3Alloc(size);
      if (!dest)
        exit(6);
      if (classic) {
        classic_decode(test, data, len, dest, size);
      } else if (to) {
        CHECK(tj3EncodeYUV8(h, data, w, 0, ht, pf, dest, 1));
      } else if (from) {
        CHECK(tj3DecodeYUV8(h, data, 1, dest, w, 0, ht, pf));
      } else if (bits == 8) {
        CHECK(tj3Decompress8(h, data, len, dest, 0, pf));
      } else if (bits == 12) {
        CHECK(tj3Decompress12(h, data, len, (short *)dest, 0, pf));
      } else {
        CHECK(tj3Decompress16(h, data, len, (unsigned short *)dest, 0, pf));
      }
    }
    if (h)
      tj3Destroy(h);
    double end = now_us();
    if (i >= 0)
      times[i] = end - start;
    if (save && i == -1) {
      char outfile[80];
      snprintf(outfile, sizeof(outfile), "c-%s", test);
      FILE *f = fopen(outfile, "wb");
      if (!f)
        exit(7);
      if (fwrite(dest, 1, size, f) != size || fclose(f))
        exit(8);
    }
    tj3Free(dest);
  }
  qsort(times, iterations, sizeof(double), cmp);
  printf("%s %.1f %.1f %.1f\n", test, times[0], times[iterations / 2],
         times[iterations - 1]);
  free(times);
  free(data);
}
int main(int argc, char **argv) {
  int w = 0, h = 0;
  if (argc < 4 || sscanf(argv[3], "%dx%d", &w, &h) != 2 ||
      (w != 640 && w != 1920) || (h != 480 && h != 1080) ||
      atoi(argv[2]) <= 0 || atoi(argv[2]) > 32)
    return 1;
  for (char *a = strtok(argv[1], ","); a; a = strtok(NULL, ","))
    run(a, w, h, atoi(argv[2]), argc > 4);
  return 0;
}
