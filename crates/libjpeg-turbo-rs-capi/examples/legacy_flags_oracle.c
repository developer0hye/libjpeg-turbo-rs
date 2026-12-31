/*
 * P4-361: which parameters the `flags` of a TurboJPEG 2.x function set and
 * clear on the handle (`processFlags` in turbojpeg.c), and what its output is.
 *
 * Every function that takes flags is called with each flag alone, with none
 * and with all, on a handle whose parameters are all off and on one whose
 * parameters are all on. Then every function is called with each flag and a
 * second one, without flags, uses the same handle. A line is printed for each
 * trial: the results, a digest of the last output, and the parameters.
 *
 * The program is built against stock TurboJPEG and against this crate's
 * library. `tests/capi_p4_361_legacy_flags.rs` compares the two outputs.
 *
 * Usage: legacy_flags_oracle <directory for a temporary image>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <turbojpeg.h>

#define WIDTH 48
#define HEIGHT 32
#define PIXELS (WIDTH * HEIGHT * 3)
#define FLAGS 10
#define FUNCTIONS 5

static const struct {
  const char *name;
  int bits;
} flag[FLAGS] = {
  { "0", 0 },
  { "BOTTOMUP", TJFLAG_BOTTOMUP },
  { "FASTUPSAMPLE", TJFLAG_FASTUPSAMPLE },
  { "NOREALLOC", TJFLAG_NOREALLOC },
  { "FASTDCT", TJFLAG_FASTDCT },
  { "ACCURATEDCT", TJFLAG_ACCURATEDCT },
  { "STOPONWARNING", TJFLAG_STOPONWARNING },
  { "PROGRESSIVE", TJFLAG_PROGRESSIVE },
  { "LIMITSCANS", TJFLAG_LIMITSCANS },
  { "all", TJFLAG_BOTTOMUP | TJFLAG_FASTUPSAMPLE | TJFLAG_NOREALLOC |
           TJFLAG_FASTDCT | TJFLAG_STOPONWARNING | TJFLAG_PROGRESSIVE |
           TJFLAG_LIMITSCANS }
};

static const int parameter[7] = {
  TJPARAM_BOTTOMUP, TJPARAM_FASTUPSAMPLE, TJPARAM_NOREALLOC, TJPARAM_FASTDCT,
  TJPARAM_STOPONWARNING, TJPARAM_PROGRESSIVE, TJPARAM_SCANLIMIT
};

static const char *const function[FUNCTIONS] = {
  "tjCompress2", "tjDecompress2", "tjTransform", "tjEncodeYUV3", "tjDecodeYUV"
};

/* The inputs: an image, its file and its planes. */
static unsigned char image[PIXELS], *file, *planes;
static unsigned long file_size, planes_size;

static unsigned long long digest(const unsigned char *bytes, size_t size)
{
  unsigned long long hash = 14695981039346656037ULL;
  size_t i;

  for (i = 0; i < size; i++) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

/* Call function `f`, and print its result and a digest of its output. */
static void call(int f, tjhandle handle, int quality, int flags)
{
  unsigned long capacity = tjBufSize(WIDTH, HEIGHT, TJSAMP_420), size = 0;
  unsigned char *out = NULL;
  int result = -2;

  if (f == 0 || f == 2) {
    /* The caller's own memory with NOREALLOC, the library's without. */
    if (flags & TJFLAG_NOREALLOC) out = (unsigned char *)tj3Alloc(capacity);
  } else
    out = (unsigned char *)calloc(1, f == 3 ? planes_size : PIXELS);

  switch (f) {
  case 0:
    result = tjCompress2(handle, image, WIDTH, 0, HEIGHT, TJPF_RGB, &out, &size,
                         TJSAMP_420, quality, flags);
    break;
  case 1:
    size = PIXELS;
    result = tjDecompress2(handle, file, file_size, out, WIDTH, 0, HEIGHT,
                           TJPF_RGB, flags);
    break;
  case 2: {
    tjtransform transform;

    memset(&transform, 0, sizeof(transform));
    transform.op = TJXOP_HFLIP;
    result = tjTransform(handle, file, file_size, 1, &out, &size, &transform,
                         flags);
    break;
  }
  case 3:
    /* 4:4:4, because this crate rounds subsampled chroma another way. */
    size = planes_size;
    result = tjEncodeYUV3(handle, image, WIDTH, 0, HEIGHT, TJPF_RGB, out, 4,
                          TJSAMP_444, flags);
    break;
  case 4:
    size = PIXELS;
    result = tjDecodeYUV(handle, planes, 4, TJSAMP_420, out, WIDTH, 0, HEIGHT,
                         TJPF_RGB, flags);
    break;
  }
  printf(" %d %lu %016llx", result, size, digest(out, out ? size : 0));
  if (f == 0 || f == 2) tj3Free(out);
  else free(out);
}

static void end_trial(tjhandle handle)
{
  int i;

  printf(", parameters");
  for (i = 0; i < 7; i++) printf(" %d", tj3Get(handle, parameter[i]));
  printf("\n");
  tjDestroy(handle);
}

int main(int argc, char **argv)
{
  static const int qualities[4] = { 30, 95, 96, 100 };
  char path[4096];
  tjhandle handle = tjInitTransform();
  int f, g, i, j, q;

  if (argc != 2) return 2;
  for (i = 0; i < PIXELS; i++) {
    int x = i / 3 % WIDTH, y = i / 3 / WIDTH, c = i % 3;

    image[i] = (unsigned char)(x * 7 + y * 13 + c * 40 + x * y % 17);
  }
  planes_size = tjBufSizeYUV2(WIDTH, 4, HEIGHT, TJSAMP_444);
  planes = (unsigned char *)calloc(1, planes_size);
  if (!handle || !planes ||
      tjCompress2(handle, image, WIDTH, 0, HEIGHT, TJPF_RGB, &file, &file_size,
                  TJSAMP_420, 90, TJFLAG_ACCURATEDCT) != 0)
    return 3;
  memcpy(planes, image, planes_size);
  tjDestroy(handle);

  for (f = 0; f < FUNCTIONS; f++)
    for (q = 0; q < (f == 0 ? 4 : 1); q++)
      for (i = 0; i < FLAGS; i++)
        for (j = 0; j < 2; j++) {
          int p;

          handle = tjInitTransform();
          for (p = 0; p < 7; p++)
            tj3Set(handle, parameter[p], j * (p == 6 ? 700 : 1));
          printf("%s, quality %d, all %s, %s:", function[f], qualities[q],
                 j ? "on" : "off", flag[i].name);
          call(f, handle, qualities[q], flag[i].bits);
          end_trial(handle);
        }

  for (f = 0; f < FUNCTIONS; f++)
    for (i = 0; i < FLAGS; i++)
      for (g = 0; g < FUNCTIONS; g++) {
        handle = tjInitTransform();
        printf("%s %s, then %s 0:", function[f], flag[i].name, function[g]);
        call(f, handle, 95, flag[i].bits);
        call(g, handle, 95, 0);
        end_trial(handle);
      }

  /* These two make a handle of their own. */
  snprintf(path, sizeof(path), "%s/image.ppm", argv[1]);
  for (i = 0; i < FLAGS; i++)
    for (j = 0; j < FLAGS; j++) {
      int width = 0, height = 0, format = TJPF_RGB, result;
      unsigned char *loaded;

      result = tjSaveImage(path, image, WIDTH, 0, HEIGHT, TJPF_RGB, flag[i].bits);
      loaded = tjLoadImage(path, &width, 1, &height, &format, flag[j].bits);
      printf("tjSaveImage %s, tjLoadImage %s: %d %d %d %016llx\n", flag[i].name,
             flag[j].name, result, width, height,
             digest(loaded, loaded ? PIXELS : 0));
      tj3Free(loaded);
    }
  remove(path);
  tj3Free(file);
  free(planes);
  return 0;
}
