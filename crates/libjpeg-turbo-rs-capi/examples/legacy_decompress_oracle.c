/*
 * P4-351 C oracle: what tjDecompress2 does with the width, height and flags
 * it is given.
 *
 * Each `<workdir>/<label>.jpg` is decoded with the bounds of `bounds_of`, in
 * two pixel formats, with a tight and a wide pitch, and with five sets of
 * flags, into a block that holds the largest result (twice the image) and is
 * filled with 0xA5 first. A line is printed for each call: its result, the
 * refusal if tjDecompress2 itself made it, a digest of the WHOLE block (so
 * the bytes that must stay untouched count as well), and the parameters that
 * the flags set. A second line gives what tj3Decompress8 then writes with the
 * same handle: tjDecompress2 leaves its scaling factor on the handle and
 * removes the cropping region. The Rust mirror
 * (`tests/capi_p4_351_legacy_decompress_size.rs`) prints the same lines from
 * this crate's exports and compares them verbatim.
 *
 * Usage: legacy_decompress_oracle <workdir> <label>...
 */

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <turbojpeg.h>

#define BOUNDS 76

static const int PARAMS[7] = {
  TJPARAM_BOTTOMUP, TJPARAM_NOREALLOC, TJPARAM_FASTUPSAMPLE, TJPARAM_FASTDCT,
  TJPARAM_STOPONWARNING, TJPARAM_PROGRESSIVE, TJPARAM_SCANLIMIT
};

static unsigned char *read_file(const char *path, size_t *size)
{
  FILE *file = fopen(path, "rb");
  unsigned char *bytes;
  long length;

  if (!file) return NULL;
  if (fseek(file, 0, SEEK_END) != 0 || (length = ftell(file)) <= 0 ||
      fseek(file, 0, SEEK_SET) != 0) {
    fclose(file);
    return NULL;
  }
  bytes = (unsigned char *)malloc((size_t)length);
  if (!bytes || fread(bytes, 1, (size_t)length, file) != (size_t)length) {
    free(bytes);
    fclose(file);
    return NULL;
  }
  fclose(file);
  *size = (size_t)length;
  return bytes;
}

static unsigned long long fnv1a(const unsigned char *bytes, size_t size)
{
  unsigned long long hash = 14695981039346656037ULL;
  size_t i;

  for (i = 0; i < size; i++) {
    hash ^= bytes[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

/* Every scaled size, one less in each direction, one more in both, and the
 * bounds that are not a size. */
static void bounds_of(int width, int height, int bounds[BOUNDS][2])
{
  int count = 0, i, n = 0;
  tjscalingfactor *factors = tj3GetScalingFactors(&count);

  for (i = 0; i < 16; i++) {
    int w = TJSCALED(width, factors[i]), h = TJSCALED(height, factors[i]);
    int sizes[4][2] = { { w, h }, { w - 1, h }, { w, h - 1 }, { w + 1, h + 1 } };

    memcpy(bounds[n], sizes, sizeof(sizes));
    n += 4;
  }
  {
    int others[12][2] = {
      { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 }, { 0, height * 3 },
      { width * 3, 0 }, { width * 3, height * 3 }, { INT_MAX, INT_MAX },
      { -1, height }, { width, -1 }, { INT_MIN, INT_MIN }, { INT_MAX, 1 }
    };
    memcpy(bounds[n], others, sizeof(others));
  }
}

int main(int argc, char **argv)
{
  int arg;

  if (argc < 3) {
    fprintf(stderr, "usage: %s <workdir> <label>...\n", argv[0]);
    return 2;
  }
  for (arg = 2; arg < argc; arg++) {
    char path[4096];
    size_t size = 0, block_size;
    unsigned char *jpeg, *block;
    int bounds[BOUNDS][2], formats[2] = { TJPF_RGB, TJPF_BGRA };
    int width, height, b, f, wide, set;
    tjhandle header = tj3Init(TJINIT_DECOMPRESS);

    snprintf(path, sizeof(path), "%s/%s.jpg", argv[1], argv[arg]);
    jpeg = read_file(path, &size);
    if (!jpeg || tj3DecompressHeader(header, jpeg, size) != 0) {
      fprintf(stderr, "cannot read %s\n", path);
      return 1;
    }
    width = tj3Get(header, TJPARAM_JPEGWIDTH);
    height = tj3Get(header, TJPARAM_JPEGHEIGHT);
    if (tj3Get(header, TJPARAM_COLORSPACE) == TJCS_GRAY)
      formats[1] = TJPF_GRAY;
    if (tj3Get(header, TJPARAM_COLORSPACE) == TJCS_CMYK)
      formats[0] = formats[1] = TJPF_CMYK;
    tj3Destroy(header);
    bounds_of(width, height, bounds);
    block_size = ((size_t)width * 2 * 4 + 5) * height * 2 + 64;
    block = (unsigned char *)malloc(block_size);

    for (b = 0; b < BOUNDS; b++)
      for (f = 0; f < 2; f++)
        for (wide = 0; wide < 2; wide++)
          for (set = 0; set < 5; set++) {
            static const int FLAGS[5] = {
              0, TJFLAG_BOTTOMUP, TJFLAG_FASTUPSAMPLE | TJFLAG_FASTDCT,
              TJFLAG_BOTTOMUP | TJFLAG_NOREALLOC | TJFLAG_STOPONWARNING |
                TJFLAG_PROGRESSIVE | TJFLAG_LIMITSCANS, 0
            };
            tjhandle handle = tj3Init(TJINIT_DECOMPRESS);
            int pitch = wide ? width * 2 * 4 + 5 : 0, rc, p;
            const char *text;

            if (set == 4) {
              /* A region for tjDecompress2 to remove. */
              tjregion corner = { 0, 0, 1, 1 };

              tj3DecompressHeader(handle, jpeg, size);
              tj3SetCroppingRegion(handle, corner);
            }
            memset(block, 0xA5, block_size);
            rc = tjDecompress2(handle, jpeg, (unsigned long)size, block,
                               bounds[b][0], pitch, bounds[b][1], formats[f],
                               FLAGS[set]);
            text = rc ? tj3GetErrorStr(handle) : "";
            printf("%s %dx%d format %d pitch %d set %d: %d %016llx %s |",
                   argv[arg], bounds[b][0], bounds[b][1], formats[f], pitch,
                   set, rc, fnv1a(block, block_size),
                   strncmp(text, "tjDecompress2()", 15) ? "" : text);
            for (p = 0; p < 7; p++) printf(" %d", tj3Get(handle, PARAMS[p]));
            if (rc == 0) {
              memset(block, 0xA5, block_size);
              rc = tj3Decompress8(handle, jpeg, size, block, 0, formats[f]);
              printf(" | %d %016llx", rc, fnv1a(block, block_size));
            }
            printf("\n");
            tj3Destroy(handle);
          }
    free(block);
    free(jpeg);
  }
  return 0;
}
