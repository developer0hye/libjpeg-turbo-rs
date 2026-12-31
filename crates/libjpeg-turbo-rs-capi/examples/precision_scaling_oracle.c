/*
 * P4-352 C oracle: what the three tj3Decompress functions write for every
 * scaling factor, with and without a cropping region.
 *
 * Each `<workdir>/<label>.jpg` goes through tj3Decompress8, tj3Decompress12
 * and tj3Decompress16 at each of the sixteen factors, tight and with a wide
 * pitch, into a block that holds the largest result (twice the image) and is
 * filled with 0xA5 first. A line is printed for each call: whether the region
 * was accepted, the result, and a digest of the WHOLE block, so the bytes
 * that must stay untouched count as well. The Rust mirror
 * (`tests/capi_p4_352_high_precision_scaling.rs`) prints the same lines from
 * this crate's exports.
 *
 * Usage: precision_scaling_oracle <workdir> <label>...
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <turbojpeg.h>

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

int main(int argc, char **argv)
{
  int arg, count = 0;
  tjscalingfactor *factors = tj3GetScalingFactors(&count);

  if (argc < 3 || count != 16) {
    fprintf(stderr, "usage: %s <workdir> <label>...\n", argv[0]);
    return 2;
  }
  for (arg = 2; arg < argc; arg++) {
    char path[4096];
    size_t size = 0, block_size;
    unsigned char *jpeg, *block;
    int format, width, height, bits, f, cropped, wide;
    tjhandle header = tj3Init(TJINIT_DECOMPRESS);

    snprintf(path, sizeof(path), "%s/%s.jpg", argv[1], argv[arg]);
    jpeg = read_file(path, &size);
    if (!jpeg || tj3DecompressHeader(header, jpeg, size) != 0) {
      fprintf(stderr, "cannot read %s\n", path);
      return 1;
    }
    width = tj3Get(header, TJPARAM_JPEGWIDTH);
    height = tj3Get(header, TJPARAM_JPEGHEIGHT);
    format = tj3Get(header, TJPARAM_COLORSPACE) == TJCS_GRAY ? TJPF_GRAY :
                                                              TJPF_RGB;
    tj3Destroy(header);
    block_size = ((size_t)width * 2 * 4 + 5) * height * 2 * 2 + 64;
    block = (unsigned char *)malloc(block_size);

    for (bits = 8; bits <= 16; bits += 4)
      for (f = 0; f < count; f++)
        for (cropped = 0; cropped < 2; cropped++)
          for (wide = 0; wide < 2; wide++) {
            tjhandle handle = tj3Init(TJINIT_DECOMPRESS);
            int pitch = wide ? width * 2 * 4 + 5 : 0, region = 0, rc;

            tj3DecompressHeader(handle, jpeg, size);
            tj3SetScalingFactor(handle, factors[f]);
            if (cropped) {
              /* The second iMCU column, two columns by three rows. */
              tjregion inside = {
                TJSCALED(tjMCUWidth[tj3Get(handle, TJPARAM_SUBSAMP)],
                         factors[f]), 1, 2, 3
              };
              region = tj3SetCroppingRegion(handle, inside);
            }
            memset(block, 0xA5, block_size);
            if (bits == 8)
              rc = tj3Decompress8(handle, jpeg, size, block, pitch, format);
            else if (bits == 12)
              rc = tj3Decompress12(handle, jpeg, size, (short *)block, pitch,
                                   format);
            else
              rc = tj3Decompress16(handle, jpeg, size, (unsigned short *)block,
                                   pitch, format);
            printf("%s tj3Decompress%d %d/%d crop %d pitch %d: %d %d %016llx\n",
                   argv[arg], bits, factors[f].num, factors[f].denom, cropped,
                   pitch, region, rc, fnv1a(block, block_size));
            tj3Destroy(handle);
          }
    free(block);
    free(jpeg);
  }
  return 0;
}
