/*
 * P4-355 C oracle: which image files tj3LoadImage8 reads, and what it returns
 * for them.
 *
 * Each `<workdir>/<name>` is loaded with `*pixelFormat = TJPF_UNKNOWN` and an
 * alignment of 1, and the answer is one line: the size, the pixel format and
 * an FNV-1a digest of the pixels, or `refused`. The Rust mirror
 * (`tests/capi_p4_355_image_loader_limits.rs`) prints the same lines from
 * this crate's export and compares them verbatim. The texts of the refusals
 * are not printed: 3.2.0 reports "No error" for them.
 *
 * Usage: image_loader_oracle <workdir> <name>...
 */

#include <stdio.h>
#include <stdlib.h>

#include <turbojpeg.h>

int main(int argc, char **argv)
{
  int arg;

  if (argc < 3) {
    fprintf(stderr, "usage: %s <workdir> <name>...\n", argv[0]);
    return 2;
  }
  for (arg = 2; arg < argc; arg++) {
    tjhandle handle = tj3Init(TJINIT_COMPRESS);
    int width = 0, height = 0, format = TJPF_UNKNOWN;
    unsigned long long hash = 14695981039346656037ULL;
    unsigned char *pixels;
    char path[4096];
    size_t i, size;

    snprintf(path, sizeof(path), "%s/%s", argv[1], argv[arg]);
    pixels = tj3LoadImage8(handle, path, &width, 1, &height, &format);
    if (!pixels) {
      printf("%s refused\n", argv[arg]);
    } else {
      size = (size_t)width * height * tjPixelSize[format];
      for (i = 0; i < size; i++) {
        hash ^= pixels[i];
        hash *= 1099511628211ULL;
      }
      printf("%s %dx%d format %d %016llx\n", argv[arg], width, height, format,
             hash);
    }
    tj3Free(pixels);
    tj3Destroy(handle);
  }
  return 0;
}
