/*
 * Use TurboJPEG's full-resolution converter as the color reference in
 * tests/yuv_conversion.rs.  One file holds w*h RGB triplets or three
 * consecutive, full-sized planes.  The converted bytes go to stdout.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <turbojpeg.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(int argc, char **argv)
{
  if (argc != 5 || (strcmp(argv[1], "encode") && strcmp(argv[1], "decode")))
    return 2;
  int encode = !strcmp(argv[1], "encode");
  int width = atoi(argv[2]), height = atoi(argv[3]);
  if (width < 1 || height < 1 || width > 4096 || height > 4096)
    return 2;
  size_t len = (size_t)width * height * 3;
  FILE *input = fopen(argv[4], "rb");
  unsigned char *src = malloc(len), *dst = malloc(len);
  tjhandle handle = tj3Init(encode ? TJINIT_COMPRESS : TJINIT_DECOMPRESS);
  int result = 1;
#ifdef _WIN32
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  if (!handle || !src || !dst || !input || fread(src, 1, len, input) != len)
    goto cleanup;
  if (tj3Set(handle, TJPARAM_SUBSAMP, TJSAMP_444) ||
      (encode ? tj3EncodeYUV8(handle, src, width, 0, height, TJPF_RGB, dst, 1)
              : tj3DecodeYUV8(handle, src, 1, dst, width, 0, height, TJPF_RGB))) {
    fprintf(stderr, "%s\n", tj3GetErrorStr(handle));
    goto cleanup;
  }
  result = fwrite(dst, 1, len, stdout) == len ? 0 : 1;
cleanup:
  if (input) fclose(input);
  if (handle) tj3Destroy(handle);
  free(src);
  free(dst);
  return result;
}
