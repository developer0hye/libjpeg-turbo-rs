/*
 * P4-366: what a compressing TurboJPEG function does with the buffer its
 * caller brings, without TJPARAM_NOREALLOC (`jpeg_mem_dest_tj` and
 * `empty_mem_output_buffer` in jdatadst-tj.c).
 *
 * A buffer that is large enough stays the caller's: the output is in it, the
 * pointer is what it was, and nothing is freed. So the buffer here is not a
 * block of `malloc` at all, and a library that frees it stops the program. A
 * line is printed for each call: the result, where the output went, its size
 * and a digest, and whether anything was written behind the buffer.
 *
 * The program is built against stock TurboJPEG and against this crate's
 * library. `tests/capi_p4_366_output_buffer.rs` compares the two outputs.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <turbojpeg.h>

#define SIDE 32
#define SAMPLES (SIDE * SIDE * 3)
#define ROOM (16 * 1024)
#define CANARY 0x5A
#define FUNCTIONS 8

static const char *const name[FUNCTIONS] = {
  "tj3Compress8", "tj3Compress12", "tj3Compress16", "tj3CompressFromYUV8",
  "tj3CompressFromYUVPlanes8", "tj3Transform", "tjCompress2", "tjTransform"
};

/* A quiet image first, then one whose file is several times as long. */
static unsigned char image[2][SAMPLES];
static short image12[2][SAMPLES];
static unsigned short image16[2][SAMPLES];
static unsigned char *source[2];
static size_t source_size[2];

static unsigned char arena[ROOM + 64];

static tjhandle handle_for(int which)
{
  tjhandle handle = tj3Init(which == 5 || which == 7 ? TJINIT_TRANSFORM :
                                                       TJINIT_COMPRESS);

  if (which != 5 && which != 7) {
    tj3Set(handle, TJPARAM_QUALITY, 90);
    tj3Set(handle, TJPARAM_SUBSAMP, TJSAMP_444);
  }
  if (which == 2) {
    tj3Set(handle, TJPARAM_LOSSLESS, 1);
    tj3Set(handle, TJPARAM_LOSSLESSPSV, 1);
  }
  return handle;
}

static int call(tjhandle handle, int which, int busy, unsigned char **buffer,
                size_t *size)
{
  const unsigned char *planes[3];
  tjtransform transform;
  unsigned long legacy_size = (unsigned long)*size;
  int i, result = -1;

  for (i = 0; i < 3; i++)
    planes[i] = image[busy] + i * SIDE * SIDE;
  memset(&transform, 0, sizeof(transform));
  transform.op = TJXOP_HFLIP;
  switch (which) {
  case 0:
    return tj3Compress8(handle, image[busy], SIDE, 0, SIDE, TJPF_RGB, buffer,
                        size);
  case 1:
    return tj3Compress12(handle, image12[busy], SIDE, 0, SIDE, TJPF_RGB,
                         buffer, size);
  case 2:
    return tj3Compress16(handle, image16[busy], SIDE, 0, SIDE, TJPF_RGB,
                         buffer, size);
  case 3:
    return tj3CompressFromYUV8(handle, image[busy], SIDE, 1, SIDE, buffer,
                               size);
  case 4:
    return tj3CompressFromYUVPlanes8(handle, planes, SIDE, NULL, SIDE, buffer,
                                     size);
  case 5:
    return tj3Transform(handle, source[busy], source_size[busy], 1, buffer,
                        size, &transform);
  case 6:
    result = tjCompress2(handle, image[busy], SIDE, 0, SIDE, TJPF_RGB, buffer,
                         &legacy_size, TJSAMP_444, 90, 0);
    break;
  case 7:
    result = tjTransform(handle, source[busy], source_size[busy], 1, buffer,
                         &legacy_size, &transform, 0);
    break;
  }
  *size = legacy_size;
  return result;
}

static void report(int which, const char *what, int result,
                   const unsigned char *buffer, size_t size, size_t room)
{
  unsigned long long digest = 14695981039346656037ULL;
  size_t i, damage = 0;

  for (i = 0; result == 0 && i < size; i++)
    digest = (digest ^ buffer[i]) * 1099511628211ULL;
  for (i = room; i < sizeof(arena); i++)
    damage += arena[i] != CANARY;
  printf("%s, %s: %d, %s, %lu behind the buffer, ", name[which], what, result,
         buffer == arena ? "kept" : "moved", (unsigned long)damage);
  /* A 16-bit file of the two libraries differs in markers and Huffman tables. */
  if (which == 2)
    printf("%s\n", result == 0 && size > 4 && buffer[0] == 0xFF &&
                   buffer[1] == 0xD8 && buffer[size - 2] == 0xFF &&
                   buffer[size - 1] == 0xD9 ? "a whole file" : "no file");
  else
    printf("%lu bytes, %016llx\n", (unsigned long)size, digest);
  fflush(stdout);
}

int main(void)
{
  tjhandle handle;
  int i, which;

  for (i = 0; i < SAMPLES; i++) {
    image[0][i] = (unsigned char)(100 + i / (SIDE * 24));
    image[1][i] = (unsigned char)((i * 1103515245u + 12345u) >> 16);
    image12[0][i] = (short)(image[0][i] << 4);
    image12[1][i] = (short)(image[1][i] << 4);
    image16[0][i] = (unsigned short)(image[0][i] << 8);
    image16[1][i] = (unsigned short)(image[1][i] << 8);
  }
  handle = handle_for(0);
  for (i = 0; i < 2; i++)
    call(handle, 0, i, &source[i], &source_size[i]);
  tj3Destroy(handle);

  for (which = 0; which < FUNCTIONS; which++) {
    unsigned char *buffer = arena;
    size_t size = ROOM, short_size;
    int result;

    /* A buffer for the worst case, used again and again. After the first call
     * the size slot holds the length of the last file, or whatever the caller
     * left there. The library remembers how large the buffer is. */
    memset(arena, CANARY, sizeof(arena));
    handle = handle_for(which);
    result = call(handle, which, 0, &buffer, &size);
    report(which, "large enough", result, buffer, size, ROOM);
    short_size = size;
    result = call(handle, which, 1, &buffer, &size);
    report(which, "again, for a longer file", result, buffer, size, ROOM);
    size = (size_t)-1;
    result = call(handle, which, 0, &buffer, &size);
    report(which, "again, size slot spoiled", result, buffer, size, ROOM);
    size = 0;
    result = call(handle, which, 1, &buffer, &size);
    report(which, "again, size slot 0", result, buffer, size, ROOM);
    tj3Destroy(handle);

    /* A size of 0 says that there is no buffer, unless it is the last one. */
    memset(arena, CANARY, sizeof(arena));
    handle = handle_for(which);
    buffer = arena;
    size = 0;
    result = call(handle, which, 0, &buffer, &size);
    report(which, "size 0", result, buffer, size, 0);
    if (buffer != arena)
      tj3Free(buffer);
    tj3Destroy(handle);

    /* A block that is too small is replaced, and the library frees it. */
    handle = handle_for(which);
    buffer = tj3Alloc(short_size / 2);
    size = short_size / 2;
    result = call(handle, which, 0, &buffer, &size);
    report(which, "too small", result, buffer, size, 0);
    result = call(handle, which, 1, &buffer, &size);
    report(which, "then for a longer file", result, buffer, size, 0);
    if (buffer != arena)
      tj3Free(buffer);
    tj3Destroy(handle);
  }
  tj3Free(source[0]);
  tj3Free(source[1]);
  return 0;
}
