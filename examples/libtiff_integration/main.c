/*
 * libtiff end-to-end JPEG round-trip via our libjpeg shim.
 *
 * This program round-trips COMPRESSION_JPEG TIFF strips through libtiff
 * with our shim as its JPEG provider, once per layout in LAYOUTS: grayscale,
 * RGB and CMYK. For these libtiff sets 1x1 sampling, uses
 * jpeg_write_scanlines / jpeg_read_scanlines, and switches the colour
 * conversion off by setting both jpeg_color_space and out_color_space to
 * JCS_UNKNOWN: it expects the stored samples, one byte per component
 * (tif_jpeg.c, "Suppress colorspace handling"). The shim used to answer
 * JCS_UNKNOWN with RGB, three bytes for the one of a grayscale strip, and
 * wrote past the end of the caller's strip buffer (P4-353). Hence the guard
 * bytes behind every strip read here.
 *
 * For subsampled PHOTOMETRIC_YCBCR libtiff calls jpeg_write_raw_data, with
 * rows that it sizes by comp_info after jpeg_start_compress. The shim left the
 * sizes at 0, and no strip was written (P4-371). subsampled_round_trip writes
 * such strips and reads the picture as RGB, so the reading goes through
 * jpeg_read_scanlines and not through jpeg_read_raw_data. For the raw reads
 * capi_p4_303_header_block_geometry.rs's libtiff_shaped_raw_read_matches_stock
 * replays libtiff's allocation and call shape against stock libjpeg, without
 * libtiff (P4-303 criterion 4).
 *
 * Algorithm, for each layout:
 *   1. Build a 64x64 checkerboard in memory.
 *   2. TIFFOpen a temp file, set COMPRESSION_JPEG + JPEGQUALITY=75 +
 *      ROWSPERSTRIP=8 (one DCTSIZE worth of rows per strip), write all strips
 *      via TIFFWriteEncodedStrip.
 *   3. TIFFClose, re-open for read, read all strips via TIFFReadEncodedStrip,
 *      each into a buffer of exactly the strip's size with a guard behind it.
 *   4. Compare with tolerance 32 LSB (Q=75 on a checker: measured max-diff
 *      typically 0; 32 is a generous safe margin).
 *   5. Exit 0 on success, 1 on pixel mismatch, 2 on API failure, 4 when a
 *      strip was written past its end.
 *
 * The binary must be run with our cdylib staged on DYLD_LIBRARY_PATH /
 * LD_LIBRARY_PATH so libtiff resolves its JPEG calls against our shim rather
 * than the system libjpeg.  See run.sh.
 */

#include <tiffio.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_WIDTH      64
#define IMG_HEIGHT     64
#define MAX_SPP        4
/* ROWSPERSTRIP must be a multiple of DCTSIZE (8) for COMPRESSION_JPEG.
 * Using DCTSIZE itself (8) keeps each strip small and exercises the strip
 * loop maximally. */
#define ROWS_PER_STRIP 8

/* Maximum per-channel absolute difference allowed after a Q=75 JPEG round-trip.
 * The measured max-diff is typically 0 because every 8x8 square is flat.  32 is
 * a conservative safe upper bound. */
#define MAX_DIFF_TOLERANCE 32

/* Bytes behind each strip that must keep GUARD_BYTE. More than the 3 bytes a
 * pixel that the widest wrong row could add. */
#define GUARD_BYTES (IMG_WIDTH * 4)
#define GUARD_BYTE  0xA5

struct layout {
    const char *name;
    uint16_t    photometric;
    int         spp;           /* samples per pixel */
};

static const struct layout LAYOUTS[] = {
    { "grayscale", PHOTOMETRIC_MINISBLACK, 1 },
    { "RGB",       PHOTOMETRIC_RGB,        3 },
    { "CMYK",      PHOTOMETRIC_SEPARATED,  4 },
};

static void build_checkerboard(uint8_t *buf, int spp)
{
    static const uint8_t bright[MAX_SPP] = { 220, 180, 120, 30 };
    static const uint8_t dark[MAX_SPP]   = { 35, 60, 90, 200 };

    for (int y = 0; y < IMG_HEIGHT; y++) {
        for (int x = 0; x < IMG_WIDTH; x++) {
            /* 8x8 squares so each square is exactly one DCT block. */
            const uint8_t *color = (((x / 8) + (y / 8)) & 1) == 0 ? bright : dark;
            memcpy(buf + (y * IMG_WIDTH + x) * spp, color, (size_t)spp);
        }
    }
}

/* Write `src` as a JPEG-compressed TIFF. TIFFWriteEncodedStrip is the correct
 * API for COMPRESSION_JPEG; it delivers exactly one strip (ROWSPERSTRIP rows)
 * per call, matching the iMCU-row granularity that libjpeg requires. */
static int write_strips(const char *tif_path, const struct layout *layout,
                        const uint8_t *src, tsize_t sbytes)
{
    TIFF *tif = TIFFOpen(tif_path, "w");
    if (!tif) {
        fprintf(stderr, "FAIL: %s: TIFFOpen(\"%s\", \"w\")\n", layout->name,
                tif_path);
        return 2;
    }

    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH,      (uint32_t)IMG_WIDTH);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH,     (uint32_t)IMG_HEIGHT);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, layout->spp);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE,   8);
    TIFFSetField(tif, TIFFTAG_ORIENTATION,     ORIENTATION_TOPLEFT);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG,    PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC,     layout->photometric);
    TIFFSetField(tif, TIFFTAG_COMPRESSION,     COMPRESSION_JPEG);
    TIFFSetField(tif, TIFFTAG_JPEGQUALITY,     75);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP,    (uint32_t)ROWS_PER_STRIP);

    tstrip_t nstrips = TIFFNumberOfStrips(tif);
    for (tstrip_t s = 0; s < nstrips; s++) {
        const uint8_t *strip_ptr = src + (size_t)s * (size_t)sbytes;
        if (TIFFWriteEncodedStrip(tif, s, (void *)strip_ptr, sbytes) < 0) {
            fprintf(stderr, "FAIL: %s: TIFFWriteEncodedStrip strip=%u\n",
                    layout->name, (unsigned)s);
            TIFFClose(tif);
            return 2;
        }
    }
    TIFFClose(tif);
    return 0;
}

/* Read every strip back and compare it with `src`. `strip` has room for one
 * strip and the guard. */
static int read_strips(const char *tif_path, const struct layout *layout,
                       const uint8_t *src, uint8_t *strip, tsize_t sbytes,
                       int *max_diff)
{
    TIFF *tif = TIFFOpen(tif_path, "r");
    if (!tif) {
        fprintf(stderr, "FAIL: %s: TIFFOpen(\"%s\", \"r\")\n", layout->name,
                tif_path);
        return 2;
    }

    /* Verify the header survived the round-trip. */
    uint32_t rw = 0, rh = 0;
    uint16_t rspp = 0;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH,      &rw);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH,     &rh);
    TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &rspp);

    if ((int)rw != IMG_WIDTH || (int)rh != IMG_HEIGHT ||
        (int)rspp != layout->spp || TIFFStripSize(tif) != sbytes) {
        fprintf(stderr,
            "FAIL: %s: header mismatch: got %ux%u spp=%u strip=%ld, "
            "expected %dx%d spp=%d strip=%ld\n",
            layout->name, rw, rh, (unsigned)rspp, (long)TIFFStripSize(tif),
            IMG_WIDTH, IMG_HEIGHT, layout->spp, (long)sbytes);
        TIFFClose(tif);
        return 2;
    }

    tstrip_t nstrips = TIFFNumberOfStrips(tif);
    for (tstrip_t s = 0; s < nstrips; s++) {
        memset(strip, GUARD_BYTE, (size_t)sbytes + GUARD_BYTES);
        if (TIFFReadEncodedStrip(tif, s, strip, sbytes) < 0) {
            fprintf(stderr, "FAIL: %s: TIFFReadEncodedStrip strip=%u\n",
                    layout->name, (unsigned)s);
            TIFFClose(tif);
            return 2;
        }

        int overrun = 0;
        for (int i = 0; i < GUARD_BYTES; i++) {
            if (strip[sbytes + i] != GUARD_BYTE)
                overrun = i + 1;
        }
        if (overrun > 0) {
            fprintf(stderr,
                "FAIL: %s: strip=%u was written %d bytes past its %ld\n",
                layout->name, (unsigned)s, overrun, (long)sbytes);
            TIFFClose(tif);
            return 4;
        }

        const uint8_t *expected = src + (size_t)s * (size_t)sbytes;
        for (tsize_t i = 0; i < sbytes; i++) {
            int d = abs((int)expected[i] - (int)strip[i]);
            if (d > *max_diff)
                *max_diff = d;
            if (d > MAX_DIFF_TOLERANCE) {
                fprintf(stderr,
                    "FAIL: %s: pixel mismatch at strip=%u byte=%ld: "
                    "diff=%d (tolerance=%d)\n",
                    layout->name, (unsigned)s, (long)i, d, MAX_DIFF_TOLERANCE);
                TIFFClose(tif);
                return 1;
            }
        }
    }
    TIFFClose(tif);
    return 0;
}

static int round_trip(const char *tif_path, const struct layout *layout)
{
    tsize_t  sbytes   = (tsize_t)IMG_WIDTH * ROWS_PER_STRIP * layout->spp;
    int      max_diff = 0;
    uint8_t *src      = malloc((size_t)IMG_WIDTH * IMG_HEIGHT * layout->spp);
    uint8_t *strip    = malloc((size_t)sbytes + GUARD_BYTES);
    int      status   = 2;

    if (!src || !strip) {
        fprintf(stderr, "FAIL: %s: malloc\n", layout->name);
    } else {
        build_checkerboard(src, layout->spp);
        status = write_strips(tif_path, layout, src, sbytes);
        if (status == 0)
            status = read_strips(tif_path, layout, src, strip, sbytes,
                                 &max_diff);
    }
    free(src);
    free(strip);

    if (status == 0) {
        printf("OK libtiff_integration %s max_diff=%d tolerance=%d\n",
               layout->name, max_diff, MAX_DIFF_TOLERANCE);
    }
    return status;
}

/* Write 4:2:0 strips of 16 rows, four luma samples and one of each chroma for
 * 2x2 pixels, and compare the RGB picture at the middle of each square. */
static int subsampled_round_trip(const char *tif_path)
{
    enum { SQUARE = 16, ROWS = 16, GROUP = 6 };
    static const uint8_t ycc[2][3] = { { 200, 128, 128 }, { 80, 90, 160 } };
    static const uint8_t rgb[2][3] = { { 200, 200, 200 }, { 125, 70, 13 } };
    static uint8_t  strip[IMG_WIDTH / 2 * (ROWS / 2) * GROUP];
    static uint32_t raster[IMG_WIDTH * IMG_HEIGHT];
    int             max_diff = 0;

    TIFF *tif = TIFFOpen(tif_path, "w");
    if (!tif)
        return 2;
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH,       (uint32_t)IMG_WIDTH);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH,      (uint32_t)IMG_HEIGHT);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL,  3);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE,    8);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG,     PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC,      PHOTOMETRIC_YCBCR);
    TIFFSetField(tif, TIFFTAG_YCBCRSUBSAMPLING, 2, 2);
    TIFFSetField(tif, TIFFTAG_COMPRESSION,      COMPRESSION_JPEG);
    TIFFSetField(tif, TIFFTAG_JPEGQUALITY,      75);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP,     (uint32_t)ROWS);
    for (int s = 0; s < IMG_HEIGHT / ROWS; s++) {
        uint8_t *at = strip;
        for (int y = 0; y < ROWS; y += 2) {
            for (int x = 0; x < IMG_WIDTH; x += 2) {
                const uint8_t *color = ycc[(x / SQUARE + s * ROWS / SQUARE) & 1];
                memset(at, color[0], GROUP - 2);
                memcpy(at + GROUP - 2, color + 1, 2);
                at += GROUP;
            }
        }
        if (TIFFWriteEncodedStrip(tif, (tstrip_t)s, strip,
                                  (tsize_t)sizeof(strip)) < 0) {
            fprintf(stderr, "FAIL: YCbCr 4:2:0: TIFFWriteEncodedStrip strip=%d\n",
                    s);
            TIFFClose(tif);
            return 2;
        }
    }
    TIFFClose(tif);

    tif = TIFFOpen(tif_path, "r");
    if (!tif)
        return 2;
    int read = TIFFReadRGBAImageOriented(tif, IMG_WIDTH, IMG_HEIGHT, raster,
                                         ORIENTATION_TOPLEFT, 1);
    TIFFClose(tif);
    if (!read) {
        fprintf(stderr, "FAIL: YCbCr 4:2:0: TIFFReadRGBAImageOriented\n");
        return 2;
    }
    for (int y = SQUARE / 2; y < IMG_HEIGHT; y += SQUARE) {
        for (int x = SQUARE / 2; x < IMG_WIDTH; x += SQUARE) {
            const uint8_t *color = rgb[(x / SQUARE + y / SQUARE) & 1];
            uint32_t       pixel = raster[y * IMG_WIDTH + x];
            int            got[3] = { (int)TIFFGetR(pixel), (int)TIFFGetG(pixel),
                                      (int)TIFFGetB(pixel) };
            for (int i = 0; i < 3; i++) {
                int d = abs(got[i] - (int)color[i]);
                if (d > max_diff)
                    max_diff = d;
            }
        }
    }
    if (max_diff > MAX_DIFF_TOLERANCE) {
        fprintf(stderr, "FAIL: YCbCr 4:2:0: diff=%d (tolerance=%d)\n", max_diff,
                MAX_DIFF_TOLERANCE);
        return 1;
    }
    printf("OK libtiff_integration YCbCr 4:2:0 max_diff=%d tolerance=%d\n",
           max_diff, MAX_DIFF_TOLERANCE);
    return 0;
}

int main(int argc, char **argv)
{
    const char *tif_path = (argc > 1) ? argv[1]
                                      : "/tmp/libtiff_integration_test.tif";

    /* Suppress libtiff's default error/warning output so the test produces
     * clean stdout.  We surface errors only via the return-code checks. */
    TIFFSetWarningHandler(NULL);
    TIFFSetErrorHandler(NULL);

    for (size_t i = 0; i < sizeof(LAYOUTS) / sizeof(LAYOUTS[0]); i++) {
        int status = round_trip(tif_path, &LAYOUTS[i]);
        if (status != 0)
            return status;
    }
    return subsampled_round_trip(tif_path);
}
