# ABI Compatibility Policy

> **Audience.** Distro packagers, downstream Rust consumers, anyone shipping a binary that links against `libjpeg-turbo-rs-capi`'s cdylib in place of upstream `libjpeg.so.62` / `libjpeg.so.8` / `libturbojpeg.so.0`. If you are only consuming the Rust API (`use libjpeg_turbo_rs::*;`), this document does not apply — Rust's normal type system gives you binary stability.
>
> **TL;DR.** We target **JPEG_LIB_VERSION = 80** (the v8 ABI). The canonical SONAME for that ABI is `libjpeg.so.8` / `libjpeg.8.dylib`, and that is the **default** since P4-3 (2026-05-17). The historic `libjpeg.so.62` default has been removed because v6b-compiled consumers can silently read garbage from later v8 fields. v6b is still available via a single opt-in switch: `CAPI_ACK_V6B_SONAME=1`. The build script auto-implies `CAPI_SONAME=libjpeg.so.62` and `CAPI_INSTALL_NAME=@rpath/libjpeg.62.dylib` when that flag is set, so SONAME and macOS install_name stay in lockstep.

## Why this document exists

Upstream libjpeg-turbo's CMake build supports three `JPEG_LIB_VERSION` settings (`references/libjpeg-turbo/CMakeLists.txt:273-393`):

| `WITH_JPEG7` | `WITH_JPEG8` | `JPEG_LIB_VERSION` | Default SONAME (Linux) | Notes                             |
|--------------|--------------|--------------------|------------------------|-----------------------------------|
| (off)        | (off)        | 62                 | `libjpeg.so.62`        | Default — most distros            |
| ON           | (off)        | 70                 | `libjpeg.so.7`         | Adds scale_num/scale_denom etc.   |
| (any)        | ON           | 80                 | `libjpeg.so.8`         | Adds is_baseline, block_size etc. |

Each version adds new fields to `struct jpeg_decompress_struct` and `struct jpeg_compress_struct`. A consumer compiled against v6b (`#include <jpeglib.h>` with `JPEG_LIB_VERSION = 62`) sees a *smaller* struct than a consumer compiled against v8. Field offsets for fields that exist in both versions are usually compatible, but only because v8 *appends* new fields to the end — the appended fields don't exist in the v6b consumer's view.

The danger: a library that *advertises* the v6b SONAME (`libjpeg.so.62`) but *exposes* the v8 layout silently passes a wider struct to a narrower consumer. The consumer reads only the v6b prefix correctly. Any v8-only field the consumer doesn't know about is fine. But if the *library* writes to an appended v8 field (e.g. `is_baseline` at offset 312) and a v6b consumer's struct only has `308` bytes, the library is writing past the consumer's allocation. **This is undefined behavior.**

## Our policy

### What we target

- **Struct layout: JPEG_LIB_VERSION = 80** (v8). All offsets in `crates/libjpeg-turbo-rs-capi/src/jpeglib.rs` are computed against the v8 LP64 layout. The compile-time assertion block at `jpeglib.rs:3900-3970` pins these.
- **Public symbol surface: TurboJPEG 3.x + classic libjpeg API at v8 level.** This describes exported names and struct layout, not complete classic behavioral parity. The remaining classic contract gaps are indexed in `docs/LAST_MILE.md`. The TurboJPEG surface includes `tj3*`, 21 wired legacy aliases, and 18 deliberately deprecated aliases documented in the [migration matrix](#legacy-turbojpeg-1x2x-aliases--partial-coverage-p4-18).
- **Precision:** 8/12/16-bit and lossless paths are supported by the native/TJ3 APIs. Classic high-precision scanline completion and raw option/state fidelity remain P4-94/P4-95/P4-98/P4-102.

### What we deliberately do *not* target

- **v6b binary compatibility.** A binary compiled against `JPEG_LIB_VERSION = 62` headers cannot safely link against our cdylib unless its struct layout happens to coincide with ours up to the field it touches. We make no guarantee of that.
- **v7 binary compatibility.** Same as v6b — we do not ship per-version cdylib variants.
- **Multi-precision libjpeg `jpeg16_*` / `jpeg12_*` symbols beyond what upstream `jpeglib.h` declares.** Upstream's high-precision raw-data entry points are 8/12 only; we mirror that.

### GNU/Linux ELF symbol-version caveat (P4-81)

The current Linux cdylib has the correct default `DT_SONAME` and exports the
required symbol names, but does not yet attach upstream's GNU
`LIBJPEG_8.0`/`LIBJPEGTURBO_8.0` version definitions to them. On the measured
Ubuntu 24.04 glibc loader, a prebuilt OpenCV 4.6 consumer still binds both
versioned create functions to our unversioned exports and completes encode
and decode, while printing:

```text
libjpeg.so.8: no version information available
```

This is functional compatibility evidence for that environment, not a claim
of warning-free distro packaging or compatibility with every ELF loader.
Distro packagers should treat the missing version definitions as an open
replacement gap until P4-81 closes. The reproducible binding evidence is in
`experiments/opencv_downstream_2026-08-02.md`.

**This is about the cdylib cargo emits, which is not what is installed.**
`scripts/install_capi.sh` relinks the shipped Linux library from the crate's
staticlib with a named version script, so the library in a release bundle
*does* carry `LIBJPEG_8.0` — rustc's anonymous version tag is why the cdylib
itself cannot (see P4-81 in `docs/last_mile/phase4.md`). What P4-81 still
tracks is the downstream re-verification of that relinked library, which is
blocked on P4-124. A packager installing the bundle is on the relinked path;
a developer running `cargo build` and pointing `LD_LIBRARY_PATH` at
`target/release` is on the unversioned one.

### Crate-private version node `LIBJPEGTURBORS_PRIVATE_1.0` (P4-129)

`src/jpeglib.rs` defines 16 `jpeg_capi_test_*` accessors that the shim's own
dlopen-based test suites resolve out of the shared library. They share the
`jpeg_` prefix, so the `jpeg_*` pattern in the reference node used to stamp all
16 as `@@LIBJPEG_8.0` — advertising 16 entry points **no real libjpeg has** as
reference v8 API.

They are now claimed by exact name under **`LIBJPEGTURBORS_PRIVATE_1.0`**, a
node deliberately named so it cannot be mistaken for an upstream one. Exact
names outrank patterns, which is the precedence the `jpeg_mem_dest` /
`jpeg_mem_src` assignment already relies on.

**These are not API.** They carry no stability guarantee, belong to no libjpeg
or TurboJPEG surface, and exist only so the shim's tests can inspect state
through the shared library. Do not link them.

They stay dynamically visible rather than becoming `local:` because eight test
suites resolve them from this cdylib; hiding them would break those without
improving the shipped surface's honesty, which is what the mislabelling
actually cost. `tests/capi_symbol_versions.rs` reads the accessor list out of
`src/jpeglib.rs`, so a 17th added without updating `build.rs` fails CI instead
of silently rejoining the reference node.

### ABI-layout compatibility matrix

The matrix below covers struct-layout/SONAME compatibility only; it does not
promote the partial classic implementation to behavioral drop-in status. Set
both variables at build time; they are honored by
`crates/libjpeg-turbo-rs-capi/build.rs`.

| Consumer compiled against     | Safe `CAPI_SONAME`            | Safe `CAPI_INSTALL_NAME`         | Notes                                                  |
|-------------------------------|-------------------------------|----------------------------------|--------------------------------------------------------|
| v8 headers (`libjpeg.so.8`)   | `libjpeg.so.8` *(default)*    | `@rpath/libjpeg.8.dylib` *(default)* | Correct advertised layout/SONAME. Create-time version/size guards match upstream since 2026-08-11 (P4-110); other behavioral gaps remain open. |
| TurboJPEG (`libturbojpeg.so.0`) | `libturbojpeg.so.0`         | `@rpath/libturbojpeg.0.dylib`    | Safe for TJ3 callers — TurboJPEG API is opaque-handle, no struct ABI. Legacy 1.x/2.x surface is partial: 21 aliases wired in `legacy.rs` (mostly v2/v3 variants + buffer/image helpers); 18 deliberately deprecated (v1 / un-versioned variants like `tjAlloc`, `tjFree`, `tjCompress`, `tjGetScalingFactors`). See the [Legacy TurboJPEG 1.x/2.x aliases](#legacy-turbojpeg-1x2x-aliases--partial-coverage-p4-18) section below for the per-symbol migration matrix (P4-18 closed 2026-05-19). |
| v7 headers (`libjpeg.so.7`)   | (unsupported)                 | (unsupported)                    | Recompile against v8 or use upstream v7.               |
| v6b headers (`libjpeg.so.62`) | `libjpeg.so.62` *opt-in*      | `@rpath/libjpeg.62.dylib` *opt-in* | **Renames the library; does not change the ABI.** The struct mirrors stay v8, so since P4-110 (2026-08-11) a consumer *compiled against v6b headers* is now **rejected at `jpeg_create_*`** with `JERR_BAD_LIB_VERSION` (it passes 62) — as a real v8 libjpeg rejects it. That is the improvement, not a regression: before the guard, such a consumer had a v8 struct written into its smaller v6b allocation. The opt-in is therefore only useful for a consumer that is itself built against v8 headers but resolves the v6b SONAME. Requires `CAPI_ACK_V6B_SONAME=1`. See below. |

### Threading contract

Upstream's rule, and ours since P4-132 closed on 2026-09-08: **a `jpeg_decompress_struct` / `jpeg_compress_struct` may be used from any thread, one thread at a time.** Create it on one thread, hand it to another, drive and destroy it there — the private state the shim keeps for the object travels with the object. It is the object that travels, not a copy of it: a `jpeg_decompress_struct` copied by value aliases its private state, exactly as it does upstream, and destroying both is a double free on both libraries. What is *not* allowed is the same as upstream: two threads inside calls on one `cinfo` at once is a data race, and the application, not the library, enforces the hand-off (a join, a channel, a mutex — anything that orders thread A's last call before thread B's first). Distinct `cinfo`s are independent and need no synchronisation.

Concretely:

- **Supported:** thread A calls `jpeg_create_decompress(cinfo)`; the application passes `cinfo` to thread B; thread B calls `jpeg_read_header(cinfo, …)` through `jpeg_destroy_decompress(cinfo)`. Likewise for the compress side. Pinned by `crates/libjpeg-turbo-rs-capi/tests/capi_thread_affinity.rs`, which also counts live private state through the crate's non-exported test hooks, so a leak on the destroying thread is a number rather than a guess.
- **Supported:** several threads each running their own `cinfo` from create to destroy with no lock between them (same suite, eight threads).
- **Undefined:** two threads inside calls on the same `cinfo` at once. Upstream's `libjpeg.txt` (3.2.0, lines 2222-2225) says the same — *"the JPEG library currently is not thread-safe. You must not call jpeg_consume_input() from one thread of control if a different library routine is working on the same JPEG object in another thread"* — and there is nothing observable to assert about a data race, so it is stated here rather than tested.

**How it works.** The v8 `struct jpeg_decompress_struct` is ABI-mirrored byte-for-byte, so there is no room to append a private pointer. Upstream itself keeps per-instance internal state behind the opaque `struct jpeg_decomp_master *master` slot, which no consumer dereferences; the shim boxes `DecompressPrivate` there (`crates/libjpeg-turbo-rs-capi/src/jpeglib.rs`, `decompress_private_raw`), as it has always boxed `CompressPrivate` behind `jpeg_compress_struct::master`. `jpeg_destroy_*` is the single release point: it drops the box and nulls the slot, so an object destroyed and re-created at the same address starts clean (also pinned in the suite). `jpeg_abort_*` keeps the state, as upstream's `jpeg_abort` keeps its master. The private state has no registry and no lock (the coefficient-array table behind `jpeg_read_coefficients` is a separate, unchanged global mutex), so the change is not measurable on a single-threaded benchmark (`experiments/capi_thread_affinity_2026-09-08.md`).

**History.** Until 2026-09-08 the decompressor's state lived in a `thread_local!` map keyed by the `cinfo` address, with a second one holding the 12/16-bit scanline state, which kept ownership on the creating thread and dropped the state when that thread exited. P4-16 (closed 2026-05-19) documented that as a deliberate divergence and named FFmpeg's frame-threaded path as the trigger to fix it; P4-132 (#463) was that trigger, sharpened by upstream 3.2 removing thread-local storage from its libjpeg API entirely. Nothing about the current layout is stricter than upstream.

### Legacy TurboJPEG 1.x/2.x aliases — partial coverage (P4-18)

Our `libturbojpeg.so.0` cdylib exports the full **TurboJPEG 3** API (`tj3*`) and **21 of the 39** legacy 1.x/2.x aliases. The remaining 18 legacy symbols are intentionally not exported and live in `crates/libjpeg-turbo-rs-capi/tests/symbol_inventory.rs:190-207` as "documented-deprecated, migrate to the TJ3 successor". Consumers compiled against TJ 1.x/2.x headers that touch any of the 18 will fail at `dlsym` / link time with `symbol not found`; consumers that touch only the 21 wired aliases work today.

**Migration matrix.** Each missing symbol has a documented successor on the TJ3 surface; in most cases the signatures match closely enough that a thin C shim is one or two lines.

| Missing 1.x/2.x symbol | Recommended successor | Migration notes |
| --- | --- | --- |
| `tjAlloc(int bytes)` | `tj3Alloc(size_t bytes)` | Signature change is `int → size_t`; cast at the call site. Allocates from the same allocator. |
| `tjFree(unsigned char *buf)` | `tj3Free(void *buf)` | Pointer-type widening; no behavioural change. |
| `tjCompress(...)` | `tjCompress2(...)` (wired) → `tj3Compress8(...)` | The v1 entry point predates the buffer-size argument added in v2. Use `tjCompress2` directly; we already export it. |
| `tjCompressFromYUV(...)` | `tj3CompressFromYUV8(...)` | Pass quality / subsamp through `tj3Set(handle, TJPARAM_*, …)` before calling. |
| `tjCompressFromYUVPlanes(...)` | `tj3CompressFromYUVPlanes8(...)` | Same as above; planar variant. |
| `tjDecodeYUVPlanes(...)` | `tj3DecodeYUVPlanes8(...)` | Planar YUV → packed RGB conversion (no JPEG). |
| `tjDecompress(...)` | `tjDecompress2(...)` (wired) → `tj3Decompress8(...)` | Like `tjCompress`: use `tjDecompress2` we already export. |
| `tjDecompressHeader(...)` | `tjDecompressHeader3(...)` (wired) → `tj3DecompressHeader(...)` | Both 1.x and 2.x header-only variants are subsumed by the v3 form, which is wired. |
| `tjDecompressHeader2(...)` | `tjDecompressHeader3(...)` (wired) → `tj3DecompressHeader(...)` | Same as `tjDecompressHeader`. |
| `tjDecompressToYUV(...)` | `tj3DecompressToYUV8(...)` | Allocate output via `tj3YUVBufSize()` first. |
| `tjDecompressToYUV2(...)` | `tj3DecompressToYUV8(...)` | Upstream's body picks the scaling factor that fits the requested `width` x `height` and calls `tj3SetScalingFactor` first; a shim doing the same gets the scaled planes stock writes, into a `tjBufSizeYUV2(width, align, height, …)` buffer (P4-234 / #667). |
| `tjDecompressToYUVPlanes(...)` | `tj3DecompressToYUVPlanes8(...)` | Plane sizes via `tj3YUVPlaneSize()`; scaling as for `tjDecompressToYUV2`. |
| `tjEncodeYUV(...)` | `tjEncodeYUV3(...)` (wired) → `tj3EncodeYUV8(...)` | The v3 form is wired in `legacy.rs`. |
| `tjEncodeYUV2(...)` | `tjEncodeYUV3(...)` (wired) → `tj3EncodeYUV8(...)` | Same as `tjEncodeYUV`. |
| `tjEncodeYUVPlanes(...)` | `tj3EncodeYUVPlanes8(...)` | Planar variant. |
| `tjGetErrorCode(tjhandle h)` | `tj3GetErrorCode(tjhandle h)` | Signature compatible; return codes match `TJERR_*` enum. With no current error (a fresh handle, or after a call that clears it) the shim returns `TJERR_WARNING` where upstream returns `TJERR_FATAL` (P4-332). |
| `tjGetErrorStr(void)` (no-handle) | `tj3GetErrorStr(NULL)` (no-handle form) | TJ3 wraps the no-handle form behind a NULL-handle convention. |
| `tjGetScalingFactors(int *numFactors)` | `tj3GetScalingFactors(int *numFactors)` | Identical signature; return value is the same `tjscalingfactor *` array. |

**Tiny shim recipe.** If your consumer cannot be recompiled against TJ3, wrap the missing symbol in a one-line C function next to its callers and rebuild that translation unit only. Example:

```c
/* shim_legacy_tj.c — re-implement two missing symbols in terms of the TJ3 successors. */
#include <turbojpeg.h>
#include <stdlib.h>

unsigned char *tjAlloc(int bytes) { return tj3Alloc((size_t)bytes); }
void           tjFree (unsigned char *buf) { tj3Free(buf); }
```

Compile and link that file alongside your existing consumer; no source changes required upstream of the shim.

**If you absolutely need the 18 symbols wired in our cdylib itself** (e.g. you cannot ship an extra shim translation unit alongside, or you `LD_PRELOAD` the cdylib directly), see P4-18 Option A in `docs/last_mile/phase4.md`. Each symbol becomes a `pub extern "C" fn` in `crates/libjpeg-turbo-rs-capi/src/legacy.rs` that delegates to its `tj3*` successor — the implementation work is mechanical but not yet scheduled. File an issue with the use case to trigger the work.

### The `libjpeg.so.62` opt-in path

Our build.rs default is **`CAPI_SONAME=libjpeg.so.8`** (P4-3, 2026-05-17). The v6b SONAME `libjpeg.so.62` is no longer the default; it remains available as an opt-in for distro experiments.

**Updated 2026-08-11 (P4-110).** This section used to say the v6b SONAME
*works* for the majority of v6b consumers (Pillow 10.x, ImageMagick 7, libtiff
4.x, GD 2.x, FFmpeg 6.x) "because they only read fields that exist in both v6b
and v8 at compatible offsets". **That is no longer true, and the reason it
stopped being true is a bug fix.**

`jpeg_create_decompress` is a macro that expands to
`jpeg_CreateDecompress(cinfo, JPEG_LIB_VERSION, sizeof(struct
jpeg_decompress_struct))` **at the consumer's compile time**. A genuinely
v6b-compiled consumer therefore passes `62` and a v6b-sized struct, and since
P4-110 both are checked: it now gets `JERR_BAD_LIB_VERSION` from the first
call, exactly as a real v8 libjpeg gives it.

That is strictly better than what it replaced. Before the guard those
consumers did not "work" — they got this shim's full v8 struct written into
their smaller v6b allocation, past the end of it, which is the P0 P4-110 was
filed for. The failure modes below were the *observable* half of that; the
memory write was the dangerous half.

So: the v6b opt-in renames the library, and nothing more. It is useful only
where the consumers are themselves built against v8 headers and merely resolve
the `.so.62` name. For actual v6b consumers, use upstream libjpeg — and see
`docs/LAST_MILE.md`'s stage E, which says a v6b/v7 decision must never be made
"by putting a `.so.62` name on a v8 struct mirror".

The original list of silent breakages, kept because it explains what the guard
now prevents:

1. **A v6b consumer reads `cinfo.scale_num` / `cinfo.scale_denom` / `cinfo.do_fancy_upsampling`** — these are at v8 offsets (68, 72, 96 etc.) but a v6b struct does not have them. Our shim writes there. Result: depending on what the v6b consumer has at *those* byte offsets in *its* struct, we silently corrupt a v6b-only field.
2. **A v6b consumer reads `cinfo.is_baseline` (offset 312, v8-only)** — does not exist in v6b struct. Reading is undefined.
3. **A v6b consumer with a custom `jpeg_error_mgr` whose `format_message` walks an addon table** — works either way; format_message is at offset 0 of the error manager and is ABI-stable since libjpeg v6.

To opt into the v6b SONAME at build time (e.g. for distro replacement experiments where you control every consumer), set the single acknowledgement env:

```bash
CAPI_ACK_V6B_SONAME=1 cargo build -p libjpeg-turbo-rs-capi --release
```

The build script then auto-derives `CAPI_SONAME=libjpeg.so.62` and `CAPI_INSTALL_NAME=@rpath/libjpeg.62.dylib`, keeping the Linux SONAME and macOS install_name in lockstep so dyld can resolve the v6b name. Explicit `CAPI_SONAME` / `CAPI_INSTALL_NAME` overrides still win if you need a non-standard combination.

Without `CAPI_ACK_V6B_SONAME=1`, build.rs emits a loud `cargo:warning=` if v6b SONAME or install_name is requested by hand — the same warning fires if SONAME and install_name disagree on v6b vs v8 (which would silently break load-time resolution on macOS).

### `mem->max_memory_to_use` is enforced in the memory manager and on the classic decode sequence (P4-14)

**Updated 2026-08-13.** This section previously said the field was never
enforced and defaulted to `1000000000L`. Both statements are now out of date,
and the second was wrong when written: upstream's `jpeg_mem_init` returns **0**
(`jmemnobs.c:101-104`), meaning unlimited, and our default matches it.

`cinfo->mem->max_memory_to_use` is present at the correct upstream offset — a
compile-time `offset_of!` assertion in `crates/libjpeg-turbo-rs-capi/src/memmgr.rs`
fails the build if it ever drifts — and `realize_virt_arrays` now compares
against it, which is the only place upstream consults it either. Exceeding it
raises `JERR_NO_BACKING_STORE` ("Memory limit exceeded", code 51), matching
upstream's shipped no-backing-store build.

**The classic decode sequence is bounded too (2026-08-13):**
`jpeg_read_header` → `jpeg_start_decompress` → `jpeg_read_scanlines` runs on
the native decoder rather than through the vtable, so `jpeg_start_decompress`
performs the equivalent check itself, with upstream's scope and accounting:
the budget applies exactly when whole-image coefficient arrays would exist —
multi-scan streams (progressive or non-interleaved sequential) and
buffered-image mode — and weighs only those coefficient-array bytes
(byte-equal to upstream's `maximum_space` on 13 bisected geometries),
including upstream's clamp that realizes a stream at *any* positive budget
when every array fits one access window. Refusal is
`JERR_NO_BACKING_STORE` at start; baseline single-scan decodes outside
buffered-image mode are never bounded, matching stock (measured:
`examples/classic_budget_oracle.c` trace-compared verbatim). Known residue: for multi-window streams stock's
refusal threshold sits above the coefficient bytes (strip mechanics plus
the already-allocated deduction — measured 1.5×–4.1× above on small
images, 1.7% at 1024×1024), so in that band we accept where stock refuses;
and a *suspending* source in buffered-image mode defers decoding past the
check entirely. Both are recorded in P4-14.

**Scope of the enforcement, precisely.** `realize_virt_arrays` compares the
budget against the virtual arrays' full footprint and raises
`JERR_NO_BACKING_STORE` when it does not fit. This is **stricter than
upstream** in one direction: upstream parcels a shortfall into strips of
`maxaccess` rows and only fails when even that minimum will not fit, so a
budget landing between the minimum and the full footprint succeeds there and
fails here. Honouring such a budget requires strip-wise realization, which
P4-14 tracks. The alternative — allocating full height anyway and silently
exceeding a budget the caller set — is worse.

It is also **laxer** in another: `total_space_allocated` counts only pooled
blocks, not the manager struct or the boxed virtual-array controls that
upstream includes, so very close to the limit we can accept a request upstream
refuses.

`alloc_small`, `alloc_large`, `alloc_sarray`, `request_virt_sarray` and
`request_virt_barray` still allocate without consulting the budget; upstream
does not check it there either.

**For the tightest bound on untrusted input**, the Rust-side controls remain
stronger than upstream's field ever was: `TJPARAM_MAXMEMORY` and
`TJPARAM_MAXPIXELS` on the TurboJPEG API, or `Decoder::set_max_memory()` /
`DecodeLimits` on the Rust API, bound the output buffer and the decode's
planes as well as the coefficient arrays — at every precision since P4-199 —
though not every allocation: docs/STABILITY.md "What the memory budget covers" lists what the
estimate leaves out. `docs/FEATURE_PARITY.md`
marks this area ✅ on the strength of those; the classic `cinfo->mem` field
documented here now matches upstream's behaviour on the documented decode
sequence, with the strip-wise and overhead residues P4-14 records.

## Field-presence reference

The list below is the contract we mirror from `references/libjpeg-turbo/src/jpeglib.h`. Field names that appear under "v6b layout" are present in the v6b ABI; everything below them is appended in later versions.

### `struct jpeg_decompress_struct` (v8 layout, LP64)

```
common (all versions):
  err               offset   0  (jpeg_error_mgr*)
  mem               offset   8  (jpeg_memory_mgr*)
  progress          offset  16  (jpeg_progress_mgr*)
  client_data       offset  24  (void*)
  is_decompressor   offset  32  (boolean)
  global_state      offset  36  (int)

v6b layout (also present in v8):
  src               offset  40  (jpeg_source_mgr*)
  image_width       offset  48
  image_height      offset  52
  num_components    offset  56
  jpeg_color_space  offset  60
  out_color_space   offset  64

v7+ extensions (NOT in v6b):
  scale_num         offset  68
  scale_denom       offset  72
  output_gamma      offset  80
  buffered_image    offset  88
  raw_data_out      offset  92
  ... (continued — see jpeglib.rs:226-338)

v8+ extensions (NOT in v6b or v7):
  is_baseline       offset 312   (boolean, JPEG_LIB_VERSION >= 80)
  ... (block_size etc. — see jpeglib.rs:318+)
```

For the full enumeration of v6b → v7 → v8 differences, see the `#if JPEG_LIB_VERSION >= 70` and `>= 80` blocks in `references/libjpeg-turbo/src/jpeglib.h:191,371,393,419,465,498,654,697,742,1003`.

### `struct jpeg_compress_struct`

Symmetric to the decompress side — refer to `crates/libjpeg-turbo-rs-capi/src/jpeglib.rs` and `references/libjpeg-turbo/src/jpeglib.h:300+` for the per-version field list.

## Roadmap — T4 (v6b/v7 drop-in) is tracked as P2-A

T4 ("System v6b/v7 drop-in") is an explicit non-goal under the current
default. The only honest path to closing it is the per-ABI cdylib
matrix tracked as **P2-A** in the master plan
(`/Users/yhkwon/.claude/plans/dreamy-moseying-swing.md`). When triggered
the work is:

1. Add a `CAPI_LIB_VERSION = 62 | 70 | 80` cfg gate.
2. Generate per-version `JpegDecompressPublic` / `JpegCompressPublic` types with conditional fields (likely via `bindgen` or a small build-time code-gen step — hand-maintaining three ~200-field mirrors is known-fragile).
3. Pin per-version offset assertions for each.
4. Build per-version cdylibs (`libjpeg.so.62.cdylib`, `libjpeg.so.7.cdylib`, `libjpeg.so.8.cdylib`).
5. Add a CI matrix entry per version.

This is genuinely large work and is *out of scope* for the current "v8-targeted with documented v6b risk" policy. The decision to take it on should be evidence-driven: at least one named real consumer that we want to support, and an explicit user requirement that opt-in `CAPI_SONAME=libjpeg.so.8` is not acceptable.

## Binary distribution (P4-131 — PARTIAL)

**Tagged releases attach native bundles** for `x86_64`/`aarch64` Linux,
`x86_64`/`aarch64` macOS and `x86_64` Windows (MSVC): the libraries with their
SONAME chains — on Windows the DLLs with their import libraries — the headers,
the `.pc` files and the CMake config, checksummed by a single `SHA256SUMS`.
Before 2026-08-18 there was no such artifact, and a packager wanting to replace
a system `libjpeg.so.8` had to clone, install a Rust toolchain, build, and run
`scripts/install_capi.sh` by hand.

The bundle *is* that script's output — `scripts/package_capi_release.sh` runs
it and archives the result unchanged. That is the one staging path P4-124 needs
before a packager's download can be the tree the downstream harnesses test;
P4-124 is open, and those harnesses still stage the raw cargo cdylib. Contents,
verification and install steps are in
[`RELEASE_ARTIFACTS.md`](RELEASE_ARTIFACTS.md).

**Downloading it does not make this a drop-in.** The convenience cuts against
the tier table: a packager who builds from source reads it on the way past, and
one who unpacks a `.so` does not. The T3 classic-ABI gaps are open, the bundle
says so in its own `BUNDLE.txt`, and the tiers above still govern whether it
may replace a system library.

One part of **P4-131 (#462)** remains open, which is why it is PARTIAL rather
than closed.

### Windows — shipped since 2026-09-07, MSVC only

`install_capi.sh` stages upstream's Visual C++ layout on Windows: the DLL as
`bin/jpeg8.dll` (`jpeg62.dll` under the `--soname` v6b opt-in, with the same
documented risk as on Linux) and `bin/turbojpeg.dll`, with import libraries
`lib/jpeg.lib` and `lib/turbojpeg.lib`. There is no SONAME: a Windows
consumer's import table records the DLL's file name, so the name is the
identity, and the import libraries are regenerated from the DLL's export table
to bind to the shipped names — cargo's own import library binds to
`libjpeg_turbo_rs_capi.dll`, which the bundle does not contain. The `.pc`
files keep `-ljpeg`, which under MSVC pkg-config (`--msvc-syntax`) is
`jpeg.lib`; a MinGW consumer expects `libjpeg-8.dll` and `libjpeg.dll.a`
instead, and no bundle ships that layout. C's `unsigned long` has 32 bits on
64-bit Windows, and so have the sizes of the TurboJPEG functions before
version 3 (P4-368). `boolean` differs from stock's (P4-334). The DLL links the dynamic Visual C++
runtime, as upstream's does. [`RELEASE_ARTIFACTS.md`](RELEASE_ARTIFACTS.md)
has the install steps.

### Signing and SBOM — attested since 2026-09-07

Every bundle a release attaches carries Sigstore build provenance and a
CycloneDX SBOM, both signed by the release workflow's own identity in the job
that built the bytes. `gh attestation verify <bundle> --repo
developer0hye/libjpeg-turbo-rs` checks origin, which the checksum beside the
file never could. Upstream libjpeg-turbo ships GPG-signed source tarballs; the
mechanism differs (keyless Sigstore, bound to a workflow rather than to a
maintainer's key) but the question it answers — *did this come from the
project?* — is the same. [`RELEASE_ARTIFACTS.md`](RELEASE_ARTIFACTS.md) has
the verification commands and what a verified attestation does and does not
prove.

### Distro packaging (deb/rpm) — undecided

Still neither in scope nor a recorded non-goal, which is itself the problem: a
packager cannot plan against "unstated". The trade-off is that first-party
`.deb`/`.rpm` packages would reach the consumers most exposed to the T3 gaps
above, while the same packages are what a distribution would need in order to
evaluate the library at all. The tarballs now give a packager everything a
`debian/rules` needs, so what is left is whether this project wants to be the
packager itself.

**This is a maintainer decision, not a technical one**, and it is recorded as
open rather than resolved here. #462 carries it.

## Verification commands

```bash
# Default build (libjpeg.so.8 SONAME, v8 layout — the safe, recommended path).
cargo build -p libjpeg-turbo-rs-capi --release
otool -D target/release/liblibjpeg_turbo_rs_capi.dylib  # macOS — expects libjpeg.8.dylib
readelf -d target/release/liblibjpeg_turbo_rs_capi.so | grep SONAME  # Linux — expects libjpeg.so.8

# v6b opt-in (documented-risk path). One env switches everything:
# the build script derives CAPI_SONAME=libjpeg.so.62 and
# CAPI_INSTALL_NAME=@rpath/libjpeg.62.dylib automatically.
CAPI_ACK_V6B_SONAME=1 cargo build -p libjpeg-turbo-rs-capi --release

# Verify the offset assertions catch any future struct-shape drift.
cargo build -p libjpeg-turbo-rs-capi --release  # const-eval asserts run at compile time
```
