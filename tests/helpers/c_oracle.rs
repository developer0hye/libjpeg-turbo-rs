//! Builds and runs the C reference oracles that the stock tools cannot
//! stand in for: the four-component CMYK oracle, and the gray→4bpp
//! TurboJPEG oracle added for issue #369.
//!
//! Issues #313 / #339. Every other encode cross-check shells out to `cjpeg`,
//! but cjpeg reads only PNM/BMP/GIF/Targa — it cannot ingest CMYK at all. The
//! four-component path therefore had no C reference and its options were only
//! ever compared against themselves, which is how an 18-byte spurious JFIF
//! marker survived in every CMYK file we ever wrote.
//!
//! `examples/cmyk_encode_c_oracle.c` drives libjpeg directly to close that
//! gap. It needs libjpeg's headers and library, which a runtime-only install
//! does not provide, so this module locates a development install and compiles
//! the harness on demand, caching the binary next to the test executables.
//!
//! Set `CMYK_C_ORACLE` to a prebuilt binary to skip discovery and compilation
//! entirely — useful where libjpeg is built from source in a non-standard
//! layout.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

/// Serializes builds within a process. Tests run concurrently and several will
/// ask for the oracle at once; without this they race to compile into the same
/// artifact directory, and the loser sees its staging file renamed out from
/// under it. That failure surfaces as "no libjpeg install found", which is a
/// thoroughly misleading way to say "you lost a race".
static BUILD_LOCK: Mutex<()> = Mutex::new(());

/// A libjpeg development install: headers plus a linkable library.
struct LibjpegDevInstall {
    include_dir: PathBuf,
    lib_dir: PathBuf,
}

/// Prefixes to search for a development install, most specific first.
///
/// An explicit `LIBJPEG_TURBO_PREFIX` is **exclusive**, matching the rule the
/// C-ABI crate's helpers already apply and the rule `helpers::c_tool_path`
/// applies to the command-line tools. Falling through would defeat the reason
/// the variable exists: a leg that names 3.2.0 and finds only the tools there
/// would compile its C oracles against whatever `/usr` happens to ship — on
/// Ubuntu, 2.1.x — and report the result as a 3.2.0 comparison (P4-130).
/// Failing closed turns a mis-provisioned prefix into an error instead.
fn dev_prefixes() -> Vec<PathBuf> {
    if let Ok(prefix) = std::env::var("LIBJPEG_TURBO_PREFIX") {
        return vec![PathBuf::from(prefix)];
    }
    let mut prefixes: Vec<PathBuf> = Vec::new();
    if let Ok(prefix) = std::env::var("CONDA_PREFIX") {
        prefixes.push(PathBuf::from(prefix));
    }
    prefixes.extend(
        [
            "/opt/libjpeg-turbo",
            "/opt/homebrew/opt/jpeg-turbo",
            "/opt/homebrew",
            "/usr/local",
            "/usr",
        ]
        .iter()
        .map(PathBuf::from),
    );
    prefixes
}

fn find_libjpeg_dev() -> Option<LibjpegDevInstall> {
    for prefix in dev_prefixes() {
        let include_dir: PathBuf = prefix.join("include");
        if !include_dir.join("jpeglib.h").exists() {
            continue;
        }
        for lib_name in ["lib64", "lib"] {
            let lib_dir: PathBuf = prefix.join(lib_name);
            let has_library: bool = ["libjpeg.a", "libjpeg.so", "libjpeg.dylib"]
                .iter()
                .any(|file| lib_dir.join(file).exists());
            if has_library {
                return Some(LibjpegDevInstall {
                    include_dir,
                    lib_dir,
                });
            }
        }
    }
    None
}

/// A directory two levels above the test executable: `target/<profile>/` up
/// to Cargo 1.99 (`deps/<test-binary>`), the test's own unit directory from
/// 1.100 (`build/<pkg>/<hash>/out/<test-binary>`). Either way it is inside
/// the build directory, writable and gitignored, so the compiled oracle stays
/// out of the source tree.
fn artifact_dir() -> Option<PathBuf> {
    let mut path: PathBuf = std::env::current_exe().ok()?;
    path.pop();
    path.pop();
    Some(path)
}

/// Locate — building if necessary — the CMYK reference oracle.
///
/// Returns `None` when no libjpeg development install can be found, which is
/// the ordinary state of a machine with only the runtime tools installed.
/// Callers apply the project's skip-locally / fail-in-CI policy.
pub fn cmyk_c_oracle() -> Option<PathBuf> {
    if let Ok(prebuilt) = std::env::var("CMYK_C_ORACLE") {
        let path: PathBuf = PathBuf::from(prebuilt);
        if path.exists() {
            return Some(path);
        }
        // An explicit path that does not exist is a misconfiguration, not a
        // reason to silently fall back to a different binary.
        panic!("CMYK_C_ORACLE points at {path:?}, which does not exist");
    }

    let artifact_dir: PathBuf = artifact_dir()?;
    let oracle: PathBuf = artifact_dir.join("cmyk_encode_c_oracle");
    let _guard = BUILD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let source: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("cmyk_encode_c_oracle.c");
    if !source.exists() {
        return None;
    }
    if is_newer(&oracle, &source) {
        return Some(oracle);
    }

    let install: LibjpegDevInstall = find_libjpeg_dev()?;

    // Build to a name unique across processes and rename, so a concurrently
    // running test binary cannot observe a half-written executable or compile
    // into the same staging path.
    let staging: PathBuf =
        artifact_dir.join(format!("cmyk_encode_c_oracle.{}.tmp", std::process::id()));
    let compiler: String = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let output = Command::new(&compiler)
        .arg("-O2")
        .arg("-o")
        .arg(&staging)
        .arg(&source)
        .arg(format!("-I{}", install.include_dir.display()))
        .arg(format!("-L{}", install.lib_dir.display()))
        .arg("-ljpeg")
        .arg(format!("-Wl,-rpath,{}", install.lib_dir.display()))
        .output()
        .ok()?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&staging);
        panic!(
            "failed to build the CMYK C oracle with {compiler} against {:?}:\n{}",
            install.include_dir,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    if std::fs::rename(&staging, &oracle).is_err() {
        // Another test binary finished first and its build is equally valid.
        let _ = std::fs::remove_file(&staging);
        return oracle.exists().then_some(oracle);
    }
    Some(oracle)
}

/// Locate — building if necessary — the tables-only reference oracle
/// (`examples/tables_only_c_oracle.c`).
///
/// P4-116: `jpeg_write_tables()` has no `cjpeg` switch, so the abbreviated
/// tables-only stream can only be cross-validated through the library API.
/// Same build-and-cache and `None`-means-skip contract as [`cmyk_c_oracle`].
pub fn tables_only_c_oracle() -> Option<PathBuf> {
    build_libjpeg_oracle("tables_only_c_oracle")
}

/// Locate the arbitrary-sampling and installed-table oracle for issue #673.
pub fn custom_sampling_c_oracle() -> Option<PathBuf> {
    build_libjpeg_oracle("custom_sampling_c_oracle")
}

/// Locate — building if necessary — the YCbCr-output oracle
/// (`examples/ycbcr_decode_c_oracle.c`).
///
/// Issue #683 / P4-244: neither `djpeg` nor TurboJPEG can ask libjpeg for
/// `out_color_space = JCS_YCbCr`, so this program is the only C reference for
/// `Decoder::set_output_colorspace(ColorSpace::YCbCr)`. Same build-and-cache
/// and `None`-means-skip contract as [`cmyk_c_oracle`].
pub fn ycbcr_decode_c_oracle() -> Option<PathBuf> {
    build_libjpeg_oracle("ycbcr_decode_c_oracle")
}

/// Locate (building if necessary) the raw component-plane oracle
/// (`examples/raw_decode_c_oracle.c`), which drives libjpeg's
/// `jpeg_read_raw_data` with `raw_data_out = TRUE`. Same build-and-cache and
/// `None`-means-skip contract as [`cmyk_c_oracle`].
pub fn raw_decode_c_oracle() -> Option<PathBuf> {
    build_libjpeg_oracle("raw_decode_c_oracle")
}

/// One component plane as libjpeg's raw output reports it: its
/// `downsampled_width` x `downsampled_height` active area, row by row.
pub struct CRawPlane {
    pub width: usize,
    pub height: usize,
    pub samples: Vec<u8>,
}

/// Decode `jpeg` through the raw oracle. `smoothing` is libjpeg's
/// `do_block_smoothing`, on by default there.
///
/// `Err(stderr)` is libjpeg refusing the stream, for the caller to assert on.
pub fn decode_with_raw_c_oracle(
    oracle: &Path,
    jpeg: &[u8],
    smoothing: bool,
) -> Result<Vec<CRawPlane>, String> {
    let dir = tempfile::tempdir().expect("tempdir for the raw oracle input");
    let input: PathBuf = dir.path().join("raw_oracle_input.jpg");
    std::fs::write(&input, jpeg).expect("write the raw oracle input");
    let mut command = Command::new(oracle);
    command.arg(&input);
    if !smoothing {
        command.arg("nosmooth");
    }
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("failed to run {oracle:?}: {error:?}"));
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    let mut rest: &[u8] = &output.stdout;
    fn next_line(rest: &mut &[u8]) -> Vec<usize> {
        let newline: usize = rest
            .iter()
            .position(|&byte| byte == b'\n')
            .expect("raw oracle header line");
        let line: String = String::from_utf8_lossy(&rest[..newline]).into_owned();
        *rest = &rest[newline + 1..];
        line.split_whitespace()
            .filter(|field| *field != "RAW")
            .map(|field| field.parse().expect("raw oracle number"))
            .collect()
    }
    let components: usize = next_line(&mut rest)[0];
    let mut planes: Vec<CRawPlane> = Vec::with_capacity(components);
    for _ in 0..components {
        let dims: Vec<usize> = next_line(&mut rest);
        let (width, height): (usize, usize) = (dims[0], dims[1]);
        assert!(
            rest.len() >= width * height,
            "raw oracle wrote a short {width}x{height} plane"
        );
        planes.push(CRawPlane {
            width,
            height,
            samples: rest[..width * height].to_vec(),
        });
        rest = &rest[width * height..];
    }
    assert!(rest.is_empty(), "raw oracle wrote trailing bytes");
    Ok(planes)
}

/// Scaling, upsampling and cropping for the YCbCr and CMYK output oracle.
pub struct CYcbcrRequest {
    /// `scale_num / scale_denom`.
    pub scale: (u32, u32),
    /// `do_fancy_upsampling`.
    pub fancy: bool,
    /// `djpeg -crop`-style region: x, y, width, height in output pixels.
    pub crop: Option<(usize, usize, usize, usize)>,
}

/// Decode `jpeg` through the YCbCr oracle.
///
/// `Ok((width, height, samples))` is libjpeg's interleaved Y, Cb, Cr output.
/// `Err(stderr)` is libjpeg refusing the request — an expected outcome for
/// sources it will not convert (e.g. `JERR_CONVERSION_NOTIMPL`), which the
/// caller asserts on rather than skipping.
pub fn decode_with_ycbcr_c_oracle(
    oracle: &Path,
    jpeg: &[u8],
    request: &CYcbcrRequest,
) -> Result<(usize, usize, Vec<u8>), String> {
    decode_color_output(oracle, jpeg, request, false)
}

/// Request stock libjpeg's interleaved CMYK output for a CMYK or YCCK JPEG.
pub fn decode_with_cmyk_c_oracle(
    oracle: &Path,
    jpeg: &[u8],
    request: &CYcbcrRequest,
) -> Result<(usize, usize, Vec<u8>), String> {
    decode_color_output(oracle, jpeg, request, true)
}

fn decode_color_output(
    oracle: &Path,
    jpeg: &[u8],
    request: &CYcbcrRequest,
    cmyk: bool,
) -> Result<(usize, usize, Vec<u8>), String> {
    let dir = tempfile::tempdir().expect("tempdir for the color oracle input");
    let input: PathBuf = dir.path().join("color_oracle_input.jpg");
    std::fs::write(&input, jpeg).expect("write the color oracle input");
    let mut command = Command::new(oracle);
    command
        .arg(&input)
        .arg(request.scale.0.to_string())
        .arg(request.scale.1.to_string())
        .arg(if request.fancy { "1" } else { "0" });
    if let Some((x, y, width, height)) = request.crop {
        for value in [x, y, width, height] {
            command.arg(value.to_string());
        }
    }
    let (tag, channels) = if cmyk {
        command.arg("--cmyk");
        ("CMYK", 4)
    } else {
        ("YCbCr", 3)
    };
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("failed to run {oracle:?}: {error:?}"));
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    let newline: usize = output
        .stdout
        .iter()
        .position(|&byte| byte == b'\n')
        .expect("color oracle header line");
    let header: String = String::from_utf8_lossy(&output.stdout[..newline]).into_owned();
    let fields: Vec<&str> = header.split_whitespace().collect();
    assert!(
        fields.len() == 3 && fields[0] == tag,
        "malformed color oracle header {header:?}"
    );
    let width: usize = fields[1].parse().expect("oracle width");
    let height: usize = fields[2].parse().expect("oracle height");
    let samples: Vec<u8> = output.stdout[newline + 1..].to_vec();
    assert_eq!(
        samples.len(),
        width * height * channels,
        "color oracle wrote a short image for {width}x{height}"
    );
    Ok((width, height, samples))
}

/// Shared build-and-cache for the `libjpeg`-linked oracles under `examples/`.
fn build_libjpeg_oracle(stem: &str) -> Option<PathBuf> {
    let artifact_dir: PathBuf = artifact_dir()?;
    // Different pinned releases must never share a cached executable.
    use std::hash::{Hash, Hasher};
    let install: LibjpegDevInstall = find_libjpeg_dev()?;
    let mut key = std::collections::hash_map::DefaultHasher::new();
    install.include_dir.hash(&mut key);
    install.lib_dir.hash(&mut key);
    let cache_name = format!("{stem}-{:x}", key.finish());
    let oracle: PathBuf = artifact_dir.join(&cache_name);
    let _guard = BUILD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let source: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join(format!("{stem}.c"));
    if !source.exists() {
        return None;
    }
    let headers = install.include_dir.join("jpeglib.h");
    let library = ["libjpeg.a", "libjpeg.so", "libjpeg.dylib"]
        .iter()
        .map(|name| install.lib_dir.join(name))
        .find(|path| path.exists())?;
    if is_newer(&oracle, &source) && is_newer(&oracle, &headers) && is_newer(&oracle, &library) {
        return Some(oracle);
    }

    let staging: PathBuf = artifact_dir.join(format!("{cache_name}.{}.tmp", std::process::id()));
    let compiler: String = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let output = Command::new(&compiler)
        .arg("-O2")
        .arg("-o")
        .arg(&staging)
        .arg(&source)
        .arg(format!("-I{}", install.include_dir.display()))
        .arg(format!("-L{}", install.lib_dir.display()))
        .arg("-ljpeg")
        .arg(format!("-Wl,-rpath,{}", install.lib_dir.display()))
        .output()
        .ok()?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&staging);
        panic!(
            "failed to build the {stem} C oracle with {compiler} against {:?}:\n{}",
            install.include_dir,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    if std::fs::rename(&staging, &oracle).is_err() {
        let _ = std::fs::remove_file(&staging);
        return oracle.exists().then_some(oracle);
    }
    Some(oracle)
}

/// A TurboJPEG development install: `turbojpeg.h` plus a linkable
/// `libturbojpeg`. Discovered separately from libjpeg because runtime
/// packages (e.g. `libjpeg-turbo-progs`) ship neither, and some prefixes
/// carry one library but not the other.
fn find_turbojpeg_dev() -> Option<LibjpegDevInstall> {
    for prefix in dev_prefixes() {
        let include_dir: PathBuf = prefix.join("include");
        if !include_dir.join("turbojpeg.h").exists() {
            continue;
        }
        for lib_name in ["lib64", "lib"] {
            let lib_dir: PathBuf = prefix.join(lib_name);
            let has_library: bool = ["libturbojpeg.a", "libturbojpeg.so", "libturbojpeg.dylib"]
                .iter()
                .any(|file| lib_dir.join(file).exists());
            if has_library {
                return Some(LibjpegDevInstall {
                    include_dir,
                    lib_dir,
                });
            }
        }
    }
    None
}

/// Locate — building if necessary — the issue #369 gray→4bpp TurboJPEG
/// oracle (`examples/gray_argb_c_oracle.c`). Same build-and-cache and
/// `None`-means-skip contract as [`cmyk_c_oracle`], but linked against
/// `libturbojpeg` (tj3 API) rather than `libjpeg`, and with no prebuilt-binary
/// environment override.
pub fn gray_argb_c_oracle() -> Option<PathBuf> {
    let artifact_dir: PathBuf = artifact_dir()?;
    let oracle: PathBuf = artifact_dir.join("gray_argb_c_oracle");
    let _guard = BUILD_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let source: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("gray_argb_c_oracle.c");
    if !source.exists() {
        return None;
    }
    if is_newer(&oracle, &source) {
        return Some(oracle);
    }

    let install: LibjpegDevInstall = find_turbojpeg_dev()?;

    let staging: PathBuf =
        artifact_dir.join(format!("gray_argb_c_oracle.{}.tmp", std::process::id()));
    let compiler: String = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let output = Command::new(&compiler)
        .arg("-O2")
        .arg("-o")
        .arg(&staging)
        .arg(&source)
        .arg(format!("-I{}", install.include_dir.display()))
        .arg(format!("-L{}", install.lib_dir.display()))
        .arg("-lturbojpeg")
        .arg(format!("-Wl,-rpath,{}", install.lib_dir.display()))
        .output()
        .ok()?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&staging);
        panic!(
            "failed to build the gray-ARGB C oracle with {compiler} against {:?}:\n{}",
            install.include_dir,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    if std::fs::rename(&staging, &oracle).is_err() {
        let _ = std::fs::remove_file(&staging);
        return oracle.exists().then_some(oracle);
    }
    Some(oracle)
}

/// Decode `jpeg_path` through the gray-ARGB oracle to `format_name`
/// (e.g. "ARGB"), returning the raw 4bpp pixel buffer.
///
/// Panics on oracle failure: once the harness exists, a non-zero exit is a
/// real problem with the case under test, not a reason to skip.
pub fn decode_with_gray_argb_c_oracle(
    oracle: &Path,
    jpeg_path: &Path,
    format_name: &str,
) -> Vec<u8> {
    let output = Command::new(oracle)
        .arg(jpeg_path)
        .arg(format_name)
        .output()
        .unwrap_or_else(|error| panic!("failed to run {oracle:?}: {error:?}"));
    assert!(
        output.status.success() && !output.stdout.is_empty(),
        "gray-ARGB C oracle failed for {format_name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn is_newer(candidate: &Path, source: &Path) -> bool {
    let (Ok(candidate_meta), Ok(source_meta)) = (candidate.metadata(), source.metadata()) else {
        return false;
    };
    match (candidate_meta.modified(), source_meta.modified()) {
        (Ok(built), Ok(edited)) => built >= edited,
        _ => false,
    }
}

/// Encode raw interleaved CMYK through the C oracle, returning the JPEG bytes.
///
/// Panics on oracle failure: once the harness exists, a non-zero exit is a real
/// problem with the case under test, not a reason to skip.
pub fn encode_with_cmyk_c_oracle(oracle: &Path, pixels: &[u8], args: &[String]) -> Vec<u8> {
    use std::io::Write;
    use std::process::Stdio;

    let mut child = Command::new(oracle)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|error| panic!("failed to spawn {oracle:?}: {error:?}"));
    let mut stdin = child.stdin.take().expect("oracle stdin");
    let payload: Vec<u8> = pixels.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&payload);
    });
    let output = child
        .wait_with_output()
        .unwrap_or_else(|error| panic!("failed to run {oracle:?}: {error:?}"));
    let _ = writer.join();
    assert!(
        output.status.success() && !output.stdout.is_empty(),
        "CMYK C oracle failed for args {args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

/// Locate — building if necessary — the 12-bit CMYK / YCCK oracle
/// (`examples/cmyk12_c_oracle.c`).
///
/// Issue #694: `cjpeg` reads no four-component input and `djpeg` writes no
/// four-component output, so a 12-bit CMYK or YCCK stream can only be made
/// and decoded through the library API. Same build-and-cache and
/// `None`-means-skip contract as [`cmyk_c_oracle`].
pub fn cmyk12_c_oracle() -> Option<PathBuf> {
    build_libjpeg_oracle("cmyk12_c_oracle")
}

/// Encode interleaved 12-bit C, M, Y, K samples through the oracle; `ycck`
/// stores them as YCCK (Adobe transform 2) rather than CMYK.
pub fn encode_with_cmyk12_c_oracle(
    oracle: &Path,
    samples: &[i16],
    width: usize,
    height: usize,
    quality: u8,
    ycck: bool,
) -> Vec<u8> {
    use std::io::Write;
    use std::process::Stdio;

    assert_eq!(samples.len(), width * height * 4, "CMYK sample count");
    let mut child = Command::new(oracle)
        .arg("encode")
        .arg(width.to_string())
        .arg(height.to_string())
        .arg(quality.to_string())
        .arg(if ycck { "ycck" } else { "cmyk" })
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|error| panic!("failed to spawn {oracle:?}: {error:?}"));
    let mut stdin = child.stdin.take().expect("oracle stdin");
    let payload: Vec<u8> = samples.iter().flat_map(|s| s.to_ne_bytes()).collect();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&payload);
    });
    let output = child
        .wait_with_output()
        .unwrap_or_else(|error| panic!("failed to run {oracle:?}: {error:?}"));
    let _ = writer.join();
    assert!(
        output.status.success() && !output.stdout.is_empty(),
        "12-bit CMYK oracle failed to encode: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

/// Decode a 12-bit JPEG through the oracle at libjpeg's default output colour
/// space, returning `(width, height, components, samples)`.
pub fn decode_with_cmyk12_c_oracle(oracle: &Path, jpeg: &[u8]) -> (usize, usize, usize, Vec<i16>) {
    let dir = tempfile::tempdir().expect("tempdir for the 12-bit CMYK oracle input");
    let input: PathBuf = dir.path().join("cmyk12_oracle_input.jpg");
    std::fs::write(&input, jpeg).expect("write the 12-bit CMYK oracle input");
    let output = Command::new(oracle)
        .arg("decode")
        .arg(&input)
        .output()
        .unwrap_or_else(|error| panic!("failed to run {oracle:?}: {error:?}"));
    assert!(
        output.status.success(),
        "12-bit CMYK oracle failed to decode: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let newline: usize = output
        .stdout
        .iter()
        .position(|&byte| byte == b'\n')
        .expect("12-bit CMYK oracle header line");
    let header: String = String::from_utf8_lossy(&output.stdout[..newline]).into_owned();
    let fields: Vec<usize> = header
        .split_whitespace()
        .map(|field| field.parse().expect("numeric oracle header field"))
        .collect();
    assert_eq!(fields.len(), 3, "malformed oracle header {header:?}");
    let samples: Vec<i16> = output.stdout[newline + 1..]
        .chunks_exact(2)
        .map(|pair| i16::from_ne_bytes([pair[0], pair[1]]))
        .collect();
    assert_eq!(
        samples.len(),
        fields[0] * fields[1] * fields[2],
        "12-bit CMYK oracle wrote a short image"
    );
    (fields[0], fields[1], fields[2], samples)
}
