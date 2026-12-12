//! Code-level FFI safety gate for `crates/libjpeg-turbo-rs-capi/src/`.
//!
//! Several memory-safety defects shipped in `libjpeg-turbo-rs-capi` <= 0.3.1
//! shared structural patterns that no 64-bit host test or native run could
//! reliably catch:
//!
//! 1. **Literal byte offsets into C structs (P4-196 / GHSA-2gg8-p3wj-x26h,
//!    P4-333 / GHSA-5x8v-v936-jwq5):** `(cinfo as *const u8).add(32)` and
//!    `(cinfo as *const u8).add(8)` were right on LP64 and caused type
//!    confusion on 32-bit targets. Struct offsets must come from
//!    `std::mem::offset_of!`, `size_of::<...>()` / `COMMON_*_OFFSET`, or
//!    typed pointer access — never hardcoded numeric byte offsets (including
//!    `wrapping_add` / `wrapping_sub` on byte-pointer casts).
//! 2. **Returning pointers into replaceable `CString` allocations (P4-301 /
//!    GHSA-gvx6-qj7q-m29j, P4-331 / GHSA-w937-6qf5-gr56):** `CString` error
//!    slots were replaced and freed while callers held the old pointer.
//!    TurboJPEG error-string modules must stay free of `CString`, `jpeglib.rs`
//!    must never hand out `last_error.as_ptr()`, and no `CString::...as_ptr()`
//!    escape may enter `capi/src/`, even when split across lines by rustfmt.
//! 3. **Unregistered `extern "C"` string-returning exports:** every exported
//!    `extern "C" fn` returning `*const <path::>c_char` or `*mut <path::>c_char`
//!    must be registered below with a non-empty list of Miri test suites
//!    selected by an executable `cargo miri test` step inside `.github/workflows/ci.yml`'s
//!    `miri` job, so a new string-returning C-ABI symbol cannot land without
//!    an explicit pointer-lifetime test under Miri.
//!
//! **Mechanism:** pure scanning rules over the comment- and literal-masked
//! source (`tests/helpers/unsafe_scan.rs`), plus negative self-tests that
//! replay the exact historical P4-196, P4-333, P4-301, and P4-331 patterns
//! (including multiline, qualified-path, wrapping-offset, and non-Miri-job
//! bypass shapes) to prove each rule fails when violated.
//!
//! **Environment:** reads the repository source tree, so it skips when run
//! from a packaged crate or under `wasm32-wasip1` where sibling crate sources
//! are absent.

#![cfg(not(target_arch = "wasm32"))]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[path = "helpers/unsafe_scan.rs"]
mod unsafe_scan;
use unsafe_scan::masked_code;

const CAPI_SRC_DIR: &str = "crates/libjpeg-turbo-rs-capi/src";
const CI_WORKFLOW: &str = ".github/workflows/ci.yml";

/// Modules that implement TurboJPEG / error-string FFI surfaces and must stay
/// completely free of `CString` (fixed per-handle / per-thread `errStr`
/// buffers only — P4-301, P4-331).
const CSTRING_FORBIDDEN_FILES: [&str; 4] = [
    "crates/libjpeg-turbo-rs-capi/src/bufsize.rs",
    "crates/libjpeg-turbo-rs-capi/src/error_str.rs",
    "crates/libjpeg-turbo-rs-capi/src/legacy.rs",
    "crates/libjpeg-turbo-rs-capi/src/tj3.rs",
];

/// Every `extern "C"` function in `crates/libjpeg-turbo-rs-capi/src/` whose
/// return type is `*const <path::>c_char` or `*mut <path::>c_char`, paired
/// with the non-empty list of Miri test suites that enforce its
/// pointer-lifetime contract inside `ci.yml`'s `miri` job.
struct StringReturnExport {
    file: &'static str,
    symbol: &'static str,
    miri_suites: &'static [&'static str],
}

const STRING_RETURN_EXPORTS: [StringReturnExport; 2] = [
    StringReturnExport {
        file: "crates/libjpeg-turbo-rs-capi/src/tj3.rs",
        symbol: "tj3GetErrorStr",
        miri_suites: &["capi_no_handle_error_str", "capi_handle_error_str"],
    },
    StringReturnExport {
        file: "crates/libjpeg-turbo-rs-capi/src/legacy.rs",
        symbol: "tjGetErrorStr2",
        miri_suites: &["capi_no_handle_error_str", "capi_handle_error_str"],
    },
];

/// Pointer-offset methods whose numeric-literal argument is always a byte
/// offset and therefore forbidden with any integer literal in C-ABI code.
const BYTE_POINTER_METHODS: [&str; 6] = [
    "byte_add",
    "byte_sub",
    "byte_offset",
    "wrapping_byte_add",
    "wrapping_byte_sub",
    "wrapping_byte_offset",
];

/// Typed pointer-offset methods. A numeric literal `> 1` is forbidden (use
/// `offset_of!` / named constants), and even `0` or `1` is forbidden on an
/// inline byte-pointer cast (`as *const u8`, `.cast::<u8>()`, etc.).
const TYPED_POINTER_METHODS: [&str; 4] = ["add", "sub", "offset", "wrapping_offset"];

/// Methods shared by integers and raw pointers (`ptr::wrapping_add` /
/// `ptr::wrapping_sub`). Forbidden with any integer literal on a byte-pointer
/// receiver (e.g. `cinfo.cast::<u8>().wrapping_add(32)`), while leaving
/// ordinary integer wrapping arithmetic like `(len as u16).wrapping_add(2)`
/// untouched.
const WRAPPING_BYTE_POINTER_METHODS: [&str; 2] = ["wrapping_add", "wrapping_sub"];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn capi_source_files(root: &Path) -> Vec<PathBuf> {
    let dir: PathBuf = root.join(CAPI_SRC_DIR);
    let mut out: Vec<PathBuf> = Vec::new();
    walk_rs(&dir, &mut out);
    out.sort();
    out
}

fn walk_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path: PathBuf = entry.path();
        if path.is_dir() {
            walk_rs(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

fn rel_path(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Parse an integer literal expression (decimal, hex, octal, binary, with
/// optional leading sign, underscores, and integer type suffix). Returns
/// `None` if `expr` is not a pure numeric literal (e.g., a named constant or
/// variable like `COMMON_MEM_OFFSET` or `i`).
fn parse_int_literal(expr: &str) -> Option<u128> {
    let trimmed: &str = expr.trim();
    if trimmed.is_empty() {
        return None;
    }
    let unsigned: &str = trimmed
        .strip_prefix('+')
        .or_else(|| trimmed.strip_prefix('-'))
        .unwrap_or(trimmed)
        .trim();
    if unsigned.is_empty() || !unsigned.as_bytes()[0].is_ascii_digit() {
        return None;
    }
    let suffixes: [&str; 12] = [
        "usize", "isize", "u128", "i128", "u64", "i64", "u32", "i32", "u16", "i16", "u8", "i8",
    ];
    let mut digits: &str = unsigned;
    for suffix in suffixes {
        if let Some(stem) = digits.strip_suffix(suffix) {
            digits = stem;
            break;
        }
    }
    let cleaned: String = digits.chars().filter(|&c| c != '_').collect();
    if cleaned.is_empty() {
        return None;
    }
    if let Some(hex) = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
    {
        u128::from_str_radix(hex, 16).ok()
    } else if let Some(oct) = cleaned
        .strip_prefix("0o")
        .or_else(|| cleaned.strip_prefix("0O"))
    {
        u128::from_str_radix(oct, 8).ok()
    } else if let Some(bin) = cleaned
        .strip_prefix("0b")
        .or_else(|| cleaned.strip_prefix("0B"))
    {
        u128::from_str_radix(bin, 2).ok()
    } else {
        cleaned.parse::<u128>().ok()
    }
}

/// Whether `type_name` (whitespace-stripped) is a byte scalar type (`u8`,
/// `i8`, or any path ending in `::c_char` / bare `c_char`).
fn is_byte_scalar_type(type_name: &str) -> bool {
    type_name == "u8"
        || type_name == "i8"
        || type_name == "c_char"
        || type_name.ends_with("::c_char")
}

/// Whether the text immediately preceding `.method(` casts its receiver to a
/// byte pointer (`as *const <byte>`, `as *mut <byte>`, or `.cast::<byte>()`),
/// supporting any qualified `c_char` path (`ffi::c_char`, `std::os::raw::c_char`,
/// etc.).
fn receiver_is_byte_pointer_cast(prefix: &str) -> bool {
    let window: &str = prefix
        .rsplit([';', '{', '}'])
        .next()
        .unwrap_or(prefix)
        .trim_end();
    let compact: String = window.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some(inner) = compact.strip_suffix(")") {
        if let Some(after_cast) = inner.rsplit("as*const").next() {
            if after_cast.len() < inner.len() && is_byte_scalar_type(after_cast) {
                return true;
            }
        }
        if let Some(after_cast) = inner.rsplit("as*mut").next() {
            if after_cast.len() < inner.len() && is_byte_scalar_type(after_cast) {
                return true;
            }
        }
    }
    if let Some(before_parens) = compact.strip_suffix(">()") {
        if let Some(ty) = before_parens.rsplit(".cast::<").next() {
            if ty.len() < before_parens.len() && is_byte_scalar_type(ty) {
                return true;
            }
        }
    }
    false
}

/// Find forbidden hardcoded numeric pointer offsets in a single masked source.
fn literal_pointer_offset_violations(file: &str, source: &str) -> Vec<String> {
    let code: String = masked_code(source);
    let bytes: &[u8] = code.as_bytes();
    let len: usize = bytes.len();
    let mut violations: Vec<String> = Vec::new();
    let mut i: usize = 0;

    while i < len {
        if bytes[i] != b'.' {
            i += 1;
            continue;
        }
        let dot_pos: usize = i;
        i += 1;
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let name_start: usize = i;
        while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let method: &str = &code[name_start..i];
        let is_byte_method: bool = BYTE_POINTER_METHODS.contains(&method);
        let is_typed_method: bool = TYPED_POINTER_METHODS.contains(&method);
        let is_wrapping_method: bool = WRAPPING_BYTE_POINTER_METHODS.contains(&method);
        if !is_byte_method && !is_typed_method && !is_wrapping_method {
            continue;
        }
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] != b'(' {
            continue;
        }
        let arg_start: usize = i + 1;
        let mut depth: usize = 1;
        let mut j: usize = arg_start;
        while j < len && depth > 0 {
            match bytes[j] {
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
            j += 1;
        }
        if depth != 0 {
            continue;
        }
        let arg: &str = &code[arg_start..j - 1];
        let Some(value) = parse_int_literal(arg) else {
            continue;
        };

        let line_no: usize = code[..dot_pos].bytes().filter(|&b| b == b'\n').count() + 1;
        let on_byte_cast: bool = receiver_is_byte_pointer_cast(&code[..dot_pos]);
        if is_byte_method {
            violations.push(format!(
                "{file}:{line_no}: literal byte pointer offset `.{method}({})` — use `offset_of!` or a target-width constant",
                arg.trim()
            ));
        } else if is_wrapping_method {
            if on_byte_cast {
                violations.push(format!(
                    "{file}:{line_no}: literal byte-pointer wrapping offset `.{method}({})` — use `offset_of!` or a target-width constant (P4-196 / P4-333)",
                    arg.trim()
                ));
            }
        } else if value > 1 || on_byte_cast {
            violations.push(format!(
                "{file}:{line_no}: literal pointer offset `.{method}({})` — use `offset_of!`, `size_of`, or a named constant instead of hardcoded struct offsets (P4-196 / P4-333)",
                arg.trim()
            ));
        }
    }
    violations
}

/// Find forbidden `CString` uses or `CString` / `last_error` pointer escapes
/// (scanning full statements across line breaks so rustfmt formatting cannot
/// hide a chained `.as_ptr()`).
fn cstring_pointer_violations(file: &str, source: &str) -> Vec<String> {
    let code: String = masked_code(source);
    let mut violations: Vec<String> = Vec::new();

    if CSTRING_FORBIDDEN_FILES.contains(&file) {
        for (idx, line) in code.lines().enumerate() {
            if contains_whole_ident(line, "CString") {
                violations.push(format!(
                    "{file}:{}: `CString` is forbidden in TurboJPEG error-string modules (use fixed-capacity `errStr` buffers; P4-301 / P4-331)",
                    idx + 1
                ));
            }
        }
    }

    // Split masked code into statement chunks delimited by `;`, `{`, `}`,
    // tracking the running 1-based line number in O(n) so large files like
    // `jpeglib.rs` scan in milliseconds.
    let mut start: usize = 0;
    let mut start_line: usize = 1;
    let mut cur_line: usize = 1;
    let bytes: &[u8] = code.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            cur_line += 1;
        }
        if matches!(b, b';' | b'{' | b'}') || idx + 1 == bytes.len() {
            let end: usize = if idx + 1 == bytes.len() {
                bytes.len()
            } else {
                idx
            };
            let chunk: &str = &code[start..end];
            if (file.ends_with("/jpeglib.rs") && chunk.contains("last_error"))
                || chunk.contains("CString::")
            {
                let compact: String = chunk.chars().filter(|c| !c.is_whitespace()).collect();
                if file.ends_with("/jpeglib.rs") && compact.contains("last_error.as_ptr(") {
                    violations.push(format!(
                        "{file}:{start_line}: `last_error.as_ptr()` escapes a replaceable `CString` across FFI (P4-301 / P4-331)"
                    ));
                }
                if compact.contains("CString::") && compact.contains(".as_ptr(") {
                    violations.push(format!(
                        "{file}:{start_line}: temporary/replaceable `CString` `.as_ptr()` escapes across FFI"
                    ));
                }
            }
            start = idx + 1;
            start_line = cur_line;
        }
    }

    violations
}

fn contains_whole_ident(line: &str, ident: &str) -> bool {
    let is_ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut from: usize = 0;
    while let Some(offset) = line.get(from..).and_then(|rest| rest.find(ident)) {
        let start: usize = from + offset;
        let end: usize = start + ident.len();
        let left_ok: bool = line[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !is_ident(c));
        let right_ok: bool = line[end..].chars().next_back().is_none_or(|c| !is_ident(c));
        if left_ok && right_ok {
            return true;
        }
        from = end;
    }
    false
}

/// Whether `ret_compact` (whitespace-stripped return type) contains `*const` or
/// `*mut` followed by an optional `::`-separated Rust path ending in the exact
/// type identifier `c_char`.
fn return_type_contains_c_char_ptr(ret_compact: &str) -> bool {
    for prefix in ["*const", "*mut"] {
        let mut from: usize = 0;
        while let Some(rel) = ret_compact[from..].find(prefix) {
            let after: &str = &ret_compact[from + rel + prefix.len()..];
            from += rel + prefix.len();
            // Consume a Rust type path (`ident` and `::` segments).
            let path_len: usize = after
                .bytes()
                .take_while(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b':')
                .count();
            let path: &str = &after[..path_len];
            let last_segment: &str = path.rsplit("::").next().unwrap_or("");
            if last_segment == "c_char" {
                return true;
            }
        }
    }
    false
}

/// Extract `(symbol_name, line_number)` for every `extern "C" fn` declaration
/// in `source` whose return type is `*const <path::>c_char` or
/// `*mut <path::>c_char`.
fn c_string_return_exports(source: &str) -> Vec<(String, usize)> {
    let code: String = masked_code(source);
    let mut found: Vec<(String, usize)> = Vec::new();
    let mut search_from: usize = 0;

    while let Some(rel) = code[search_from..].find("extern") {
        let pos: usize = search_from + rel;
        search_from = pos + "extern".len();
        let left_ok: bool = code[..pos]
            .chars()
            .next_back()
            .is_none_or(|c| !(c.is_alphanumeric() || c == '_'));
        if !left_ok {
            continue;
        }
        let tail: &str = &code[pos..];
        let Some(open_brace_or_semi) = tail.find(['{', ';']) else {
            continue;
        };
        if tail.as_bytes()[open_brace_or_semi] == b';' {
            continue;
        }
        let header: &str = &tail[..open_brace_or_semi];
        let Some(fn_rel) = header.find("fn ") else {
            continue;
        };
        let before_fn: &str = header[..fn_rel].trim();
        if !before_fn.starts_with("extern") || !before_fn.contains('"') {
            continue;
        }
        let after_fn: &str = header[fn_rel + 3..].trim_start();
        let name: &str = after_fn
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .next()
            .unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let Some(arrow_pos) = after_fn.find("->") else {
            continue;
        };
        let ret: String = after_fn[arrow_pos + 2..]
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        if return_type_contains_c_char_ptr(&ret) {
            let line_no: usize = code[..pos].bytes().filter(|&b| b == b'\n').count() + 1;
            found.push((name.to_string(), line_no));
        }
    }
    found
}

/// Executable `cargo miri test` steps inside `.github/workflows/ci.yml`'s
/// `miri` job (ignoring steps with `if:`, `continue-on-error: true`,
/// `--no-run`, or `--list`, and returning empty if the `miri` job itself is
/// conditional or forgiven).
fn executable_miri_job_scripts(workflow: &str) -> Vec<String> {
    let mut inside_miri: bool = false;
    let mut scripts: Vec<String> = Vec::new();
    let mut step_script: Option<String> = None;
    let mut step_disabled: bool = false;
    let mut collecting_script_indent: Option<usize> = None;

    let flush =
        |scripts: &mut Vec<String>, step_script: &mut Option<String>, step_disabled: &mut bool| {
            if let Some(script) = step_script.take() {
                if !*step_disabled
                    && script.contains("cargo miri test")
                    && !script.contains("--no-run")
                    && !script.contains("--list")
                {
                    scripts.push(script);
                }
            }
            *step_disabled = false;
        };

    for line in workflow.lines() {
        if !inside_miri {
            inside_miri = line.trim_end() == "  miri:";
            continue;
        }
        let indent: usize = line.len() - line.trim_start().len();
        let trimmed: &str = line.trim();
        if !trimmed.is_empty() && indent <= 2 && !trimmed.starts_with('#') {
            break;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(key_indent) = collecting_script_indent {
            if indent > key_indent {
                if let Some(script) = step_script.as_mut() {
                    script.push(' ');
                    script.push_str(trimmed);
                }
                continue;
            }
            collecting_script_indent = None;
        }
        // Job-level `if:` or truthy `continue-on-error:` disables every step.
        if indent == 4
            && step_script.is_none()
            && (trimmed.starts_with("if:")
                || trimmed
                    .strip_prefix("continue-on-error:")
                    .is_some_and(|v| v.trim().trim_matches(['"', '\'']) != "false"))
        {
            return Vec::new();
        }
        let (is_new_step, body): (bool, &str) = match trimmed.strip_prefix("- ") {
            Some(rest) => (true, rest),
            None => (false, trimmed),
        };
        if is_new_step {
            flush(&mut scripts, &mut step_script, &mut step_disabled);
        }
        let key_indent: usize = if is_new_step { indent + 2 } else { indent };
        if let Some(rest) = body.strip_prefix("run:") {
            let rest: &str = rest.trim();
            if matches!(rest, ">" | "|" | ">-" | "|-") {
                step_script = Some(String::new());
                collecting_script_indent = Some(key_indent);
            } else {
                let unquoted: &str = rest
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .or_else(|| rest.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
                    .unwrap_or(rest);
                step_script = Some(unquoted.to_string());
            }
        } else if body.starts_with("if:")
            || body
                .strip_prefix("continue-on-error:")
                .is_some_and(|v| v.trim().trim_matches(['"', '\'']) != "false")
        {
            step_disabled = true;
        }
    }
    flush(&mut scripts, &mut step_script, &mut step_disabled);
    scripts
}

/// Whether `script` selects exact `--test <suite>` as a complete token pair.
fn miri_script_selects_suite(script: &str, suite: &str) -> bool {
    let tokens: Vec<&str> = script.split_whitespace().collect();
    tokens
        .windows(2)
        .any(|pair| pair[0] == "--test" && pair[1] == suite)
}

/// Validate `exports` against the executable `miri` job scripts in `workflow`
/// and the suite files on disk under `root`.
fn registered_exports_miri_problems(
    root: &Path,
    workflow: &str,
    exports: &[StringReturnExport],
) -> Vec<String> {
    let miri_scripts: Vec<String> = executable_miri_job_scripts(workflow);
    let mut problems: Vec<String> = Vec::new();
    for entry in exports {
        if entry.miri_suites.is_empty() {
            problems.push(format!(
                "{}: `{}` registers no Miri suites (miri_suites must be non-empty)",
                entry.file, entry.symbol
            ));
            continue;
        }
        for suite in entry.miri_suites {
            let suite_path: PathBuf =
                root.join(format!("crates/libjpeg-turbo-rs-capi/tests/{suite}.rs"));
            if !suite_path.is_file() {
                problems.push(format!(
                    "registered Miri suite for `{}` is missing: {}",
                    entry.symbol,
                    suite_path.display()
                ));
            }
            if !miri_scripts
                .iter()
                .any(|script| miri_script_selects_suite(script, suite))
            {
                problems.push(format!(
                    "{CI_WORKFLOW}'s `miri` job has no executable `cargo miri test` step selecting exact `--test {suite}` for `{}`",
                    entry.symbol
                ));
            }
        }
    }
    problems
}

#[test]
fn capi_sources_contain_no_hardcoded_struct_byte_offsets() {
    let root: PathBuf = repo_root();
    if !root.join(CAPI_SRC_DIR).is_dir() {
        return;
    }
    let files: Vec<PathBuf> = capi_source_files(&root);
    assert!(
        !files.is_empty(),
        "expected C-ABI source files under {CAPI_SRC_DIR}"
    );
    let mut violations: Vec<String> = Vec::new();
    for path in files {
        let rel: String = rel_path(&root, &path);
        let source: String = std::fs::read_to_string(&path).expect("readable capi source");
        violations.extend(literal_pointer_offset_violations(&rel, &source));
    }
    assert!(
        violations.is_empty(),
        "hardcoded numeric pointer offsets found in {CAPI_SRC_DIR}:\n{}",
        violations.join("\n")
    );
}

#[test]
fn capi_sources_do_not_escape_replaceable_cstring_pointers() {
    let root: PathBuf = repo_root();
    if !root.join(CAPI_SRC_DIR).is_dir() {
        return;
    }
    let files: Vec<PathBuf> = capi_source_files(&root);
    let mut violations: Vec<String> = Vec::new();
    for path in files {
        let rel: String = rel_path(&root, &path);
        let source: String = std::fs::read_to_string(&path).expect("readable capi source");
        violations.extend(cstring_pointer_violations(&rel, &source));
    }
    assert!(
        violations.is_empty(),
        "forbidden CString pointer patterns found in {CAPI_SRC_DIR}:\n{}",
        violations.join("\n")
    );
}

#[test]
fn every_c_string_return_export_is_registered_and_miri_covered() {
    let root: PathBuf = repo_root();
    if !root.join(CAPI_SRC_DIR).is_dir() {
        return;
    }
    let workflow: String =
        std::fs::read_to_string(root.join(CI_WORKFLOW)).expect("ci.yml readable");
    let files: Vec<PathBuf> = capi_source_files(&root);

    let mut discovered: BTreeSet<(String, String)> = BTreeSet::new();
    for path in files {
        let rel: String = rel_path(&root, &path);
        let source: String = std::fs::read_to_string(&path).expect("readable capi source");
        for (symbol, _line) in c_string_return_exports(&source) {
            discovered.insert((rel.clone(), symbol));
        }
    }

    let registered: BTreeSet<(String, String)> = STRING_RETURN_EXPORTS
        .iter()
        .map(|entry| (entry.file.to_string(), entry.symbol.to_string()))
        .collect();

    let miri_problems: Vec<String> =
        registered_exports_miri_problems(&root, &workflow, &STRING_RETURN_EXPORTS);
    assert!(
        miri_problems.is_empty(),
        "registered C-ABI string-returning exports are not Miri-covered:\n{}",
        miri_problems.join("\n")
    );

    let unregistered: Vec<String> = discovered
        .difference(&registered)
        .map(|(f, s)| format!("{f}: `{s}`"))
        .collect();
    let stale: Vec<String> = registered
        .difference(&discovered)
        .map(|(f, s)| format!("{f}: `{s}`"))
        .collect();
    assert!(
        unregistered.is_empty() && stale.is_empty(),
        "C-ABI string-returning exports drifted from STRING_RETURN_EXPORTS:\n\
         unregistered (register lifetime + add Miri test): {unregistered:?}\n\
         stale (removed or renamed): {stale:?}"
    );
}

/// TDD self-test: prove every rule rejects the exact historical bug shapes
/// (P4-196, P4-333, P4-301, P4-331) and bypass shapes (wrapping offsets on
/// byte casts, multiline CString chains, qualified `c_char` return paths,
/// non-Miri suites, empty `miri_suites`) while accepting legitimate idioms.
#[test]
fn rules_reject_historical_capi_vulnerability_shapes_and_accept_safe_idioms() {
    // P4-196 exact shape: `(cinfo as *const u8).add(32)`
    let p4_196 = r#"
        unsafe fn read_flag(cinfo: *const c_void) -> c_int {
            *(cinfo as *const u8).add(32).cast::<c_int>()
        }
    "#;
    assert!(
        !literal_pointer_offset_violations("jpeglib.rs", p4_196).is_empty(),
        "P4-196 literal `.add(32)` must be rejected"
    );

    // P4-333 exact shape: `(cinfo as *const u8).add(8)`
    let p4_333 = r#"
        unsafe fn read_mem(cinfo: *const c_void) -> *mut c_void {
            *(cinfo as *const u8).add(8).cast::<*mut c_void>()
        }
    "#;
    assert!(
        !literal_pointer_offset_violations("jpeglib.rs", p4_333).is_empty(),
        "P4-333 literal `.add(8)` must be rejected"
    );

    // Hex literal, `byte_add`, byte-cast `.add(1)`, and `wrapping_add` /
    // `wrapping_sub` on byte-pointer casts must all be rejected.
    for (desc, snippet) in [
        ("`.byte_add(16)`", "let p = cinfo.byte_add(16);"),
        (
            "hex `.add(0x20usize)`",
            "let p = (cinfo as *const u8).add(0x20usize);",
        ),
        ("byte-cast `.add(1)`", "let p = (cinfo as *mut u8).add(1);"),
        (
            "`cast::<u8>().wrapping_add(32)`",
            "let p = cinfo.cast::<u8>().wrapping_add(32);",
        ),
        (
            "`(cinfo as *const u8).wrapping_sub(8)`",
            "let p = (cinfo as *const u8).wrapping_sub(8);",
        ),
        (
            "`cast::<std::os::raw::c_char>().wrapping_add(8)`",
            "let p = cinfo.cast::<std::os::raw::c_char>().wrapping_add(8);",
        ),
    ] {
        assert!(
            !literal_pointer_offset_violations("jpeglib.rs", snippet).is_empty(),
            "{desc} must be rejected"
        );
    }

    // Legitimate idioms must pass: named offset constant, typed `.add(1)`,
    // integer `.wrapping_add(2)`, and comments mentioning `.add(32)`.
    let safe_offsets = r#"
        // Formerly `(cinfo as *const u8).add(32)` (P4-196) and `.add(8)` (P4-333).
        unsafe fn read_safe(cinfo: *mut c_void, next: *const u8, len: usize) -> *const u8 {
            let _flag = (cinfo as *const u8).add(COMMON_IS_DECOMPRESSOR_OFFSET);
            let _mem = (cinfo as *mut *mut JpegMemoryMgr).add(1);
            let _seg: u16 = (len as u16).wrapping_add(2);
            next.add(1)
        }
    "#;
    assert!(
        literal_pointer_offset_violations("jpeglib.rs", safe_offsets).is_empty(),
        "safe pointer and integer idioms must pass: {:?}",
        literal_pointer_offset_violations("jpeglib.rs", safe_offsets)
    );

    // P4-301 / P4-331 shapes, including multiline rustfmt chains.
    assert!(
        !cstring_pointer_violations(
            "crates/libjpeg-turbo-rs-capi/src/tj3.rs",
            "struct TjInstance { last_error: CString }"
        )
        .is_empty(),
        "CString in tj3.rs must be rejected"
    );
    assert!(
        !cstring_pointer_violations(
            "crates/libjpeg-turbo-rs-capi/src/bufsize.rs",
            "static SLOT: Mutex<Option<CString>> = Mutex::new(None);"
        )
        .is_empty(),
        "CString in bufsize.rs must be rejected"
    );
    assert!(
        !cstring_pointer_violations(
            "crates/libjpeg-turbo-rs-capi/src/jpeglib.rs",
            "pub unsafe extern \"C\" fn bad(p: &Priv) -> *const c_char {\n    p.last_error\n        .as_ptr()\n}"
        )
        .is_empty(),
        "multiline `last_error\\n.as_ptr()` in jpeglib.rs must be rejected"
    );
    assert!(
        !cstring_pointer_violations(
            "crates/libjpeg-turbo-rs-capi/src/jpeglib.rs",
            "let p = CString::new(\"oops\")\n    .unwrap_or_default()\n    .as_ptr();"
        )
        .is_empty(),
        "multiline `CString::new(...)\\n.as_ptr()` must be rejected"
    );
    assert!(
        cstring_pointer_violations(
            "crates/libjpeg-turbo-rs-capi/src/bufsize.rs",
            "// Old store used Mutex<Option<CString>> before P4-301."
        )
        .is_empty(),
        "comment mentioning CString must not trigger a false positive"
    );

    // Unregistered string-returning extern "C" exports with bare and qualified
    // `c_char` return paths must all be detected; extern imports must not.
    let new_exports = r#"
        pub unsafe extern "C" fn tj3GetExperimentalHint(
            handle: *mut c_void,
        ) -> *const c_char {
            std::ptr::null()
        }
        pub unsafe extern "C" fn tj3GetFfiHint() -> *const ffi::c_char {
            std::ptr::null()
        }
        pub unsafe extern "C" fn tj3GetRawHint() -> *mut std::os::raw::c_char {
            std::ptr::null_mut()
        }
        extern "C" {
            fn imported_fn() -> *const c_char;
        }
    "#;
    let export_names: Vec<String> = c_string_return_exports(new_exports)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(
        export_names,
        vec!["tj3GetExperimentalHint", "tj3GetFfiHint", "tj3GetRawHint"],
        "must detect bare, `ffi::c_char`, and `std::os::raw::c_char` exports only"
    );

    // Miri-job registration check must reject empty `miri_suites` and suites
    // that appear only in non-Miri jobs (`capi_jpeglib_encode`).
    let root: PathBuf = repo_root();
    if root.join(CI_WORKFLOW).is_file() {
        let workflow: String =
            std::fs::read_to_string(root.join(CI_WORKFLOW)).expect("ci.yml readable");
        let empty_entry: [StringReturnExport; 1] = [StringReturnExport {
            file: "crates/libjpeg-turbo-rs-capi/src/tj3.rs",
            symbol: "tj3GetErrorStr",
            miri_suites: &[],
        }];
        assert!(
            !registered_exports_miri_problems(&root, &workflow, &empty_entry).is_empty(),
            "empty miri_suites must be rejected"
        );
        let non_miri_entry: [StringReturnExport; 1] = [StringReturnExport {
            file: "crates/libjpeg-turbo-rs-capi/src/tj3.rs",
            symbol: "tj3GetErrorStr",
            miri_suites: &["capi_jpeglib_encode"],
        }];
        assert!(
            !registered_exports_miri_problems(&root, &workflow, &non_miri_entry).is_empty(),
            "a suite selected only in non-Miri jobs must be rejected"
        );
    }
}
