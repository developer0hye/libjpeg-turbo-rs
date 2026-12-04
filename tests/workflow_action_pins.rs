//! Every GitHub Actions step runs an action pinned to a full commit SHA.
//!
//! A tag such as `@v7` or a branch such as `@stable` can be moved to other
//! code at any time, and the release workflow's jobs hold the crates.io and
//! npm publish credentials. A SHA cannot move. The pinned release goes in a
//! trailing `# vX.Y.Z` comment (`# master` for an action with no releases),
//! which Dependabot's github-actions updater rewrites along with the SHA. A
//! `docker://` action is fetched from a registry, so it needs an image digest.
//!
//! **Environment:** this reads the repository tree, so it reports an explicit
//! SKIP where that tree is absent — a packaged crate, or a sandboxed target
//! such as `wasm32-wasip1`, which preopens only `.` and `/tmp`.

use std::path::{Path, PathBuf};

const WORKFLOW_DIR: &str = ".github/workflows";

fn workflow_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(WORKFLOW_DIR)
}

fn workflow_files() -> Vec<PathBuf> {
    let dir: PathBuf = workflow_dir();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "yml" || e == "yaml"))
        .collect();
    files.sort();
    files
}

/// A line split at its YAML comment: a `#` at the start or after whitespace.
fn split_comment(line: &str) -> (&str, Option<&str>) {
    let bytes: &[u8] = line.as_bytes();
    for (index, &byte) in bytes.iter().enumerate() {
        if byte == b'#' && (index == 0 || bytes[index - 1].is_ascii_whitespace()) {
            return (&line[..index], Some(&line[index + 1..]));
        }
    }
    (line, None)
}

/// Every `uses:` value on a line, in block style (`- uses: x`, `uses: x`) or
/// flow style (`{ uses: x, with: … }`), with surrounding quotes removed.
fn action_references(code: &str) -> Vec<String> {
    let mut references: Vec<String> = Vec::new();
    let mut search_from: usize = 0;
    while let Some(found) = code[search_from..].find("uses:") {
        let start: usize = search_from + found;
        search_from = start + "uses:".len();
        let is_key: bool = start == 0
            || code[..start]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_whitespace() || c == '{' || c == ',' || c == '-');
        if !is_key {
            continue;
        }
        let value: &str = code[search_from..].trim_start();
        let reference: &str = match value.chars().next() {
            Some(quote @ ('"' | '\'')) => value[1..].split(quote).next().unwrap_or(""),
            _ => value
                .split(|c: char| c.is_whitespace() || c == ',' || c == '}')
                .next()
                .unwrap_or(""),
        };
        references.push(reference.to_string());
    }
    references
}

fn is_hex(text: &str, length: usize) -> bool {
    text.len() == length && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// `v<digits>(.<digits>)*`, or `master` for an action that publishes no
/// releases (`dtolnay/rust-toolchain`).
fn is_release_annotation(comment: Option<&str>) -> bool {
    let Some(first) = comment.and_then(|c| c.split_whitespace().next()) else {
        return false;
    };
    if first == "master" {
        return true;
    }
    first.strip_prefix('v').is_some_and(|version| {
        version
            .split('.')
            .all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()))
    })
}

/// `None` when the reference is acceptable, else why it is not.
fn pin_problem(reference: &str, comment: Option<&str>) -> Option<&'static str> {
    // An action in this repository is the checked-out code itself.
    if reference.starts_with("./") {
        return None;
    }
    if let Some(image) = reference.strip_prefix("docker://") {
        let is_digest: bool = image
            .rsplit_once("@sha256:")
            .is_some_and(|(_, digest)| is_hex(digest, 64));
        return (!is_digest).then_some("is a container image without an @sha256: digest");
    }
    let Some((_, revision)) = reference.rsplit_once('@') else {
        return Some("names no revision");
    };
    if !is_hex(revision, 40) {
        return Some("is not pinned to a 40-character commit SHA");
    }
    if !is_release_annotation(comment) {
        return Some("has no `# vX.Y.Z` (or `# master`) comment naming what the SHA is");
    }
    None
}

#[test]
fn every_workflow_action_is_pinned_to_a_commit_sha() {
    if !workflow_dir().is_dir() {
        eprintln!(
            "SKIP: {WORKFLOW_DIR} not readable from {}. This gate inspects the \
             repository tree, which a packaged crate and a sandboxed target \
             (wasm32-wasip1) do not provide.",
            env!("CARGO_MANIFEST_DIR")
        );
        return;
    }
    let mut problems: Vec<String> = Vec::new();
    let mut references: usize = 0;
    for path in workflow_files() {
        let text: String = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let name: String = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        for (index, line) in text.lines().enumerate() {
            let (code, comment) = split_comment(line);
            for reference in action_references(code) {
                references += 1;
                if let Some(problem) = pin_problem(&reference, comment) {
                    problems.push(format!("{name}:{}: `{reference}` {problem}", index + 1));
                }
            }
        }
    }
    // A scan that matched nothing would pass vacuously.
    assert!(
        references > 100,
        "found only {references} `uses:` references; the scan is broken"
    );
    assert!(
        problems.is_empty(),
        "unpinned actions:\n{}",
        problems.join("\n")
    );
}

/// Runs one workflow line through the same path as the gate.
fn line_problems(line: &str) -> Vec<Option<&'static str>> {
    let (code, comment) = split_comment(line);
    action_references(code)
        .iter()
        .map(|reference| pin_problem(reference, comment))
        .collect()
}

#[test]
fn the_pin_check_accepts_every_yaml_spelling_of_a_pinned_step() {
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    for line in [
        format!("      - uses: actions/checkout@{sha} # v7.0.1"),
        format!("        uses: actions/checkout@{sha} # v7"),
        format!("      - uses: \"actions/checkout@{sha}\" # v7.0.1"),
        format!("      - uses: 'actions/checkout@{sha}' # v7.0.1"),
        format!("      - {{ uses: actions/checkout@{sha}, with: {{ fetch-depth: 0 }} }} # v7.0.1"),
        format!("      - uses: dtolnay/rust-toolchain@{sha} # master"),
        "      - uses: ./.github/actions/local".to_string(),
        format!("      - uses: docker://alpine@sha256:{}", "a".repeat(64)),
    ] {
        assert_eq!(line_problems(&line), vec![None], "rejected: {line}");
    }
}

#[test]
fn the_pin_check_rejects_tags_branches_and_unnamed_shas() {
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    for line in [
        "      - uses: actions/checkout@v7".to_string(),
        "        uses: dtolnay/rust-toolchain@stable".to_string(),
        "      - { uses: actions/checkout@v7 }".to_string(),
        format!("      - uses: actions/checkout@{} # v7.0.1", &sha[..39]),
        format!("      - uses: actions/checkout@{sha}"),
        format!("      - uses: actions/checkout@{sha} # TODO"),
        "      - uses: docker://alpine:3.20".to_string(),
        "      - uses: docker://alpine".to_string(),
    ] {
        let problems: Vec<Option<&'static str>> = line_problems(&line);
        assert_eq!(problems.len(), 1, "no reference found in: {line}");
        assert!(problems[0].is_some(), "accepted: {line}");
    }
    // A key that merely ends in `uses` is not a step reference.
    assert!(line_problems("        reuses: actions/checkout@v7").is_empty());
}
