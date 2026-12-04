//! Every GitHub Actions step runs an action pinned to a full commit SHA.
//!
//! A tag such as `@v7` or a branch such as `@stable` can be moved to other
//! code at any time, and the release workflow's jobs hold the crates.io and
//! npm publish credentials. A SHA cannot move. The pinned release goes in a
//! trailing `# vX.Y.Z` comment (`# master` for an action with no releases),
//! which Dependabot's github-actions updater rewrites along with the SHA.

use std::path::{Path, PathBuf};

fn workflow_files() -> Vec<PathBuf> {
    let dir: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "yml" || e == "yaml"))
        .collect();
    files.sort();
    files
}

/// The reference after `uses:` on a step line, if the line has one.
fn action_reference(line: &str) -> Option<&str> {
    let trimmed: &str = line.trim_start();
    let rest: &str = trimmed
        .strip_prefix("- uses:")
        .or_else(|| trimmed.strip_prefix("uses:"))?;
    rest.split_whitespace().next()
}

/// `None` when the reference is acceptable, else why it is not.
fn pin_problem(reference: &str, line: &str) -> Option<&'static str> {
    // Actions in this repository and container images are not fetched by tag.
    if reference.starts_with("./") || reference.starts_with("docker://") {
        return None;
    }
    let Some((_, revision)) = reference.rsplit_once('@') else {
        return Some("names no revision");
    };
    let is_sha: bool = revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit());
    if !is_sha {
        return Some("is not pinned to a 40-character commit SHA");
    }
    if !line.contains(" # ") {
        return Some("has no `# <release>` comment naming what the SHA is");
    }
    None
}

#[test]
fn every_workflow_action_is_pinned_to_a_commit_sha() {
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
            let Some(reference) = action_reference(line) else {
                continue;
            };
            references += 1;
            if let Some(problem) = pin_problem(reference, line) {
                problems.push(format!("{name}:{}: `{reference}` {problem}", index + 1));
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

#[test]
fn the_pin_check_rejects_tags_branches_and_bare_shas() {
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    let pinned: String = format!("      - uses: actions/checkout@{sha} # v7.0.1");
    assert_eq!(
        pin_problem(action_reference(&pinned).unwrap(), &pinned),
        None
    );
    for line in [
        "      - uses: actions/checkout@v7".to_string(),
        "        uses: dtolnay/rust-toolchain@stable".to_string(),
        format!("      - uses: actions/checkout@{}", &sha[..39]),
        format!("      - uses: actions/checkout@{sha}"),
    ] {
        let reference: &str = action_reference(&line).unwrap();
        assert!(pin_problem(reference, &line).is_some(), "accepted: {line}");
    }
    assert_eq!(
        pin_problem("./.github/actions/local", "uses: ./.github/actions/local"),
        None
    );
}
