//! Every GitHub Actions step runs an action pinned to a full commit SHA.
//!
//! A tag such as `@v7` or a branch such as `@stable` can be moved to other
//! code at any time, and the release workflow's jobs hold the crates.io and
//! npm publish credentials. A SHA cannot move. The pinned release goes in a
//! trailing `# vX.Y.Z` comment (`# master` for an action with no releases),
//! which Dependabot's github-actions updater rewrites along with the SHA. A
//! `docker://` action is fetched from a registry, so it needs an image digest.
//! Every flow mapping (`{ … }`) fails too, whatever its keys spell: a
//! flow-style step is one, and the line reader in `helpers/workflow_yaml.rs`
//! does not parse them. So does a `uses` key it cannot decode: a reference it
//! cannot read must not pass unchecked. Workflows here are block style.
//!
//! **Environment:** this reads the repository tree, so it reports an explicit
//! SKIP where that tree is absent — a packaged crate, or a sandboxed target
//! such as `wasm32-wasip1`, which preopens only `.` and `/tmp`.

use std::path::{Path, PathBuf};

#[path = "helpers/workflow_yaml.rs"]
mod workflow_yaml;

use workflow_yaml::{
    action_reference, ends_clean, is_yaml_space, lines, ActionReference, WorkflowLine,
};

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

fn is_hex(text: &str, length: usize) -> bool {
    text.len() == length && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// `v<digits>(.<digits>)*`, or `master` for an action that publishes no
/// releases (`dtolnay/rust-toolchain`).
fn is_release_annotation(comment: Option<&str>) -> bool {
    let Some(first) = comment.and_then(|c| c.split(is_yaml_space).find(|word| !word.is_empty()))
    else {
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
        if !ends_clean(&text) {
            problems.push(format!(
                "{name}: the reader ends inside a quoted scalar or flow collection, so \
                 its lines after that point were not read reliably"
            ));
        }
        for line in lines(&text) {
            let Some(found) = action_reference(&line) else {
                continue;
            };
            references += 1;
            if let Some(problem) = line_problem(&found, &line) {
                problems.push(format!("{name}:{}: {problem}", line.number));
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

/// Why an action reference on this line is not acceptable, if it is not.
fn line_problem(found: &ActionReference, line: &WorkflowLine<'_>) -> Option<String> {
    match found {
        ActionReference::Flow => Some(
            "is a flow mapping (`{ … }`) or a `uses` key this gate cannot decode; write steps in block style, as `- uses: owner/repo@<sha> # vX.Y.Z`"
                .to_string(),
        ),
        ActionReference::Block(reference) => {
            pin_problem(reference, line.comment).map(|problem| format!("`{reference}` {problem}"))
        }
    }
}

/// Runs a workflow fragment through the same path as the gate.
fn fragment_problems(text: &str) -> Vec<Option<String>> {
    lines(text)
        .iter()
        .filter_map(|line| action_reference(line).map(|found| line_problem(&found, line)))
        .collect()
}

#[test]
fn the_pin_check_accepts_every_block_spelling_of_a_pinned_step() {
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    for line in [
        format!("      - uses: actions/checkout@{sha} # v7.0.1"),
        format!("        uses: actions/checkout@{sha} # v7"),
        format!("        uses: actions/checkout@{sha} #v7.0.1"),
        format!("      - uses: \"actions/checkout@{sha}\" # v7.0.1"),
        format!("      - uses: 'actions/checkout@{sha}' # v7.0.1"),
        format!("      - uses: dtolnay/rust-toolchain@{sha} # master"),
        "      - uses: ./.github/actions/local".to_string(),
        format!("      - uses: docker://alpine@sha256:{}", "a".repeat(64)),
        // An apostrophe inside a plain scalar is literal, not a quote: the
        // comment after it is still the annotation.
        format!("      - uses: owner/repo/it's@{sha} # v1.2.0"),
        // A quoted key is the same key.
        format!("      - 'uses': actions/checkout@{sha} # v7.0.1"),
        format!("      -   uses: actions/checkout@{sha} # v7.0.1"),
        // A quoted key may be followed by spaces before its `:`.
        format!("      - \"uses\" : actions/checkout@{sha} # v7.0.1"),
        // An anchor before the key.
        format!("      - &checkout uses: actions/checkout@{sha} # v7.0.1"),
    ] {
        assert_eq!(fragment_problems(&line), vec![None], "rejected: {line}");
    }
}

#[test]
fn the_pin_check_rejects_tags_branches_unnamed_shas_and_flow_steps() {
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    for line in [
        "      - uses: actions/checkout@v7".to_string(),
        "        uses: dtolnay/rust-toolchain@stable".to_string(),
        format!("      - uses: actions/checkout@{} # v7.0.1", &sha[..39]),
        format!("      - uses: actions/checkout@{sha}"),
        format!("      - uses: actions/checkout@{sha} # TODO"),
        // A ref may contain `,` or `}`; the whole block value is the revision.
        format!("      - uses: actions/checkout@{sha},branch # v7.0.1"),
        "      - uses: docker://alpine:3.20".to_string(),
        "      - uses: docker://alpine".to_string(),
        // Flow style is refused whatever it names, in either field order,
        // even with a `#` inside a quoted name.
        format!("      - {{ uses: actions/checkout@{sha} }} # v7.0.1"),
        "      - { name: \"Build #2\", uses: actions/checkout@v7 }".to_string(),
        format!("      - {{ uses: actions/checkout@{sha}, name: \"Build #2\" }} # v7.0.1"),
        // An apostrophe in a plain scalar does not hide the key after it.
        "      - { name: Don't cache, uses: actions/checkout@v7 }".to_string(),
        "      - \"uses\": actions/checkout@v7".to_string(),
        // YAML does not separate a comment with a non-breaking space: the
        // value YAML reads is the SHA with the "comment" attached.
        format!("      - uses: actions/checkout@{sha}\u{a0}# v7.0.1"),
        // An escape in a quoted key: it decodes to `uses`.
        "      - \"u\\x73es\": actions/checkout@v7".to_string(),
        // A quoted key this reader cannot decode, on a line naming `uses`.
        "      - \"uses\\q\": actions/checkout@v7".to_string(),
        // An anchored, quoted value in a flow mapping, and a nested mapping
        // before a quoted key: nothing in a flow collection is read.
        "      - { name: &label \"Build #2\", uses: actions/checkout@v7 }".to_string(),
        format!("      - {{ with: {{ a: 1 }}, \"uses\": actions/checkout@{sha} }} # v7.0.1"),
        // A quoted value with text after its closing quote.
        format!("      - uses: \"actions/checkout@{sha}\" extra # v7.0.1"),
    ] {
        let problems: Vec<Option<String>> = fragment_problems(&line);
        assert_eq!(problems.len(), 1, "no reference found in: {line}");
        assert!(problems[0].is_some(), "accepted: {line}");
    }
}

/// A flow-style step is a flow mapping, which may span lines. Every flow
/// mapping is refused where it opens, whatever its keys spell, so no
/// spelling of `uses` inside one can pass unread.
#[test]
fn a_flow_step_over_several_lines_is_refused() {
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    for workflow in [
        "      - { name: build,\n          with: x, uses: actions/checkout@v7 }\n".to_string(),
        format!("      - {{ name: build,\n          uses: actions/checkout@{sha} }} # v7.0.1\n"),
        format!("      - {{\n          name: build,\n          uses: actions/checkout@{sha} # v7.0.1\n        }}\n"),
    ] {
        let problems: Vec<Option<String>> = fragment_problems(&workflow);
        assert_eq!(problems.len(), 1, "no reference found in: {workflow}");
        assert!(problems[0].is_some(), "accepted: {workflow}");
    }
    // A flow mapping with no `uses` at all is refused too; after it closes,
    // block steps are read as before.
    let after: String = format!(
        "      - {{ name: build,\n          run: make }}\n      - uses: actions/checkout@{sha} # v7.0.1\n"
    );
    let problems: Vec<Option<String>> = fragment_problems(&after);
    assert_eq!(problems.len(), 2, "{problems:?}");
    assert!(problems[0].is_some());
    assert_eq!(problems[1], None);
    // A quoted key that decodes to `uses` without spelling it.
    let escaped: &str = "      - { \"u\\x73es\": actions/checkout@v7 }\n";
    assert!(fragment_problems(escaped).iter().all(Option::is_some));
    assert!(!fragment_problems(escaped).is_empty());
    // An anchor on an empty node ends at the closing brace: the mapping
    // closes, and the next step is a block step again.
    let anchored: String =
        format!("on: {{push: &event}}\n      - uses: actions/checkout@{sha} # v7.0.1\n");
    assert!(ends_clean(&anchored));
    assert_eq!(fragment_problems(&anchored).last(), Some(&None));
}

/// More than one space after `-` moves the step's key column; a sibling of a
/// block scalar `name:` is aligned with that column, and is a key.
#[test]
fn a_sibling_after_a_block_scalar_is_read_at_the_real_key_column() {
    let workflow: &str = concat!(
        "      -   name: |\n",
        "            a long step name\n",
        "          uses: actions/checkout@v7\n",
    );
    let problems: Vec<Option<String>> = fragment_problems(workflow);
    assert_eq!(
        problems.len(),
        1,
        "the sibling `uses:` was read as scalar content"
    );
    assert!(problems[0].is_some());
}

/// A quoted scalar may span lines; its continuation is content, so a `[` that
/// starts one opens nothing and the next step is read as a block step.
#[test]
fn a_quoted_name_over_several_lines_is_content() {
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    let workflow: String = format!(
        "      - name: \"a long\n          [draft] uses: not-a-key@v1\"\n        uses: actions/checkout@{sha} # v7.0.1\n"
    );
    assert!(ends_clean(&workflow));
    assert_eq!(fragment_problems(&workflow), vec![None]);
    // The same after an anchor: the quote still opens the scalar.
    let anchored: String = workflow.replace("name: \"a long", "name: &title \"a long");
    assert!(ends_clean(&anchored));
    assert_eq!(fragment_problems(&anchored), vec![None]);
}

/// An indented continuation of a plain scalar is content, so a quote that
/// starts it is a character, and a quoted value that starts on the next line
/// may mention `uses` without being a key.
#[test]
fn scalar_continuations_are_content() {
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    for workflow in [
        format!(
            "      - name: Test\n          '90s fixtures\n        uses: actions/checkout@{sha} # v7.0.1\n"
        ),
        format!(
            "      - name:\n          \"uses the cache\n          and more\"\n        uses: actions/checkout@{sha} # v7.0.1\n"
        ),
    ] {
        assert!(ends_clean(&workflow), "{workflow}");
        assert_eq!(fragment_problems(&workflow), vec![None], "{workflow}");
    }
}

/// A file the lexer leaves inside a quote fails the gate as a whole.
#[test]
fn a_file_left_inside_a_quote_is_not_clean() {
    assert!(!ends_clean(
        "      - name: \"never closed\n        uses: actions/checkout@v7\n"
    ));
    assert!(!ends_clean(
        "      - { name: build,\n        uses: actions/checkout@v7\n"
    ));
    assert!(ends_clean(
        "      - name: \"closed\"\n        uses: actions/checkout@v7\n"
    ));
}

#[test]
fn text_that_only_mentions_uses_is_not_a_reference() {
    let workflow: &str = concat!(
        "      - name: \"Compiler uses: clang\"\n",
        "        reuses: actions/checkout@v7\n",
        "        run: |\n",
        "          uses: not-a-step@v1\n",
        "          echo \"- uses: also-not@v2\"\n",
        "      - name: after the script\n",
        "      - name: Don't stop\n",
        "        run: echo ${{ matrix.os }} it's # uses: a-comment@v3\n",
        "        run: sed 's,uses:,step:,g' workflow.yml\n",
        "    branches: [main] # uses the default branch\n",
        "      - \"uses: a quoted entry, not a key\"\n",
    );
    assert!(fragment_problems(workflow).is_empty());
    // The block scalar ends where the indentation does: the next step's
    // `uses:` is read again.
    let after: String = format!("{workflow}        uses: actions/checkout@v7\n");
    assert_eq!(fragment_problems(&after).len(), 1);
}
