//! Every GitHub Actions step runs an action pinned to a full commit SHA.
//!
//! A tag such as `@v7` or a branch such as `@stable` can be moved to other
//! code at any time, and the release workflow's jobs hold the crates.io and
//! npm publish credentials. A SHA cannot move. The pinned release goes in a
//! trailing `# vX.Y.Z` comment (`# master` for an action with no fixed
//! release), which Dependabot's github-actions updater rewrites along with the
//! SHA. A `docker://` action is fetched from a registry, so it needs an image
//! digest.
//! The line reader in `helpers/workflow_yaml.rs` follows a strict subset of
//! YAML's block style, and every line outside it fails this gate with the
//! reason: a flow mapping, a quote left open at the end of a line, an
//! anchor, and so on. A reference it cannot read must not pass unchecked, so
//! a valid workflow may be refused here; rewrite it in the subset.
//!
//! **Environment:** this reads the repository tree, so it reports an explicit
//! SKIP where that tree is absent — a packaged crate, or a sandboxed target
//! such as `wasm32-wasip1`, which preopens only `.` and `/tmp`.

use std::path::{Path, PathBuf};

#[path = "helpers/workflow_yaml.rs"]
mod workflow_yaml;

use workflow_yaml::{action_reference, is_yaml_space, lines, ActionReference, WorkflowLine};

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

/// `v<digits>(.<digits>)*`, or `master` for an action with no fixed release
/// (`dtolnay/rust-toolchain`, whose one release tag, `v1`, is re-pointed).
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
        ActionReference::Unreadable(reason) => Some(format!(
            "has {reason}, which this gate does not read; rewrite it in the subset \
             `tests/helpers/workflow_yaml.rs` reads (block style, steps as \
             `- uses: owner/repo@<sha> # vX.Y.Z`)"
        )),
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

/// Does the gate fail on this fragment?
fn gate_fails_on(text: &str) -> bool {
    fragment_problems(text).iter().any(Option::is_some)
}

/// Is this one line outside the reader's subset (not merely unpinned)?
fn is_refused(line: &str) -> bool {
    lines(line)
        .first()
        .and_then(action_reference)
        .is_some_and(|found| matches!(found, ActionReference::Unreadable(_)))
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
    ] {
        assert_eq!(fragment_problems(&line), vec![None], "rejected: {line}");
    }
}

#[test]
fn the_pin_check_rejects_tags_branches_unnamed_shas_and_unreadable_lines() {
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
        // Refused at its `{`, before the apostrophe is read.
        "      - { name: Don't cache, uses: actions/checkout@v7 }".to_string(),
        "      - \"uses\": actions/checkout@v7".to_string(),
        // YAML does not separate a comment with a non-breaking space: the
        // value YAML reads is the SHA with the "comment" attached.
        format!("      - uses: actions/checkout@{sha}\u{a0}# v7.0.1"),
        // An escape in a quoted key: it decodes to `uses`.
        "      - \"u\\x73es\": actions/checkout@v7".to_string(),
        // A quoted key this reader cannot decode, on a line naming `uses`.
        "      - \"uses\\q\": actions/checkout@v7".to_string(),
        "      - { name: &label \"Build #2\", uses: actions/checkout@v7 }".to_string(),
        format!("      - {{ with: {{ a: 1 }}, \"uses\": actions/checkout@{sha} }} # v7.0.1"),
        // An anchor before a pinned key is refused like any anchor.
        format!("      - &checkout uses: actions/checkout@{sha} # v7.0.1"),
        // A quoted value with text after its closing quote.
        format!("      - uses: \"actions/checkout@{sha}\" extra # v7.0.1"),
    ] {
        let problems: Vec<Option<String>> = fragment_problems(&line);
        assert_eq!(problems.len(), 1, "no reference found in: {line}");
        assert!(problems[0].is_some(), "accepted: {line}");
    }
}

/// Each construct outside the subset is refused on the line where it
/// appears, whatever it holds: a pinned step inside one is refused too.
#[test]
fn every_construct_outside_the_subset_is_refused() {
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    for line in [
        // A quote left open: the scalar continues on the next line.
        "      - name: \"a long".to_string(),
        "      - name: 'a long".to_string(),
        "          '90s fixtures".to_string(),
        // Flow mappings, on one line or opening several.
        format!("      - {{ uses: actions/checkout@{sha} }} # v7.0.1"),
        "      - { name: build,".to_string(),
        "on: {push: &event}".to_string(),
        // Flow sequences other than a one-line list of plain words, paths
        // and quoted scalars: a mapping entry (a quoted key too), a nested
        // flow, one left open, an empty entry, a `*`, a missing `,`.
        format!("    steps: [uses: actions/checkout@{sha}]"),
        "    steps: [name: Build]".to_string(),
        "    steps: [{uses: actions/checkout@v7}]".to_string(),
        "    branches: [\"main\": x]".to_string(),
        "    branches: ['uses': actions/checkout@v7]".to_string(),
        "    branches: [main,".to_string(),
        "    branches: [main,, dev]".to_string(),
        "    branches: [release/*]".to_string(),
        "    branches: ['main' 'dev']".to_string(),
        // Anchors, aliases and tags.
        format!("      - &checkout uses: actions/checkout@{sha} # v7.0.1"),
        "        uses: *checkout".to_string(),
        "        uses: !!str actions/checkout@v7".to_string(),
        // Explicit keys.
        "      - ? uses".to_string(),
        "      ?".to_string(),
        // Block scalar headers other than `key: |` / `key: >`.
        "      - |".to_string(),
        "        run: |2".to_string(),
        "        run: | extra".to_string(),
        // A root node after a document marker.
        "--- {jobs: {build: {steps: [{uses: actions/checkout@v7}]}}}".to_string(),
        "--- &workflow".to_string(),
        "... !tag".to_string(),
        // Line breaks `str::lines` does not split at, and a byte order mark
        // in front of a document marker.
        "      - \"uses\":\r        actions/checkout@v7".to_string(),
        "      - name: a\u{85}      - uses: actions/checkout@v7".to_string(),
        "      - name: a\u{2028}x".to_string(),
        "      - name: a\u{2029}x".to_string(),
        "\u{feff}--- {jobs: {build: {steps: [{uses: actions/checkout@v7}]}}}".to_string(),
        // A quoted key with an unknown escape.
        "      - \"name\\q\": build".to_string(),
    ] {
        assert!(is_refused(&line), "not refused: {line}");
    }
}

/// Plain scalars that merely start with an indicator character, `${{ }}`
/// expressions and one-line lists of words are inside the subset.
#[test]
fn ordinary_lines_are_inside_the_subset() {
    for line in [
        "    branches: [main, release-1.x]",
        "        manifest: [Cargo.toml, fuzz/Cargo.toml]",
        "    tags: ['v*', \"wasm-v*\", 'capi-v*']",
        "    needs: [ check ,test-lib ]",
        "        os: [ubuntu-latest, macos-latest, windows-latest]",
        "    needs: []",
        "        name: -O2 build",
        "        name: ?maybe",
        "    if: ${{ !cancelled() && needs.check.result == 'success' }}",
        "        run: echo x:|",
        "        name: Don't cache # it's a comment",
        "      - name: \"Build #2\" # quoted, then a comment",
        "        run: >-",
        "        run: |+",
        "    needs: [check,\ttest-lib]",
        "---",
        "--- # the workflow",
        "        ---not-a-marker",
    ] {
        let read = lines(line);
        assert_eq!(read[0].outside_subset, None, "refused: {line}");
    }
}

/// A flow mapping spread over lines fails the gate on its first line; after
/// it, block steps are read as before.
#[test]
fn a_flow_step_over_several_lines_fails_the_gate() {
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    for workflow in [
        "      - { name: build,\n          with: x, uses: actions/checkout@v7 }\n".to_string(),
        format!("      - {{ name: build,\n          uses: actions/checkout@{sha} }} # v7.0.1\n"),
        format!("      - {{\n          name: build,\n          uses: actions/checkout@{sha} # v7.0.1\n        }}\n"),
    ] {
        assert!(gate_fails_on(&workflow), "accepted: {workflow}");
    }
    let after: String = format!(
        "      - {{ name: build,\n          run: make }}\n      - uses: actions/checkout@{sha} # v7.0.1\n"
    );
    let problems: Vec<Option<String>> = fragment_problems(&after);
    assert_eq!(problems.len(), 2, "{problems:?}");
    assert!(problems[0].is_some());
    assert_eq!(problems[1], None);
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

/// A carriage return inside a block scalar's content would end the scalar
/// for a YAML parser; the line is refused rather than read as content.
#[test]
fn a_hidden_line_break_in_a_block_scalar_fails_the_gate() {
    let workflow: &str = concat!(
        "      - run: |\n",
        "          echo hi\r      - uses: actions/checkout@v7\n",
    );
    assert!(gate_fails_on(workflow));
    // A `\r\n` line ending is an ordinary line break.
    let sha: &str = "0123456789abcdef0123456789abcdef01234567";
    let crlf: String = format!(
        "      - run: |\r\n          echo hi\r\n      - uses: actions/checkout@{sha} # v7.0.1\r\n"
    );
    // Exactly one action, read and accepted: not swallowed by the script.
    assert_eq!(fragment_problems(&crlf), vec![None]);
}

/// A block scalar's content ends at the first non-blank line indented less
/// than its first line. In valid YAML only a comment can sit between that
/// and the key's column: it is a comment, not content, and the next key is
/// read again.
#[test]
fn a_block_scalar_ends_where_its_content_indentation_does() {
    for (workflow, comment_line) in [
        (
            concat!(
                "      - name: |\n",
                "              a long step name\n",
                "\n",
                "          # v9.9.9 is named in a comment, not in the name\n",
                "        uses: actions/checkout@v7\n",
            ),
            3,
        ),
        // Nested sequence entries: the key column is after every `- `.
        (
            concat!(
                "      - - name: |\n",
                "              a long step name\n",
                "            # a comment\n",
                "          uses: actions/checkout@v7\n",
            ),
            2,
        ),
    ] {
        let read = lines(workflow);
        assert!(!read[comment_line].is_block_scalar_content, "{workflow}");
        assert!(read[comment_line].comment.is_some(), "{workflow}");
        assert!(gate_fails_on(workflow), "{workflow}");
    }
    // An empty block scalar: the next line at the key's own column is a
    // sibling key, which YAML reads and so must this gate.
    for empty in [
        "      - run: |\n        uses: actions/checkout@v7\n",
        "      - - run: |\n          uses: actions/checkout@v7\n",
        "      -   run: >-\n          uses: actions/checkout@v7\n",
    ] {
        assert!(gate_fails_on(empty), "read as content: {empty}");
    }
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
        "      - run: echo\n",
        "          \"uses\":artifact-3.2.0\n",
    );
    assert!(fragment_problems(workflow).is_empty());
    // The block scalar ends where the indentation does: the next step's
    // `uses:` is read again.
    let after: String = format!("{workflow}        uses: actions/checkout@v7\n");
    assert_eq!(fragment_problems(&after).len(), 1);
}
