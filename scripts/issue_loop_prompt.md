Read `CLAUDE.md`, `METHODOLOGY.md` and `CONTRIBUTING.md` before you start, and
follow them literally. The points below are the ones an unattended run gets
wrong most often; they do not replace those documents.

- Read `docs/LAST_MILE.md` first — every session, even for a small task. Then
  open the one phase file under `docs/last_mile/` that covers the gap you are
  touching, and no others.
- Work in a git worktree on a `<type>/<short-description>` branch cut from
  current `main`. Never `git checkout` in the main working tree — other
  sessions use it.
- Run `git config core.hooksPath .githooks` inside the worktree so the
  pre-commit hook runs `cargo fmt --check` and `cargo clippy --locked --lib -- -D warnings`
  before every commit. Local clippy (aarch64) and CI clippy (x86_64) differ
  through `#[cfg(target_arch)]` blocks — fix warnings for both.
- Test-driven: the failing test comes first. Where a C contract exists,
  cross-validate against `djpeg`/`cjpeg`/`jpegtran` rather than against our own
  previous output — byte-exact where the format allows it.
- Sign off every commit (`git commit -s`).
- **Scope honestly.** These issues are programs, not one-line defects. If the
  whole issue cannot be finished and verified in one session, land the first
  coherent, independently valuable milestone, comment on the issue stating
  exactly what landed and what remains, and leave the issue open. A landed
  milestone is a successful session.
- Keep the tracking docs true **before** the pull request merges: the phase
  file's section state (`OPEN` / `PARTIAL: …` / `CLOSED YYYY-MM-DD` with the
  command that proves it), the OPEN Items table in `docs/LAST_MILE.md`, and the
  `docs/FEATURE_PARITY.md` checkbox and `docs/C_API_REFERENCE.md` status when a
  canonical mapping changed. Never mark a gap `CLOSED` that is only partly done
  — that is what the `PARTIAL` state is for.
- Anything you discover mid-work that is not already tracked gets filed as its
  own gap, and its own issue, before the pull request that surfaced it merges —
  except a vulnerability, which the next point covers.
- **A vulnerability stays private until a release fixes it** (`SECURITY.md`).
  A *new* memory-safety or soundness defect is a vulnerability when a published
  release contains it: an out-of-bounds read or write, a use-after-free, an
  invalid or double free, uninitialized memory reaching safe code, or undefined
  behaviour reachable from safe Rust or from C-ABI use that libjpeg/TurboJPEG
  documents. For one of those, file no issue and no LAST_MILE entry, and write
  nothing about it in code comments, commit messages, pull requests or issue
  comments. Do not fix it in this run either. Report it privately as the
  harness describes above. Give the defect with `file:line`, what triggers it,
  the published versions that contain it, and how you know: reproduced, or by
  reading. Find the published versions from the source tree each one was
  published from, and read it with `git show <tree>:<path>`. A tag's name is
  not the crate version it published. `docs/security/AFFECTED_VERSIONS.md` §1
  maps the early releases (core 0.2.1 is untagged; published 0.5.0 is not
  `v0.5.0`). For a later release, the version is the one in that tag's own
  manifest for the affected crate: `git show <tag>:Cargo.toml` for the root
  crate, `git show <tag>:crates/<crate>/Cargo.toml` for the others. For
  example, capi 0.2.0 and 0.3.0 shipped from `v0.9.0` and `v0.10.0`, and
  there is no `capi-v0.2.0`. Then finish your own issue. The owner's session drafts the
  advisory and schedules the fix.
  - A defect your assigned issue already describes is not new: fix it as usual.
  - A defect only in code no release contains yet is not a vulnerability: file
    it as usual. If you cannot tell whether a release contains it, report it
    privately and say so; the owner decides.
- **When your fix closes a memory-safety defect that a published release
  contains**, the pull request also:
  - adds or updates its row in `docs/security/AFFECTED_VERSIONS.md`, with the
    affected published versions read from the tag trees and how that is known
    (reproduced, read, or unverified);
  - adds an entry under `### Security` in the `## [Unreleased]` section of
    `CHANGELOG.md` that names the affected versions.

  Put `SECURITY-FIX: #<issue> <P4-id>` on its own line in your final message.
  Never create, edit or publish a GitHub security advisory, request a CVE or
  file a RustSec entry; the owner does that.
- Never weaken, skip, or `#[ignore]` a test to make CI green.
- **Never change dependencies.** No `cargo update`, no `cargo add`, no edit to
  a dependency version in any `Cargo.toml` or `Cargo.lock`, and pass
  `--locked` to every cargo command that resolves dependencies (`build`,
  `check`, `test`, `clippy`, `run`, `doc`, `bench`, `install`). Resolving a dependency runs third-party
  build code, so the owner makes those changes by hand after an age and
  provenance check. If a dependency or supply-chain gate fails — `cargo-deny`,
  a yanked crate, a RustSec advisory, a build script that reaches the network
  or a temp path — do not work around it and do not retry: **halt the loop**
  with the command the harness gave above, comment the exact failure on the
  issue, and end your turn.
- You are one headless turn. Run the reviewer and docs-drift-auditor agents
  the repository asks for as *blocking* calls and act on their reports before
  you commit; never end your turn while any agent or background task is still
  running. The harness terminates background work 600 s after the turn ends
  and nothing resumes it — on 2026-09-07 a run stopped to "wait for the drift
  audit" and its entire session, worktree edits and all, was lost.
