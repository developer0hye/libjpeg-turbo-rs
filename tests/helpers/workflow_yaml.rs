//! Line-level reading of GitHub Actions workflow files, shared by the gates
//! that look at action references (`workflow_action_pins.rs`) and at
//! version numbers (`oracle_version_pins.rs`), so both agree on what a
//! comment is and which lines are action references.
//!
//! This is not a YAML parser. It reads a strict subset of YAML's block style
//! and marks every line outside that subset, so a gate built on it fails
//! closed: a workflow GitHub would run may be refused here (rewrite it in the
//! subset), but no `uses` key in a workflow with no refused line goes unread.
//!
//! Lines are split at `\n` (a `\r\n` ending included). A line holding any
//! other character a YAML parser may break a line at (`\r`, and U+0085,
//! U+2028, U+2029 under YAML 1.1), or a byte order mark, is refused wherever
//! it is, inside a block scalar too: the parser would see lines this reader
//! does not.
//!
//! The only state carried from one line to the next is a block scalar
//! written `key: |` or `key: >` (with an optional `-` or `+`): its content
//! ends at the first non-blank line indented less than the content's first
//! line, as in YAML. Every other line is read on its own, and it is outside
//! the subset if it has:
//!
//! - a quoted scalar that does not close on the same line;
//! - a flow mapping (`{ … }`), or a flow sequence other than a one-line list
//!   of plain words, paths and quoted scalars (`[main, fuzz/Cargo.toml, 'v*']`);
//! - an anchor, alias or tag (`&a`, `*a`, `!t`), or an explicit key (`? `);
//! - anything but a comment after a document marker (`---`, `...`);
//! - any other block scalar header (`- |`, `key: |2`);
//! - a quoted scalar opening the line (a key, or a sequence entry after
//!   `- `) with an escape this reader does not know.
//!
//! A plain scalar continued on the next line is read as a line of its own.
//! That can only refuse or check more, never less: a continuation that
//! looks like a key (`a: b`) is invalid YAML.

#![allow(dead_code)]

/// One workflow line, with its comment split off.
pub struct WorkflowLine<'a> {
    /// 1-based line number.
    pub number: usize,
    pub raw: &'a str,
    /// The line before its comment.
    pub code: &'a str,
    /// The text after a comment's `#`, if there is a comment.
    pub comment: Option<&'a str>,
    /// Inside a `|` or `>` block scalar (a `run:` script, say): content, not keys.
    pub is_block_scalar_content: bool,
    /// Why the line is outside the subset this reader follows, if it is.
    pub outside_subset: Option<&'static str>,
}

/// What a line says about an action reference.
#[derive(Debug, PartialEq, Eq)]
pub enum ActionReference {
    /// A block-style `uses:` key, with its value unquoted.
    Block(String),
    /// A line this reader cannot vouch for, and why: outside the subset, or a
    /// `uses` value it cannot decode. The pin gate fails on it.
    Unreadable(&'static str),
}

/// YAML's separation spaces: space and tab only. A non-breaking space is
/// content, so it neither starts a comment nor ends a value.
pub fn is_yaml_space(character: char) -> bool {
    character == ' ' || character == '\t'
}

fn trim_yaml_space(text: &str) -> &str {
    text.trim_matches(is_yaml_space)
}

/// Does `text` start with a separation space, or is it empty (end of line)?
fn ends_token(text: &str) -> bool {
    text.is_empty() || text.starts_with(is_yaml_space)
}

const OPEN_QUOTE: &str = "a quoted scalar that does not close on its line";
const FLOW_MAPPING: &str = "a flow mapping (`{ … }`)";
const FLOW_SEQUENCE: &str =
    "a flow sequence that is not a one-line list of plain words, paths and quoted scalars, such as `[main, fuzz/Cargo.toml, 'v*']`";
const NODE_PROPERTY: &str = "an anchor, alias or tag (`&a`, `*a`, `!t`)";
const EXPLICIT_KEY: &str = "an explicit key (`? `)";
const BLOCK_HEADER: &str =
    "a block scalar header other than `key: |` or `key: >` (with an optional `-` or `+`)";
const HIDDEN_BREAK: &str =
    "a carriage return, U+0085, U+2028, U+2029 or byte order mark, which a YAML parser may read as a line break or a stream start";
const DOCUMENT_MARKER: &str = "a node after a document marker (`--- …`)";
const UNDECODABLE_KEY: &str =
    "a quoted scalar opening the line (a key or a sequence entry) with an escape this reader does not know";
const UNDECODABLE_VALUE: &str = "a `uses` value this reader cannot decode";

/// One line as the lexer sees it.
struct Lexed {
    /// Byte offset of the comment's `#`, if the line has a comment.
    comment_at: Option<usize>,
    /// Byte offset of a block scalar indicator (`|` or `>`) where a node starts.
    block_indicator_at: Option<usize>,
    outside_subset: Option<&'static str>,
}

/// Byte offset just past the quote that closes the quoted scalar opening at
/// `open`, if it closes on this line.
fn quoted_scalar_end(line: &str, open: usize, quote: char) -> Option<usize> {
    let mut characters = line[open + 1..].char_indices().peekable();
    while let Some((offset, character)) = characters.next() {
        if quote == '"' && character == '\\' {
            characters.next();
        } else if character == quote {
            // `''` is a quote inside a single-quoted scalar.
            if quote == '\'' && characters.peek().is_some_and(|&(_, next)| next == '\'') {
                characters.next();
            } else {
                return Some(open + 1 + offset + 1);
            }
        }
    }
    None
}

/// Byte offset just past the `]` of the one-line flow sequence opening at
/// `open`, if each entry is a plain word or path (`fuzz/Cargo.toml`) or a
/// quoted scalar, followed directly by `,` or `]`. A quoted entry followed by
/// `:` would be a key, and anything else may be a mapping or a nested flow.
fn flow_sequence_end(line: &str, open: usize) -> Option<usize> {
    let is_word_character =
        |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-' | '/');
    let mut at: usize = open + 1;
    loop {
        let rest: &str = &line[at..];
        let entry: &str = rest.trim_start_matches(is_yaml_space);
        at += rest.len() - entry.len();
        let entry_length: usize = match entry.chars().next()? {
            quote @ ('"' | '\'') => quoted_scalar_end(line, at, quote)? - at,
            _ => entry.len() - entry.trim_start_matches(is_word_character).len(),
        };
        at += entry_length;
        let rest: &str = &line[at..];
        let after: &str = rest.trim_start_matches(is_yaml_space);
        at += rest.len() - after.len();
        match after.chars().next()? {
            ']' => return Some(at + 1),
            ',' if entry_length > 0 => at += 1,
            _ => return None,
        }
    }
}

/// Reads one line on its own.
///
/// A node starts at the start of the line and after a `- `, `? ` or `: `
/// indicator. Only there do quotes, `[`, `{`, `&`, `*`, `!`, `?`, `|` and `>`
/// mean anything; elsewhere they are characters of a plain scalar
/// (`name: Don't`, `if: ${{ !cancelled() }}`). A `#` starts a comment outside
/// quotes, at the start of the line or after a space or tab.
fn lex(line: &str) -> Lexed {
    let refuse = |reason: &'static str| Lexed {
        comment_at: None,
        block_indicator_at: None,
        outside_subset: Some(reason),
    };
    // A root node may follow `---` on its line; only a comment may here.
    if let Some(after) = line
        .strip_prefix("---")
        .or_else(|| line.strip_prefix("..."))
    {
        let content: &str = trim_yaml_space(after);
        if ends_token(after) && !content.is_empty() && !content.starts_with('#') {
            return refuse(DOCUMENT_MARKER);
        }
    }
    let mut block_indicator_at: Option<usize> = None;
    let mut at_node_start: bool = true;
    // After an indicator: a space makes the next character a node start.
    let mut after_indicator: bool = false;
    let mut previous_is_space: bool = true;
    let mut skip_to: usize = 0;
    for (index, character) in line.char_indices() {
        if index < skip_to {
            continue;
        }
        if is_yaml_space(character) {
            if after_indicator {
                at_node_start = true;
                after_indicator = false;
            }
            previous_is_space = true;
            continue;
        }
        if character == '#' && previous_is_space {
            return Lexed {
                comment_at: Some(index),
                block_indicator_at,
                outside_subset: None,
            };
        }
        previous_is_space = false;
        after_indicator = false;
        let is_node_start: bool = at_node_start;
        at_node_start = false;
        let rest: &str = &line[index + character.len_utf8()..];
        if !is_node_start {
            // `key: value`; a `:` with no space after it is plain text.
            after_indicator = character == ':';
            continue;
        }
        match character {
            '"' | '\'' => match quoted_scalar_end(line, index, character) {
                Some(end) => skip_to = end,
                None => return refuse(OPEN_QUOTE),
            },
            '{' => return refuse(FLOW_MAPPING),
            '[' => match flow_sequence_end(line, index) {
                Some(end) => skip_to = end,
                None => return refuse(FLOW_SEQUENCE),
            },
            '&' | '*' | '!' => return refuse(NODE_PROPERTY),
            '?' if ends_token(rest) => return refuse(EXPLICIT_KEY),
            '-' | ':' if ends_token(rest) => after_indicator = true,
            '|' | '>' => block_indicator_at = Some(index),
            // A plain scalar starts here.
            _ => after_indicator = character == ':',
        }
    }
    Lexed {
        comment_at: None,
        block_indicator_at,
        outside_subset: None,
    }
}

/// Splits a line at its YAML comment: a `#` outside quotes, at the start of
/// the line or after a space or tab.
pub fn split_comment(line: &str) -> (&str, Option<&str>) {
    match lex(line).comment_at {
        Some(at) => (&line[..at], Some(&line[at + 1..])),
        None => (line, None),
    }
}

fn indentation(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

/// Is `code`, whose block scalar indicator is at `indicator_at`, a
/// `key: |` / `key: >` header (with an optional `-` or `+`) of a key whose
/// line holds no tab before it? The parent column is then plain to count.
fn is_followed_block_header(code: &str, indicator_at: usize) -> bool {
    let header: &str = trim_yaml_space(&code[indicator_at..]);
    let is_header: bool = matches!(header, "|" | ">" | "|-" | ">-" | "|+" | ">+");
    let before: &str = code[..indicator_at].trim_end_matches(is_yaml_space);
    is_header
        && before.ends_with(':')
        && !before.contains('\t')
        && matches!(block_key(code), Ok(Some(_)))
}

/// A block scalar being read: the column its parent key starts at, and the
/// indentation of its content once the first non-blank line has set it.
struct BlockScalar {
    parent_column: usize,
    content_indent: Option<usize>,
}

impl BlockScalar {
    /// Is `raw` part of this block scalar's content?
    fn holds(&mut self, raw: &str) -> bool {
        if trim_yaml_space(raw).is_empty() {
            return true;
        }
        let indent: usize = indentation(raw);
        match self.content_indent {
            Some(content) => indent >= content,
            None if indent > self.parent_column => {
                self.content_indent = Some(indent);
                true
            }
            None => false,
        }
    }
}

/// The column of a line's mapping key: after each leading `-` and the
/// spaces that follow it.
fn key_column(line: &str) -> usize {
    let mut column: usize = indentation(line);
    let mut rest: &str = &line[column..];
    while let Some(after) = rest.strip_prefix('-') {
        if !after.starts_with(' ') {
            break;
        }
        let spaces: usize = after.len() - after.trim_start_matches(' ').len();
        column += 1 + spaces;
        rest = &after[spaces..];
    }
    column
}

/// Every line of a workflow, with comments split off, block scalar contents
/// marked, and lines outside the subset marked with the reason.
pub fn lines(text: &str) -> Vec<WorkflowLine<'_>> {
    let mut result: Vec<WorkflowLine<'_>> = Vec::new();
    let mut block: Option<BlockScalar> = None;
    for (index, raw) in text.lines().enumerate() {
        if raw.contains(['\r', '\u{85}', '\u{2028}', '\u{2029}', '\u{feff}']) {
            result.push(WorkflowLine {
                number: index + 1,
                raw,
                code: raw,
                comment: None,
                is_block_scalar_content: false,
                outside_subset: Some(HIDDEN_BREAK),
            });
            continue;
        }
        if let Some(scalar) = block.as_mut() {
            if scalar.holds(raw) {
                result.push(WorkflowLine {
                    number: index + 1,
                    raw,
                    code: "",
                    comment: None,
                    is_block_scalar_content: true,
                    outside_subset: None,
                });
                continue;
            }
            block = None;
        }
        let lexed: Lexed = lex(raw);
        let (code, comment): (&str, Option<&str>) = match lexed.comment_at {
            Some(at) => (&raw[..at], Some(&raw[at + 1..])),
            None => (raw, None),
        };
        let mut outside_subset: Option<&'static str> = lexed.outside_subset;
        if let Some(indicator_at) = lexed.block_indicator_at {
            if is_followed_block_header(code, indicator_at) {
                block = Some(BlockScalar {
                    parent_column: key_column(raw),
                    content_indent: None,
                });
            } else {
                outside_subset = Some(BLOCK_HEADER);
            }
        }
        if outside_subset.is_none() && block_key(code).is_err() {
            outside_subset = Some(UNDECODABLE_KEY);
        }
        result.push(WorkflowLine {
            number: index + 1,
            raw,
            code,
            comment,
            is_block_scalar_content: false,
            outside_subset,
        });
    }
    result
}

/// Decodes a double-quoted scalar's body (after its opening quote) up to its
/// closing quote: the text and what follows the quote. `None` for an escape
/// this reader does not know, or no closing quote on the line.
fn decode_double_quoted(body: &str) -> Option<(String, &str)> {
    let mut decoded: String = String::new();
    let mut characters = body.char_indices();
    while let Some((index, character)) = characters.next() {
        match character {
            '"' => return Some((decoded, &body[index + 1..])),
            '\\' => {
                let (_, escape) = characters.next()?;
                let simple: Option<char> = match escape {
                    '0' => Some('\0'),
                    'a' => Some('\u{7}'),
                    'b' => Some('\u{8}'),
                    't' | '\t' => Some('\t'),
                    'n' => Some('\n'),
                    'v' => Some('\u{b}'),
                    'f' => Some('\u{c}'),
                    'r' => Some('\r'),
                    'e' => Some('\u{1b}'),
                    ' ' => Some(' '),
                    '"' => Some('"'),
                    '/' => Some('/'),
                    '\\' => Some('\\'),
                    'N' => Some('\u{85}'),
                    '_' => Some('\u{a0}'),
                    'L' => Some('\u{2028}'),
                    'P' => Some('\u{2029}'),
                    _ => None,
                };
                if let Some(character) = simple {
                    decoded.push(character);
                    continue;
                }
                let digits: usize = match escape {
                    'x' => 2,
                    'u' => 4,
                    'U' => 8,
                    _ => return None,
                };
                let mut code: u32 = 0;
                for _ in 0..digits {
                    let (_, digit) = characters.next()?;
                    code = code * 16 + digit.to_digit(16)?;
                }
                decoded.push(char::from_u32(code)?);
            }
            other => decoded.push(other),
        }
    }
    None
}

/// Decodes a single-quoted scalar's body (after its opening quote) up to its
/// closing quote; `''` is a quote.
fn decode_single_quoted(body: &str) -> Option<(String, &str)> {
    let mut decoded: String = String::new();
    let mut characters = body.char_indices().peekable();
    while let Some((index, character)) = characters.next() {
        if character == '\'' {
            if characters.peek().is_some_and(|&(_, next)| next == '\'') {
                characters.next();
                decoded.push('\'');
                continue;
            }
            return Some((decoded, &body[index + 1..]));
        }
        decoded.push(character);
    }
    None
}

/// A scalar that starts `text`: decoded, and what follows it. A plain scalar
/// runs to the first `: ` (or a `:` at the end), the only place one can end
/// before a mapping value.
enum Scalar<'a> {
    Quoted(String, &'a str),
    Plain(&'a str, &'a str),
    Undecodable,
}

fn leading_scalar(text: &str) -> Scalar<'_> {
    let decoded: Option<(String, &str)> = match text.chars().next() {
        Some('"') => decode_double_quoted(&text[1..]),
        Some('\'') => decode_single_quoted(&text[1..]),
        _ => {
            let end: usize = text
                .match_indices(':')
                .map(|(at, _)| at)
                .find(|&at| ends_token(&text[at + 1..]))
                .unwrap_or(text.len());
            return Scalar::Plain(text[..end].trim_end_matches(is_yaml_space), &text[end..]);
        }
    };
    match decoded {
        Some((value, rest)) => Scalar::Quoted(value, rest),
        None => Scalar::Undecodable,
    }
}

/// The first key of a block-style line and its value text, if the line has
/// one. `Err(())` when the line starts with a quoted scalar this reader
/// cannot decode, whether or not a `:` follows it.
pub fn block_key(code: &str) -> Result<Option<(String, &str)>, ()> {
    let mut rest: &str = code.trim_start_matches(is_yaml_space);
    // Sequence entry indicators.
    loop {
        match rest.strip_prefix('-') {
            Some("") => return Ok(None),
            Some(after) if after.starts_with(is_yaml_space) => {
                rest = after.trim_start_matches(is_yaml_space);
            }
            _ => break,
        }
    }
    let (key, after_key): (String, &str) = match leading_scalar(rest) {
        Scalar::Quoted(key, after) => (key, after),
        Scalar::Plain(key, after) => (key.to_string(), after),
        Scalar::Undecodable => return Err(()),
    };
    match after_key
        .trim_start_matches(is_yaml_space)
        .strip_prefix(':')
    {
        // In block style the `:` of a key needs a space or the line's end
        // after it; `"a":b` is text (a plain scalar's continuation, say).
        Some(value) if ends_token(value) => Ok(Some((key, value))),
        // A scalar with no `:` after it is a value (a sequence entry), not a key.
        _ => Ok(None),
    }
}

/// The action reference a line carries, if any. Every line outside the
/// subset counts as an unreadable one, since it may hide a `uses` key.
pub fn action_reference(line: &WorkflowLine<'_>) -> Option<ActionReference> {
    if line.is_block_scalar_content {
        return None;
    }
    if let Some(reason) = line.outside_subset {
        return Some(ActionReference::Unreadable(reason));
    }
    // An undecodable key was marked outside the subset by `lines`.
    let Ok(Some((key, value))) = block_key(line.code) else {
        return None;
    };
    if key != "uses" {
        return None;
    }
    let value: &str = trim_yaml_space(value);
    let reference: String = match leading_scalar(value) {
        Scalar::Quoted(reference, rest) if trim_yaml_space(rest).is_empty() => reference,
        Scalar::Plain(..) => value.to_string(),
        _ => return Some(ActionReference::Unreadable(UNDECODABLE_VALUE)),
    };
    Some(ActionReference::Block(reference))
}

/// The text of a line that names versions other than an action's own: an
/// action reference line loses its reference and the release token that
/// opens its comment, and keeps any prose after that.
pub fn text_outside_action_release<'a>(line: &WorkflowLine<'a>) -> &'a str {
    match action_reference(line) {
        Some(ActionReference::Block(_)) => {
            let annotation: &str = line.comment.unwrap_or("").trim_start_matches(is_yaml_space);
            match annotation.split_once(is_yaml_space) {
                Some((_, prose)) => prose,
                None => "",
            }
        }
        _ => line.raw,
    }
}
