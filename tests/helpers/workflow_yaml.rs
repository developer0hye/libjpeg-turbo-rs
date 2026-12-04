//! Line-level reading of GitHub Actions workflow files, shared by the gates
//! that look at action references (`workflow_action_pins.rs`) and at
//! version numbers (`oracle_version_pins.rs`), so both agree on what a
//! comment is and which lines are action references.
//!
//! This is not a YAML parser, and it does not pretend to be one. It reads
//! the block style these workflows are written in, with a small lexer for
//! what decides a line's meaning: where a quoted scalar starts and ends
//! (across lines too), where a comment starts, and whether a line is inside
//! a flow collection. In block style a mapping key can only start a line, so
//! the reader decodes exactly that key. A step is a mapping, so a flow-style
//! step is a flow mapping: every flow mapping (`{ … }`) is reported, whatever
//! its keys spell, and the pin gate fails on it. Flow sequences
//! (`branches: [main]`) hold only scalars here and are read as such. A key
//! the reader cannot decode on a line naming `uses` fails too, as does a
//! file the lexer leaves inside a quote or a flow collection, since every
//! line after the mistake would be misread.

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
    /// Starts inside a flow collection (`{ … }` or `[ … ]`) opened on an
    /// earlier line, or opens one itself.
    pub is_in_flow: bool,
    /// Opens a flow mapping (`{`).
    pub opens_flow_mapping: bool,
    /// Starts inside a quoted scalar opened on an earlier line.
    pub starts_in_quote: bool,
}

/// What a line says about an action reference.
#[derive(Debug, PartialEq, Eq)]
pub enum ActionReference {
    /// A block-style `uses:` key, with its value unquoted.
    Block(String),
    /// What this reader does not parse: a flow mapping (any `{ … }`, which a
    /// flow-style step must be), or a `uses` key or value it cannot decode.
    /// The pin gate fails on it.
    Flow,
}

/// YAML's separation spaces: space and tab only. A non-breaking space is
/// content, so it neither starts a comment nor ends a value.
pub fn is_yaml_space(character: char) -> bool {
    character == ' ' || character == '\t'
}

fn trim_yaml_space(text: &str) -> &str {
    text.trim_matches(is_yaml_space)
}

/// Lexer state carried from one line to the next.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct LexState {
    flow_depth: usize,
    /// The quote of a quoted scalar that continues onto the next line.
    quote: Option<char>,
}

/// One line as the lexer sees it.
struct Lexed {
    /// Byte offset of the comment's `#`, if the line has a comment.
    comment_at: Option<usize>,
    end: LexState,
    opened_flow: bool,
    opened_flow_mapping: bool,
}

/// Reads one line from the state the lines before it left.
///
/// A quote opens a quoted scalar only where a scalar can start: at the start
/// of the line, after a `- `, `? ` or `: ` indicator or an anchor or tag
/// (`&name `, `!tag `), or after `{`, `[` or `,` inside a flow collection.
/// Anywhere else it is a literal character of a plain scalar (`name: Don't`).
/// `{` and `[` open a flow collection only where a scalar can start, so
/// `${{ … }}` in a plain scalar opens nothing. A `#` starts a comment outside
/// quotes, at the start of the line or after a space or tab.
fn lex(line: &str, start: LexState) -> Lexed {
    let mut quote: Option<char> = start.quote;
    let mut flow_depth: usize = start.flow_depth;
    let mut escaped: bool = false;
    let mut at_scalar_start: bool = quote.is_none();
    // An indicator (`-`, `?`, `:`) or a node property (`&anchor`, `!tag`)
    // after which a space leaves the lexer where a scalar can start.
    let mut pending_start: bool = false;
    let mut in_property: bool = false;
    let mut previous_is_space: bool = true;
    let mut opened_flow: bool = false;
    let mut opened_flow_mapping: bool = false;
    let mut characters = line.char_indices().peekable();
    while let Some((index, character)) = characters.next() {
        match quote {
            Some('"') => {
                if escaped {
                    escaped = false;
                } else if character == '\\' {
                    escaped = true;
                } else if character == '"' {
                    quote = None;
                }
                previous_is_space = false;
                continue;
            }
            Some(_) => {
                if character == '\'' {
                    // `''` is an escaped quote inside a single-quoted scalar.
                    if characters.peek().is_some_and(|&(_, next)| next == '\'') {
                        characters.next();
                    } else {
                        quote = None;
                    }
                }
                previous_is_space = false;
                continue;
            }
            None => {}
        }
        if is_yaml_space(character) {
            if pending_start || in_property {
                at_scalar_start = true;
                pending_start = false;
                in_property = false;
            }
            previous_is_space = true;
            continue;
        }
        if character == '#' && previous_is_space {
            return Lexed {
                comment_at: Some(index),
                end: LexState {
                    flow_depth,
                    quote: None,
                },
                opened_flow,
                opened_flow_mapping,
            };
        }
        previous_is_space = false;
        if in_property {
            // An anchor or tag on an empty node ends at a flow delimiter,
            // which is then read as one.
            if !(flow_depth > 0 && matches!(character, ',' | ']' | '}')) {
                continue;
            }
            in_property = false;
        }
        pending_start = false;
        let was_scalar_start: bool = at_scalar_start;
        at_scalar_start = false;
        match character {
            '"' | '\'' if was_scalar_start => quote = Some(character),
            '&' | '!' if was_scalar_start => in_property = true,
            '{' | '[' if was_scalar_start => {
                flow_depth += 1;
                opened_flow = true;
                opened_flow_mapping |= character == '{';
                at_scalar_start = true;
            }
            ',' if flow_depth > 0 => at_scalar_start = true,
            '}' | ']' if flow_depth > 0 => flow_depth -= 1,
            '-' | '?' if was_scalar_start => pending_start = true,
            ':' => {
                pending_start = true;
                // In a flow collection a value may follow `:` directly.
                at_scalar_start = flow_depth > 0;
            }
            _ => {}
        }
    }
    Lexed {
        comment_at: None,
        end: LexState { flow_depth, quote },
        opened_flow,
        opened_flow_mapping,
    }
}

/// Splits a line at its YAML comment: a `#` outside quotes, at the start of
/// the line or after a space or tab.
pub fn split_comment(line: &str) -> (&str, Option<&str>) {
    match lex(line, LexState::default()).comment_at {
        Some(at) => (&line[..at], Some(&line[at + 1..])),
        None => (line, None),
    }
}

fn indentation(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

/// The column of a line's mapping key: after a leading `-` and the spaces
/// that follow it, if the line starts a sequence entry.
fn key_column(line: &str) -> usize {
    let indent: usize = indentation(line);
    let rest: &str = &line[indent..];
    match rest.strip_prefix('-') {
        Some(after) if after.starts_with(is_yaml_space) => {
            indent + 1 + (after.len() - after.trim_start_matches(is_yaml_space).len())
        }
        _ => indent,
    }
}

/// Does this code end a key with a block scalar indicator (`|`, `>-`, `|+2` …)?
fn opens_block_scalar(code: &str) -> bool {
    let Some((_, value)) = code.trim_end_matches(is_yaml_space).rsplit_once(':') else {
        return false;
    };
    let value: &str = trim_yaml_space(value);
    let mut characters = value.chars();
    matches!(characters.next(), Some('|' | '>'))
        && characters.all(|c| c == '-' || c == '+' || c.is_ascii_digit())
}

fn read(text: &str) -> (Vec<WorkflowLine<'_>>, LexState) {
    let mut result: Vec<WorkflowLine<'_>> = Vec::new();
    let mut block_key_column: Option<usize> = None;
    // After a plain scalar value, a more indented line continues it.
    let mut plain_value_column: Option<usize> = None;
    let mut state: LexState = LexState::default();
    for (index, raw) in text.lines().enumerate() {
        if let Some(column) = plain_value_column {
            if !trim_yaml_space(raw).is_empty() && indentation(raw) > column {
                result.push(WorkflowLine {
                    number: index + 1,
                    raw,
                    code: "",
                    comment: plain_comment(raw),
                    is_block_scalar_content: true,
                    is_in_flow: false,
                    opens_flow_mapping: false,
                    starts_in_quote: false,
                });
                continue;
            }
            if !trim_yaml_space(raw).is_empty() {
                plain_value_column = None;
            }
        }
        if let Some(column) = block_key_column {
            if trim_yaml_space(raw).is_empty() || indentation(raw) > column {
                result.push(WorkflowLine {
                    number: index + 1,
                    raw,
                    code: "",
                    comment: None,
                    is_block_scalar_content: true,
                    is_in_flow: false,
                    opens_flow_mapping: false,
                    starts_in_quote: false,
                });
                continue;
            }
            block_key_column = None;
        }
        let started: LexState = state;
        let lexed: Lexed = lex(raw, started);
        let (code, comment): (&str, Option<&str>) = match lexed.comment_at {
            Some(at) => (&raw[..at], Some(&raw[at + 1..])),
            None => (raw, None),
        };
        state = lexed.end;
        // A block scalar opens only from a block-style line that ends clean,
        // and so does a plain value another line may continue.
        let is_clean_block_line: bool =
            started == LexState::default() && state == LexState::default();
        if is_clean_block_line && opens_block_scalar(code) {
            block_key_column = Some(key_column(raw));
        } else if is_clean_block_line && ends_with_plain_value(code) {
            plain_value_column = Some(key_column(raw));
        }
        result.push(WorkflowLine {
            number: index + 1,
            raw,
            code,
            comment,
            is_block_scalar_content: false,
            is_in_flow: started.flow_depth > 0 || lexed.opened_flow,
            opens_flow_mapping: lexed.opened_flow_mapping,
            starts_in_quote: started.quote.is_some(),
        });
    }
    (result, state)
}

/// The comment of a plain scalar's continuation line: a `#` after a space or
/// tab (quotes mean nothing inside a plain scalar).
fn plain_comment(raw: &str) -> Option<&str> {
    raw.char_indices()
        .find(|&(at, c)| c == '#' && raw[..at].ends_with(is_yaml_space))
        .map(|(at, _)| &raw[at + 1..])
}

/// Does this block line end with a plain scalar value (`key: some text`, or a
/// `- some text` entry), which a more indented next line would continue?
fn ends_with_plain_value(code: &str) -> bool {
    let value: &str = match block_key(code) {
        Ok(Some((_, value))) => value,
        Ok(None) => {
            let entry: &str = code.trim_start_matches(is_yaml_space);
            match entry.strip_prefix('-') {
                Some(after) if after.starts_with(is_yaml_space) => after,
                _ => return false,
            }
        }
        Err(()) => return false,
    };
    let value: &str = trim_yaml_space(value);
    !value.is_empty()
        && !value.starts_with(['"', '\'', '|', '>', '[', '{', '&', '!', '*', '-', '?', '#'])
}

/// Every line of a workflow, with comments split off, block scalar contents
/// marked, and quotes and flow collections followed across lines.
pub fn lines(text: &str) -> Vec<WorkflowLine<'_>> {
    read(text).0
}

/// Whether the lexer ends the file outside any quote or flow collection. A
/// file that does not is misread from wherever the lexer went wrong, so a
/// gate must fail on it.
pub fn ends_clean(text: &str) -> bool {
    read(text).1 == LexState::default()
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
    /// A quoted scalar that does not close on this line.
    Multiline,
    Undecodable,
}

/// Does a quoted scalar's body close on this line?
fn closes_on_line(body: &str, quote: char) -> bool {
    let mut characters = body.chars().peekable();
    while let Some(character) = characters.next() {
        if quote == '"' && character == '\\' {
            characters.next();
        } else if character == quote {
            if quote == '\'' && characters.peek() == Some(&'\'') {
                characters.next();
            } else {
                return true;
            }
        }
    }
    false
}

fn leading_scalar(text: &str) -> Scalar<'_> {
    let decoded: Option<(String, &str)> = match text.chars().next() {
        // Unclosed on this line: a scalar over several lines, which an
        // implicit key cannot be.
        Some(quote @ ('"' | '\'')) if !closes_on_line(&text[1..], quote) => {
            return Scalar::Multiline
        }
        Some('"') => decode_double_quoted(&text[1..]),
        Some('\'') => decode_single_quoted(&text[1..]),
        _ => {
            let end: usize = text
                .match_indices(':')
                .map(|(at, _)| at)
                .find(|&at| text[at + 1..].is_empty() || text[at + 1..].starts_with(is_yaml_space))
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
/// one. `Err(())` when the line starts with a key this reader cannot decode.
fn block_key(code: &str) -> Result<Option<(String, &str)>, ()> {
    let mut rest: &str = code.trim_start_matches(is_yaml_space);
    // Sequence entry and complex-key indicators, then node properties.
    loop {
        match rest.strip_prefix(['-', '?']) {
            Some("") => return Ok(None),
            Some(after) if after.starts_with(is_yaml_space) => {
                rest = after.trim_start_matches(is_yaml_space);
            }
            _ => break,
        }
    }
    while rest.starts_with(['&', '!']) {
        match rest.find(is_yaml_space) {
            Some(at) => rest = rest[at..].trim_start_matches(is_yaml_space),
            None => return Ok(None),
        }
    }
    let (key, after_key): (String, &str) = match leading_scalar(rest) {
        Scalar::Quoted(key, after) => (key, after),
        Scalar::Plain(key, after) => (key.to_string(), after),
        Scalar::Multiline => return Ok(None),
        Scalar::Undecodable => return Err(()),
    };
    match after_key
        .trim_start_matches(is_yaml_space)
        .strip_prefix(':')
    {
        Some(value) => Ok(Some((key, value))),
        // A scalar with no `:` after it is a value (a sequence entry), not a key.
        None => Ok(None),
    }
}

/// The action reference a line carries, if any.
pub fn action_reference(line: &WorkflowLine<'_>) -> Option<ActionReference> {
    if line.is_block_scalar_content {
        return None;
    }
    // A flow-style step is a flow mapping, whatever its keys spell.
    if line.opens_flow_mapping {
        return Some(ActionReference::Flow);
    }
    // Inside a flow sequence (or a mapping already reported where it opens):
    // scalars, not steps.
    if line.is_in_flow {
        return None;
    }
    // The continuation of a quoted block scalar is its content.
    if line.starts_in_quote {
        return None;
    }
    let (key, value): (String, &str) = match block_key(line.code) {
        Ok(Some(found)) => found,
        Ok(None) => return None,
        Err(()) => return line.code.contains("uses").then_some(ActionReference::Flow),
    };
    if key != "uses" {
        return None;
    }
    let value: &str = trim_yaml_space(value);
    let reference: String = match leading_scalar(value) {
        Scalar::Quoted(reference, rest) if trim_yaml_space(rest).is_empty() => reference,
        Scalar::Plain(..) => value.to_string(),
        _ => return Some(ActionReference::Flow),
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
