//! Line-level reading of GitHub Actions workflow files, shared by the gates
//! that look at action references (`workflow_action_pins.rs`) and at
//! version numbers (`oracle_version_pins.rs`), so both agree on what a
//! comment is and which lines are action references.
//!
//! This is not a YAML parser, and it does not pretend to be one: it reads
//! the block style these workflows are written in, with a small lexer for
//! the parts that decide what a line means: where a quoted scalar starts,
//! where a comment starts, and whether a line is inside a flow collection.
//! A spelling it cannot read with certainty — a flow-style step
//! (`- { uses: … }`, on one line or several) — is reported as such, and the
//! pin gate fails on it rather than skipping it.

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
}

/// What a line says about an action reference.
#[derive(Debug, PartialEq, Eq)]
pub enum ActionReference {
    /// A block-style `uses:` key, with its value unquoted.
    Block(String),
    /// A `uses:` key this reader does not parse: inside a flow mapping, or
    /// in another spelling a block key cannot have. The pin gate fails on it.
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

/// One line as the lexer sees it.
struct Lexed {
    /// Byte offset of the comment's `#`, if the line has a comment.
    comment_at: Option<usize>,
    /// The code with the contents of quoted scalars removed (their quotes
    /// kept), so a key search cannot match text inside a string.
    visible: String,
    /// Flow depth after the line.
    flow_depth: usize,
    /// Whether the line opened a flow collection.
    opened_flow: bool,
}

/// Reads one line, starting at `flow_depth` (from the lines before it).
///
/// A quote opens a quoted scalar only where a scalar can start: at the start
/// of the line, after a `- `, `? ` or `: ` indicator, or after `{`, `[` or
/// `,` inside a flow collection. Anywhere else it is a literal character of
/// a plain scalar (`name: Don't`). `{` and `[` open a flow collection only
/// where a scalar can start, so `${{ … }}` in a plain scalar opens nothing.
/// A `#` starts a comment outside quotes, at the start of the line or after a
/// space or tab.
fn lex(line: &str, mut flow_depth: usize) -> Lexed {
    let mut visible: String = String::with_capacity(line.len());
    let mut quote: Option<char> = None;
    let mut escaped: bool = false;
    let mut at_scalar_start: bool = true;
    // An indicator (`-`, `?`, `:`) that a following space would confirm.
    let mut pending_indicator: bool = false;
    let mut previous_is_space: bool = true;
    let mut opened_flow: bool = false;
    let mut quote_start: usize = 0;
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
                    close_quote(&mut visible, &line[quote_start..index], character);
                } else {
                    // Inside the quotes: dropped from `visible`.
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
                        close_quote(&mut visible, &line[quote_start..index], character);
                    }
                }
                previous_is_space = false;
                continue;
            }
            None => {}
        }
        if is_yaml_space(character) {
            if pending_indicator {
                at_scalar_start = true;
                pending_indicator = false;
            }
            previous_is_space = true;
            visible.push(character);
            continue;
        }
        if character == '#' && previous_is_space {
            return Lexed {
                comment_at: Some(index),
                visible,
                flow_depth,
                opened_flow,
            };
        }
        pending_indicator = false;
        let was_scalar_start: bool = at_scalar_start;
        at_scalar_start = false;
        match character {
            '"' | '\'' if was_scalar_start => {
                quote = Some(character);
                quote_start = index + character.len_utf8();
            }
            '{' | '[' if was_scalar_start => {
                flow_depth += 1;
                opened_flow = true;
                at_scalar_start = true;
            }
            ',' if flow_depth > 0 => at_scalar_start = true,
            '}' | ']' if flow_depth > 0 => flow_depth -= 1,
            '-' | '?' if was_scalar_start => pending_indicator = true,
            ':' => {
                pending_indicator = true;
                // In a flow collection a value may follow `:` directly.
                at_scalar_start = flow_depth > 0;
            }
            _ => {}
        }
        previous_is_space = false;
        visible.push(character);
    }
    Lexed {
        comment_at: None,
        visible,
        flow_depth,
        opened_flow,
    }
}

/// Ends a quoted scalar in `visible`: its quotes, without its contents, so a
/// key search cannot match text inside a string — except a quoted key that is
/// exactly `uses`, which is the `uses` key, and is kept as plain `uses`.
fn close_quote(visible: &mut String, contents: &str, quote: char) {
    if contents == "uses" {
        let opening: Option<char> = visible.pop();
        debug_assert_eq!(opening, Some(quote));
        visible.push_str("uses");
    } else {
        visible.push(quote);
    }
}

/// Splits a line at its YAML comment: a `#` outside quotes, at the start of
/// the line or after a space or tab.
pub fn split_comment(line: &str) -> (&str, Option<&str>) {
    match lex(line, 0).comment_at {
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

/// Every line of a workflow, with comments split off, block scalar contents
/// marked, and flow collections followed across lines.
pub fn lines(text: &str) -> Vec<WorkflowLine<'_>> {
    let mut result: Vec<WorkflowLine<'_>> = Vec::new();
    let mut block_key_column: Option<usize> = None;
    let mut flow_depth: usize = 0;
    for (index, raw) in text.lines().enumerate() {
        if let Some(column) = block_key_column {
            if trim_yaml_space(raw).is_empty() || indentation(raw) > column {
                result.push(WorkflowLine {
                    number: index + 1,
                    raw,
                    code: "",
                    comment: None,
                    is_block_scalar_content: true,
                    is_in_flow: false,
                });
                continue;
            }
            block_key_column = None;
        }
        let started_in_flow: bool = flow_depth > 0;
        let lexed: Lexed = lex(raw, flow_depth);
        let (code, comment): (&str, Option<&str>) = match lexed.comment_at {
            Some(at) => (&raw[..at], Some(&raw[at + 1..])),
            None => (raw, None),
        };
        flow_depth = lexed.flow_depth;
        // A block scalar cannot start inside a flow collection.
        if flow_depth == 0 && !started_in_flow && opens_block_scalar(code) {
            block_key_column = Some(key_column(raw));
        }
        result.push(WorkflowLine {
            number: index + 1,
            raw,
            code,
            comment,
            is_block_scalar_content: false,
            is_in_flow: started_in_flow || lexed.opened_flow,
        });
    }
    result
}

/// The action reference a line carries, if any.
pub fn action_reference(line: &WorkflowLine<'_>) -> Option<ActionReference> {
    if line.is_block_scalar_content {
        return None;
    }
    let visible: String = lex(line.code, usize::from(line.is_in_flow)).visible;
    // `uses:` where a key can start: the start of the line, after the
    // line's `- ` (or `? `), or after `{` or `,` in a flow collection.
    let names_uses_key: bool = visible.match_indices("uses:").any(|(at, _)| {
        let before: &str = visible[..at].trim_end_matches(is_yaml_space);
        let lead: &str = before.trim_start_matches(is_yaml_space);
        lead.is_empty() || lead == "-" || lead == "?" || before.ends_with(['{', ','])
    });
    if !names_uses_key {
        return None;
    }
    if line.is_in_flow {
        return Some(ActionReference::Flow);
    }
    let key: &str = line.code.trim_start_matches(is_yaml_space);
    let key: &str = match key.strip_prefix('-') {
        Some(after) if after.starts_with(is_yaml_space) => after.trim_start_matches(is_yaml_space),
        _ => key,
    };
    let Some(value) = ["uses:", "\"uses\":", "'uses':"]
        .iter()
        .find_map(|spelling| key.strip_prefix(spelling))
    else {
        // It names the key in a form this reader does not parse: unreadable,
        // so it must fail rather than pass unchecked.
        return Some(ActionReference::Flow);
    };
    let value: &str = trim_yaml_space(value);
    let unquoted: &str = match value.chars().next() {
        Some(quote @ ('"' | '\'')) if value.len() >= 2 && value.ends_with(quote) => {
            &value[1..value.len() - 1]
        }
        _ => value,
    };
    Some(ActionReference::Block(unquoted.to_string()))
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
