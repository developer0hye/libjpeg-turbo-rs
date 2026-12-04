//! Line-level reading of GitHub Actions workflow files, shared by the gates
//! that look at action references (`workflow_action_pins.rs`) and at
//! version numbers (`oracle_version_pins.rs`), so both agree on what a
//! comment is and which lines are action references.
//!
//! This is not a YAML parser, and it does not pretend to be one: it reads
//! the block style these workflows are written in. A spelling it cannot read
//! with certainty — a flow-style step (`- { uses: … }`) — is reported as
//! such, and the pin gate fails on it rather than skipping it.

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
}

/// What a line says about an action reference.
#[derive(Debug, PartialEq, Eq)]
pub enum ActionReference {
    /// A block-style `uses:` key, with its value unquoted.
    Block(String),
    /// A `uses:` key inside a flow mapping, which this reader does not parse.
    Flow,
}

/// Splits a line at its YAML comment: a `#` outside quotes, at the start of
/// the line or after whitespace.
pub fn split_comment(line: &str) -> (&str, Option<&str>) {
    let mut quote: Option<char> = None;
    let mut previous: Option<char> = None;
    let mut escaped: bool = false;
    for (index, character) in line.char_indices() {
        match quote {
            Some('"') if escaped => escaped = false,
            Some('"') if character == '\\' => escaped = true,
            Some(open) if character == open => quote = None,
            Some(_) => {}
            None if character == '"' || character == '\'' => quote = Some(character),
            None if character == '#' && previous.is_none_or(char::is_whitespace) => {
                return (&line[..index], Some(&line[index + 1..]));
            }
            None => {}
        }
        previous = Some(character);
    }
    (line, None)
}

fn indentation(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

/// The column of a line's mapping key: after a leading `- `, if any.
fn key_column(line: &str) -> usize {
    let indent: usize = indentation(line);
    if line[indent..].starts_with("- ") {
        indent + 2
    } else {
        indent
    }
}

/// Does this code end a key with a block scalar indicator (`|`, `>-`, `|+2` …)?
fn opens_block_scalar(code: &str) -> bool {
    let Some((_, value)) = code.trim_end().rsplit_once(':') else {
        return false;
    };
    let value: &str = value.trim();
    let mut characters = value.chars();
    matches!(characters.next(), Some('|' | '>'))
        && characters.all(|c| c == '-' || c == '+' || c.is_ascii_digit())
}

/// Every line of a workflow, with comments split off and block scalar
/// contents marked.
pub fn lines(text: &str) -> Vec<WorkflowLine<'_>> {
    let mut result: Vec<WorkflowLine<'_>> = Vec::new();
    let mut block_key_column: Option<usize> = None;
    for (index, raw) in text.lines().enumerate() {
        if let Some(column) = block_key_column {
            if raw.trim().is_empty() || indentation(raw) > column {
                result.push(WorkflowLine {
                    number: index + 1,
                    raw,
                    code: "",
                    comment: None,
                    is_block_scalar_content: true,
                });
                continue;
            }
            block_key_column = None;
        }
        let (code, comment) = split_comment(raw);
        if opens_block_scalar(code) {
            block_key_column = Some(key_column(raw));
        }
        result.push(WorkflowLine {
            number: index + 1,
            raw,
            code,
            comment,
            is_block_scalar_content: false,
        });
    }
    result
}

/// Removes the contents of quoted scalars, so a key search cannot match text
/// inside a string such as `name: "Compiler uses: clang"`.
fn without_quoted_text(code: &str) -> String {
    let mut kept: String = String::with_capacity(code.len());
    let mut quote: Option<char> = None;
    let mut escaped: bool = false;
    for character in code.chars() {
        match quote {
            Some('"') if escaped => escaped = false,
            Some('"') if character == '\\' => escaped = true,
            Some(open) if character == open => {
                quote = None;
                kept.push(character);
            }
            Some(_) => {}
            None => {
                if character == '"' || character == '\'' {
                    quote = Some(character);
                }
                kept.push(character);
            }
        }
    }
    kept
}

/// The action reference a line carries, if any.
pub fn action_reference(line: &WorkflowLine<'_>) -> Option<ActionReference> {
    if line.is_block_scalar_content {
        return None;
    }
    let key: &str = line.code.trim_start();
    let key: &str = key.strip_prefix("- ").unwrap_or(key).trim_start();
    if let Some(value) = key.strip_prefix("uses:") {
        let value: &str = value.trim();
        let unquoted: &str = match value.chars().next() {
            Some(quote @ ('"' | '\'')) if value.len() >= 2 && value.ends_with(quote) => {
                &value[1..value.len() - 1]
            }
            _ => value,
        };
        return Some(ActionReference::Block(unquoted.to_string()));
    }
    let visible: String = without_quoted_text(line.code);
    let is_flow_key: bool = visible.contains('{')
        && visible
            .match_indices("uses:")
            .any(|(at, _)| visible[..at].trim_end().ends_with(['{', ',']));
    is_flow_key.then_some(ActionReference::Flow)
}

/// The text of a line that names versions other than an action's own: an
/// action reference line loses its reference and the release token that
/// opens its comment, and keeps any prose after that.
pub fn text_outside_action_release<'a>(line: &WorkflowLine<'a>) -> &'a str {
    match action_reference(line) {
        Some(ActionReference::Block(_)) => {
            let annotation: &str = line.comment.unwrap_or("").trim_start();
            match annotation.split_once(char::is_whitespace) {
                Some((_, prose)) => prose,
                None => "",
            }
        }
        _ => line.raw,
    }
}
