//! Per-result budgets for an OpenAI-compatible chat stream. Count content, including
//! the continuation marker, with the serving model's existing Rust tokenizer.
use pyo3::prelude::*;
use pyo3::types::PyDict;
#[allow(dead_code)]
#[path = "../vendor/codex/truncate.rs"]
mod codex_truncate;
mod search;

fn budget(tool: &str) -> Option<usize> {
    match tool {
        "read" | "bash" | "shell" => Some(2048),
        "glob" | "grep" => Some(1024),
        _ => None,
    }
}

fn byte_index(text: &str, char_index: usize) -> usize {
    text.char_indices()
        .nth(char_index)
        .map_or(text.len(), |(i, _)| i)
}

// OpenCode v2 labels each returned file line, so a later page can start at
// the first omitted line, even if this result itself starts past line one.
fn preview(tool: &str, text: &str, end: usize) -> String {
    let head = &text[..end];
    if tool == "read" {
        if let Some((header, body)) = head.split_once('\n') {
            if let (Some((file, range)), Some((lines, _))) =
                (header.rsplit_once(", lines "), body.rsplit_once('\n'))
            {
                if let (Some((first, _)), Some((last, _))) = (
                    range.split_once('-'),
                    lines.lines().last().and_then(|line| line.split_once(": ")),
                ) {
                    if let (Ok(a), Ok(b)) = (first.parse::<usize>(), last.parse::<usize>()) {
                        if a > 0 && b >= a && b < usize::MAX && b - a + 1 == lines.lines().count() {
                            return format!("{file}, lines {a}-{b}\n{lines}\n[Partial read. Continue with offset: {} if needed.]", b + 1);
                        }
                    }
                }
            }
        }
        return format!("{head}\n[Partial read. Narrow the range or search for the needed text.]");
    }
    format!(
        "{}\n[Partial results. Narrow the search if needed.]",
        head.rsplit_once('\n')
            .map_or(head, |(s, _)| if s.is_empty() { head } else { s })
    )
}

#[pyfunction(signature = (tool, text, tokenizer, query=""))]
fn limit(
    tool: &str,
    text: &str,
    tokenizer: &Bound<'_, PyAny>,
    query: &str,
) -> PyResult<Option<(String, usize, usize)>> {
    let Some(max) = budget(tool) else {
        return Ok(None);
    };
    if text.is_empty() {
        return Ok(None);
    }
    let kwargs = PyDict::new(tokenizer.py());
    kwargs.set_item("add_special_tokens", false)?;
    let encode = |s: &str| tokenizer.call_method("encode", (s,), Some(&kwargs));
    let tokens = encode(text)?;
    let n = tokens.len()?;
    if n <= max {
        return Ok(None);
    }
    if tool == "read" && !query.is_empty() {
        if let Some(page) = search::Page::parse(text) {
            if let Some((selected, used)) = page.select(query, |s| encode(s)?.len())? {
                return Ok(Some((selected, n, used)));
            }
        }
    }
    let boundary = |i: usize| -> PyResult<usize> {
        let span: (usize, usize) = tokens.call_method1("token_to_chars", (i,))?.extract()?;
        Ok(byte_index(text, span.0))
    };
    if matches!(tool, "shell" | "bash") {
        // Codex's UTF-8-safe head/tail cut, with an exact model-token check.
        let marker = "\n[Middle of command output omitted.]\n";
        let mut bytes = (text.len() * (max - 16) / n).max(marker.len());
        loop {
            let part = codex_truncate::truncate_middle_with_marker(text, bytes, marker);
            let used = encode(&part)?.len()?;
            if used <= max {
                return Ok(Some((part, n, used)));
            }
            if bytes <= marker.len() {
                return Err(pyo3::exceptions::PyValueError::new_err("marker too long"));
            }
            bytes = (bytes * (max - 16) / used).max(marker.len());
        }
    }
    let mut keep = max - 20;
    loop {
        let part = preview(tool, text, boundary(keep)?);
        let used = encode(&part)?.len()?;
        if used <= max {
            return Ok(Some((part, n, used)));
        }
        if keep == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Cannot fit tool preview",
            ));
        }
        keep = keep.saturating_sub((used - max).max(8));
    }
}

/// The fork only returns line indices. Reconstruct every excerpt from the
/// original read, rejecting invalid spans and enforcing the actual model cost.
#[pyfunction]
fn from_candidates(
    text: &str,
    tokenizer: &Bound<'_, PyAny>,
    overview: bool,
    candidates: Vec<Vec<usize>>,
) -> PyResult<Option<(String, usize, usize)>> {
    let Some(page) = search::Page::parse(text) else {
        return Ok(None);
    };
    let kwargs = PyDict::new(tokenizer.py());
    kwargs.set_item("add_special_tokens", false)?;
    let count = |s: &str| tokenizer.call_method("encode", (s,), Some(&kwargs))?.len();
    let n = count(text)?;
    if n <= 2048 {
        return Ok(None);
    }
    for ids in candidates {
        let Some(part) = page.from_rows(ids) else {
            continue;
        };
        let used = count(&part)?;
        if used <= if overview { 1280 } else { search::TARGET } {
            return Ok(Some((part, n, used)));
        }
    }
    Ok(None)
}

#[pymodule]
fn exo_tool_budget(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(limit, m)?)?;
    m.add_function(wrap_pyfunction!(from_candidates, m)?)?;
    Ok(())
}
