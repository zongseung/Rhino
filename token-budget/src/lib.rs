//! Per-result budgets for an OpenAI-compatible chat stream. Count content, including
//! the continuation marker, with the serving model's existing Rust tokenizer.
use pyo3::prelude::*;
use pyo3::types::PyDict;
#[allow(dead_code)]
#[path = "../vendor/codex/truncate.rs"]
mod codex_truncate;
mod search;

mod common;
use common::{budget, preview};

fn byte_index(text: &str, char_index: usize) -> usize {
    text.char_indices()
        .nth(char_index)
        .map_or(text.len(), |(i, _)| i)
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
