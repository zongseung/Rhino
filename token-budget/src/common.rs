pub fn budget(tool: &str) -> Option<usize> {
    match tool {
        "read" | "bash" | "shell" => Some(2048),
        "glob" | "grep" => Some(1024),
        _ => None,
    }
}

// OpenCode v2 labels each returned file line, so a later page can start at
// the first omitted line, even if this result itself starts past line one.
pub fn preview(tool: &str, text: &str, end: usize) -> String {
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
