//! Query-local BM25 over complete, numbered lines. Never open a client path.
use std::collections::{BTreeMap, BTreeSet};

pub const TARGET: usize = 896;

fn terms(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split(|c: char| !c.is_alphanumeric()).flat_map(|word| {
        let mut terms = Vec::new();
        if word.len() > 160 || word.len() < 2 {
            return terms;
        }
        let word = word.to_lowercase();
        if matches!(
            word.as_str(),
            "the"
                | "and"
                | "in"
                | "of"
                | "is"
                | "for"
                | "can"
                | "you"
                | "with"
                | "please"
                | "my"
                | "how"
                | "to"
                | "this"
                | "an"
                | "what"
                | "about"
                | "explain"
                | "does"
                | "are"
                | "me"
                | "해줘"
                | "주세요"
                | "설명해줘"
        ) {
            return terms;
        }
        // Hangul bigrams match compound nouns and different particles.
        if word.chars().count() > 2 && word.chars().all(|c| ('가'..='힣').contains(&c)) {
            terms.extend(
                word.chars()
                    .collect::<Vec<_>>()
                    .windows(2)
                    .map(|w| w.iter().collect::<String>()),
            );
        }
        terms.push(word);
        terms
    })
}

struct Chunk {
    start: usize,
    end: usize,
    len: usize,
    counts: BTreeMap<String, usize>,
    heading: bool,
}

pub struct Page<'a> {
    path: &'a str,
    lines: Vec<&'a str>,
    chunks: Vec<Chunk>,
}

impl<'a> Page<'a> {
    pub fn parse(text: &'a str) -> Option<Self> {
        let (header, body) = text.split_once('\n')?;
        let (path, range) = header.rsplit_once(", lines ")?;
        if !path.starts_with("Read file ") || path.len() > 1024 {
            return None;
        }
        let (first, last) = range.split_once('-')?;
        let n = last.parse::<usize>().ok()?;
        if first != "1" || !(2..=2000).contains(&n) {
            return None;
        }
        let mut iter = body.lines();
        let mut lines = Vec::new();
        let mut chunks = Vec::new();
        let mut words = Vec::new();
        let mut start = 0;
        let mut chars = 0;
        let mut heading = false;
        let mut fence = false;
        for i in 0..n {
            let line = iter.next()?;
            let (number, content) = line.split_once(": ")?;
            if number.parse::<usize>().ok()? != i + 1 {
                return None;
            }
            let stripped = content.trim_start();
            let is_title = !fence
                && stripped.starts_with('#')
                && stripped.trim_start_matches('#').starts_with(' ');
            if stripped.starts_with("~~~") || stripped.starts_with("\x60\x60\x60") {
                fence = !fence
            }
            let length = content.chars().count();
            if i > start && (is_title || chars + length > 420 || i - start >= 10) {
                chunks.push(chunk(start, i, &mut words, heading));
                start = i;
                chars = 0;
                heading = false;
            }
            lines.push(line);
            chars += length;
            heading |= is_title;
            words.extend(terms(content));
        }
        if iter.any(|s| !s.is_empty() && !s.starts_with("[Output truncated.")) {
            return None;
        }
        chunks.push(chunk(start, n, &mut words, heading));
        Some(Self {
            path,
            lines,
            chunks,
        })
    }

    fn ranked(&self, query: &str) -> Vec<usize> {
        let keys: BTreeSet<String> = terms(query).take(64).collect();
        if keys.is_empty() {
            return vec![];
        }
        let n = self.chunks.len() as f64;
        let avg = self.chunks.iter().map(|c| c.len).sum::<usize>() as f64 / n;
        let mut scores = vec![0.0; self.chunks.len()];
        for key in keys {
            let df = self
                .chunks
                .iter()
                .filter(|c| c.counts.contains_key(&key))
                .count() as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for (i, c) in self.chunks.iter().enumerate() {
                if let Some(&tf) = c.counts.get(&key) {
                    let tf = tf as f64;
                    // A top-level title is much more specific than an incidental
                    // mention in a path, example, badge or citation.
                    let title = self.lines[c.start]
                        .split_once(": ")
                        .map_or("", |(_, t)| t.trim_start());
                    let in_title = c.heading && terms(title).any(|t| t == key);
                    let boost = if in_title && title.starts_with("# ") {
                        5.0
                    } else if in_title {
                        1.0
                    } else {
                        0.0
                    };
                    let weight = if matches!(key.as_str(), "project" | "file" | "프로젝트" | "파일")
                    {
                        0.25
                    } else {
                        1.0
                    };
                    scores[i] += weight
                        * idf
                        * (boost
                            + tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * c.len as f64 / avg.max(1.0))));
                }
            }
        }
        // Retain neighboring context without transitive score propagation.
        for (i, s) in scores.iter_mut().enumerate() {
            if self.chunks[i].heading {
                *s *= 1.6
            }
            if i == 0 {
                *s *= 1.6
            }
        }
        for (i, s) in scores.clone().into_iter().enumerate() {
            if i > 0 {
                scores[i - 1] = scores[i - 1].max(s * 0.20)
            }
            if i + 1 < scores.len() {
                scores[i + 1] =
                    scores[i + 1].max(s * if self.chunks[i].heading { 0.70 } else { 0.25 });
            }
            if i == 0 && self.chunks[i].heading && scores.len() > 2 {
                scores[2] = scores[2].max(s * 0.38);
            }
        }
        let best = scores.iter().copied().fold(0.0, f64::max);
        let mut order: Vec<usize> = (0..scores.len())
            .filter(|&i| scores[i] > 0.0 && scores[i] >= best * 0.08)
            .collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        order.truncate(12);
        order
    }

    // For topic-level requests, include a short map of the document.
    // Preserve original numbers, order and complete lines throughout.
    fn render(&self, ids: &BTreeSet<usize>, outline: bool) -> String {
        let mut rows = BTreeSet::new();
        for &id in ids {
            let c = &self.chunks[id];
            rows.extend(c.start..c.end);
        }
        if outline {
            rows.extend(
                self.chunks
                    .iter()
                    .filter(|c| c.heading)
                    .map(|c| c.start)
                    .filter(|&i| {
                        let line = self.lines[i];
                        line.len() <= 200
                            && line
                                .split_once(": ")
                                .is_some_and(|(_, s)| s.starts_with("## ") || s.starts_with("# "))
                    })
                    .take(12),
            );
        }
        self.render_rows(rows)
    }

    pub fn from_rows(&self, ids: Vec<usize>) -> Option<String> {
        if ids.is_empty()
            || ids.iter().any(|&i| i >= self.lines.len())
            || ids.windows(2).any(|w| w[1] <= w[0])
        {
            return None;
        }
        Some(self.render_rows(ids.into_iter().collect()))
    }

    fn render_rows(&self, rows: BTreeSet<usize>) -> String {
        let mut s = format!(
            "{} [Selected lines only, original line numbers.]",
            self.path
        );
        for row in rows {
            s.push('\n');
            s.push_str(self.lines[row]);
        }
        s.push_str("\n[End of search excerpts. For overview questions, answer briefly from the evidence above. Respect requested length, avoid unsupported interpretations, and read further only if essential information is missing.]");
        s
    }

    pub fn select<E>(
        &self,
        query: &str,
        mut count: impl FnMut(&str) -> Result<usize, E>,
    ) -> Result<Option<(String, usize)>, E> {
        let mut ids = BTreeSet::new();
        let mut best = None;
        let ranked = self.ranked(query);
        let mut outline = ranked.first() == Some(&0) && self.chunks[0].heading;
        let target = if outline { 1280 } else { TARGET };
        for i in ranked {
            ids.insert(i);
            let mut s = self.render(&ids, outline);
            if ids.len() == 1 && outline && count(&s)? > target / 2 {
                outline = false;
                s = self.render(&ids, false);
            }
            let used = count(&s)?;
            if used > target {
                ids.remove(&i);
                // Fall back if even the highest-scoring passage cannot fit.
                if ids.is_empty() {
                    return Ok(None);
                }
                continue;
            }
            best = Some((s, used));
            if ids.len() == 6 || target - used < 32 {
                break;
            }
        }
        Ok(best)
    }
}

fn chunk(start: usize, end: usize, words: &mut Vec<String>, heading: bool) -> Chunk {
    let len = words.len();
    let mut counts = BTreeMap::new();
    for term in words.drain(..) {
        *counts.entry(term).or_insert(0) += 1
    }
    Chunk {
        start,
        end,
        len,
        counts,
        heading,
    }
}
