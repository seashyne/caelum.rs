//! Prompt-lookup (n-gram) draft generator for speculative decoding.
//!
//! Drafts are copied verbatim from the most recent earlier occurrence of the last
//! `n` history tokens. No extra model or draft head is required.

#[derive(Debug, Clone)]
pub struct PromptLookup {
    pub n: usize,
    pub max_draft: usize,
}

impl Default for PromptLookup {
    fn default() -> Self {
        Self { n: 3, max_draft: 6 }
    }
}

impl PromptLookup {
    /// Returns up to `max_draft` tokens following the newest non-overlapping
    /// occurrence of the last `n` history tokens.
    pub fn draft(&self, history: &[u32]) -> Vec<u32> {
        if self.n == 0 || self.max_draft == 0 || history.len() < 2 * self.n {
            return Vec::new();
        }
        let tail_start = history.len() - self.n;
        let key = &history[tail_start..];

        let mut found: Option<usize> = None;
        // Newest occurrence first; `start + n <= tail_start` avoids overlapping the tail.
        for start in (0..=tail_start - self.n).rev() {
            if &history[start..start + self.n] == key {
                found = Some(start);
                break;
            }
        }

        let Some(start) = found else {
            return Vec::new();
        };
        let draft_start = start + self.n;
        // Never draft tokens that belong to the lookup key itself (no overlap with the tail).
        let draft_end = (draft_start + self.max_draft).min(tail_start);
        if draft_end <= draft_start {
            return Vec::new();
        }
        history[draft_start..draft_end].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_draft_from_earlier_occurrence() {
        let lookup = PromptLookup { n: 3, max_draft: 4 };
        let history = [1, 2, 3, 4, 5, 1, 2, 3];
        assert_eq!(lookup.draft(&history), vec![4, 5]);
    }

    #[test]
    fn test_draft_no_match() {
        let lookup = PromptLookup { n: 3, max_draft: 4 };
        let history = [1, 2, 3, 4, 5, 6];
        assert!(lookup.draft(&history).is_empty());
    }

    #[test]
    fn test_draft_respects_max_and_no_overlap() {
        let lookup = PromptLookup { n: 2, max_draft: 2 };
        let history = [7, 8, 9, 7, 8];
        assert_eq!(lookup.draft(&history), vec![9]);
        assert!(lookup.draft(&[7, 8]).is_empty());
    }
}
