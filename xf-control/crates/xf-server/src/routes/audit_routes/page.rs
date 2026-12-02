use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use serde_json::Value;

pub(super) struct AuditPage {
    from: i64,
    end: i64,
    retained_limit: usize,
    total: usize,
    entries: BinaryHeap<Reverse<RankedEntry>>,
}

impl AuditPage {
    pub(super) fn new(from: i64, size: i64) -> Self {
        let end = from.saturating_add(size);
        let retained_limit = if (from < 0) != (end < 0) {
            // A mixed-sign slice needs the final count to resolve the negative index.
            usize::MAX
        } else if end <= from {
            0
        } else {
            usize::try_from(end).unwrap_or(usize::MAX)
        };
        Self {
            from,
            end,
            retained_limit,
            total: 0,
            entries: BinaryHeap::new(),
        }
    }

    pub(super) fn push(&mut self, event: Value) {
        let entry = RankedEntry {
            ordinal: self.total,
            event,
        };
        self.total += 1;
        if self.entries.len() < self.retained_limit {
            self.entries.push(Reverse(entry));
        } else if let Some(mut lowest) = self.entries.peek_mut() {
            if entry > lowest.0 {
                *lowest = Reverse(entry);
            }
        }
    }

    pub(super) fn finish(self) -> (Vec<Value>, usize) {
        let from = slice_index(self.from, self.total);
        let end = slice_index(self.end, self.total).max(from);
        let entries = self
            .entries
            .into_sorted_vec()
            .into_iter()
            .skip(from)
            .take(end - from)
            .map(|Reverse(entry)| entry.event)
            .collect();
        (entries, self.total)
    }
}

struct RankedEntry {
    ordinal: usize,
    event: Value,
}

impl Ord for RankedEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // The upstream local query sorts the timestamp text and keeps input order on ties.
        self.event["@timestamp"]
            .as_str()
            .cmp(&other.event["@timestamp"].as_str())
            .then_with(|| other.ordinal.cmp(&self.ordinal))
    }
}

impl PartialOrd for RankedEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for RankedEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for RankedEntry {}

fn slice_index(index: i64, len: usize) -> usize {
    if index < 0 {
        len.saturating_sub(usize::try_from(index.unsigned_abs()).unwrap_or(usize::MAX))
    } else {
        len.min(usize::try_from(index).unwrap_or(usize::MAX))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn audit_page_counts_all_matches_and_retains_only_the_requested_prefix() {
        let mut page = AuditPage::new(3, 2);
        for number in 0..5_000 {
            page.push(json!({"@timestamp": format!("{number:04}"), "number": number}));
        }
        assert_eq!(page.entries.len(), 5);
        let (entries, total) = page.finish();
        assert_eq!(total, 5_000);
        assert_eq!(entries[0]["number"], 4_996);
        assert_eq!(entries[1]["number"], 4_995);
    }
}
