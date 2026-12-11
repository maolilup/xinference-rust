#[derive(Debug, PartialEq)]
pub(super) struct HubFailure {
    pub(super) provider: &'static str,
    pub(super) repository: String,
    pub(super) revision: String,
    pub(super) status: u16,
}

impl HubFailure {
    pub(super) fn parse(fields: &str) -> Option<Self> {
        let mut fields = fields.split_ascii_whitespace();
        let provider = match fields.next()? {
            "huggingface" => "huggingface",
            "modelscope" => "modelscope",
            _ => return None,
        };
        let repository = fields.next()?;
        let (owner, repo) = repository.split_once('/')?;
        if ![owner, repo]
            .into_iter()
            .all(|value| identifier(value, 48, false))
        {
            return None;
        }
        let revision = fields.next()?;
        if revision != "-" && !identifier(revision, 80, true) {
            return None;
        }
        let status = fields.next()?.parse().ok()?;
        if !(400..=599).contains(&status) || fields.next().is_some() {
            return None;
        }
        Some(Self {
            provider,
            repository: repository.into(),
            revision: revision.into(),
            status,
        })
    }
}

fn identifier(value: &str, max_len: usize, allow_slash: bool) -> bool {
    value.len() <= max_len
        && value
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        && value
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c) || (allow_slash && c == b'/'))
}
