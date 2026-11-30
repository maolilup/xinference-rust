use std::cmp::Reverse;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;
use serde::Serialize;

use super::file_identity::{file_identity, FileIdentity};
use super::{log_path, LOG_FILENAME, LOG_FILES};

const MAX_RUNTIME_LOG_BYTES: usize = 256 * 1024;

#[derive(Default, Serialize)]
pub(crate) struct RuntimeLogPage {
    text: String,
    cursor: String,
    has_more: bool,
    reset: bool,
}

#[derive(Clone, Copy)]
struct Cursor {
    file: FileIdentity,
    offset: u64,
}

impl Cursor {
    fn parse(value: &str) -> Option<Self> {
        let mut parts = value.split(':');
        let device = parts.next()?.parse().ok()?;
        let inode = parts.next()?.parse().ok()?;
        let offset = parts.next()?.parse().ok()?;
        if parts.next().is_some() {
            return None;
        }
        Some(Self {
            file: FileIdentity { device, inode },
            offset,
        })
    }

    fn encode(self) -> String {
        format!("{}:{}:{}", self.file.device, self.file.inode, self.offset)
    }
}

pub(crate) fn read_runtime_log(directory: &Path, cursor: &str) -> io::Result<RuntimeLogPage> {
    let _files = LOG_FILES.lock().unwrap_or_else(|error| error.into_inner());
    let active = match File::open(log_path(directory)) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(RuntimeLogPage::default())
        }
        Err(error) => return Err(error),
    };
    let active_id = file_identity(&active)?;
    let position = Cursor::parse(cursor);
    if let Some(position) = position.filter(|position| position.file != active_id) {
        let archives = archives_in_rotation_order(directory)?;
        if let Some((index, archived)) = archives
            .iter()
            .enumerate()
            .find(|(_, archive)| archive.0 == position.file)
        {
            let next_id = archives.get(index + 1).map_or(active_id, |next| next.0);
            let file = match File::open(&archived.1) {
                Ok(file) => file,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    return read_chunk(active, active_id, None, true, None);
                }
                Err(error) => return Err(error),
            };
            // A file rotated by an external writer may have moved since discovery.
            if file_identity(&file)? == position.file {
                return read_chunk(
                    file,
                    position.file,
                    Some(position.offset),
                    true,
                    Some(next_id),
                );
            }
        }
    }
    let offset = position
        .filter(|position| position.file == active_id)
        .map(|position| position.offset);
    read_chunk(active, active_id, offset, !cursor.is_empty(), None)
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum ArchiveKey {
    Number(Reverse<u64>),
    Date(String, bool, u64),
}

fn archives_in_rotation_order(directory: &Path) -> io::Result<Vec<(FileIdentity, PathBuf)>> {
    static DATE_SUFFIX: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^([0-9]{4}-[0-9]{2}-[0-9]{2})(?:\.([0-9]+))?$").unwrap());
    let mut archives = Vec::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(suffix) = name
            .to_str()
            .and_then(|name| name.strip_prefix(LOG_FILENAME))
            .and_then(|tail| tail.strip_prefix('.'))
        else {
            continue;
        };
        let key = if let Ok(sequence) = suffix.parse::<u64>() {
            ArchiveKey::Number(Reverse(sequence))
        } else if let Some(parts) = DATE_SUFFIX.captures(suffix) {
            let sequence = parts.get(2).and_then(|value| value.as_str().parse().ok());
            ArchiveKey::Date(
                parts[1].to_owned(),
                sequence.is_none(),
                sequence.unwrap_or_default(),
            )
        } else {
            continue;
        };
        if !entry.file_type()?.is_file() {
            continue;
        }
        let path = entry.path();
        if let Ok(id) = File::open(&path).and_then(|file| file_identity(&file)) {
            archives.push((key, id, path));
        }
    }
    archives.sort_unstable_by(|left, right| left.0.cmp(&right.0));
    Ok(archives
        .into_iter()
        .map(|(_, id, path)| (id, path))
        .collect())
}

fn read_chunk(
    mut file: File,
    id: FileIdentity,
    offset: Option<u64>,
    has_cursor: bool,
    next_archive: Option<FileIdentity>,
) -> io::Result<RuntimeLogPage> {
    let size = file.metadata()?.len();
    let valid_offset = offset.filter(|&offset| offset <= size);
    let start = valid_offset.unwrap_or_else(|| size.saturating_sub(MAX_RUNTIME_LOG_BYTES as u64));
    let aligned = if start == 0 {
        true
    } else {
        let mut previous = [0];
        file.seek(SeekFrom::Start(start - 1))?;
        file.read_exact(&mut previous)?;
        previous[0] == b'\n'
    };
    file.seek(SeekFrom::Start(start))?;
    let mut data = Vec::new();
    file.take(MAX_RUNTIME_LOG_BYTES as u64)
        .read_to_end(&mut data)?;
    let line_start = if aligned {
        0
    } else {
        data.iter()
            .position(|&byte| byte == b'\n')
            .map_or(data.len(), |index| index + 1)
    };
    let line_end = data[line_start..]
        .iter()
        .rposition(|&byte| byte == b'\n')
        .map_or(line_start, |index| line_start + index + 1);
    // Never expose partial lines. This also protects old logs from deliberately
    // placing the byte cursor after the identifying prefix of a setup token.
    let text = String::from_utf8_lossy(&data[line_start..line_end])
        .split_inclusive('\n')
        .filter(|line| {
            !line.contains("Initial setup required. Use setup_token=")
                && !line.contains("Setup token:")
        })
        .collect();
    let consumed = if data.len() == MAX_RUNTIME_LOG_BYTES && line_end == line_start {
        data.len()
    } else {
        line_end
    };
    let offset = start + consumed as u64;
    let has_more = offset < size && data.len() == MAX_RUNTIME_LOG_BYTES;
    let (cursor, has_more) = match next_archive {
        Some(next) if !has_more => (
            Cursor {
                file: next,
                offset: 0,
            },
            true,
        ),
        _ => (Cursor { file: id, offset }, has_more),
    };
    Ok(RuntimeLogPage {
        text,
        cursor: cursor.encode(),
        has_more,
        reset: has_cursor && valid_offset.is_none(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_omits_credentials_even_when_a_cursor_points_inside_their_line() {
        let directory = tempfile::tempdir().unwrap();
        let text = concat!(
            "service ready\n",
            "Initial setup required. Use setup_token=fixture-rust at POST /v1/admin/setup\n",
            "Initial administrator setup reopened. Setup token: fixture-python\n",
            "  Setup token: fixture-initial-upstream\n",
            "listener started\n",
        );
        fs::write(log_path(directory.path()), text).unwrap();
        let first = read_runtime_log(directory.path(), "").unwrap();
        assert_eq!(first.text, "service ready\nlistener started\n");
        let mut cursor = Cursor::parse(&first.cursor).unwrap();
        for offset in 0..text.len() {
            cursor.offset = offset as u64;
            let page = read_runtime_log(directory.path(), &cursor.encode()).unwrap();
            assert!(!page.text.contains("fixture"), "cursor {offset}");
            assert_eq!(page.cursor, first.cursor);
        }
    }
}
