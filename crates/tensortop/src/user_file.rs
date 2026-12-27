//! Files that tensortop creates for the user who ran `sudo`.

use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, fchown};
use std::path::{Path, PathBuf};

use anyhow::anyhow;

use crate::message;

/// Returns the user ID and group ID of the user who ran `sudo`, or `None` without `sudo`.
pub fn sudo_user() -> Option<(u32, u32)> {
    let id = |name: &str| std::env::var(name).ok()?.parse::<u32>().ok();
    id("SUDO_UID").zip(id("SUDO_GID"))
}

/// Deletes a new file on drop, unless it was kept. Otherwise the user could not reuse the name
/// after an error, because existing files are not overwritten.
pub struct DeleteOnDrop(Option<PathBuf>);

impl DeleteOnDrop {
    pub fn keep(&mut self) {
        self.0 = None;
    }
}

impl Drop for DeleteOnDrop {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

/// Creates the file with mode 0600 and gives it to the user who ran `sudo`. Fails if the file
/// exists.
pub fn create(path: &Path) -> anyhow::Result<(File, DeleteOnDrop)> {
    let name = message::file_name(path);
    let cannot = |error: io::Error| {
        let reason = match error.kind() {
            ErrorKind::AlreadyExists => "the file already exists".to_owned(),
            ErrorKind::NotFound => "no such directory".to_owned(),
            ErrorKind::PermissionDenied => "permission denied".to_owned(),
            _ => message::system_error(&error),
        };
        anyhow!("Cannot write {name}: {reason}")
    };
    let mut new = OpenOptions::new();
    let new = new.write(true).create_new(true).mode(0o600);
    let file = new.open(path).map_err(cannot)?;
    // From here on, the file is deleted if something fails.
    let delete = DeleteOnDrop(Some(path.to_owned()));
    // Some file systems don't store owners and permissions. Continue anyway, but tell the user.
    if let Some((user, group)) = sudo_user()
        && let Err(error) = fchown(&file, Some(user), Some(group))
    {
        let reason = message::system_error(&error);
        message::print_message(&format!("Cannot change the owner of {name}: {reason}."));
    }
    if file.metadata().is_ok_and(|file| file.mode() & 0o077 != 0) {
        message::print_message(&format!(
            "Other users can read {name}, because the file system does not support permissions."
        ));
    }
    Ok((file, delete))
}

#[cfg(test)]
mod tests {
    use std::{env, process};

    use super::*;

    #[test]
    fn create_errors_state_the_reason() {
        let dir = env::temp_dir().join(format!("tensortop-reasons-{}", process::id()));
        fs::create_dir(&dir).unwrap();
        let taken = dir.join("taken");
        fs::write(&taken, "an older recording").unwrap();
        for (path, reason) in [
            (taken.clone(), "the file already exists"),
            (dir.join("none/a"), "no such directory"),
            (taken.join("a"), "Not a directory"),
        ] {
            let error = create(&path).err().unwrap().to_string();
            assert_eq!(error, format!("Cannot write {}: {reason}", path.display()));
        }
        assert_eq!(fs::read(&taken).unwrap(), b"an older recording");
        fs::remove_dir_all(&dir).unwrap();
    }
}
