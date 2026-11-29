pub mod specifier;

pub use specifier::{suggest_corrected_specifier, validate_ref, VersionSpecifier};

use std::path::PathBuf;

use crate::config::Config;
use crate::errors::VvmError;

/// Look up an installed directory or alias before interpreting the input as a
/// release, branch, commit, or PR specifier.
pub fn installed_version(config: &Config, input: &str) -> Result<(String, PathBuf), VvmError> {
    let lookup = |name: &str| -> Result<Option<PathBuf>, VvmError> {
        let direct = config.versions_dir().join(name);
        if direct.exists() {
            return Ok(Some(direct));
        }
        let alias = config.aliases_dir().join(name);
        if alias.exists() {
            let target = std::fs::read_link(alias)?;
            return Ok(Some(config.aliases_dir().join(target)));
        }
        Ok(None)
    };

    if let Some(dir) = lookup(input)? {
        return Ok((input.to_owned(), dir));
    }
    let name = VersionSpecifier::parse(input)?.dir_name();
    if let Some(dir) = lookup(&name)? {
        return Ok((name, dir));
    }
    Err(VvmError::VersionNotFound(format!(
        "'{}' is not installed. Run: vvm install {}",
        name, input
    )))
}
