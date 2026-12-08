pub mod specifier;

pub use specifier::{suggest_corrected_specifier, validate_ref, VersionSpecifier};

use std::path::PathBuf;

use crate::config::Config;
use crate::errors::VvmError;

/// Look up an installed directory or alias before interpreting the input as a
/// release, branch, commit, or PR specifier. Return the resolved directory's
/// name (never the alias name) together with its path.
pub fn installed_version(config: &Config, input: &str) -> Result<(String, PathBuf), VvmError> {
    let lookup = |name: &str| -> Result<Option<(String, PathBuf)>, VvmError> {
        let direct = config.versions_dir().join(name);
        let dir = if direct.is_dir() {
            Some(direct)
        } else {
            let alias = config.aliases_dir().join(name);
            if alias.is_symlink() && alias.is_dir() {
                let target = std::fs::read_link(alias)?;
                Some(config.aliases_dir().join(target))
            } else {
                None
            }
        };
        Ok(dir.map(|dir| {
            let name = dir.file_name().unwrap_or_default().to_string_lossy().into();
            (name, dir)
        }))
    };

    if let Some(installed) = lookup(input)? {
        return Ok(installed);
    }
    let specifier = VersionSpecifier::parse(input)?;
    if let Some(installed) = lookup(&specifier.dir_name())? {
        return Ok(installed);
    }

    // The parser accepts arbitrary release names for compatibility. Only use
    // a numeric release prefix for install hints, so a missing alias such as
    // `dev` does not suggest installing a release named `dev`. This is hint
    // eligibility, not a change to the accepted version-specifier grammar.
    let suggest_install = match specifier {
        VersionSpecifier::Release(version) => {
            version.split_once('.').is_some_and(|(major, rest)| {
                !major.is_empty()
                    && major.chars().all(|c| c.is_ascii_digit())
                    && rest.starts_with(|c: char| c.is_ascii_digit())
            })
        }
        _ => true,
    };
    let alias = config.aliases_dir().join(input);
    let mut message = format!("'{}' is not installed", input);
    // A dangling alias still names an alias, even if it looks like a version.
    if suggest_install && !alias.is_symlink() && !alias.exists() {
        message.push_str(&format!(". Run: vvm install {}", input));
    }
    Err(VvmError::VersionNotFound(message))
}
