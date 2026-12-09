pub mod alias;
pub mod current;
pub mod env;
pub mod info;
pub mod init;
pub mod install;
pub mod install_extra;
pub mod ls;
pub mod ls_remote;
pub mod pip;
pub mod uninstall;
pub mod use_cmd;

use indicatif::ProgressBar;

/// Print a persistent line above the spinner — or straight to stderr when the
/// spinner is hidden. `ProgressBar::println` is a silent no-op on a hidden bar,
/// and a bar is hidden both in verbose mode and whenever stderr is not a
/// terminal (CI, `| tee`, sbatch logs), which used to swallow every warning
/// and verification line routed through it.
pub(crate) fn log_info(spinner: &ProgressBar, msg: impl AsRef<str>) {
    if spinner.is_hidden() {
        eprintln!("{}", msg.as_ref());
    } else {
        spinner.println(msg);
    }
}
