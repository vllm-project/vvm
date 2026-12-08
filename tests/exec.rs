use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

struct TestRoot(PathBuf);

impl TestRoot {
    fn new() -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        loop {
            let root = std::env::temp_dir().join(format!(
                "vvm-exec-{}-{}",
                std::process::id(),
                NEXT_ID.fetch_add(1, Ordering::Relaxed)
            ));
            match std::fs::create_dir(&root) {
                Ok(()) => return Self(root),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("create test directory: {err}"),
            }
        }
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_vvm"))
            .env("VVM_DIR", &self.0)
            .env("NO_COLOR", "1")
            .args(args)
            .output()
            .unwrap()
    }

    fn success(&self, args: &[&str]) -> String {
        let output = self.run(args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    }

    fn assert_missing(&self, input: &str, install_hint: bool) {
        for args in [vec!["exec", input, "--", "/bin/true"], vec!["use", input]] {
            let output = self.run(&args);
            assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
            let expected = format!(
                "error: Version not found: '{input}' is not installed{}\n",
                if install_hint {
                    format!(". Run: vvm install {input}")
                } else {
                    String::new()
                }
            );
            assert_eq!(String::from_utf8(output.stderr).unwrap(), expected);
        }
    }
}

impl Drop for TestRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn exec_resolves_an_alias_without_switching_the_active_version() {
    let root = TestRoot::new();
    let version = root.0.join("versions/v0.18.0");
    let active = root.0.join("versions/nightly");
    std::fs::create_dir_all(version.join("venv/bin")).unwrap();
    std::fs::create_dir_all(&active).unwrap();
    std::fs::create_dir(root.0.join("aliases")).unwrap();
    std::os::unix::fs::symlink(&active, root.0.join("current")).unwrap();

    root.success(&["alias", "dev", "0.18.0"]);
    let selected = root.success(&[
        "exec",
        "dev",
        "--",
        "/bin/sh",
        "-c",
        "printf %s \"$VIRTUAL_ENV\"",
    ]);
    assert_eq!(Path::new(&selected), version.join("venv"));
    assert_eq!(std::fs::read_link(root.0.join("current")).unwrap(), active);
}

#[test]
fn missing_alias_reports_the_input_without_an_install_hint() {
    let root = TestRoot::new();
    for input in ["dev", "local-main-abcdef12"] {
        root.assert_missing(input, false);
    }
}

#[test]
fn missing_version_reports_the_input_with_an_install_hint() {
    let root = TestRoot::new();
    for input in [
        "0.18.0",
        "v0.18.0",
        "0.18.0rc1",
        "nightly",
        "commit:abcdef12",
        "branch:main",
        "pr:1234",
    ] {
        root.assert_missing(input, true);
    }
}

#[test]
fn malformed_explicit_specifiers_keep_the_parser_error() {
    let root = TestRoot::new();
    for input in ["commit:xyz", "branch:", "pr:abc"] {
        for args in [vec!["exec", input, "--", "/bin/true"], vec!["use", input]] {
            let output = root.run(&args);
            assert!(!output.status.success());
            let error = String::from_utf8(output.stderr).unwrap();
            assert!(error.contains("Invalid version specifier:"), "{error}");
            assert!(!error.contains("vvm install"), "{error}");
        }
    }
}

#[test]
fn regular_alias_files_do_not_surface_a_read_link_error() {
    let root = TestRoot::new();
    std::fs::create_dir(root.0.join("aliases")).unwrap();
    std::fs::write(root.0.join("aliases/dev"), "not a symlink").unwrap();
    root.assert_missing("dev", false);
}

#[test]
fn dangling_aliases_do_not_suggest_installing_the_alias_name() {
    let root = TestRoot::new();
    std::fs::create_dir(root.0.join("aliases")).unwrap();
    for input in ["dev", "0.18.0", "nightly"] {
        std::os::unix::fs::symlink("../versions/removed", root.0.join("aliases").join(input))
            .unwrap();
        root.assert_missing(input, false);
    }
}

#[test]
fn use_reports_the_same_directory_name_for_aliases_and_versions() {
    let root = TestRoot::new();
    let version = root.0.join("versions/v0.18.0");
    std::fs::create_dir_all(&version).unwrap();
    root.success(&["alias", "dev", "0.18.0"]);
    std::os::unix::fs::symlink("../versions/v0.18.0", root.0.join("aliases/relative")).unwrap();
    for input in ["dev", "relative", "0.18.0", "v0.18.0"] {
        assert_eq!(root.success(&["use", input]), "✓ Using v0.18.0\n");
        assert_eq!(
            std::fs::canonicalize(root.0.join("current")).unwrap(),
            std::fs::canonicalize(&version).unwrap()
        );
    }
}
