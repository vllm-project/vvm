use std::path::Path;
use std::process::Command;

#[test]
fn exec_resolves_an_alias_without_switching_the_active_version() {
    let root = std::env::temp_dir().join(format!("vvm-exec-alias-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let version = root.join("versions/v0.18.0");
    let active = root.join("versions/nightly");
    std::fs::create_dir_all(version.join("venv/bin")).unwrap();
    std::fs::create_dir_all(&active).unwrap();
    std::fs::create_dir(root.join("aliases")).unwrap();
    std::os::unix::fs::symlink(&active, root.join("current")).unwrap();

    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_vvm"))
            .env("VVM_DIR", &root)
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    };
    run(&["alias", "dev", "0.18.0"]);
    let selected = run(&[
        "exec",
        "dev",
        "--",
        "/bin/sh",
        "-c",
        "printf %s \"$VIRTUAL_ENV\"",
    ]);
    assert_eq!(Path::new(&selected), version.join("venv"));
    assert_eq!(std::fs::read_link(root.join("current")).unwrap(), active);
    std::fs::remove_dir_all(root).unwrap();
}
