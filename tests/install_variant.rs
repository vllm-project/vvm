use std::fs;
use std::os::unix::fs::{symlink, PermissionsExt};
use std::process::Command;

#[test]
fn reuse_honors_explicit_cuda_variant() {
    let root = std::env::temp_dir().join(format!("vvm-install-variant-{}", std::process::id()));
    let installed = root.join("versions/v0.18.0");
    let previous = root.join("versions/previous");
    fs::create_dir_all(&installed).unwrap();
    fs::create_dir_all(&previous).unwrap();
    fs::write(
        installed.join("metadata.json"),
        r#"{"type":"release","name":"v0.18.0","version":"0.18.0","cuda":"cpu","installed_at":"2026-01-01T00:00:00Z"}"#,
    )
    .unwrap();
    symlink(&previous, root.join("current")).unwrap();

    // An installed release needs only the uv availability check.
    let uv = root.join("uv");
    fs::write(&uv, "#!/bin/sh\ntest \"$1\" = --version\n").unwrap();
    fs::set_permissions(&uv, fs::Permissions::from_mode(0o755)).unwrap();
    let install = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_vvm"));
        command
            .args(["install", "v0.18.0"])
            .env("VVM_DIR", &root)
            .env("PATH", &root)
            .env_remove("VVM_CUDA_VARIANT");
        command
    };

    for result in [
        install().args(["--cuda", "cu130"]).output().unwrap(),
        install().env("VVM_CUDA_VARIANT", "cu130").output().unwrap(),
    ] {
        assert!(!result.status.success(), "{result:?}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        for detail in ["cpu", "cu130", "--force"] {
            assert!(stderr.contains(detail), "{stderr}");
        }
        assert_eq!(fs::read_link(root.join("current")).unwrap(), previous);
    }

    // The CLI takes precedence over the environment override.
    assert!(install()
        .args(["--cuda", "cpu"])
        .env("VVM_CUDA_VARIANT", "cu130")
        .status()
        .unwrap()
        .success());
    assert_eq!(fs::read_link(root.join("current")).unwrap(), installed);
    assert!(install().status().unwrap().success());
    fs::remove_dir_all(root).unwrap();
}
