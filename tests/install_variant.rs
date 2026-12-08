use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::{symlink, PermissionsExt};
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

struct InstallFixture {
    root: PathBuf,
    installed: PathBuf,
    previous: PathBuf,
}

impl InstallFixture {
    fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "vvm-install-variant-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let fixture = Self {
            installed: root.join("versions").join(name),
            previous: root.join("versions/previous"),
            root,
        };
        fs::create_dir_all(&fixture.installed).unwrap();
        fs::create_dir_all(&fixture.previous).unwrap();
        let install_type = if name == "nightly" {
            "nightly"
        } else if name.starts_with("branch-") {
            "branch"
        } else if name.starts_with("pr-") {
            "pr"
        } else {
            "release"
        };
        fs::write(
            fixture.installed.join("metadata.json"),
            serde_json::json!({"type":install_type,"name":name,"version":"0.18.0",
                "branch": "main", "pr": 1234,
                "commit":"old-commit","cuda":"cpu","installed_at":"2026-01-01T00:00:00Z"})
            .to_string(),
        )
        .unwrap();
        symlink(&fixture.previous, fixture.root.join("current")).unwrap();
        let uv = fixture.root.join("uv");
        fs::write(&uv, "#!/bin/sh\ntest \"$1\" = --version\n").unwrap();
        fs::set_permissions(&uv, fs::Permissions::from_mode(0o755)).unwrap();
        fixture
    }

    fn install(&self, specifier: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_vvm"));
        command
            .args(["install", specifier])
            .env("VVM_DIR", &self.root)
            .env("PATH", &self.root)
            .env_remove("VVM_CUDA_VARIANT");
        command
    }

    fn assert_unchanged(&self) {
        assert_eq!(
            fs::read_link(self.root.join("current")).unwrap(),
            self.previous
        );
        assert!(self.installed.join("metadata.json").exists());
        assert!(!self.installed.join(".installing").exists());
    }
}

impl Drop for InstallFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

// Any attempted HTTP lookup hits this local rejecting proxy, never the network.
struct NetworkGuard {
    address: std::net::SocketAddr,
    attempts: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl NetworkGuard {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let attempts = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (count, stopping) = (Arc::clone(&attempts), Arc::clone(&stop));
        let thread = thread::spawn(move || {
            for connection in listener.incoming() {
                let mut stream = connection.unwrap();
                if stopping.load(Ordering::SeqCst) {
                    break;
                }
                count.fetch_add(1, Ordering::SeqCst);
                let _ = stream.write_all(
                    b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
            }
        });
        Self {
            address,
            attempts,
            stop,
            thread: Some(thread),
        }
    }

    fn apply(&self, command: &mut Command) {
        let proxy = format!("http://{}", self.address);
        for key in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ] {
            command.env(key, &proxy);
        }
        command
            .env("NO_PROXY", "")
            .env("no_proxy", "")
            .env("GITHUB_TOKEN", "test-token");
    }
}

impl Drop for NetworkGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(self.address);
        let _ = self.thread.take().unwrap().join();
    }
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn mismatch(result: &Output, from_env: bool) {
    assert!(!result.status.success(), "{result:?}");
    let stderr = String::from_utf8_lossy(&result.stderr);
    for detail in ["cpu", "cu130", "--force"] {
        assert!(stderr.contains(detail), "{stderr}");
    }
    assert_eq!(
        stderr.contains("$VVM_CUDA_VARIANT=cu130"),
        from_env,
        "{stderr}"
    );
    if from_env {
        assert!(stderr.contains("--cuda cpu"), "{stderr}");
    }
}

#[test]
fn reuse_honors_explicit_cuda_variant() {
    let fixture = InstallFixture::new("v0.18.0");
    for from_env in [false, true] {
        let mut command = fixture.install("v0.18.0");
        if from_env {
            command.env("VVM_CUDA_VARIANT", "cu130");
        } else {
            command.args(["--cuda", "cu130"]);
        }
        mismatch(&command.output().unwrap(), from_env);
        fixture.assert_unchanged();
    }
    assert!(fixture
        .install("v0.18.0")
        .args(["--cuda", "cpu"])
        .env("VVM_CUDA_VARIANT", "cu130")
        .status()
        .unwrap()
        .success());
    assert_eq!(
        fs::read_link(fixture.root.join("current")).unwrap(),
        fixture.installed
    );
    // Detection on a different host must not prevent reusing the CPU install.
    let smi = fixture.root.join("nvidia-smi");
    fs::write(&smi, "#!/bin/sh\nprintf 'CUDA Version: 13.0\\n'\n").unwrap();
    fs::set_permissions(smi, fs::Permissions::from_mode(0o755)).unwrap();
    assert!(fixture.install("v0.18.0").status().unwrap().success());
}

#[test]
fn force_allows_variant_change_to_reach_update_lookup() {
    let fixture = InstallFixture::new("branch-main");
    let network = NetworkGuard::new();
    let mut command = fixture.install("branch:main");
    network.apply(&mut command);
    let result = command
        .args(["--cuda", "cu130", "--force"])
        .output()
        .unwrap();
    assert!(
        !result.status.success(),
        "the rejecting proxy must fail the update"
    );
    assert!(network.attempts.load(Ordering::SeqCst) > 0);
    assert!(!String::from_utf8_lossy(&result.stderr).contains("was requested"));
    fixture.assert_unchanged();
}

#[test]
fn dynamic_variant_mismatch_fails_before_network_lookup() {
    for (specifier, directory) in [
        ("nightly", "nightly"),
        ("branch:main", "branch-main"),
        ("pr:1234", "pr-1234"),
        ("0.18.0", "v0.18.0"),
    ] {
        for from_env in [false, true] {
            let fixture = InstallFixture::new(directory);
            let network = NetworkGuard::new();
            let mut command = fixture.install(specifier);
            network.apply(&mut command);
            if from_env {
                command.env("VVM_CUDA_VARIANT", "cu130");
            } else {
                command.args(["--cuda", "cu130"]);
            }
            let result = command.output().unwrap();
            assert_eq!(
                network.attempts.load(Ordering::SeqCst),
                0,
                "{specifier}: {result:?}"
            );
            mismatch(&result, from_env);
            fixture.assert_unchanged();
        }
    }
}

#[test]
fn unreadable_variant_metadata_suggests_force_without_network_lookup() {
    for (specifier, directory) in [
        ("v0.18.0", "v0.18.0"),
        ("nightly", "nightly"),
        ("branch:main", "branch-main"),
        ("pr:1234", "pr-1234"),
    ] {
        let fixture = InstallFixture::new(directory);
        fs::write(fixture.installed.join("metadata.json"), "{broken").unwrap();
        let network = NetworkGuard::new();
        let mut command = fixture.install(specifier);
        network.apply(&mut command);
        let result = command.args(["--cuda", "cpu"]).output().unwrap();
        assert!(!result.status.success(), "{result:?}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            stderr.contains("cannot verify the installed variant"),
            "{stderr}"
        );
        assert!(stderr.contains("--force"), "{stderr}");
        assert_eq!(network.attempts.load(Ordering::SeqCst), 0);
        fixture.assert_unchanged();
    }
}

#[test]
fn waiter_checks_environment_variant_after_install_finishes() {
    let fixture = InstallFixture::new("v0.18.0");
    let metadata = fs::read(fixture.installed.join("metadata.json")).unwrap();
    fs::remove_file(fixture.installed.join("metadata.json")).unwrap();
    fs::write(fixture.installed.join(".installing"), "other-node:1234").unwrap();
    thread::scope(|scope| {
        let mut child = ChildGuard(
            fixture
                .install("v0.18.0")
                .env("VVM_CUDA_VARIANT", "cu130")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let stdout = child.0.stdout.take().unwrap();
        let (sender, receiver) = mpsc::channel();
        scope.spawn(move || {
            let mut line = String::new();
            BufReader::new(stdout).read_line(&mut line).unwrap();
            let _ = sender.send(line);
        });
        let line = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(line.contains("waiting"), "{line}");
        let pending = fixture.installed.join("metadata.tmp");
        fs::write(&pending, metadata).unwrap();
        fs::rename(pending, fixture.installed.join("metadata.json")).unwrap();
        fs::remove_file(fixture.installed.join(".installing")).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let status = loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                break status;
            }
            assert!(Instant::now() < deadline, "waiter did not finish");
            thread::sleep(Duration::from_millis(10));
        };
        let mut stderr = Vec::new();
        child
            .0
            .stderr
            .take()
            .unwrap()
            .read_to_end(&mut stderr)
            .unwrap();
        mismatch(
            &Output {
                status,
                stdout: Vec::new(),
                stderr,
            },
            true,
        );
    });
    fixture.assert_unchanged();
}
