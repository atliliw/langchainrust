"""Smoke test the standalone host against normalized archives before publication."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path(os.environ["CARGO_TARGET_DIR"]).resolve()
TARGET.mkdir(parents=True, exist_ok=True)
# The workspace directory override does not apply to a temporary consumer.
if shutil.which("rustup"):
    os.environ["RUSTUP_TOOLCHAIN"] = subprocess.check_output(
        ["rustup", "show", "active-toolchain"], cwd=ROOT, text=True
    ).split()[0]


def cargo(*args, cwd=ROOT):
    result = subprocess.run(["cargo", *args, "--offline"], cwd=cwd, capture_output=True, text=True, encoding="utf8", errors="replace")
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def patches(paths):
    return "[patch.crates-io]\n" + "".join(
        f"{name} = {{ path = {json.dumps(path.as_posix())} }}\n"
        for name, path in paths.items()
    )


packages = {p["name"]: p for p in json.loads(cargo("metadata", "--no-deps", "--format-version", "1"))["packages"]}
runtime = packages["lc-runtime"]
with tempfile.TemporaryDirectory(dir=TARGET) as tmp:
    sandbox = Path(tmp)
    source = sandbox / "build.toml"
    source.write_text(patches({name: Path(p["manifest_path"]).parent for name, p in packages.items()}), encoding="utf8")
    archives = {}
    todo = {"lc-runtime"}
    while todo:
        name = todo.pop()
        p = packages[name]
        cargo("package", "-p", name, "--allow-dirty", "--no-verify", "--config", str(source))
        stem = f"{name}-{p['version']}"
        with tarfile.open(TARGET / "package" / (stem + ".crate")) as bundle:
            bundle.extractall(sandbox, filter="data")
        archives[name] = sandbox / stem
        todo.update(dep["name"] for dep in p["dependencies"]
                    if dep["kind"] != "dev" and dep["name"] in packages and dep["name"] not in archives)
    app = sandbox / "consumer"
    sample = ROOT / "examples/managed_start"
    for name in ["src", "examples"]:
        shutil.copytree(sample / name, app / name)
    manifest = (sample / "Cargo.toml").read_text(encoding="utf8").replace(
        'path = "../../crates/lc-runtime"', f'version = "={runtime["version"]}"')
    assert "path =" not in manifest
    (app / "Cargo.toml").write_text(manifest, encoding="utf8")
    (app / ".cargo").mkdir()
    (app / ".cargo/config.toml").write_text(patches(archives), encoding="utf8")
    shutil.copyfile(ROOT / "Cargo.lock", app / "Cargo.lock")
    print("Using normalized archives:", sorted(archives), flush=True)
    for args in [("test",), ("run",), ("run", "--example", "answer")]:
        print(cargo(*args, cwd=app), flush=True)
