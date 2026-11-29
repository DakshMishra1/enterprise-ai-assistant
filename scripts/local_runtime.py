"""Pinned portable Windows llama.cpp setup. Downloads only when explicitly invoked."""

import argparse
import hashlib
import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path

RUNTIME_TAG = "b12816"
RUNTIME_FILE = "llama-b12816-bin-win-vulkan-x64.zip"
RUNTIME_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_TAG}/{RUNTIME_FILE}"
)
RUNTIME_SHA256 = "afdd97547ac79dec96fb645dfa4bdde8eae66cb4a17fb4baf3f45d4daa1e5344"
MODEL_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
MODEL_SHA256 = "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
MODEL_REVISION = "7dabda4d13d513e3e842b20f0d435c732f172cbe"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url: str, target: Path, expected: str):
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"Existing file failed checksum; preserved for inspection: {target}")
        print(f"Verified existing {target.name}", flush=True)
        return
    partial = target.with_suffix(target.suffix + ".part")
    # Exclusive creation preserves an interrupted download for deliberate recovery.
    request = urllib.request.Request(url, headers={"User-Agent": "EnterpriseAI-local-setup"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("xb") as output:
        size = int(response.headers.get("Content-Length", 0))
        downloaded, last_report = 0, 0
        while block := response.read(1024 * 1024):
            output.write(block)
            downloaded += len(block)
            if downloaded - last_report >= 200_000_000:
                print(f"{target.name}: {downloaded / 1e6:.0f} / {size / 1e6:.0f} MB", flush=True)
                last_report = downloaded
    if digest(partial) != expected:
        raise ValueError(f"Download checksum mismatch; file preserved: {partial}")
    partial.rename(target)
    print(f"Verified {target.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "serve"])
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument(
        "--model-revision",
        default=MODEL_REVISION,
        help="Immutable upstream Qwen GGUF revision for download",
    )
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.command == "download":
        if not args.model_revision or len(args.model_revision) != 40:
            parser.error("Download requires an immutable --model-revision (40-character commit).")
        root.mkdir(parents=True, exist_ok=True)
        archive = root / RUNTIME_FILE
        download(RUNTIME_URL, archive, RUNTIME_SHA256)
        runtime_dir = root / RUNTIME_TAG
        runtime_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                destination = (runtime_dir / member.filename).resolve()
                if not destination.is_relative_to(runtime_dir):
                    raise ValueError("Unsafe archive member path.")
            bundle.extractall(runtime_dir)
        model_url = (
            "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/"
            f"{args.model_revision}/{MODEL_FILE}"
        )
        download(model_url, root / MODEL_FILE, MODEL_SHA256)
        (root / "runtime.json").write_text(
            json.dumps(
                {
                    "runtime_tag": RUNTIME_TAG,
                    "runtime_sha256": RUNTIME_SHA256,
                    "model": "Qwen/Qwen2.5-3B-Instruct-GGUF",
                    "revision": args.model_revision,
                    "model_file": MODEL_FILE,
                    "model_sha256": MODEL_SHA256,
                    "quantization": "Q4_K_M",
                    "backend": "Vulkan",
                    "context_size": 4096,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        binary = next((root / RUNTIME_TAG).rglob("llama-server.exe"), None)
        if binary is None or not (root / MODEL_FILE).is_file():
            parser.error("Verified runtime/model missing; run download first.")
        command = [
            str(binary),
            "--model",
            str(root / MODEL_FILE),
            "--alias",
            "qwen2.5:3b",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--cors-origins",
            "localhost",
            "--ctx-size",
            "4096",
            "--n-gpu-layers",
            "99",
            "--parallel",
            "1",
            "--threads",
            "8",
            "--jinja",
        ]
        raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
