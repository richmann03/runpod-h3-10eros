"""Fast, resumable, atomic Hugging Face model downloader with live JSON status."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace"))
COMFY_DIR = Path(os.environ.get("COMFY_DIR", str(WORKSPACE / "ComfyUI")))
MODELS_DIR = COMFY_DIR / "models"
STAGE_ROOT = MODELS_DIR / ".downloads"
STATUS_FILE = Path(os.environ.get("DOWNLOAD_STATUS_FILE", "/tmp/download_status.json"))

DEFAULT_MODEL_FILE = "10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors"
MODEL_FILE = os.environ.get("MODEL_FILE", DEFAULT_MODEL_FILE).strip() or DEFAULT_MODEL_FILE


@dataclass
class AssetSpec:
    name: str
    repo: str
    remote_path: str
    dest_rel: str
    expected_bytes: int

    @property
    def final_path(self) -> Path:
        return MODELS_DIR / self.dest_rel

    @property
    def stage_dir(self) -> Path:
        return STAGE_ROOT / self.repo.replace("/", "__")


def build_assets() -> list[AssetSpec]:
    model_size = 20197375632 if MODEL_FILE == DEFAULT_MODEL_FILE else 20000000000
    return [
        AssetSpec(
            name=MODEL_FILE,
            repo="TenStrip/10Eros-Max",
            remote_path=MODEL_FILE,
            dest_rel=f"diffusion_models/{MODEL_FILE}",
            expected_bytes=model_size,
        ),
        AssetSpec(
            name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            repo="Comfy-Org/MiniMax-H3",
            remote_path="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            dest_rel="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            expected_bytes=15687142551,
        ),
        AssetSpec(
            name="minimax_h3_video_vae_fp16.safetensors",
            repo="Comfy-Org/MiniMax-H3",
            remote_path="vae/minimax_h3_video_vae_fp16.safetensors",
            dest_rel="vae/minimax_h3_video_vae_fp16.safetensors",
            expected_bytes=5207808496,
        ),
        AssetSpec(
            name="minimax_h3_audio_vae_fp32.safetensors",
            repo="Comfy-Org/MiniMax-H3",
            remote_path="vae/minimax_h3_audio_vae_fp32.safetensors",
            dest_rel="vae/minimax_h3_audio_vae_fp32.safetensors",
            expected_bytes=605254808,
        ),
    ]


def is_present(asset: AssetSpec) -> bool:
    p = asset.final_path
    if not p.is_file():
        return False
    size = p.stat().st_size
    if asset.name == DEFAULT_MODEL_FILE or asset.repo == "Comfy-Org/MiniMax-H3":
        return size >= int(asset.expected_bytes * 0.98)
    return size > 10 * 1024 * 1024


def dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += (Path(root) / fname).stat().st_size
            except OSError:
                pass
    return total


def atomic_write_status(payload: dict) -> None:
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, STATUS_FILE)


def find_hf_cli() -> str:
    for candidate in ("hf", "huggingface-cli"):
        found = shutil.which(candidate)
        if found:
            return found
    return "hf"


def download_one(asset: AssetSpec, state_map: dict[str, str], lock: threading.Lock) -> bool:
    if is_present(asset):
        with lock:
            state_map[asset.name] = "done"
        return True

    asset.final_path.parent.mkdir(parents=True, exist_ok=True)
    asset.stage_dir.mkdir(parents=True, exist_ok=True)

    with lock:
        state_map[asset.name] = "downloading"

    hf_bin = find_hf_cli()
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    env.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    for attempt in range(1, 4):
        print(f"[download] ({attempt}/3) {asset.repo} -> {asset.remote_path}", flush=True)
        try:
            cmd = [
                hf_bin,
                "download",
                asset.repo,
                asset.remote_path,
                "--local-dir",
                str(asset.stage_dir),
            ]
            proc = subprocess.run(cmd, env=env, check=False)
            staged = asset.stage_dir / asset.remote_path
            if not staged.is_file():
                # Fallback search by basename inside stage_dir
                matches = [
                    p
                    for p in asset.stage_dir.rglob(Path(asset.remote_path).name)
                    if p.is_file() and ".cache" not in p.parts
                ]
                staged = matches[0] if matches else staged

            if proc.returncode == 0 and staged.is_file() and staged.stat().st_size > 0:
                os.replace(staged, asset.final_path)
                with lock:
                    state_map[asset.name] = "done"
                print(f"[download] OK: {asset.final_path}", flush=True)
                return True
        except Exception as exc:
            print(f"[download] Error for {asset.name}: {exc}", flush=True)
        time.sleep(2 * attempt)

    with lock:
        state_map[asset.name] = "error"
    return False


def main() -> int:
    if not WORKSPACE.exists():
        raise RuntimeError(f"Workspace directory {WORKSPACE} does not exist.")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    assets = build_assets()
    total_expected = sum(a.expected_bytes for a in assets)
    state_map: dict[str, str] = {
        a.name: ("done" if is_present(a) else "pending") for a in assets
    }
    lock = threading.Lock()
    stop_event = threading.Event()
    start_ts = time.time()
    initial_bytes = sum(
        a.final_path.stat().st_size if a.final_path.is_file() else 0 for a in assets
    )

    def reporter() -> None:
        while not stop_event.is_set():
            repo_stage_sizes: dict[str, int] = {}
            files_info = []
            total_downloaded = 0
            for a in assets:
                if a.final_path.is_file():
                    done_b = a.final_path.stat().st_size
                    f_bytes = min(done_b, a.expected_bytes)
                else:
                    if a.repo not in repo_stage_sizes:
                        repo_stage_sizes[a.repo] = dir_bytes(a.stage_dir)
                    # Attribute staged bytes once per repo to first active asset of that repo
                    f_bytes = min(repo_stage_sizes[a.repo], a.expected_bytes)
                    repo_stage_sizes[a.repo] = max(0, repo_stage_sizes[a.repo] - f_bytes)
                total_downloaded += f_bytes
                with lock:
                    st = state_map.get(a.name, "pending")
                files_info.append(
                    {
                        "name": a.name,
                        "repo": a.repo,
                        "state": st,
                        "downloaded_bytes": f_bytes,
                        "expected_bytes": a.expected_bytes,
                        "percent": round(min(100.0, (f_bytes / max(1, a.expected_bytes)) * 100.0), 1),
                    }
                )

            elapsed = max(0.1, time.time() - start_ts)
            delta_b = max(0, total_downloaded - initial_bytes)
            speed_bps = delta_b / elapsed
            remaining_b = max(0, total_expected - total_downloaded)
            eta_s = int(remaining_b / speed_bps) if speed_bps > 1024 else None
            pct = round(min(100.0, (total_downloaded / max(1, total_expected)) * 100.0), 1)
            active = [f["name"] for f in files_info if f["state"] == "downloading"]
            msg = (
                f"Lade {len(active)} Datei(en): {', '.join(active)}"
                if active
                else "Modell-Download läuft..."
            )
            atomic_write_status(
                {
                    "state": "downloading",
                    "total_bytes": total_expected,
                    "downloaded_bytes": total_downloaded,
                    "percent": pct,
                    "speed_mb_s": round(speed_bps / (1024 * 1024), 1),
                    "eta_seconds": eta_s,
                    "files": files_info,
                    "message": msg,
                }
            )
            stop_event.wait(0.75)

    rep_thread = threading.Thread(target=reporter, daemon=True)
    rep_thread.start()

    results: list[bool] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(download_one, a, state_map, lock) for a in assets]
        for fut in as_completed(futures):
            results.append(fut.result())

    stop_event.set()
    rep_thread.join(timeout=2)

    all_ok = all(results) and all(is_present(a) for a in assets)
    if all_ok:
        shutil.rmtree(STAGE_ROOT, ignore_errors=True)

    final_files = []
    final_total = 0
    for a in assets:
        sz = a.final_path.stat().st_size if a.final_path.is_file() else 0
        final_total += sz
        final_files.append(
            {
                "name": a.name,
                "repo": a.repo,
                "state": "done" if is_present(a) else "error",
                "downloaded_bytes": sz,
                "expected_bytes": a.expected_bytes,
                "percent": 100.0 if is_present(a) else 0.0,
            }
        )

    atomic_write_status(
        {
            "state": "done" if all_ok else "error",
            "total_bytes": total_expected,
            "downloaded_bytes": final_total,
            "percent": 100.0 if all_ok else round((final_total / max(1, total_expected)) * 100.0, 1),
            "speed_mb_s": 0.0,
            "eta_seconds": 0 if all_ok else None,
            "files": final_files,
            "message": "Alle Modelle bereit." if all_ok else "Einige Dateien konnten nicht geladen werden.",
        }
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
