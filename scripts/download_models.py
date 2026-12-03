"""Fast, resumable, sequential atomic Hugging Face model downloader with live JSON status."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace"))
COMFY_DIR = Path(os.environ.get("COMFY_DIR", str(WORKSPACE / "ComfyUI")))
MODELS_DIR = COMFY_DIR / "models"
STAGE_ROOT = MODELS_DIR / ".downloads"
HF_CACHE_DIR = WORKSPACE / ".cache" / "huggingface"
HF_XET_DIR = HF_CACHE_DIR / "xet"
TMP_WORK_DIR = WORKSPACE / ".tmp"
STATUS_FILE = Path(os.environ.get("DOWNLOAD_STATUS_FILE", "/tmp/download_status.json"))

DEFAULT_REF2VA_MODEL_FILE = "10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors"
DEFAULT_HYBRID_MODEL_FILE = "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"

KNOWN_SIZES: dict[str, int] = {
    "10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors": 20197375632,
    "10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors": 40222934056,
    "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors": 22893198448,
    "10Eros_Max_8stepTurbo_v1.0_hybrid.safetensors": 40222982712,
    "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": 15687142551,
    "minimax_h3_video_vae_fp16.safetensors": 5207808496,
    "minimax_h3_audio_vae_fp32.safetensors": 605254808,
}


def _is_on(val: str | None) -> bool:
    return (val or "").strip().lower() in ("true", "1", "yes")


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
    variant = (os.environ.get("MODEL_VARIANT", "both") or "both").strip().lower()
    if variant not in ("both", "hybrid", "ref2va"):
        variant = "both"
    download_hybrid = _is_on(os.environ.get("DOWNLOAD_HYBRID"))
    ref2va_file = (
        os.environ.get("REF2VA_MODEL_FILE")
        or os.environ.get("MODEL_FILE")
        or DEFAULT_REF2VA_MODEL_FILE
    ).strip() or DEFAULT_REF2VA_MODEL_FILE
    hybrid_file = (
        os.environ.get("HYBRID_MODEL_FILE") or DEFAULT_HYBRID_MODEL_FILE
    ).strip() or DEFAULT_HYBRID_MODEL_FILE

    selected_diffusion: list[str] = []
    if variant in ("both", "hybrid") or download_hybrid:
        selected_diffusion.append(hybrid_file)
    if variant in ("both", "ref2va") and ref2va_file not in selected_diffusion:
        selected_diffusion.append(ref2va_file)

    assets: list[AssetSpec] = []
    for fname in selected_diffusion:
        assets.append(
            AssetSpec(
                name=fname,
                repo="TenStrip/10Eros-Max",
                remote_path=fname,
                dest_rel=f"diffusion_models/{fname}",
                expected_bytes=KNOWN_SIZES.get(fname, 20_000_000_000),
            )
        )

    assets.extend(
        [
            AssetSpec(
                name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                repo="Comfy-Org/MiniMax-H3",
                remote_path="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                dest_rel="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                expected_bytes=KNOWN_SIZES["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
            ),
            AssetSpec(
                name="minimax_h3_video_vae_fp16.safetensors",
                repo="Comfy-Org/MiniMax-H3",
                remote_path="vae/minimax_h3_video_vae_fp16.safetensors",
                dest_rel="vae/minimax_h3_video_vae_fp16.safetensors",
                expected_bytes=KNOWN_SIZES["minimax_h3_video_vae_fp16.safetensors"],
            ),
            AssetSpec(
                name="minimax_h3_audio_vae_fp32.safetensors",
                repo="Comfy-Org/MiniMax-H3",
                remote_path="vae/minimax_h3_audio_vae_fp32.safetensors",
                dest_rel="vae/minimax_h3_audio_vae_fp32.safetensors",
                expected_bytes=KNOWN_SIZES["minimax_h3_audio_vae_fp32.safetensors"],
            ),
        ]
    )
    return assets


def is_present(asset: AssetSpec) -> bool:
    p = asset.final_path
    if not p.is_file():
        return False
    size = p.stat().st_size
    if asset.name in KNOWN_SIZES or asset.repo == "Comfy-Org/MiniMax-H3":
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


def get_free_bytes(path: Path) -> int:
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return 0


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


def cleanup_caches() -> None:
    shutil.rmtree(HF_XET_DIR, ignore_errors=True)
    shutil.rmtree(STAGE_ROOT, ignore_errors=True)
    HF_XET_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)


def extract_error_line(stderr_text: str) -> str:
    lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if any(k in ln for k in ("Error", "error", "Exception", "RuntimeError", "No space")):
            return ln[:240]
    return lines[-1][:240] if lines else "Unbekannter Download-Fehler"


def download_one(
    asset: AssetSpec,
    state_map: dict[str, str],
    error_map: dict[str, str],
    lock: threading.Lock,
) -> bool:
    if is_present(asset):
        with lock:
            state_map[asset.name] = "done"
        return True

    asset.final_path.parent.mkdir(parents=True, exist_ok=True)
    asset.stage_dir.mkdir(parents=True, exist_ok=True)
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    HF_XET_DIR.mkdir(parents=True, exist_ok=True)
    TMP_WORK_DIR.mkdir(parents=True, exist_ok=True)

    with lock:
        state_map[asset.name] = "downloading"
        error_map.pop(asset.name, None)

    hf_bin = find_hf_cli()
    env = os.environ.copy()
    env["HF_HOME"] = str(HF_CACHE_DIR)
    env["HF_XET_CACHE"] = str(HF_XET_DIR)
    env["TMPDIR"] = str(TMP_WORK_DIR)
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["HF_XET_HIGH_PERFORMANCE"] = "1"
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    last_err = ""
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
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if proc.stdout:
                print(proc.stdout.strip(), flush=True)
            if proc.stderr:
                print(proc.stderr.strip(), file=sys.stderr, flush=True)

            staged = asset.stage_dir / asset.remote_path
            if not staged.is_file():
                matches = [
                    p
                    for p in asset.stage_dir.rglob(Path(asset.remote_path).name)
                    if p.is_file() and ".cache" not in p.parts
                ]
                staged = matches[0] if matches else staged

            if proc.returncode == 0 and staged.is_file() and staged.stat().st_size > 0:
                os.replace(staged, asset.final_path)
                cleanup_caches()
                with lock:
                    state_map[asset.name] = "done"
                    error_map.pop(asset.name, None)
                print(f"[download] OK: {asset.final_path}", flush=True)
                return True

            last_err = extract_error_line(proc.stderr or proc.stdout or f"exit={proc.returncode}")
            with lock:
                error_map[asset.name] = last_err
            if "No space left on device" in last_err:
                cleanup_caches()
                break
        except Exception as exc:
            last_err = str(exc)[:240]
            with lock:
                error_map[asset.name] = last_err
            print(f"[download] Error for {asset.name}: {exc}", flush=True)
        time.sleep(2 * attempt)

    with lock:
        state_map[asset.name] = "error"
        if last_err:
            error_map[asset.name] = last_err
    return False


def main() -> int:
    if not WORKSPACE.exists():
        raise RuntimeError(f"Workspace directory {WORKSPACE} does not exist.")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)
    HF_XET_DIR.mkdir(parents=True, exist_ok=True)
    TMP_WORK_DIR.mkdir(parents=True, exist_ok=True)

    assets = build_assets()
    total_expected = sum(a.expected_bytes for a in assets)
    already_bytes = sum(a.final_path.stat().st_size if is_present(a) else 0 for a in assets)
    remaining_needed = max(0, total_expected - already_bytes)
    free_b = get_free_bytes(WORKSPACE)
    if free_b < remaining_needed + 5 * (1024**3):
        print(
            f"[download] WARNING: Only {free_b / (1024**3):.1f} GiB free on {WORKSPACE}, "
            f"need ~{(remaining_needed + 5 * (1024**3)) / (1024**3):.1f} GiB!",
            flush=True,
        )

    state_map: dict[str, str] = {
        a.name: ("done" if is_present(a) else "pending") for a in assets
    }
    error_map: dict[str, str] = {}
    lock = threading.Lock()
    stop_event = threading.Event()
    start_ts = time.time()
    initial_bytes = sum(
        a.final_path.stat().st_size if a.final_path.is_file() else 0 for a in assets
    )

    def reporter() -> None:
        while not stop_event.is_set():
            files_info = []
            total_downloaded = 0
            stage_bytes = dir_bytes(STAGE_ROOT) + dir_bytes(HF_XET_DIR)
            for a in assets:
                with lock:
                    st = state_map.get(a.name, "pending")
                    err = error_map.get(a.name)
                if a.final_path.is_file():
                    f_bytes = min(a.final_path.stat().st_size, a.expected_bytes)
                elif st == "downloading":
                    f_bytes = min(stage_bytes, a.expected_bytes)
                else:
                    f_bytes = 0
                total_downloaded += f_bytes
                files_info.append(
                    {
                        "name": a.name,
                        "repo": a.repo,
                        "state": st,
                        "error": err,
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
            msg = f"Lade {active[0]}..." if active else "Modell-Download läuft..."
            atomic_write_status(
                {
                    "state": "downloading",
                    "total_bytes": total_expected,
                    "downloaded_bytes": total_downloaded,
                    "percent": pct,
                    "speed_mb_s": round(speed_bps / (1024 * 1024), 1),
                    "eta_seconds": eta_s,
                    "free_bytes": get_free_bytes(WORKSPACE),
                    "files": files_info,
                    "message": msg,
                }
            )
            stop_event.wait(0.75)

    rep_thread = threading.Thread(target=reporter, daemon=True)
    rep_thread.start()

    results = [download_one(a, state_map, error_map, lock) for a in assets]

    stop_event.set()
    rep_thread.join(timeout=2)

    all_ok = all(results) and all(is_present(a) for a in assets)
    if all_ok:
        shutil.rmtree(STAGE_ROOT, ignore_errors=True)
        shutil.rmtree(HF_XET_DIR, ignore_errors=True)

    final_files = []
    final_total = 0
    first_err = None
    for a in assets:
        sz = a.final_path.stat().st_size if a.final_path.is_file() else 0
        final_total += sz
        err = error_map.get(a.name)
        if err and not first_err:
            first_err = err
        final_files.append(
            {
                "name": a.name,
                "repo": a.repo,
                "state": "done" if is_present(a) else "error",
                "error": err,
                "downloaded_bytes": sz,
                "expected_bytes": a.expected_bytes,
                "percent": 100.0 if is_present(a) else 0.0,
            }
        )

    err_msg = (
        f"Download fehlgeschlagen ({first_err}). Genügend Disk-Platz?"
        if first_err
        else "Einige Dateien konnten nicht geladen werden."
    )
    atomic_write_status(
        {
            "state": "done" if all_ok else "error",
            "total_bytes": total_expected,
            "downloaded_bytes": final_total,
            "percent": 100.0 if all_ok else round((final_total / max(1, total_expected)) * 100.0, 1),
            "speed_mb_s": 0.0,
            "eta_seconds": 0 if all_ok else None,
            "free_bytes": get_free_bytes(WORKSPACE),
            "files": final_files,
            "message": "Alle Modelle bereit." if all_ok else err_msg,
        }
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
