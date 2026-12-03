"""ComfyUI auto-discovery and dynamic MiniMax H3 / 10Eros workflow builder."""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_HYBRID_MODEL = "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"
DEFAULT_REF2VA_MODEL = "10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors"
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL_FILE", "").strip() or DEFAULT_HYBRID_MODEL
DEFAULT_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
DEFAULT_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"


def model_hint(name: str) -> str:
    low = name.lower()
    if "hybrid" in low or "fl2va" in low:
        return "Hybrid / FL2VA · pixelgenaues Startbild"
    if "ref2va" in low or "orthfix" in low:
        return "Ref2VA · Referenz & Kamerabewegung"
    return ""

REQUIRED_NODES = (
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "LoadImage",
    "MiniMaxH3ImageToVideo",
    "BasicGuider",
    "RandomNoise",
    "KSamplerSelect",
    "BasicScheduler",
    "SamplerCustomAdvanced",
    "VAEDecode",
    "VAEDecodeAudio",
    "CreateVideo",
    "SaveVideo",
)
OPTIONAL_NODES = ("CFGGuider", "CLIPTextEncode")

FPS = 24
CANVAS_MULTIPLE = 32
MAX_PIXELS = 768 * 1344


def align_frame_count(duration_sec: float) -> int:
    """Snap duration (seconds @ 24fps) up to MiniMax H3's 17k+5 frame grid."""
    n = max(5, round(duration_sec * FPS))
    while n % 17 != 5:
        n += 1
    return n


def round_multiple(val: float, mult: int = CANVAS_MULTIPLE, lo: int = 256, hi: int = 1344) -> int:
    rounded = int(round(val / mult) * mult)
    return max(lo, min(hi, rounded))


def compute_dimensions(
    aspect: str,
    resolution: str,
    mode: str,
    image_size: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Compute (width, height) divisible by 32 (and 16) within H3 canvas limits."""
    if aspect == "auto" and image_size and image_size[0] > 0 and image_size[1] > 0:
        ratio = image_size[0] / image_size[1]
    elif aspect == "9:16":
        ratio = 9.0 / 16.0
    elif aspect == "1:1":
        ratio = 1.0
    else:
        ratio = 16.0 / 9.0

    if mode == "draft":
        short_edge = 384
    elif resolution == "720p":
        short_edge = 720
    else:
        short_edge = 480

    if ratio >= 1.0:
        w, h = short_edge * ratio, float(short_edge)
    else:
        w, h = float(short_edge), short_edge / ratio

    if w * h > MAX_PIXELS:
        scale = math.sqrt(MAX_PIXELS / (w * h))
        w *= scale
        h *= scale

    return round_multiple(w), round_multiple(h)


def _node_inputs(schema: dict[str, Any]) -> dict[str, Any]:
    inp = schema.get("input", {})
    merged: dict[str, Any] = {}
    for bucket in ("required", "optional"):
        block = inp.get(bucket)
        if isinstance(block, dict):
            merged.update(block)
    return merged


DYNAMIC_COMBO_TYPES = ("DYNAMIC_COMBO", "COMFY_DYNAMICCOMBO_V3")


def _extract_combo_options(spec: Any) -> list[str]:
    """Handle classic ComfyUI [[opts], meta], v3 COMBO, and DYNAMICCOMBO_V3 schemas."""
    if not isinstance(spec, (list, tuple)) or not spec:
        return []
    first = spec[0]
    if isinstance(first, list):
        return [str(x) for x in first]
    if first == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
        opts = spec[1].get("options", [])
        return [str(x) for x in opts]
    if first in DYNAMIC_COMBO_TYPES and len(spec) > 1 and isinstance(spec[1], dict):
        opts = spec[1].get("options", [])
        out: list[str] = []
        for item in opts:
            if isinstance(item, dict) and "key" in item:
                out.append(str(item["key"]))
            elif isinstance(item, str):
                out.append(item)
        return out
    return []


def _dynamic_combo_subinputs(spec: Any, selected_key: str) -> dict[str, Any]:
    """Return merged required+optional sub-inputs for a selected DYNAMIC_COMBO / COMFY_DYNAMICCOMBO_V3 option."""
    if not isinstance(spec, (list, tuple)) or len(spec) < 2:
        return {}
    if spec[0] not in DYNAMIC_COMBO_TYPES or not isinstance(spec[1], dict):
        return {}
    for item in spec[1].get("options", []):
        if isinstance(item, dict) and str(item.get("key")) == str(selected_key):
            sub_inp = item.get("inputs", {})
            merged: dict[str, Any] = {}
            for bucket in ("required", "optional"):
                block = sub_inp.get(bucket)
                if isinstance(block, dict):
                    merged.update(block)
            return merged
    return {}


def _pick_preferred(options: list[str], preferred: str, keywords: tuple[str, ...]) -> str:
    if preferred in options:
        return preferred
    for opt in options:
        low = opt.lower()
        if all(k in low for k in keywords):
            return opt
    for opt in options:
        low = opt.lower()
        if any(k in low for k in keywords):
            return opt
    return options[0] if options else preferred


@dataclass
class GenerateParams:
    prompt: str
    audio_prompt: str = ""
    negative_prompt: str = ""
    first_frame_name: str | None = None
    last_frame_name: str | None = None
    first_frame_size: tuple[int, int] | None = None
    model: str = DEFAULT_MODEL
    mode: str = "draft"
    duration_sec: float = 5.0
    aspect: str = "auto"
    resolution: str = "480p"
    steps: int = 8
    cfg: float = 1.0
    sampler: str = "euler"
    scheduler: str = "simple"
    seed: int = -1


class ComfyDiscovery:
    """Fetches and caches ComfyUI /object_info to validate every workflow against real schemas."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.object_info: dict[str, Any] = {}
        self.ready = False
        self.error: str | None = None

    async def refresh(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{self.base_url}/object_info")
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            self.ready = False
            self.error = str(exc)
            return False

        missing = [n for n in REQUIRED_NODES if n not in data]
        if missing:
            self.ready = False
            self.error = f"Fehlende ComfyUI-Nodes: {', '.join(missing)}"
            return False

        self.object_info = data
        self.ready = True
        self.error = None
        return True

    def options(self) -> dict[str, Any]:
        if not self.object_info:
            return {
                "ready": False,
                "models_ready": False,
                "missing_models": [],
                "models": [],
                "default_model": None,
                "text_encoders": [],
                "video_vaes": [],
                "audio_vaes": [],
                "samplers": ["euler", "lcm", "res_multistep", "er_sde"],
                "schedulers": ["simple", "sgm_uniform", "beta"],
            }

        unet_inputs = _node_inputs(self.object_info["UNETLoader"])
        clip_inputs = _node_inputs(self.object_info["CLIPLoader"])
        vae_inputs = _node_inputs(self.object_info["VAELoader"])
        ks_inputs = _node_inputs(self.object_info["KSamplerSelect"])
        sched_inputs = _node_inputs(self.object_info["BasicScheduler"])

        models = _extract_combo_options(unet_inputs.get("unet_name"))
        encoders = _extract_combo_options(clip_inputs.get("clip_name"))
        clip_types = _extract_combo_options(clip_inputs.get("type"))
        vaes = _extract_combo_options(vae_inputs.get("vae_name"))
        samplers = _extract_combo_options(ks_inputs.get("sampler_name"))
        schedulers = _extract_combo_options(sched_inputs.get("scheduler"))

        video_vaes = [v for v in vaes if "audio" not in v.lower()]
        audio_vaes = [v for v in vaes if "audio" in v.lower()]

        missing_models: list[str] = []
        if not models:
            missing_models.append("Diffusion-Modell (diffusion_models/)")
        if not encoders:
            missing_models.append("Text-Encoder (text_encoders/)")
        if not video_vaes:
            missing_models.append("Video-VAE (vae/)")
        if not audio_vaes:
            missing_models.append("Audio-VAE (vae/)")

        if not models:
            default_model = None
        else:
            env_default = os.environ.get("DEFAULT_MODEL_FILE", "").strip()
            if env_default and env_default in models:
                default_model = env_default
            elif DEFAULT_HYBRID_MODEL in models:
                default_model = DEFAULT_HYBRID_MODEL
            elif any("hybrid" in m.lower() or "fl2va" in m.lower() for m in models):
                default_model = _pick_preferred(models, DEFAULT_HYBRID_MODEL, ("10eros", "hybrid"))
            else:
                default_model = _pick_preferred(models, DEFAULT_REF2VA_MODEL, ("10eros", "orthfix"))

        return {
            "ready": self.ready,
            "models_ready": len(missing_models) == 0,
            "missing_models": missing_models,
            "models": models,
            "model_hints": {m: model_hint(m) for m in models},
            "default_model": default_model,
            "text_encoders": encoders,
            "default_text_encoder": _pick_preferred(encoders, DEFAULT_TEXT_ENCODER, ("qwen3vl", "minimax")) if encoders else None,
            "clip_type": _pick_preferred(clip_types, "minimax", ("minimax",)),
            "video_vaes": video_vaes,
            "default_video_vae": _pick_preferred(video_vaes, DEFAULT_VIDEO_VAE, ("video_vae",)) if video_vaes else None,
            "audio_vaes": audio_vaes,
            "default_audio_vae": _pick_preferred(audio_vaes, DEFAULT_AUDIO_VAE, ("audio_vae",)) if audio_vaes else None,
            "samplers": samplers or ["euler", "lcm", "res_multistep"],
            "schedulers": schedulers or ["simple", "sgm_uniform", "beta"],
        }

    def _validated_inputs(self, class_type: str, values: dict[str, Any]) -> dict[str, Any]:
        schema = self.object_info.get(class_type)
        if not schema:
            raise ValueError(f"ComfyUI node '{class_type}' ist nicht in /object_info vorhanden.")
        allowed = _node_inputs(schema)
        # Expand selected COMFY_DYNAMICCOMBO_V3 / DYNAMIC_COMBO sub-inputs iteratively
        changed = True
        while changed:
            changed = False
            for k, v in values.items():
                if v is None or k not in allowed:
                    continue
                sub = _dynamic_combo_subinputs(allowed[k], str(v))
                for sub_k, sub_spec in sub.items():
                    dotted = f"{k}.{sub_k}"
                    if dotted not in allowed:
                        allowed[dotted] = sub_spec
                        changed = True

        out: dict[str, Any] = {}
        for k, v in values.items():
            if v is None:
                continue
            if k not in allowed:
                raise ValueError(
                    f"Input '{k}' existiert nicht in Node '{class_type}'. Erlaubt: {list(allowed.keys())}"
                )
            # LoadImage.image lists files present at /object_info fetch time, not freshly uploaded files
            if not (class_type == "LoadImage" and k == "image"):
                opts = _extract_combo_options(allowed[k])
                if opts and not isinstance(v, list) and str(v) not in opts:
                    raise ValueError(
                        f"Ungültiger Wert '{v}' für '{class_type}.{k}'. Erlaubt: {opts[:20]}"
                    )
            out[k] = v
        return out

    def build_workflow(self, params: GenerateParams, job_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.ready:
            raise RuntimeError("ComfyUI ist noch nicht bereit (/object_info nicht geladen).")

        opts = self.options()
        if not opts.get("models_ready"):
            missing_txt = ", ".join(opts.get("missing_models") or ["unbekannt"])
            raise RuntimeError(f"Erforderliche Modelle fehlen in ComfyUI: {missing_txt}. Bitte Pod-Logs und Disk-Platz (120 GB) prüfen.")

        model_name = params.model if params.model in opts["models"] else opts["default_model"]
        clip_name = opts["default_text_encoder"]
        clip_type = opts["clip_type"]
        video_vae = opts["default_video_vae"]
        audio_vae = opts["default_audio_vae"]

        sampler = params.sampler if params.sampler in opts["samplers"] else _pick_preferred(opts["samplers"], "euler", ("euler",))
        scheduler = params.scheduler if params.scheduler in opts["schedulers"] else _pick_preferred(opts["schedulers"], "simple", ("simple",))

        width, height = compute_dimensions(
            params.aspect, params.resolution, params.mode, params.first_frame_size
        )
        length = align_frame_count(params.duration_sec)
        seed = params.seed if params.seed >= 0 else random.randint(0, 2**53 - 1)
        steps = max(1, min(50, int(params.steps)))
        cfg = max(1.0, float(params.cfg))

        full_prompt = params.prompt.strip()
        if params.audio_prompt.strip():
            sep = "\n\n" if full_prompt else ""
            full_prompt = f"{full_prompt}{sep}Audio: {params.audio_prompt.strip()}"
        if not full_prompt:
            full_prompt = "Natural smooth motion with ambient room tone."

        workflow: dict[str, Any] = {}

        def add(node_id: str, class_type: str, inputs: dict[str, Any]) -> str:
            workflow[node_id] = {
                "class_type": class_type,
                "inputs": self._validated_inputs(class_type, inputs),
            }
            return node_id

        add("1", "UNETLoader", {"unet_name": model_name, "weight_dtype": "default"})
        add("2", "CLIPLoader", {"clip_name": clip_name, "type": clip_type, "device": "default"})
        add("3", "VAELoader", {"vae_name": video_vae})
        add("4", "VAELoader", {"vae_name": audio_vae})

        h3_inputs: dict[str, Any] = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "prompt": full_prompt,
            "width": width,
            "height": height,
            "length": length,
        }
        if params.first_frame_name:
            add("5", "LoadImage", {"image": params.first_frame_name})
            h3_inputs["first_frame"] = ["5", 0]
        if params.last_frame_name:
            add("6", "LoadImage", {"image": params.last_frame_name})
            h3_inputs["last_frame"] = ["6", 0]

        add("7", "MiniMaxH3ImageToVideo", h3_inputs)

        use_cfg = cfg > 1.0 and "CFGGuider" in self.object_info and "CLIPTextEncode" in self.object_info
        if use_cfg:
            add("8", "CLIPTextEncode", {"clip": ["2", 0], "text": params.negative_prompt.strip()})
            guider_id = add(
                "9",
                "CFGGuider",
                {"model": ["1", 0], "positive": ["7", 0], "negative": ["8", 0], "cfg": cfg},
            )
        else:
            guider_id = add("9", "BasicGuider", {"model": ["1", 0], "conditioning": ["7", 0]})

        add("10", "RandomNoise", {"noise_seed": seed})
        add("11", "KSamplerSelect", {"sampler_name": sampler})
        add("12", "BasicScheduler", {"model": ["1", 0], "scheduler": scheduler, "steps": steps, "denoise": 1.0})
        add(
            "13",
            "SamplerCustomAdvanced",
            {
                "noise": ["10", 0],
                "guider": [guider_id, 0],
                "sampler": ["11", 0],
                "sigmas": ["12", 0],
                "latent_image": ["7", 1],
            },
        )
        add("14", "VAEDecode", {"samples": ["13", 0], "vae": ["3", 0]})
        add("15", "VAEDecodeAudio", {"samples": ["13", 0], "vae": ["4", 0]})

        create_video_schema = _node_inputs(self.object_info["CreateVideo"])
        cv_inputs: dict[str, Any] = {"images": ["14", 0], "fps": float(FPS), "audio": ["15", 0]}
        if "bit_depth" in create_video_schema:
            bd_opts = _extract_combo_options(create_video_schema["bit_depth"])
            if "auto" in bd_opts:
                cv_inputs["bit_depth"] = "auto"
        add("16", "CreateVideo", cv_inputs)

        save_video_schema = _node_inputs(self.object_info["SaveVideo"])
        sv_inputs: dict[str, Any] = {"video": ["16", 0], "filename_prefix": f"h3_{job_id}"}
        fmt_spec = save_video_schema.get("format")
        if fmt_spec is not None:
            fmt_opts = _extract_combo_options(fmt_spec)
            fmt_choice = "mp4" if "mp4" in fmt_opts else ("auto" if "auto" in fmt_opts else (fmt_opts[0] if fmt_opts else None))
            if fmt_choice:
                sv_inputs["format"] = fmt_choice
                if isinstance(fmt_spec, (list, tuple)) and fmt_spec[0] in DYNAMIC_COMBO_TYPES:
                    fmt_sub = _dynamic_combo_subinputs(fmt_spec, fmt_choice)
                    if "codec" in fmt_sub:
                        codec_opts = _extract_combo_options(fmt_sub["codec"])
                        codec_choice = "h264" if "h264" in codec_opts else ("auto" if "auto" in codec_opts else (codec_opts[0] if codec_opts else None))
                        if codec_choice:
                            sv_inputs["format.codec"] = codec_choice
                elif "codec" in save_video_schema:
                    codec_opts = _extract_combo_options(save_video_schema["codec"])
                    if "h264" in codec_opts:
                        sv_inputs["codec"] = "h264"
                    elif "auto" in codec_opts:
                        sv_inputs["codec"] = "auto"
        elif "codec" in save_video_schema:
            codec_opts = _extract_combo_options(save_video_schema["codec"])
            if "h264" in codec_opts:
                sv_inputs["codec"] = "h264"
            elif "auto" in codec_opts:
                sv_inputs["codec"] = "auto"
        add("17", "SaveVideo", sv_inputs)

        resolved_meta = {
            "job_id": job_id,
            "model": model_name,
            "model_role": "hybrid" if ("hybrid" in model_name.lower() or "fl2va" in model_name.lower()) else "ref2va",
            "clip": clip_name,
            "video_vae": video_vae,
            "audio_vae": audio_vae,
            "mode": params.mode,
            "duration_sec": params.duration_sec,
            "frame_count": length,
            "fps": FPS,
            "aspect": params.aspect,
            "resolution": params.resolution,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg": cfg,
            "sampler": sampler,
            "scheduler": scheduler,
            "seed": seed,
            "prompt": params.prompt,
            "audio_prompt": params.audio_prompt,
            "negative_prompt": params.negative_prompt,
            "has_first_frame": bool(params.first_frame_name),
            "has_last_frame": bool(params.last_frame_name),
        }
        return workflow, resolved_meta
