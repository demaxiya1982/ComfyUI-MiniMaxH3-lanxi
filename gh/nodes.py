from __future__ import annotations

import math
import os
import json
import logging
import gc
import shutil
import subprocess
import tempfile
import threading
import time

import folder_paths
import nodes
import torch
import comfy.model_management as model_management
from comfy_api.latest import ComfyExtension, io
from comfy_api.latest._input_impl import VideoFromFile
from comfy_extras import nodes_audio

from .conditioning import build_conditioning
from .core import align_frame_count_down
from .audio_ops import decode_av_latent
from .sampling import (
    DEFAULT_SAMPLER_NAME,
    DEFAULT_SCHEDULER_NAME,
    SAMPLER_OPTIONS,
    SCHEDULER_OPTIONS,
    setup_dual_clock_sampling_gh,
)
from .tiled_sampler import GoohaiMinimaxH3TiledSampler
from .latent_upscaler import GoohaiMinimaxH3LatentUpscaler
from ..refmod.nodes import load_visual_mods
from .long_video import (
    MAX_SEGMENTS,
    SEGMENT_TYPE,
    build_multi_plan,
    build_segment_bundle,
)

# Protocol of the "MiniMax H3 分段提示词输入（岚汐）" node from SwapMotion
# Studio. Decoded here (console side only) so this pack has no hard dependency
# on that plugin: the string is MARKER + JSON keyed by 1-based segment number.
SEGMENT_PROMPT_MARKER = "<<<MH3_SEGMENTS_V1>>>"


def decode_segment_prompts(text):
    """Return {1-based segment number: prompt} for the marked format, else None."""
    raw = str(text or "").strip()
    if not raw.startswith(SEGMENT_PROMPT_MARKER):
        return None
    body = raw[len(SEGMENT_PROMPT_MARKER):].strip()
    if not body:
        return {}
    try:
        data = json.loads(body)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    out = {}
    for key, value in data.items():
        try:
            number = int(str(key))
        except (TypeError, ValueError):
            continue
        prompt = str(value or "").strip()
        if 1 <= number <= MAX_SEGMENTS and prompt:
            out[number] = prompt
    return out


def apply_segment_prompts(plan, overrides):
    """Return (plan_copy, applied_numbers, skipped_numbers)."""
    segments = plan.get("segments") or []
    new_plan = dict(plan)
    new_segments = [dict(segment) for segment in segments]
    applied, skipped = [], []
    for number, prompt in sorted(overrides.items()):
        index = number - 1
        if 0 <= index < len(new_segments):
            new_segments[index]["prompt"] = prompt
            applied.append(number)
        else:
            skipped.append(number)
    new_plan["segments"] = new_segments
    return new_plan, applied, skipped


NODE_CATEGORY = "Goohai/MiniMax H3 Integration"
MOD_CATEGORY = "Goohai/MiniMax H3 Integration/RefMod"
MAX_REFMOD_SLOTS = 8
MAX_RESOLUTION = 16384
ASPECTS = {
    "adaptive": None,
    "16:9": 16 / 9,
    "9:16": 9 / 16,
    "3:2": 3 / 2,
    "2:3": 2 / 3,
    "4:3": 4 / 3,
    "3:4": 3 / 4,
    "1:1": 1.0,
    "21:9": 21 / 9,
}
DEFAULT_CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
DEFAULT_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
DEFAULT_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"


def _schedule_background_model_cleanup() -> None:
    """Unload ComfyUI models after AV decode has returned its outputs.

    This is intentionally detached from node execution: decoded tensors are
    already materialized, while downstream nodes remain free to continue. A
    tiny grace period lets ComfyUI publish the node outputs before the global
    model cache is released.
    """
    def cleanup() -> None:
        try:
            time.sleep(0.05)
            unload_all = getattr(model_management, "unload_all_models", None)
            if callable(unload_all):
                unload_all()
            empty_cache = getattr(model_management, "soft_empty_cache", None)
            if callable(empty_cache):
                empty_cache(force=True)
            gc.collect()
            logging.info("MiniMax H3 AV decode background model cleanup completed")
        except Exception:
            logging.exception("MiniMax H3 AV decode background model cleanup failed")

    threading.Thread(
        target=cleanup,
        name="minimax-h3-av-decode-cleanup",
        daemon=True,
    ).start()


def _files(content_type: str):
    return sorted(folder_paths.filter_files_content_types(os.listdir(folder_paths.get_input_directory()), [content_type]))


def _image_files():
    return _files("image")


def _video_files():
    return _files("video")


def _audio_files():
    return _files("audio")


def _uploaded_media(name, tooltip=None, hidden=False):
    """Store a custom-uploaded filename without Combo enum validation.

    The DOM panel owns the upload control.  A fixed upload Combo cannot
    represent an unused slot: ComfyUI validates every submitted Combo value,
    so the old ``(none)`` sentinel made the last empty media slots invalid.
    Empty strings are valid optional STRING values and are converted to None
    by the existing file loaders.
    """
    return io.String.Input(
        name,
        default="",
        optional=True,
        tooltip=tooltip,
        extra_dict={"hidden": True} if hidden else None,
    )


def _hidden_combo(name, options, default=None):
    return io.Combo.Input(
        name,
        options=options,
        default=default,
        extra_dict={"hidden": True},
    )


def _hidden_boolean(name, default):
    return io.Boolean.Input(name, default=default, extra_dict={"hidden": True})


def _hidden_float(name, default, minimum, maximum, step, round_value=None):
    return io.Float.Input(
        name,
        default=default,
        min=minimum,
        max=maximum,
        step=step,
        round=round_value,
        extra_dict={"hidden": True},
    )


def _hidden_int(name, default, minimum, maximum, step=1):
    return io.Int.Input(
        name,
        default=default,
        min=minimum,
        max=maximum,
        step=step,
        extra_dict={"hidden": True},
    )


def _coerce_int(value, default=0, minimum=None, maximum=None):
    """Accept legacy serialized widget values without leaking them downstream."""
    if value is None or value == "" or value == "(none)":
        result = int(default)
    else:
        try:
            result = int(float(value))
        except (TypeError, ValueError):
            result = int(default)
    if minimum is not None:
        result = max(int(minimum), result)
    if maximum is not None:
        result = min(int(maximum), result)
    return result


def _mode_model_number(mode):
    return 1 if mode == "all_reference" else 0


def _restore_ui_state(gh_state_json, main_mode, prompt, media_values):
    """Recover DOM-owned values from the workflow's serialized state."""
    if not gh_state_json or gh_state_json == "(none)":
        return main_mode, prompt, media_values
    try:
        state = json.loads(gh_state_json)
    except (TypeError, ValueError, json.JSONDecodeError):
        return main_mode, prompt, media_values
    if not isinstance(state, dict):
        return main_mode, prompt, media_values

    restored_mode = state.get("mode")
    if restored_mode in {"text_keyframes", "all_reference"}:
        main_mode = restored_mode

    prompts = state.get("prompts")
    if isinstance(prompts, dict) and isinstance(prompts.get(main_mode), str):
        prompt = prompts[main_mode]
    elif isinstance(state.get("prompt"), str):
        prompt = state["prompt"]

    # When the media list exists it is the source of truth, including removals.
    # This prevents stale hidden widget values from reviving deleted uploads.
    serialized_media = state.get("media")
    if isinstance(serialized_media, list):
        restored_media = {}
        for item in serialized_media:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            slot, entry = item
            if slot not in media_values or not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if isinstance(name, str) and name and name != "(none)":
                restored_media[slot] = name
        media_values = {name: restored_media.get(name, "") for name in media_values}

    return main_mode, prompt, media_values


def _serialized_first_visual_name(gh_state_json, mode):
    if not gh_state_json or gh_state_json == "(none)":
        return None
    try:
        state = json.loads(gh_state_json)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    media = dict(state.get("media", [])) if isinstance(state, dict) else {}
    if mode == "text_keyframes":
        ordered_slots = ["first_frame", "last_frame"]
    else:
        # Ref2VA presents videos before pictures, regardless of upload time.
        ordered_slots = [
            *(f"ref_video_{i}" for i in range(1, 4)),
            *(f"ref_image_{i}" for i in range(1, 10)),
        ]
    for slot in ordered_slots:
        entry = media.get(slot)
        if not isinstance(entry, dict) or entry.get("kind") not in {"image", "video"}:
            continue
        name = entry.get("name")
        if isinstance(name, str) and name and name != "(none)":
            return name
    return None


def _serialized_muted_video_slots(gh_state_json):
    if not gh_state_json or gh_state_json == "(none)":
        return set()
    try:
        state = json.loads(gh_state_json)
    except (TypeError, ValueError, json.JSONDecodeError):
        return set()
    media = state.get("media", []) if isinstance(state, dict) else []
    return {
        slot for slot, entry in media
        if isinstance(slot, str) and slot.startswith("ref_video_")
        and isinstance(entry, dict) and bool(entry.get("muted"))
    }


def _serialized_audio_trim_ranges(gh_state_json):
    """Return saved non-destructive audio selections keyed by media slot."""
    if not gh_state_json or gh_state_json == "(none)":
        return {}
    try:
        state = json.loads(gh_state_json)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    media = state.get("media", []) if isinstance(state, dict) else []
    ranges = {}
    for item in media:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        slot, entry = item
        if not isinstance(slot, str) or not isinstance(entry, dict) or entry.get("kind") != "audio":
            continue
        try:
            start = max(0.0, float(entry.get("trimStart", 0) or 0))
            raw_end = entry.get("trimEnd")
            end = float(raw_end) if raw_end is not None else None
        except (TypeError, ValueError):
            continue
        if end is not None and end > start:
            ranges[slot] = (start, end)
    return ranges


def _serialized_refmod_rows(gh_state_json, refmods_json=""):
    """Return the panel's ordered RefMod rows (``mod_1`` -> ``<Video 1>``).

    ``refmods_json`` is the hidden input the panel writes on every change.  The
    panel state is used as a fallback so a workflow saved by an older build (or
    one where the widget value was dropped) still restores its mods.
    """
    def as_list(value):
        if not value or value == "(none)":
            return None
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        return parsed if isinstance(parsed, list) else None

    rows = as_list(refmods_json)
    if rows is None and gh_state_json and gh_state_json != "(none)":
        try:
            state = json.loads(gh_state_json)
        except (TypeError, ValueError, json.JSONDecodeError):
            state = None
        if isinstance(state, dict):
            rows = state.get("mods") if isinstance(state.get("mods"), list) else None

    cleaned = []
    for item in (rows or [])[:MAX_REFMOD_SLOTS]:
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip().replace("\\", "/")
        if not name or name in {"(none)", "None"}:
            continue
        try:
            strength = float(item.get("strength", 1.0))
        except (TypeError, ValueError):
            strength = 1.0
        if not math.isfinite(strength):
            strength = 1.0
        try:
            count = int(item.get("count", item.get("visuals", 1)))
        except (TypeError, ValueError):
            count = 1
        cleaned.append({
            "name": name,
            "strength": max(0.0, min(1.0, strength)),
            "count": max(1, min(256, count)),
        })
    return cleaned


def _default_model(options, preferred):
    return preferred if preferred in options else (options[0] if options else None)


def _release_text_encoder(clip) -> None:
    """Best-effort CLIP-only VRAM release across ComfyUI versions."""
    patcher = getattr(clip, "patcher", None)
    unloaded = False
    try:
        if patcher is not None:
            unload = getattr(model_management, "unload_model_and_clones", None)
            if not callable(unload):
                # Compatibility with ComfyUI builds that used the older name.
                unload = getattr(model_management, "unload_model_clones", None)
            if callable(unload):
                unload(patcher)
                unloaded = True
    except Exception as exc:
        logging.warning("MiniMax H3 could not explicitly unload the text encoder: %s", exc)
    finally:
        if patcher is not None and not unloaded:
            try:
                # Last-resort targeted offload. Never unload every model here:
                # both VAEs are still required by downstream nodes.
                detach = getattr(patcher, "detach", None)
                if callable(detach):
                    detach()
            except Exception as exc:
                logging.warning("MiniMax H3 could not detach the text encoder: %s", exc)
        try:
            empty_cache = getattr(model_management, "soft_empty_cache", None)
            if callable(empty_cache):
                empty_cache()
        except Exception as exc:
            logging.warning("MiniMax H3 could not clear released text-encoder cache: %s", exc)


def _round32(value: float) -> int:
    return max(32, int(value / 32 + 0.5) * 32)


def calculate_canvas(aspect: str, megapixels: float, source_width=None, source_height=None):
    ratio = ASPECTS.get(aspect, ASPECTS["16:9"])
    if ratio is None:
        try:
            ratio = float(source_width) / float(source_height)
        except (TypeError, ValueError, ZeroDivisionError):
            ratio = ASPECTS["16:9"]
    area = max(0.05, float(megapixels)) * 1024 * 1024
    # Round both axes independently from the requested aspect ratio. Using
    # area / rounded_width makes even 1:1 drift after the second rounding.
    width = _round32((area * ratio) ** 0.5)
    height = _round32((area / ratio) ** 0.5)
    if ratio == 1.0:
        height = width
    return min(MAX_RESOLUTION, width), min(MAX_RESOLUTION, height)


def calculate_length(duration_seconds: float) -> int:
    requested_frames = max(5, round(float(duration_seconds) * 24))
    return requested_frames + (5 - (requested_frames % 17)) % 17


def _load_image_file(value):
    if not value or value == "(none)":
        return None
    image, _mask = nodes.LoadImage().load_image(value)
    return image


def _load_audio_file(value):
    if not value or value == "(none)":
        return None
    try:
        return nodes_audio.LoadAudio.load(value)[0]
    except Exception as primary_error:
        # ComfyUI's PyAV loader can reject otherwise usable files (notably
        # some FLAC encoders or files containing a damaged metadata/frame
        # block).  Decode through FFmpeg to a plain PCM WAV as a compatibility
        # fallback.  This also broadens support to common formats such as
        # M4A/AAC, OGG/Opus, WMA and AIFF without changing H3's AUDIO contract.
        source_path = folder_paths.get_annotated_filepath(value)
        try:
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                import imageio_ffmpeg
                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

            with tempfile.TemporaryDirectory(prefix="minimax_h3_audio_") as temp_dir:
                wav_path = os.path.join(temp_dir, "decoded.wav")
                process = subprocess.run(
                    [
                        ffmpeg,
                        "-hide_banner", "-loglevel", "error", "-y",
                        "-fflags", "+discardcorrupt", "-err_detect", "ignore_err",
                        "-i", source_path,
                        "-vn", "-map", "0:a:0",
                        "-c:a", "pcm_s16le", wav_path,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if process.returncode != 0 or not os.path.isfile(wav_path):
                    details = (process.stderr or "").strip()[-1200:]
                    raise RuntimeError(details or f"FFmpeg exited with code {process.returncode}")
                waveform, sample_rate = nodes_audio.load(wav_path)
                logging.info(
                    "MiniMax H3 decoded audio through FFmpeg compatibility fallback: %s",
                    os.path.basename(source_path),
                )
                return {"waveform": waveform.unsqueeze(0), "sample_rate": sample_rate}
        except Exception as fallback_error:
            raise RuntimeError(
                f"无法解码音频 {os.path.basename(str(source_path))}。"
                "节点支持常见音频格式，但该文件可能已损坏、扩展名与实际编码不符，"
                "或当前环境缺少可用的 FFmpeg。"
                f"\nComfyUI/PyAV: {primary_error}"
                f"\nFFmpeg fallback: {fallback_error}"
            ) from fallback_error


def _trim_audio_to_duration(audio, duration_seconds):
    """Return a same-rate AUDIO value exactly matching the requested duration."""
    if audio is None:
        return None
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    sample_count = max(1, round(float(duration_seconds) * sample_rate))
    trimmed = waveform[..., :sample_count]
    if trimmed.shape[-1] < sample_count:
        trimmed = torch.nn.functional.pad(trimmed, (0, sample_count - trimmed.shape[-1]))
    return {"waveform": trimmed, "sample_rate": sample_rate}


def _apply_audio_selection(audio, selection):
    """Slice an AUDIO value by a saved UI range without changing its rate."""
    if audio is None or not selection:
        return audio
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    start_seconds, end_seconds = selection
    start_sample = max(0, min(waveform.shape[-1], round(float(start_seconds) * sample_rate)))
    end_sample = max(start_sample + 1, min(waveform.shape[-1], round(float(end_seconds) * sample_rate)))
    return {"waveform": waveform[..., start_sample:end_sample], "sample_rate": sample_rate}


def _sample_video_frames(frames, source_fps, target_frames):
    """Convert the source to 24fps without changing playback speed.

    The caller supplies H3's maximum target frame count. Longer references are
    clipped to that window, while shorter references keep their own duration
    instead of repeating their final frame to fill the generated-video length.
    """
    if frames is None or frames.shape[0] <= 1:
        return frames
    source_fps = float(source_fps or 0)
    requested = max(1, int(target_frames))
    # Keep the old helper contract for direct callers that pass a legacy FPS
    # value. The node itself passes the calculated target frame count.
    if requested <= 30:
        target_fps = requested
        duration = min(frames.shape[0] / source_fps, 360 / 24) if source_fps > 0 else 0
        target_frames = min(360, max(48, round(duration * target_fps)))
        if source_fps <= 0:
            sampled = frames[:target_frames]
        else:
            source_end = min(frames.shape[0] - 1, max(0, math.ceil(duration * source_fps) - 1))
            indices = torch.linspace(0, source_end, target_frames).round().long()
            return frames[indices]
    else:
        if source_fps > 0:
            source_duration_frames = max(1, round(frames.shape[0] * 24 / source_fps))
            target_frames = min(requested, source_duration_frames)
        else:
            target_frames = min(requested, frames.shape[0])
    if source_fps <= 0:
        source_indices = torch.arange(target_frames, dtype=torch.long)
    else:
        # Preserve source playback rate: 60fps -> 24fps drops frames at the
        # 24fps cadence; 12fps -> 24fps repeats source frames at that cadence.
        source_indices = torch.floor(torch.arange(target_frames, dtype=torch.float32) * source_fps / 24).long()
    source_indices = source_indices.clamp(max=frames.shape[0] - 1)
    return frames[source_indices][:target_frames]


def _load_video_frames(value, target_frames):
    if not value or value == "(none)":
        return None, None
    path = folder_paths.get_annotated_filepath(value)
    components = VideoFromFile(path).get_components()
    frames = components.images
    frames = _sample_video_frames(frames, components.frame_rate, target_frames)
    return frames, components.audio


class MiniMaxH3IntegrationGH(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        image_files = _image_files()
        video_files = _video_files()
        audio_files = _audio_files()
        return io.Schema(
            node_id="LanxiH3Studio",
            display_name="MiniMaxH3长视频操作台（lanxi)",
            category=NODE_CATEGORY,
            description="Integrated MiniMax H3 conditioning input. The diffusion model remains external.",
            inputs=[
                _hidden_combo("main_mode", ["text_keyframes", "all_reference", "multi_segment"], "text_keyframes"),
                io.Combo.Input(
                    "clip_name",
                    options=folder_paths.get_filename_list("text_encoders"),
                    default=_default_model(folder_paths.get_filename_list("text_encoders"), DEFAULT_CLIP),
                ),
                io.Combo.Input(
                    "video_vae_name",
                    options=folder_paths.get_filename_list("vae"),
                    default=_default_model(folder_paths.get_filename_list("vae"), DEFAULT_VIDEO_VAE),
                ),
                io.Combo.Input(
                    "audio_vae_name",
                    options=folder_paths.get_filename_list("vae"),
                    default=_default_model(folder_paths.get_filename_list("vae"), DEFAULT_AUDIO_VAE),
                ),
                io.Combo.Input("aspect", options=list(ASPECTS), default="adaptive"),
                io.Float.Input("megapixels", default=0.5, min=0.2, max=2.0, step=0.1, round=0.1),
                io.Combo.Input(
                    "ref_image_size",
                    options=["match", "1.2x", "1.5x", "2x", "max"],
                    default="match",
                ),
                io.Combo.Input(
                    "audio_mode",
                    options=["lock_source", "reference_only", "native"],
                    default="lock_source",
                ),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, default="", extra_dict={"hidden": True}),
                _uploaded_media("first_frame", tooltip="Optional first frame", hidden=True),
                _uploaded_media("last_frame", tooltip="Optional last frame", hidden=True),
                _uploaded_media("hybrid_audio", tooltip="Optional audio for keyframe Hybrid", hidden=True),
                _uploaded_media("ref_image_1", hidden=True),
                _uploaded_media("ref_image_2", hidden=True),
                _uploaded_media("ref_image_3", hidden=True),
                _uploaded_media("ref_image_4", hidden=True),
                _uploaded_media("ref_image_5", hidden=True),
                _uploaded_media("ref_image_6", hidden=True),
                _uploaded_media("ref_image_7", hidden=True),
                _uploaded_media("ref_image_8", hidden=True),
                _uploaded_media("ref_image_9", hidden=True),
                _uploaded_media("ref_video_1", hidden=True),
                _uploaded_media("ref_video_2", hidden=True),
                _uploaded_media("ref_video_3", hidden=True),
                _uploaded_media("ref_audio_1", hidden=True),
                _uploaded_media("ref_audio_2", hidden=True),
                _uploaded_media("ref_audio_3", hidden=True),
                _hidden_combo("task_type", ["auto", "t2va", "i2va", "l2va", "fl2va", "ref2va", "hybrid"], "auto"),
                _hidden_float("audio_denoise_strength", 0.0, 0.0, 1.0, 0.01, 0.01),
                # Match T8: 1 selects the first audio; 0 disables remapping.
                _hidden_int("drive_audio_ordinal", 1, 0, 6),
                _hidden_boolean("strict_prompt_tags", True),
                # Keep this last so adding persistence does not shift legacy
                # widgets_values positions for any existing input.
                io.String.Input("gh_state_json", default="", optional=True, extra_dict={"hidden": True}),
                # Ordered RefMod rows written by the panel.  mod_1 -> <Video 1>,
                # mod_2 -> <Video 2>, ...; the panel is the source of truth and
                # this hidden widget is what gets serialized into the prompt.
                io.String.Input(
                    "refmods_json",
                    default="",
                    optional=True,
                    extra_dict={"hidden": True},
                    tooltip="Ordered RefMod list bound to <Video n> tags (managed by the panel)",
                ),
                io.String.Input(
                    "segments_json",
                    default="",
                    optional=True,
                    extra_dict={"hidden": True},
                    tooltip="Long-video segment table (managed by the panel; 1-8 segments)",
                ),
                # Keep new inputs after every legacy widget so old workflow
                # widget-value positions remain unchanged.
                io.String.Input(
                    "prompt_override",
                    display_name="Prompt",
                    optional=True,
                    force_input=True,
                    tooltip="Optional upstream prompt; overrides the local prompt editor when connected",
                ),
            ],
            # The adapter stays the only expansion node for the private
            # "MiniMax" socket; the merged RefMod list is exposed separately so
            # it can also drive Apply/TextEncode/Save nodes.
            outputs=[
                io.Custom(SEGMENT_TYPE).Output(
                    display_name="segments",
                    tooltip="Long-video segment plan; connect to the long-video sampler",
                ),
            ],
        )

    @classmethod
    def execute(cls, main_mode, aspect, megapixels, clip_name, video_vae_name, audio_vae_name,
                prompt, first_frame, last_frame, hybrid_audio, ref_image_1, ref_image_2, ref_image_3,
                ref_image_4, ref_image_5, ref_image_6, ref_image_7, ref_image_8, ref_image_9,
                ref_video_1, ref_video_2, ref_video_3, ref_audio_1, ref_audio_2, ref_audio_3,
                task_type, audio_mode, audio_denoise_strength,
                drive_audio_ordinal, strict_prompt_tags, ref_image_size,
                gh_state_json="", refmods_json="", segments_json="", prompt_override=None):
        preview, plan_mods, plan = build_multi_plan(
            aspect=aspect, megapixels=megapixels, segments_json=segments_json,
            clip_name=clip_name, video_vae_name=video_vae_name,
            audio_vae_name=audio_vae_name, audio_mode=audio_mode,
            audio_denoise_strength=audio_denoise_strength,
            strict_prompt_tags=strict_prompt_tags, ref_image_size=ref_image_size,
        )
        # "MiniMax H3 分段提示词输入（岚汐）" (SwapMotion Studio) outputs a
        # marked string keyed by 1-based segment number. Apply it here so the
        # console's segments output already carries the right prompts, and
        # rebuild the preview conditioning which was encoded from the panel.
        node_prompts = decode_segment_prompts(prompt_override) if prompt_override else None
        if node_prompts:
            plan, applied, skipped = apply_segment_prompts(plan, node_prompts)
            start_index = int(plan["range"]["start"]) - 1
            try:
                rebuilt = build_segment_bundle(plan, start_index, clip=plan.get("clip"))
                plan["preview"] = {"index": start_index, "bundle": rebuilt}
            except Exception as exc:  # noqa: BLE001 - preview is optional
                plan["preview"] = None
                logging.warning("segmented prompt override: preview rebuild failed: %s", exc)
            logging.info(
                "segmented prompt override: applied to %d segment(s), skipped %s",
                len(applied), skipped,
            )
        return io.NodeOutput(plan)
        # ComfyUI can replay an older hidden-widget snapshot as the literal
        # string "(none)". T8 treats this control as an int, with 0 disabling
        # remapping, so normalize it before calling the shared conditioning.
        drive_audio_ordinal = _coerce_int(drive_audio_ordinal, default=1, minimum=0, maximum=6)
        media_values = {
            "first_frame": first_frame, "last_frame": last_frame, "hybrid_audio": hybrid_audio,
            "ref_image_1": ref_image_1, "ref_image_2": ref_image_2, "ref_image_3": ref_image_3,
            "ref_image_4": ref_image_4, "ref_image_5": ref_image_5, "ref_image_6": ref_image_6,
            "ref_image_7": ref_image_7, "ref_image_8": ref_image_8, "ref_image_9": ref_image_9,
            "ref_video_1": ref_video_1, "ref_video_2": ref_video_2, "ref_video_3": ref_video_3,
            "ref_audio_1": ref_audio_1, "ref_audio_2": ref_audio_2, "ref_audio_3": ref_audio_3,
        }
        main_mode, prompt, media_values = _restore_ui_state(
            gh_state_json, main_mode, prompt, media_values
        )
        if prompt_override is not None:
            prompt = str(prompt_override)
        first_frame = media_values["first_frame"]
        last_frame = media_values["last_frame"]
        hybrid_audio = media_values["hybrid_audio"]
        ref_image_1, ref_image_2, ref_image_3 = (media_values[f"ref_image_{i}"] for i in range(1, 4))
        ref_image_4, ref_image_5, ref_image_6 = (media_values[f"ref_image_{i}"] for i in range(4, 7))
        ref_image_7, ref_image_8, ref_image_9 = (media_values[f"ref_image_{i}"] for i in range(7, 10))
        ref_video_1, ref_video_2, ref_video_3 = (media_values[f"ref_video_{i}"] for i in range(1, 4))
        ref_audio_1, ref_audio_2, ref_audio_3 = (media_values[f"ref_audio_{i}"] for i in range(1, 4))
        # RefMod rows are ordered by the panel; row 1 is <Video 1>.
        refmod_rows = _serialized_refmod_rows(gh_state_json, refmods_json)
        refmod_note = ""
        if refmod_rows and main_mode != "all_reference":
            refmod_rows = []
            refmod_note = (
                "RefMods were kept in the workflow but not applied: they bind to "
                "<Video n> and require All-purpose reference mode, so the mods "
                "output is empty in this mode."
            )
        ref_mods = load_visual_mods(refmod_rows) if refmod_rows else []
        audio_trim_ranges = _serialized_audio_trim_ranges(gh_state_json)
        first = _load_image_file(first_frame)
        last = _load_image_file(last_frame)
        hybrid = _apply_audio_selection(
            _load_audio_file(hybrid_audio), audio_trim_ranges.get("hybrid_audio")
        )
        # Hybrid uses the same H3-aligned timeline for the mux track, target
        # audio latent, and reference-audio condition. This prevents a longer
        # source file from giving the reference condition a different clock.
        effective_duration = calculate_length(duration_seconds) / 24.0
        hybrid = _trim_audio_to_duration(hybrid, effective_duration)
        # The dedicated Hybrid upload is the GH equivalent of T8's first
        # autogrow ref_audio input. Keep it as a reference and also provide it
        # as the internal drive track so Hybrid works without an <Audio N> tag.
        refs = {
            f"ref_image_{i}": loaded
            for i, value in enumerate(
                [ref_image_1, ref_image_2, ref_image_3, ref_image_4, ref_image_5,
                 ref_image_6, ref_image_7, ref_image_8, ref_image_9],
                1,
            )
            if (loaded := _load_image_file(value)) is not None
        }
        ref_videos, video_audio = {}, {}
        muted_video_slots = _serialized_muted_video_slots(gh_state_json)
        for i, value in enumerate([ref_video_1, ref_video_2, ref_video_3], 1):
            # Sample at the source playback rate through H3's complete aligned
            # timeline (e.g. 124 frames / 5.167s for a displayed 5s).
            frames, soundtrack = _load_video_frames(value, calculate_length(duration_seconds))
            if frames is not None:
                ref_videos[f"ref_video_{i}"] = frames
                if soundtrack is not None and f"ref_video_{i}" not in muted_video_slots:
                    # Keep paired audio on the reference video's own retained
                    # timeline. A short reference must not grow to the target
                    # generation duration through audio padding either.
                    reference_duration = align_frame_count_down(int(frames.shape[0])) / 24.0
                    video_audio[f"ref_video_audio_{i}"] = _trim_audio_to_duration(
                        soundtrack, reference_duration
                    )
        audios = [
            _trim_audio_to_duration(
                _apply_audio_selection(
                    _load_audio_file(value), audio_trim_ranges.get(f"ref_audio_{index}")
                ),
                effective_duration,
            )
            for index, value in enumerate([ref_audio_1, ref_audio_2, ref_audio_3], 1)
        ]
        audios = {f"ref_audio_{i}": value for i, value in enumerate(audios, 1) if value is not None}
        ordered_drive_audios = [
            video_audio[f"ref_video_audio_{i}"]
            for i in range(1, 4)
            if f"ref_video_audio_{i}" in video_audio
        ] + list(audios.values())
        if (
            main_mode == "all_reference"
            and audio_mode == "lock_source"
            and drive_audio_ordinal == 0
            and ordered_drive_audios
        ):
            drive_audio_ordinal = 1
        selected_drive_audio = (
            ordered_drive_audios[drive_audio_ordinal - 1]
            if main_mode == "all_reference" and 0 < drive_audio_ordinal <= len(ordered_drive_audios)
            else None
        )
        internal_drive_audio = hybrid if main_mode == "text_keyframes" and hybrid is not None else selected_drive_audio

        visual_source = None
        serialized_first_visual = _serialized_first_visual_name(gh_state_json, main_mode)
        if main_mode == "text_keyframes":
            if serialized_first_visual and first_frame == serialized_first_visual:
                visual_source = first
            elif serialized_first_visual and last_frame == serialized_first_visual:
                visual_source = last
            else:
                visual_source = first if first is not None else last
        else:
            if serialized_first_visual:
                for slot, filename in ((f"ref_video_{i}", value) for i, value in enumerate(
                    [ref_video_1, ref_video_2, ref_video_3], 1
                )):
                    if filename == serialized_first_visual:
                        visual_source = ref_videos.get(slot)
                        break
                if visual_source is None:
                    for slot, filename in ((f"ref_image_{i}", value) for i, value in enumerate(
                        [ref_image_1, ref_image_2, ref_image_3, ref_image_4, ref_image_5, ref_image_6, ref_image_7, ref_image_8, ref_image_9], 1
                    )):
                        if filename == serialized_first_visual:
                            visual_source = refs.get(slot)
                            break
            ordered_visual_values = [
                ref_videos.get(f"ref_video_{i}") for i in range(1, 4)
            ] + [
                refs.get(f"ref_image_{i}") for i in range(1, 10)
            ]
            for value in (() if visual_source is not None else ordered_visual_values):
                if value is not None:
                    visual_source = value
                    break
        if visual_source is not None:
            source_height, source_width = int(visual_source.shape[1]), int(visual_source.shape[2])
        else:
            # RefMods do not expose pixel dimensions to the panel, so keep the
            # adaptive canvas fallback in sync with what the UI displays.
            source_width = source_height = None
        width, height = calculate_canvas(aspect, megapixels, source_width, source_height)
        length = calculate_length(duration_seconds)
        clip = nodes.CLIPLoader().load_clip(clip_name, "minimax")[0]
        video_vae = nodes.VAELoader().load_vae(video_vae_name)[0]
        audio_vae = nodes.VAELoader().load_vae(audio_vae_name)[0]

        if main_mode == "text_keyframes":
            refs, ref_videos, video_audio = {}, {}, {}
            audios = {"ref_audio_1": hybrid} if hybrid is not None else {}
        elif main_mode == "all_reference":
            # Keep keyframe uploads in the workflow state so switching back
            # does not lose them, but do not feed them into Ref2VA execution.
            first, last, hybrid = None, None, None
        elif hybrid is not None:
            audios["ref_audio_1"] = hybrid

        # Only keyframe Hybrid has an internal drive track. Reference-only
        # mode must always let the model generate audio.
        if internal_drive_audio is None:
            audio_mode = "native"
        is_original_audio = audio_mode == "lock_source"
        effective_duration = length / 24.0
        final_audio = _trim_audio_to_duration(internal_drive_audio, effective_duration)

        try:
            result = build_conditioning(
                clip, video_vae, audio_vae, prompt, width, height, length,
                "auto", audio_mode, audio_denoise_strength, True,
                strict_prompt_tags, ref_image_size, internal_drive_audio, final_audio,
                first, last, refs, ref_videos, video_audio, audios,
                ref_mods=ref_mods,
            )
        finally:
            _release_text_encoder(clip)
            clip = None
        bundle = {
            "positive": result[0], "av_latent": result[1], "mux_audio": result[2],
            "conditioned_prompt": result[3], "media_map_json": result[4], "report": result[5],
            "video_vae": video_vae, "audio_vae": audio_vae,
            "width": width, "height": height, "length": length,
            "duration_seconds": duration_seconds, "resolved_mode": main_mode,
            "is_original_audio": is_original_audio,
            "refmods": ref_mods,
        }
        if refmod_note:
            bundle["report"] = f"{bundle['report']}\nwarning: {refmod_note}"
        return io.NodeOutput(bundle, ref_mods, None)


class MiniMaxH3IntegrationAdapterGH(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3IntegrationAdapterGH",
            category=NODE_CATEGORY,
            inputs=[io.Custom("MiniMax").Input("integration", display_name="<")],
            outputs=[
                io.Conditioning.Output("positive"), io.Latent.Output("av_latent"),
                io.Vae.Output("video_vae"), io.Vae.Output("audio_vae"), io.Int.Output("models number"),
                io.Audio.Output("mux_audio"), io.Boolean.Output("is_original_audio"),
                io.String.Output("conditioned_prompt"),
                io.String.Output("media_map_json"), io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, integration):
        return io.NodeOutput(
            integration["positive"], integration["av_latent"],
            integration["video_vae"], integration["audio_vae"],
            _mode_model_number(integration.get("resolved_mode")),
            integration["mux_audio"], bool(integration.get("is_original_audio", False)),
            integration["conditioned_prompt"],
            integration["media_map_json"], integration["report"],
        )


class LanxiH3StudioUnpack(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LanxiH3StudioUnpack",
            display_name="MiniMax H3 操作台输出拆分（lanxi）",
            description=(
                "把长视频操作台的 segments 拆成独立输出口：视频 VAE、音频 VAE、CLIP、"
                "已编码的正向/负向 conditioning 和画布尺寸。接 H3 Upscale Video 等"
                "后处理节点时无需再单独放 Load VAE 和 CLIP Text Encode。"
                "正向 conditioning 已剥离参考图/视频注入，只保留文本，适合精修。"
            ),
            category=NODE_CATEGORY,
            inputs=[
                io.Custom(SEGMENT_TYPE).Input(
                    "segments", display_name="segments",
                    tooltip="接长视频操作台的 segments 输出。",
                ),
            ],
            outputs=[
                io.Vae.Output("video_vae", display_name="video_vae"),
                io.Vae.Output("audio_vae", display_name="audio_vae"),
                io.Clip.Output("clip", display_name="clip"),
                io.Conditioning.Output("positive", display_name="positive"),
                io.Conditioning.Output("negative", display_name="negative"),
                io.Int.Output("width", display_name="width"),
                io.Int.Output("height", display_name="height"),
            ],
        )

    @classmethod
    def execute(cls, segments):
        if not isinstance(segments, dict) or "video_vae" not in segments:
            raise ValueError(
                "LanxiH3StudioUnpack: 输入无效，请把长视频操作台的 segments 输出接进来。"
            )
        plan = segments
        video_vae = plan["video_vae"]
        audio_vae = plan["audio_vae"]
        width = int(plan.get("width") or 0)
        height = int(plan.get("height") or 0)

        bundle = (plan.get("preview") or {}).get("bundle") or {}
        raw_positive = bundle.get("positive")
        if not raw_positive:
            raise ValueError(
                "LanxiH3StudioUnpack: 操作台尚未生成 conditioning，请确认至少有一段有效提示词。"
            )

        # The console's conditioning carries minimax_* injections (reference
        # pictures/videos/audio, keyframes, frame count). Those need their
        # matching latent and confuse a refine-only pass such as H3 Upscale
        # Video, so strip them and keep the pure text embedding.
        positive = []
        for item in raw_positive:
            embedding = item[0]
            meta = dict(item[1]) if len(item) > 1 else {}
            clean_meta = {
                key: value for key, value in meta.items()
                if not str(key).startswith("minimax_")
            }
            positive.append([embedding, clean_meta])

        # Refine negative is an ordinary empty-prompt encoding. cfg=1 ignores
        # it, but the port is required by the downstream node.
        clip = plan.get("clip")
        if clip is None:
            clip = nodes.CLIPLoader().load_clip(
                plan.get("clip_name") or DEFAULT_CLIP, "minimax"
            )[0]
        negative = clip.encode_from_tokens_scheduled(clip.tokenize(""))

        return io.NodeOutput(
            video_vae, audio_vae, clip, positive, negative, width, height
        )


class MiniMaxH3DualClockT8GH(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3DualClockT8GH",
            display_name="MiniMax H3 Dual Clock - T8（lanxi）",
            description=(
                "Independent MiniMax H3 dual-clock sampler with clean locked-audio "
                "compatibility for current ComfyUI. Based on the T8 dual-clock design."
            ),
            category=NODE_CATEGORY,
            inputs=[
                io.Model.Input("model"),
                io.Latent.Input("av_latent"),
                io.Int.Input("steps", default=4, min=1, max=1000),
                io.Float.Input(
                    "shift_video", default=12.0, min=0.01, max=100.0, step=0.01, advanced=True
                ),
                io.Float.Input(
                    "shift_audio", default=3.0, min=0.01, max=100.0, step=0.01, advanced=True
                ),
                io.Combo.Input(
                    "sampler_name",
                    options=SAMPLER_OPTIONS,
                    default=DEFAULT_SAMPLER_NAME,
                    optional=True,
                ),
                io.Combo.Input(
                    "scheduler",
                    options=SCHEDULER_OPTIONS,
                    default=DEFAULT_SCHEDULER_NAME,
                    optional=True,
                ),
            ],
            outputs=[
                io.Model.Output("model"),
                io.Sampler.Output("sampler"),
                io.Sigmas.Output("sigmas"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        av_latent,
        steps,
        shift_video,
        shift_audio,
        sampler_name=DEFAULT_SAMPLER_NAME,
        scheduler=DEFAULT_SCHEDULER_NAME,
    ):
        return io.NodeOutput(*setup_dual_clock_sampling_gh(
            model,
            av_latent,
            steps,
            shift_video,
            shift_audio,
            sampler_name,
            scheduler,
        ))


class MiniMaxH3AVDecodeT8GH(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AVDecodeT8GH",
            display_name="MiniMax H3 AV Decode - T8（lanxi）",
            description=(
                "Independent MiniMax H3 joint video/audio latent decoder. "
                "Interface follows the original T8 AV Decode design."
            ),
            category=NODE_CATEGORY,
            inputs=[
                io.Latent.Input("av_latent"),
                io.Vae.Input("video_vae"),
                io.Vae.Input("audio_vae"),
            ],
            outputs=[
                io.Image.Output("frames"),
                io.Audio.Output("generated_audio"),
                io.Latent.Output("video_latent"),
                io.Latent.Output("audio_latent"),
            ],
        )

    @classmethod
    def execute(cls, av_latent, video_vae, audio_vae):
        outputs = decode_av_latent(av_latent, video_vae, audio_vae)
        _schedule_background_model_cleanup()
        return io.NodeOutput(*outputs)


class MiniMaxH3IntegrationExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            MiniMaxH3IntegrationGH,
            MiniMaxH3IntegrationAdapterGH,
            LanxiH3StudioUnpack,
            MiniMaxH3DualClockT8GH,
            MiniMaxH3AVDecodeT8GH,
            GoohaiMinimaxH3TiledSampler,
            GoohaiMinimaxH3LatentUpscaler,
        ]


def comfy_entrypoint():
    return MiniMaxH3IntegrationExtension()

