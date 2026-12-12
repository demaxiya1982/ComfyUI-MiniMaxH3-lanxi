from __future__ import annotations

import ast
import inspect
import math
import textwrap
from pathlib import Path

import torch

import node_helpers
from comfy.ldm.minimax.model import PackedLayout
from comfy.model_base import MiniMaxH3 as MiniMaxH3BaseModel

from .core import (
    CANVAS_MULTIPLE,
    FPS,
    align_frame_count_down,
    empty_av_latent,
    encode_audio_once,
    fit_audio_latent,
    nested_av_parts,
    replace_audio_latent,
    resize_image,
    sorted_autogrow_items,
    sorted_autogrow_values,
)
from .prompt_tags import media_map_json, pack_media_tag_ordinals, prepare_prompt


HYBRID_KEYFRAME_SENTINEL = "t8_keyframe_latent"
MAX_REFERENCE_IMAGE_PIXELS = 4 * 1024 * 1024
MIN_REFERENCE_VIDEO_PIXELS = 300_000
MAX_REFERENCE_VIDEO_PIXELS = 1_600_000
REFS_OVERWRITE = "refs_overwrite"
KEYFRAME_REF_CONCAT = "concat"


def _const_str(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Index):
        return _const_str(node.value)
    return None


def _is_payload_cond_video_latents(target) -> bool:
    return (
        isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id == "payload"
        and _const_str(target.slice) == "cond_video_latents"
    )


def _listcomp_iter_name(node):
    if not isinstance(node, ast.ListComp) or not node.generators:
        return None
    iterator = node.generators[0].iter
    return iterator.id if isinstance(iterator, ast.Name) else None


def method_source_from_file(path, class_name="MiniMaxH3", method_name="extra_conds") -> str:
    text = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != class_name:
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == method_name:
                segment = ast.get_source_segment(text, item)
                if segment:
                    return segment
    raise RuntimeError(f"{class_name}.{method_name} was not found in {path}")


def extra_conds_source_from_file(path) -> str:
    return method_source_from_file(path, method_name="extra_conds")


def _cond_video_latents_value(node):
    """Extract the value assigned to cond_video_latents from an AST node.

    Older ComfyUI builds assign ``payload["cond_video_latents"] = ...`` inside
    extra_conds; newer builds return a dict from ``_cond_latents`` whose
    ``"cond_video_latents"`` key holds the value.  Both shapes are handled.
    """
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if _is_payload_cond_video_latents(target):
                return node.value
    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            if _const_str(key) == "cond_video_latents":
                return value
    return None


def _policy_from_cond_latents_value(value) -> str:
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
        return KEYFRAME_REF_CONCAT
    iter_name = _listcomp_iter_name(value)
    if iter_name == "refs":
        return REFS_OVERWRITE
    if iter_name in {"keyframes", "kf", "keyframe"}:
        return "keyframes_only"
    if isinstance(value, ast.Name) and value.id in {"refs", "ref_latents"}:
        return REFS_OVERWRITE
    return "unknown"


def _classify_source(source: str) -> str:
    # inspect.getsource()/get_source_segment() return indented method bodies.
    # Without dedent, ast.parse raises IndentationError (a SyntaxError subclass)
    # and the caller silently falls back to "unknown" on every build.
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return "unknown"

    candidates = []
    for node in ast.walk(tree):
        value = _cond_video_latents_value(node)
        if value is not None:
            candidates.append((getattr(node, "lineno", 0), getattr(node, "col_offset", 0), value))
    candidates.sort(key=lambda item: (item[0], item[1]))

    last_policy = "unknown"
    for _, _, value in candidates:
        policy = _policy_from_cond_latents_value(value)
        if policy != "unknown":
            last_policy = policy
    return last_policy


def classify_cond_video_latents_policy(source: str, helper_source: str | None = None) -> str:
    """Classify how this ComfyUI build fills cond_video_latents with keyframes + refs.

    ``source`` is the MiniMaxH3.extra_conds body.  Recent builds delegate the
    actual assembly to ``MiniMaxH3._cond_latents``; pass that body as
    ``helper_source`` so delegation is classified too.
    """
    policy = _classify_source(source)
    if policy == "unknown" and helper_source:
        policy = _classify_source(helper_source)
    return policy


def _live_extra_conds_source() -> str | None:
    try:
        return inspect.getsource(inspect.unwrap(MiniMaxH3BaseModel.extra_conds))
    except (OSError, TypeError):
        return None


def _installed_extra_conds_source() -> str | None:
    try:
        import comfy.model_base as model_base
    except Exception:
        return None
    try:
        return extra_conds_source_from_file(inspect.getfile(model_base))
    except Exception:
        return None


def _live_cond_latents_source() -> str | None:
    fn = getattr(MiniMaxH3BaseModel, "_cond_latents", None)
    if fn is None:
        return None
    try:
        return inspect.getsource(inspect.unwrap(fn))
    except (OSError, TypeError):
        return None


def _installed_cond_latents_source() -> str | None:
    try:
        import comfy.model_base as model_base
    except Exception:
        return None
    try:
        return method_source_from_file(
            inspect.getfile(model_base), method_name="_cond_latents"
        )
    except Exception:
        return None


def _assert_sentinel_is_ignored_by_packed_layout() -> None:
    keyframe = {"resolved_frame_index": 0, "latent": torch.zeros(1)}
    baseline = PackedLayout(1, 2, 2, 2, 1, keyframes=[keyframe], frame_count=5)
    hybrid = PackedLayout(
        1,
        2,
        2,
        2,
        1,
        keyframes=[keyframe],
        refs=[{"kind": HYBRID_KEYFRAME_SENTINEL, "latent": torch.zeros(1)}],
        frame_count=5,
    )
    if baseline.segments != hybrid.segments or baseline.seq_len != hybrid.seq_len:
        raise RuntimeError(
            "This ComfyUI build changed MiniMax H3 PackedLayout reference handling; "
            "the T8 exact-keyframe + reference compatibility path is disabled to prevent corrupt conditioning."
        )


def assert_hybrid_layout_contract() -> str:
    """Return the live Hybrid packing policy, or fail if it cannot be used safely.

    RH / current ComfyUI still overwrites keyframe cond latents with the ref latent
    list when both payloads are present. The T8 sentinel then restores keyframe
    tensors in that list while PackedLayout ignores the unknown ref kind.

    The check is semantic (AST of extra_conds), not a brittle source substring, so
    formatting or comments in ComfyUI no longer disable Hybrid.
    """
    sources = [
        (_live_extra_conds_source(), _live_cond_latents_source()),
        (_installed_extra_conds_source(), _installed_cond_latents_source()),
    ]
    policy = "unknown"
    for source, helper in sources:
        if not source:
            continue
        policy = classify_cond_video_latents_policy(source, helper)
        if policy != "unknown":
            break

    if policy == REFS_OVERWRITE:
        _assert_sentinel_is_ignored_by_packed_layout()
        return REFS_OVERWRITE
    if policy == KEYFRAME_REF_CONCAT:
        return KEYFRAME_REF_CONCAT
    raise RuntimeError(
        "This ComfyUI build changed MiniMax H3 ref/keyframe latent assembly; "
        "the T8 Hybrid path is disabled until its ordering can be revalidated."
    )


def hybrid_available() -> bool:
    """Whether this ComfyUI build can safely pack exact keyframes with references."""
    try:
        assert_hybrid_layout_contract()
        return True
    except Exception:
        return False


def resolve_task_type(task_type: str, first_frame, last_frame, has_refs: bool) -> str:
    first = first_frame is not None
    last = last_frame is not None
    requested = (task_type or "auto").lower()
    if requested == "auto":
        if has_refs and (first or last):
            return "hybrid"
        if has_refs:
            return "ref2va"
        if first and last:
            return "fl2va"
        if first:
            return "i2va"
        if last:
            return "l2va"
        return "t2va"

    requirements = {
        "t2va": (False, False, False),
        "i2va": (True, False, False),
        "fl2va": (True, True, False),
        "l2va": (False, True, False),
        "ref2va": (False, False, True),
        "hybrid": (None, None, True),
    }
    if requested not in requirements:
        raise ValueError(f"Unknown MiniMax H3 task type: {task_type}")
    need_first, need_last, need_refs = requirements[requested]
    if need_first is not None and first != need_first:
        raise ValueError(f"{requested.upper()} first_frame connection does not match the selected task")
    if need_last is not None and last != need_last:
        raise ValueError(f"{requested.upper()} last_frame connection does not match the selected task")
    if need_refs and not has_refs:
        raise ValueError(f"{requested.upper()} requires at least one reference media input")
    if requested == "hybrid" and not (first or last):
        raise ValueError("HYBRID requires first_frame and/or last_frame")
    if requested not in {"ref2va", "hybrid"} and has_refs:
        raise ValueError(f"{requested.upper()} cannot include reference media; use Auto or Hybrid")
    return requested


REFERENCE_SIZE_SCALES = {"match": 1.0, "1.2x": 1.2, "1.5x": 1.5, "2x": 2.0}


def _reference_pixel_budget(width: int, height: int, mode: str, *, video: bool) -> int:
    maximum = MAX_REFERENCE_VIDEO_PIXELS if video else MAX_REFERENCE_IMAGE_PIXELS
    if mode == "max":
        return maximum
    desired = width * height * REFERENCE_SIZE_SCALES.get(mode, 1.0)
    if video:
        desired = max(MIN_REFERENCE_VIDEO_PIXELS, desired)
    return min(maximum, round(desired))


def _resize_reference_media(media, desired_pixels: int):
    h, w = int(media.shape[1]), int(media.shape[2])
    source_pixels = w * h
    # Reference media is never enlarged. When it is already below the chosen
    # budget, retain its pixel scale and only crop the sub-32 edge remainder.
    scale = min(1.0, math.sqrt(desired_pixels / source_pixels))
    scaled_width = max(CANVAS_MULTIPLE, round(w * scale))
    scaled_height = max(CANVAS_MULTIPLE, round(h * scale))
    target_width = max(CANVAS_MULTIPLE, math.floor(scaled_width / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    target_height = max(CANVAS_MULTIPLE, math.floor(scaled_height / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    resized = resize_image(media, scaled_width, scaled_height)
    left = max(0, (scaled_width - target_width) // 2)
    top = max(0, (scaled_height - target_height) // 2)
    return resized[:, top:top + target_height, left:left + target_width], target_width, target_height


def _resize_reference_image(image, width: int, height: int, ref_image_size: str):
    budget = _reference_pixel_budget(width, height, ref_image_size, video=False)
    return _resize_reference_media(image[:1], budget)


def _resize_reference_video(frames, width: int, height: int, ref_image_size: str):
    budget = _reference_pixel_budget(width, height, ref_image_size, video=True)
    return _resize_reference_media(frames, budget)


def _encode_reference_audio(audio_vae, audio: dict):
    latent = encode_audio_once(audio_vae, audio)
    return latent, int(latent.shape[-1])


def _refmod_visual_block(mod, strength: float):
    """Build a video-shaped reference block for one visual RefMod.

    Every visual RefMod is injected as a video-shaped latent reference.
    A still-image RefMod is widened to a single-frame video block so the
    packed layout stays valid.  No ``<Video n>`` prompt tag is assigned.
    """
    builder = getattr(mod, "ref_block", None)
    if not callable(builder):
        raise ValueError("RefMod entries must be H3RefMod objects with a ref_block() method.")
    block = builder(float(strength))
    if not isinstance(block, dict):
        return None
    block = dict(block)
    # Same marker the RefMod Apply nodes use: H3 RefMod Step Curve only mixes
    # blocks that carry it, so the integrated node must not drop it.
    block["refmod"] = True
    if block.get("kind") == "audio":
        return block
    block["kind"] = "video"
    block["latent_t"] = int(block.get("latent_t") or 1)
    block["ref_audio_t"] = 0
    block["audio_latent"] = None
    return block


def _decode_refmod_frames(video_vae, block: dict, reference_fps: float = FPS):
    """Decode a RefMod latent into the two-fps frame list H3 presents to CLIP.

    Mirrors the RefMod pack's own text encoder so a mod looks identical to the
    Qwen vision encoder whether it is attached here or through
    ``H3 RefMod Text Encode``.
    """
    pixels = video_vae.decode(block["latent"])
    if pixels is None:
        return None, None
    if pixels.ndim == 5 and pixels.shape[0] == 1:
        pixels = pixels[0]
    if pixels.ndim != 4 or pixels.shape[-1] != 3 or pixels.shape[0] < 1:
        raise ValueError(
            "The H3 video VAE must decode a RefMod to [1, T, H, W, 3] or "
            f"[T, H, W, 3]; got {tuple(pixels.shape)}."
        )
    times = [i / 2.0 for i in range(math.ceil(pixels.shape[0] * 2.0 / reference_fps))]
    indices = [min(round(t * reference_fps), pixels.shape[0] - 1) for t in times]
    return pixels[indices].cpu(), times


def build_conditioning(
    clip,
    video_vae,
    audio_vae,
    prompt: str,
    width: int,
    height: int,
    length: int,
    task_type: str = "auto",
    audio_mode: str = "lock_source",
    audio_denoise_strength: float = 0.0,
    add_source_as_reference: bool = True,
    strict_prompt_tags: bool = True,
    ref_image_size: str = "match",
    drive_audio=None,
    final_audio=None,
    first_frame=None,
    last_frame=None,
    ref_images=None,
    ref_videos=None,
    ref_video_audios=None,
    ref_audios=None,
    ref_mods=None,
    continuation_video=None,
    continuation_audio=None,
):
    """Build conditioning.

    RefMod latents stay in ``minimax_refs`` (latent-space injection is
    unchanged) but never consume ``<Video n>`` ordinals: they are appended
    after the source videos and are not referenced by prompt tags, so the
    source video is always <Video 1>.

    ``continuation_video``/``continuation_audio`` feed MiniMax's official
    reference-conditioning continuation: the previous segment's decoded tail
    is injected as an untagged video/audio reference so the model sees the
    prior footage as context. Like RefMods, it does not consume a ``<Video n>``
    ordinal, so existing prompts stay valid.
    """
    if width % 32 or height % 32:
        raise ValueError("MiniMax H3 width and height must be divisible by 32")
    if not 0.0 <= audio_denoise_strength <= 1.0:
        raise ValueError("audio_denoise_strength must be between 0 and 1")

    ref_image_entries = sorted_autogrow_items(ref_images)
    ref_image_values = [value for _, value in ref_image_entries]
    ref_video_entries = sorted_autogrow_items(ref_videos)
    ref_video_values = [value for _, value in ref_video_entries]
    ref_audio_values = sorted_autogrow_values(ref_audios)
    ref_video_audio_by_ordinal = dict(sorted_autogrow_items(ref_video_audios))
    if len(ref_image_values) > 9 or len(ref_video_values) > 3 or len(ref_audio_values) > 3:
        raise ValueError("MiniMax H3 reference limits are 9 pictures, 3 videos, and 3 standalone audios")
    video_ordinals = {ordinal for ordinal, _ in ref_video_entries}
    orphan_soundtracks = sorted(set(ref_video_audio_by_ordinal) - video_ordinals)
    if orphan_soundtracks:
        raise ValueError(
            "Reference-video soundtrack(s) have no same-numbered video: "
            + ", ".join(map(str, orphan_soundtracks))
        )

    mode = audio_mode.lower()
    if mode not in {"native", "reference_only", "lock_source", "remix_source"}:
        raise ValueError(f"Unknown audio mode: {audio_mode}")
    if mode != "native" and drive_audio is None:
        raise ValueError(f"Audio mode {audio_mode} requires drive_audio")
    if drive_audio is None and add_source_as_reference:
        add_source_as_reference = False

    latent, frame_count = empty_av_latent(width, height, length)
    latent["gh_h3_audio_mode"] = mode
    _, template_audio = nested_av_parts(latent)

    keyframes = []
    keyframe_images = []
    picture_labels: list[str] = []
    if first_frame is not None:
        image = resize_image(first_frame[:1], width, height, "center")
        keyframe_images.append(image)
        picture_labels.append("first_frame (exact frame 0)")
        keyframes.append({
            "resolved_frame_index": 0,
            "latent": video_vae.encode(image),
            # Keep the pre-encode image/VAE so a later second-pass upscale can
            # re-encode at the new target resolution instead of interpolating
            # an already downsampled latent.
            "source_image": first_frame[:1].detach().cpu(),
            "video_vae": video_vae,
        })
    if last_frame is not None:
        image = resize_image(last_frame[:1], width, height, "center")
        keyframe_images.append(image)
        picture_labels.append(f"last_frame (exact frame {frame_count - 1})")
        keyframes.append({
            "resolved_frame_index": frame_count - 1,
            "latent": video_vae.encode(image),
            "source_image": last_frame[:1].detach().cpu(),
            "video_vae": video_vae,
        })

    real_ref_items: list[dict] = []
    real_ref_blocks: list[dict] = []
    video_labels: list[str] = []
    audio_labels: list[str] = []
    # RefMod latents are injected but never occupy a <Video n> prompt tag;
    # they are queued after source videos, so the source video is <Video 1>.
    video_tag_ordinals: list[int] = []
    active_mods = [
        (mod, float(strength))
        for mod, strength in (ref_mods or [])
        if strength is not None and float(strength) > 0.0
    ]

    for image_ordinal, image in ref_image_entries:
        resized, ref_width, ref_height = _resize_reference_image(image, width, height, ref_image_size)
        encoded = video_vae.encode(resized)
        real_ref_items.append({"type": "image", "data": resized})
        real_ref_blocks.append(
            {
                "kind": "image",
                "latent_h": ref_height // 16,
                "latent_w": ref_width // 16,
                "latent": encoded,
            }
        )
        picture_labels.append(f"ref_image_{image_ordinal}")

    # RefMods stay in conditioning via latent-space injection but never
    # consume a <Video n> prompt tag (ordering/tagging only, latent unchanged).
    deferred_refmods: list[tuple[dict, dict]] = []
    for mod_index, (mod, strength) in enumerate(active_mods, 1):
        block = _refmod_visual_block(mod, strength)
        if block is None:
            continue
        name = str(getattr(mod, "name", "") or f"mod_{mod_index}")
        if block.get("kind") == "audio":
            real_ref_items.append({"type": "audio"})
            real_ref_blocks.append(block)
            audio_labels.append(f"refmod_audio_{name}")
            continue
        frames, timestamps = _decode_refmod_frames(video_vae, block)
        if frames is None:
            continue
        deferred_refmods.append(
            ({"type": "video", "data": frames, "timestamps": timestamps}, block)
        )

    for index, (video_ordinal, frames) in enumerate(ref_video_entries, 1):
        if frames.ndim != 4 or frames.shape[0] < 5:
            raise ValueError(f"ref_video_{index} must contain at least 5 IMAGE frames")
        frames, canvas_width, canvas_height = _resize_reference_video(
            frames, width, height, ref_image_size
        )
        # Match the official H3 behavior: clip references that exceed the
        # generated-video window, but never extend a short reference by
        # repeating its final frame.
        frames = frames[:frame_count]
        aligned_count = align_frame_count_down(int(frames.shape[0]))
        if aligned_count < 5:
            raise ValueError(f"ref_video_{index} is too short after 17n+5 alignment")
        frames = frames[:aligned_count]
        encoded_video = video_vae.encode(frames)

        soundtrack = ref_video_audio_by_ordinal.get(video_ordinal)
        encoded_soundtrack, soundtrack_t = None, 0
        if soundtrack is not None:
            encoded_soundtrack, soundtrack_t = _encode_reference_audio(audio_vae, soundtrack)
            real_ref_items.append({"type": "audio"})
            audio_labels.append(f"ref_video_audio_{video_ordinal}")
        sample_indices = list(range(0, frames.shape[0], FPS // 2))
        real_ref_items.append(
            {
                "type": "video",
                "data": frames[sample_indices],
                "timestamps": [sample_index / FPS for sample_index in sample_indices],
            }
        )
        real_ref_blocks.append(
            {
                "kind": "video_audio" if soundtrack_t else "video",
                "latent_t": int(encoded_video.shape[2]),
                "latent_h": canvas_height // 16,
                "latent_w": canvas_width // 16,
                "ref_audio_t": soundtrack_t,
                "latent": encoded_video,
                "audio_latent": encoded_soundtrack,
            }
        )
        video_labels.append(f"ref_video_{video_ordinal}")
        video_tag_ordinals.append(index)

    # Official reference-conditioning continuation: the previous segment's
    # decoded tail is injected as an untagged video (+optional audio) reference
    # so the model treats prior footage as generation context. Mirrors
    # MiniMax's own long-video recipe (feed the last video+audio frames back as
    # Ref2VA references). No <Video n> tag is assigned, so prompts are unchanged.
    if continuation_video is not None and getattr(continuation_video, "ndim", 0) == 4 \
            and int(continuation_video.shape[0]) >= 5:
        # Slice from the TAIL, not the front: this reference is the previous
        # segment's ending pose, so its final frame must survive any clipping.
        # _tail_continuation_ref already aligns to 17n+5; taking from the front
        # here would reintroduce the dropped-tail bug when the window is short.
        cont_frames = continuation_video[-frame_count:]
        cont_frames, cont_width, cont_height = _resize_reference_video(
            cont_frames, width, height, ref_image_size
        )
        aligned_count = align_frame_count_down(int(cont_frames.shape[0]))
        if aligned_count >= 5:
            cont_frames = cont_frames[-aligned_count:]
            encoded_cont = video_vae.encode(cont_frames)
            cont_soundtrack, cont_audio_t = None, 0
            if continuation_audio is not None:
                cont_soundtrack, cont_audio_t = _encode_reference_audio(
                    audio_vae, continuation_audio
                )
                real_ref_items.append({"type": "audio"})
            sample_indices = list(range(0, cont_frames.shape[0], FPS // 2))
            real_ref_items.append(
                {
                    "type": "video",
                    "data": cont_frames[sample_indices],
                    "timestamps": [sample_index / FPS for sample_index in sample_indices],
                }
            )
            real_ref_blocks.append(
                {
                    "kind": "video_audio" if cont_audio_t else "video",
                    "latent_t": int(encoded_cont.shape[2]),
                    "latent_h": cont_height // 16,
                    "latent_w": cont_width // 16,
                    "ref_audio_t": cont_audio_t,
                    "latent": encoded_cont,
                    "audio_latent": cont_soundtrack,
                }
            )

    # Untagged RefMods: latent stays in minimax_refs (real latent-space
    # injection), but they come after the source videos and carry no
    # <Video n> prompt tag, so <Video 1> always maps to the source video.
    for ref_item, block in deferred_refmods:
        real_ref_items.append(ref_item)
        real_ref_blocks.append(block)

    encoded_source = None
    if drive_audio is not None:
        encoded_source = fit_audio_latent(encode_audio_once(audio_vae, drive_audio), template_audio)
        existing_reference_audio = any(
            drive_audio is candidate
            for candidate in list(ref_video_audio_by_ordinal.values()) + ref_audio_values
        )
        if add_source_as_reference and not existing_reference_audio:
            real_ref_items.append({"type": "audio"})
            real_ref_blocks.append(
                {
                    "kind": "audio",
                    "ref_audio_t": int(encoded_source.shape[-1]),
                    "audio_latent": encoded_source,
                }
            )
    for index, audio in enumerate(ref_audio_values, 1):
        encoded_audio, audio_t = _encode_reference_audio(audio_vae, audio)
        real_ref_items.append({"type": "audio"})
        real_ref_blocks.append({"kind": "audio", "ref_audio_t": audio_t, "audio_latent": encoded_audio})
        audio_labels.append(f"ref_audio_{index}")

    has_refs = bool(real_ref_blocks)
    resolved_task = resolve_task_type(task_type, first_frame, last_frame, has_refs)
    counts = {"pictures": len(picture_labels), "videos": len(video_labels), "audios": len(audio_labels)}
    picture_ordinals = {
        *range(1, len(keyframe_images) + 1),
        *(ordinal + len(keyframe_images) for ordinal, _ in ref_image_entries),
    }
    video_ordinals_for_prompt = set(video_tag_ordinals)
    audio_ordinals_for_prompt = set(range(1, len(audio_labels) + 1))
    if not keyframe_images:
        picture_ordinals = {ordinal for ordinal, _ in ref_image_entries}
    if not video_tag_ordinals:
        video_ordinals_for_prompt = set()
    conditioned_prompt, prompt_warnings = prepare_prompt(
        prompt,
        counts,
        strict=strict_prompt_tags,
        task_type=resolved_task,
        valid_ordinals={
            "picture": picture_ordinals,
            "video": video_ordinals_for_prompt,
            "audio": audio_ordinals_for_prompt,
        },
    )
    packed_prompt = pack_media_tag_ordinals(
        conditioned_prompt,
        {
            "picture": {
                ordinal: packed
                for packed, ordinal in enumerate(sorted(picture_ordinals), 1)
            },
            "video": {
                ordinal: packed
                for packed, ordinal in enumerate(sorted(video_ordinals_for_prompt), 1)
            },
            "audio": {
                ordinal: packed
                for packed, ordinal in enumerate(sorted(audio_ordinals_for_prompt), 1)
            },
        },
    )
    if keyframes and real_ref_blocks:
        hybrid_policy = assert_hybrid_layout_contract()
        ref_items = [{"type": "image", "data": image} for image in keyframe_images] + real_ref_items
        if hybrid_policy == REFS_OVERWRITE:
            refs = [
                {"kind": HYBRID_KEYFRAME_SENTINEL, "latent": keyframe["latent"]}
                for keyframe in keyframes
            ] + real_ref_blocks
        else:
            refs = real_ref_blocks
        tokens = clip.tokenize(packed_prompt, minimax_ref_items=ref_items)
    elif real_ref_blocks:
        refs = real_ref_blocks
        tokens = clip.tokenize(packed_prompt, minimax_ref_items=real_ref_items)
    else:
        refs = []
        tokens = clip.tokenize(packed_prompt, images=keyframe_images)

    conditioning = clip.encode_from_tokens_scheduled(tokens)
    values = {}
    if keyframes:
        values.update({"minimax_keyframes": keyframes, "minimax_frame_count": frame_count})
    if refs:
        values["minimax_refs"] = refs
    if values:
        conditioning = node_helpers.conditioning_set_values(conditioning, values)

    if mode == "lock_source":
        latent = replace_audio_latent(latent, encoded_source, 0.0)
    elif mode == "remix_source":
        latent = replace_audio_latent(latent, encoded_source, audio_denoise_strength)

    picture_map = {
        **{index: label for index, label in enumerate(picture_labels[:len(keyframe_images)], 1)},
        **{
            ordinal + len(keyframe_images): f"ref_image_{ordinal}"
            for ordinal, _ in ref_image_entries
        },
    }
    video_map = {
        tag_ordinal: label for tag_ordinal, label in zip(video_tag_ordinals, video_labels)
    }
    media_map = media_map_json(picture_map, video_map, audio_labels)
    report_lines = [
        f"task={resolved_task}",
        f"audio_mode={mode}",
        f"frames={frame_count} ({frame_count / FPS:.3f}s at 24fps)",
        f"pictures={len(picture_labels)}, videos={len(video_labels)}, audios={len(audio_labels)}",
    ]
    if active_mods:
        report_lines.append(
            "refmods=" + ", ".join(
                f"{getattr(mod, 'name', 'mod')}@{strength:.2f}"
                for mod, strength in active_mods
            )
        )
    report_lines.extend(f"warning: {warning}" for warning in prompt_warnings)
    output_audio = final_audio if final_audio is not None else drive_audio
    return conditioning, latent, output_audio, conditioned_prompt, media_map, "\n".join(report_lines)
