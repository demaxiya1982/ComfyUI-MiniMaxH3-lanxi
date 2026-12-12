from __future__ import annotations

import os
import re

import folder_paths
from comfy_api.latest import io

CACHE_TYPE = "LANXI_H3_LATENT_CACHE"
CACHE_FILENAME = "tail.pt"
MAX_SNAPSHOTS = 12


def resolve_cache_path(value: str = "") -> str:
    """Resolve the legacy single-file cache destination."""
    raw = str(value or "").strip()
    if not raw:
        base = os.path.join(folder_paths.get_temp_directory(), "lanxi_h3_latent_cache")
        return os.path.join(base, CACHE_FILENAME)
    path = os.path.expanduser(os.path.expandvars(raw))
    if not os.path.isabs(path):
        path = os.path.abspath(path)
    if path.endswith((".pt", ".pth", ".safetensors")):
        return path
    return os.path.join(path, CACHE_FILENAME)


def resolve_cache_dir(value: str = "") -> tuple[str, str]:
    """Resolve the snapshot directory and filename stem."""
    raw = str(value or "").strip()
    if not raw:
        base = os.path.join(folder_paths.get_temp_directory(), "lanxi_h3_latent_cache")
        return base, "tail"
    path = os.path.expanduser(os.path.expandvars(raw))
    if not os.path.isabs(path):
        path = os.path.abspath(path)
    if path.endswith((".pt", ".pth", ".safetensors")):
        return os.path.dirname(path) or ".", os.path.splitext(os.path.basename(path))[0]
    return path, "tail"


def list_snapshots(value: str = "") -> list[tuple[int, str]]:
    """List (number, path) pairs of numbered snapshots, oldest first."""
    directory, stem = resolve_cache_dir(value)
    if not os.path.isdir(directory):
        return []
    pattern = re.compile(r"^" + re.escape(stem) + r"_(\d+)\.pt$", re.IGNORECASE)
    found = []
    for name in os.listdir(directory):
        match = pattern.match(name)
        if match:
            found.append((int(match.group(1)), os.path.join(directory, name)))
    found.sort(key=lambda item: item[0])
    return found


def resolve_snapshot_path(value: str = "", version: int = 0) -> str:
    """Resolve which snapshot ``version`` selects: 0 = latest, -1 = previous.

    Falls back to the legacy single ``tail.pt`` when no numbered snapshot
    exists yet, so old workflows keep their existing continuation point.
    """
    snapshots = list_snapshots(value)
    if not snapshots:
        legacy = resolve_cache_path(value)
        return legacy if os.path.isfile(legacy) else ""
    try:
        offset = int(version or 0)
    except (TypeError, ValueError):
        offset = 0
    position = len(snapshots) - 1 + offset
    if 0 <= position < len(snapshots):
        return snapshots[position][1]
    return ""


def next_snapshot_path(value: str = "") -> str:
    """Build the path for the next numbered snapshot of this run."""
    directory, stem = resolve_cache_dir(value)
    snapshots = list_snapshots(value)
    number = snapshots[-1][0] + 1 if snapshots else 1
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, f"{stem}_{number:04d}.pt")


def cleanup_snapshots(value: str = "", protect: str = "", keep: int = MAX_SNAPSHOTS) -> int:
    """Drop snapshots older than ``keep`` generations, never touching ``protect``."""
    try:
        keep = max(1, int(keep))
    except (TypeError, ValueError):
        keep = MAX_SNAPSHOTS
    snapshots = list_snapshots(value)
    if len(snapshots) <= keep:
        return 0
    protected = os.path.abspath(protect) if protect else ""
    removed = 0
    for _, path in snapshots[:-keep]:
        if protected and os.path.abspath(path) == protected:
            continue
        try:
            os.remove(path)
            removed += 1
        except OSError:
            pass
    return removed


def clear_cache_file(value: str = "") -> bool:
    """Remove every snapshot plus the legacy single file."""
    removed = False
    for _, path in list_snapshots(value):
        try:
            os.remove(path)
            removed = True
        except OSError:
            pass
    legacy = resolve_cache_path(value)
    if os.path.isfile(legacy):
        try:
            os.remove(legacy)
            removed = True
        except OSError:
            pass
    return removed


def get_cache_status(value: str = "", version: int = 0) -> dict:
    snapshots = list_snapshots(value)
    selected = resolve_snapshot_path(value, version)
    return {
        "path": selected,
        "exists": bool(selected) and os.path.isfile(selected),
        "bytes": os.path.getsize(selected) if selected and os.path.isfile(selected) else 0,
        "version": int(version or 0),
        "snapshots": [
            {"index": number, "path": path, "bytes": os.path.getsize(path) if os.path.isfile(path) else 0}
            for number, path in snapshots
        ],
    }


class LanxiH3LatentCache(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LanxiH3LatentCache",
            display_name="MiniMax H3 潜空间缓存（lanxi）",
            category="lanxi",
            description=(
                "Connect to the long-video sampler. Each run reads one saved snapshot "
                "and writes a NEW numbered one instead of overwriting the old. It "
                "stores the official continuation context (reference tail, pose anchor, "
                "color baseline), so you can generate ONE SEGMENT PER RUN and chain "
                "unlimited segments without ever accumulating frames in memory. "
                "cache_version < 0 resumes from an earlier snapshot."
            ),
            inputs=[
                io.Boolean.Input("enable", default=True, tooltip="开启后自动读取所选缓存，并在本次生成结束时保存一个新快照。"),
                io.String.Input(
                    "cache_path",
                    default=resolve_cache_path(""),
                    tooltip=(
                        "留空 = ComfyUI/temp/lanxi_h3_latent_cache 目录；填目录则在其中保存 "
                        "tail_0001.pt、tail_0002.pt……；填 .pt 路径则用它的文件名作前缀"
                        "（例如 foo.pt → foo_0001.pt）。"
                    ),
                ),
                io.Int.Input(
                    "cache_version",
                    default=0,
                    optional=True,
                    min=-MAX_SNAPSHOTS,
                    max=MAX_SNAPSHOTS,
                    step=1,
                    tooltip=(
                        "读取哪一代缓存：0 = 最新一次生成的缓存（默认，和以前一样自动续接）；"
                        "-1 = 上一份，-2 = 上上份，以此类推。"
                        "本次结果不满意时，把它改成 -1 再跑即可从上一份缓存续接；"
                        "新结果会保存为新的快照，不会覆盖历史快照。"
                    ),
                ),
            ],
            outputs=[
                io.Custom(CACHE_TYPE).Output("cache"),
            ],
        )

    @classmethod
    def execute(cls, enable=True, cache_path="", cache_version=0):
        return io.NodeOutput({
            "enabled": bool(enable),
            "path": resolve_cache_path(cache_path),
            "version": int(cache_version or 0),
        })


def _register_clear_route():
    try:
        from aiohttp import web
        from server import PromptServer

        instance = getattr(PromptServer, "instance", None)
        if instance is None:
            return

        @instance.routes.post("/lanxi/h3-latent-cache/clear")
        async def clear_cache(request):
            try:
                data = await request.json()
            except Exception:
                data = {}
            try:
                removed = clear_cache_file(data.get("path") or "")
                return web.json_response({"ok": True, "removed": bool(removed), "path": resolve_cache_path(data.get("path") or "")})
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=500)

        @instance.routes.get("/lanxi/h3-latent-cache/status")
        async def cache_status(request):
            try:
                version = int(request.query.get("version") or 0)
            except (TypeError, ValueError):
                version = 0
            return web.json_response(get_cache_status(request.query.get("path") or "", version))
    except Exception:
        pass


_register_clear_route()

NODE_CLASS_MAPPINGS = {"LanxiH3LatentCache": LanxiH3LatentCache}
NODE_DISPLAY_NAME_MAPPINGS = {"LanxiH3LatentCache": "MiniMax H3 潜空间缓存（lanxi）"}
