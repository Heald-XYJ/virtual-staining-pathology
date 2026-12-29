"""图片预处理与切割：tile 网格规划、逐块裁剪、背景块跳过、manifest 清单。

示例:
    >>> from backend.app.pipeline.tiler import plan_tiles
    >>> plans = plan_tiles(1000, 800, 512, 64)
    >>> plans[0].tile_id
    'L0_0000_0000'

注意事项:
    - 只裁剪需要的块（PIL 懒加载），不整图入内存。
    - 边缘块补 0 到 tileSize×tileSize，并记录 paddedPx（补在右/下）。
    - 背景块不落 PNG，但在 manifest 里占位（tilePath=null, skipped=true），下游按坐标对齐不受影响。
    - 单块失败重试 1 次仍失败只记该块 error，不污染整图，其余块与 manifest 照常产出。
    - 坐标基准（与模型侧对齐）：x0 / y0 / x1 / y1 是原图（level=0 的落盘大图）像素坐标，原点左上，
      右/下开区间 [x0, x1) × [y0, y1)，与 imageWidth / imageHeight 同基准，不含补边区。
    - padding 裁回：padded=true 的块只在右/下补 0（paddedPx 记 right / bottom），下游推理后按
      crop((0, 0, tileSize - paddedPx.right, tileSize - paddedPx.bottom)) 裁回有效区。
    - 失败粒度：单块粒度。该块 error 非空、tilePath=null、skipped=false 并计入 tilesFailed，
      其余块照常，任务仍可 ready（本期没有单块重切接口，是否忽略失败块由下游按 manifest 决定）。
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.errors import (
    ErrorCode,
    MediaError,
    TileError,
    ValidationError,
    VirtualStainingError,
)

# 重叠率验收区间：overlap 必须是 tileSize 的 10%~20%
_OVERLAP_MIN_RATIO = 0.10
_OVERLAP_MAX_RATIO = 0.20
# 背景判定：下采样到 64x64 灰度后，灰度 < 220 的像素算前景；前景占比 < BG_MIN_FOREGROUND 判背景
_BG_SAMPLE_SIDE = 64
_BG_FOREGROUND_LEVEL = 220
# 单块写盘失败后的重试次数（不含首次）
_TILE_SAVE_RETRIES = 1


@dataclass(frozen=True)
class TilePlan:
    """一个切块的计划：读哪块、目标尺寸、是否需要补边。"""

    tile_id: str
    x0: int
    y0: int
    x1: int
    y1: int
    level: int
    tile_size: int
    overlap: int
    padded: bool = False
    padded_px: dict | None = None


@dataclass(frozen=True)
class TileSpec:
    """切块规格：同进程直调渲染入口 render_tiles 时由 TaskService 下发的只读参数。

    示例:
        >>> TileSpec(tile_size=512, overlap=64).channels
        1

    注意事项:
        - 字段与 manifest.json 的 tileSpec 一一对应（tileSize / overlap / pyramidLevel / channels），
          渲染侧从入参拿到的和从 manifest 读到的必须是同一套值。
        - channels 跟着 TILE_CHANNELS 走（暂定 1=灰度）；算法侧训练约定定了以后只改配置默认值。
    """

    tile_size: int = 512
    overlap: int = 64
    pyramid_level: int = 0
    channels: int = 1


@dataclass
class _TileEntry:
    """manifest.json 里的一条切块记录（含跳过与失败信息）。"""

    tile_id: str
    x0: int
    y0: int
    x1: int
    y1: int
    level: int
    tile_path: str | None = None
    padded: bool = False
    padded_px: dict | None = None
    skipped: bool = False
    reason: str | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "tileId": self.tile_id,
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
            "level": self.level,
            "tilePath": self.tile_path,
            "padded": self.padded,
            "paddedPx": dict(self.padded_px) if self.padded_px else None,
            "skipped": self.skipped,
            "reason": self.reason,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> _TileEntry:
        return cls(
            tile_id=str(data["tileId"]),
            x0=int(data["x0"]),
            y0=int(data["y0"]),
            x1=int(data["x1"]),
            y1=int(data["y1"]),
            level=int(data.get("level", 0)),
            tile_path=data.get("tilePath"),
            padded=bool(data.get("padded", False)),
            padded_px=data.get("paddedPx"),
            skipped=bool(data.get("skipped", False)),
            reason=data.get("reason"),
            error=data.get("error"),
        )


@dataclass
class TileManifest:
    """切块清单（tiles/manifest.json）：下游按 grid + tiles 还原整图坐标。

    注意事项:
        - 坐标基准：x0 / y0 / x1 / y1 为原图像素坐标（原理同 plan_tiles），与 imageWidth / imageHeight 同基准。
        - tileSpec.channels 记录切块通道数（1=灰度 L，3=RGB）；归一化不在本模块，由下游 transform 做。
        - 失败粒度是单块：该块 error 非空即失败，其余块不受影响。
    """

    task_id: str
    image_width: int
    image_height: int
    tile_size: int
    overlap: int
    level: int
    rows: int
    cols: int
    # 切块通道数：1=灰度 L，3=RGB（跟着 TILE_CHANNELS 走，供下游按图取通道）
    channels: int = 1
    tiles: list[_TileEntry] = field(default_factory=list)

    @property
    def tiles_total(self) -> int:
        """规划出的总块数（含跳过与失败）。"""
        return len(self.tiles)

    @property
    def tiles_skipped(self) -> int:
        """因是背景而没落盘的块数。"""
        return sum(1 for tile in self.tiles if tile.skipped)

    @property
    def tiles_failed(self) -> int:
        """写盘失败的块数（可重跑补齐）。"""
        return sum(1 for tile in self.tiles if tile.error)

    def to_dict(self) -> dict:
        """序列化成 JSON 结构（camelCase）。"""
        return {
            "taskId": self.task_id,
            "imageWidth": self.image_width,
            "imageHeight": self.image_height,
            "tileSpec": {
                "tileSize": self.tile_size,
                "overlap": self.overlap,
                "pyramidLevel": self.level,
                "channels": self.channels,
            },
            "grid": {"rows": self.rows, "cols": self.cols},
            "tiles": [tile.to_dict() for tile in self.tiles],
            "tilesTotal": self.tiles_total,
            "tilesSkipped": self.tiles_skipped,
            "tilesFailed": self.tiles_failed,
        }

    @classmethod
    def from_dict(cls, data: dict) -> TileManifest:
        """从 manifest.json 反序列化。"""
        tile_spec = data.get("tileSpec") or {}
        grid = data.get("grid") or {}
        return cls(
            task_id=str(data["taskId"]),
            image_width=int(data["imageWidth"]),
            image_height=int(data["imageHeight"]),
            tile_size=int(tile_spec.get("tileSize", 512)),
            overlap=int(tile_spec.get("overlap", 64)),
            level=int(tile_spec.get("pyramidLevel", 0)),
            channels=int(tile_spec.get("channels", 1)),
            rows=int(grid.get("rows", 0)),
            cols=int(grid.get("cols", 0)),
            tiles=[_TileEntry.from_dict(item) for item in (data.get("tiles") or [])],
        )


def plan_tiles(
    width: int,
    height: int,
    tile_size: int,
    overlap: int,
    level: int = 0,
) -> list[TilePlan]:
    """按网格规划切块（只算坐标，不读像素）。

    参数:
        width, height: 影像宽高（像素）。
        tile_size: 块边长（正整数，默认 512）。
        overlap: 相邻块重叠像素，必须在 tileSize 的 10%~20%（512 → 52~102）。
        level: 金字塔层级，本期只支持 0。

    返回:
        TilePlan 列表，按行优先（先 y 后 x）排列，tileId 形如 L0_0000_0000。

    示例:
        >>> plans = plan_tiles(1000, 800, 512, 64)
        >>> (plans[1].x0, plans[1].x1)
        (448, 960)

    注意事项:
        - 步长 stride = tileSize - overlap；边缘块会被裁到影像边界，并标记 padded / paddedPx。
        - 重叠率越界抛 ValidationError(10001)；level != 0 抛 UNSUPPORTED_PYRAMID_LEVEL(20002)。
    """
    for name, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValidationError(f"{name} 必须是正整数，当前值: {value!r}")
    if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size <= 0:
        raise ValidationError(f"tileSize 必须是正整数，当前值: {tile_size!r}")
    if isinstance(level, bool) or not isinstance(level, int):
        raise ValidationError(f"pyramidLevel 必须是整数，当前值: {level!r}")
    if level != 0:
        raise VirtualStainingError(
            f"本期只支持金字塔 level=0，收到 level={level}",
            code=ErrorCode.UNSUPPORTED_PYRAMID_LEVEL,
        )
    min_overlap, max_overlap = _overlap_bounds(tile_size)
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or not (min_overlap <= overlap <= max_overlap)
    ):
        raise ValidationError(
            f"overlap 必须在 {min_overlap}~{max_overlap}（tileSize 的 10%~20%），当前值: {overlap!r}"
        )

    stride = tile_size - overlap
    cols = max(1, (width - overlap + stride - 1) // stride)
    rows = max(1, (height - overlap + stride - 1) // stride)
    plans: list[TilePlan] = []
    for row in range(rows):
        y0 = row * stride
        y1 = min(y0 + tile_size, height)
        for col in range(cols):
            x0 = col * stride
            x1 = min(x0 + tile_size, width)
            pad_right = tile_size - (x1 - x0)
            pad_bottom = tile_size - (y1 - y0)
            padded = pad_right > 0 or pad_bottom > 0
            plans.append(
                TilePlan(
                    tile_id=f"L{level}_{row:04d}_{col:04d}",
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    level=level,
                    tile_size=tile_size,
                    overlap=overlap,
                    padded=padded,
                    padded_px=(
                        {"left": 0, "top": 0, "right": pad_right, "bottom": pad_bottom}
                        if padded
                        else None
                    ),
                )
            )
    return plans


def extract_tiles(
    task_id: str,
    slide_path: str | Path,
    plans: list[TilePlan],
    out_dir: str | Path,
    settings: Settings,
) -> TileManifest:
    """按计划逐块裁剪、可选背景跳过、写 PNG，并原子写出 tiles/manifest.json。

    参数:
        task_id: 任务 ID。
        slide_path: 落盘后的影像路径（store_slide 的 storage_path）。
        plans: plan_tiles 的输出（必须非空）。
        out_dir: 任务目录（<STORAGE_ROOT>/<taskId>），内部会创建 tiles/L0/。
        settings: 全局配置（TILE_CHANNELS、BG_SKIP_ENABLED、BG_MIN_FOREGROUND）。

    返回:
        TileManifest（同时已写入 <out_dir>/tiles/manifest.json）。

    示例:
        >>> manifest = extract_tiles(tid, slide, plan_tiles(w, h, 512, 64), task_dir, settings)
        >>> manifest.tiles_total == len(plans)
        True

    注意事项:
        - 单块写盘失败重试 1 次，仍失败只记该块 error 并计入 tilesFailed，不影响其余块。
        - 背景块不落 PNG（tilePath=null, skipped=true, reason="background"），但仍占 manifest 一格。
    """
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValidationError("taskId 必须是非空字符串")
    if not plans:
        raise ValidationError("plans 不能为空")
    if settings.tile_channels not in (1, 3):
        raise ValidationError(
            f"TILE_CHANNELS 只能是 1 或 3，当前值: {settings.tile_channels!r}"
        )

    path = Path(slide_path)
    if not path.is_file():
        raise MediaError(f"影像文件不存在: {path}")

    tiles_dir = Path(out_dir) / "tiles"
    level_dir = tiles_dir / f"L{plans[0].level}"
    try:
        level_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise TileError(f"创建切块目录失败: {exc}") from exc

    try:
        with Image.open(path) as img:
            width, height = img.size
            mode = "L" if settings.tile_channels == 1 else "RGB"
            entries: list[_TileEntry] = []
            for plan in plans:
                if plan.x1 > width or plan.y1 > height:
                    # 计划与影像尺寸不符：属于调用方错误，直接抛，不产出半套清单
                    raise ValidationError(
                        f"切块计划越界: {plan.tile_id} ({plan.x0},{plan.y0})-({plan.x1},{plan.y1}) 超出影像 {width}x{height}"
                    )
                entries.append(_extract_one(img, plan, mode, level_dir, settings))
    except OSError as exc:
        raise MediaError(f"影像无法解码: {path}: {exc}") from exc

    manifest = TileManifest(
        task_id=task_id,
        image_width=width,
        image_height=height,
        tile_size=plans[0].tile_size,
        overlap=plans[0].overlap,
        level=plans[0].level,
        channels=settings.tile_channels,
        rows=len({plan.y0 for plan in plans}),
        cols=len({plan.x0 for plan in plans}),
        tiles=entries,
    )
    _write_manifest(tiles_dir / "manifest.json", manifest)
    return manifest


def _extract_one(
    img: Image.Image, plan: TilePlan, mode: str, level_dir: Path, settings: Settings
) -> _TileEntry:
    """处理单块：裁剪 → 转通道 → 背景判定 → 补边 → 写 PNG（失败重试一次）。"""
    entry = _TileEntry(
        tile_id=plan.tile_id,
        x0=plan.x0,
        y0=plan.y0,
        x1=plan.x1,
        y1=plan.y1,
        level=plan.level,
        padded=plan.padded,
        padded_px=dict(plan.padded_px) if plan.padded_px else None,
    )
    try:
        region = img.crop((plan.x0, plan.y0, plan.x1, plan.y1))
        if region.mode != mode:
            region = region.convert(mode)
    except (OSError, ValueError) as exc:
        entry.error = f"裁剪失败: {exc}"
        return entry

    # 背景判定用真实像素做（补出来的 0 边不参与），避免边缘块被误判成纯背景
    if settings.bg_skip_enabled and _is_background(region, settings.bg_min_foreground):
        entry.skipped = True
        entry.reason = "background"
        return entry

    tile = region
    if plan.padded:
        fill = 0 if mode == "L" else (0, 0, 0)
        canvas = Image.new(mode, (plan.tile_size, plan.tile_size), fill)
        canvas.paste(region, (0, 0))
        tile = canvas

    tile_name = f"{plan.tile_id}.png"
    target = level_dir / tile_name
    part = level_dir / f"{tile_name}.part"
    last_error: Exception | None = None
    for _ in range(_TILE_SAVE_RETRIES + 1):
        try:
            # 先写 .part 再原子改名：写失败也不留半截 PNG
            tile.save(part, format="PNG")
            os.replace(part, target)
            entry.tile_path = f"tiles/L{plan.level}/{tile_name}"
            return entry
        except OSError as exc:
            last_error = exc
            _discard(part)
    entry.error = f"写块失败（已重试 {_TILE_SAVE_RETRIES} 次）: {last_error}"
    return entry


def _is_background(region: Image.Image, min_foreground: float) -> bool:
    """下采样到 64x64 灰度后，前景（灰度 < 220）占比 < 阈值即判为背景块。"""
    small = region.convert("L").resize(
        (_BG_SAMPLE_SIDE, _BG_SAMPLE_SIDE), Image.Resampling.BILINEAR
    )
    arr = np.asarray(small)
    foreground_ratio = float((arr < _BG_FOREGROUND_LEVEL).mean())
    return foreground_ratio < min_foreground


def _overlap_bounds(tile_size: int) -> tuple[int, int]:
    # 用整数运算取 10% 的上界与 20% 的下界，避免浮点误差（如 100*0.1=10.000000000000002）
    min_overlap = math.ceil(tile_size * _OVERLAP_MIN_RATIO - 1e-9)
    max_overlap = math.floor(tile_size * _OVERLAP_MAX_RATIO + 1e-9)
    return min_overlap, max_overlap


def _write_manifest(path: Path, manifest: TileManifest) -> None:
    """原子写 manifest.json（临时文件 + fsync + os.replace）。"""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(manifest.to_dict(), fp, ensure_ascii=False, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        _discard(tmp)
        raise TileError(f"写切块清单失败: {exc}") from exc


def _discard(path: Path) -> None:
    # 清理残留临时文件属尽力而为：清理失败不覆盖原始错误
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
