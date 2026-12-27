"""大图存储：流式落盘 + MD5 校验 + 尺寸读取 + 按区域随机读块。

示例:
    >>> from pathlib import Path
    >>> from backend.app.core.config import Settings
    >>> from backend.app.pipeline.slide_store import store_slide
    >>> from datetime import datetime, timezone
    >>> settings = Settings(storage_root=Path("data/tasks"), upload_clean_dir=Path("uploads/cleaned"))
    >>> stored = store_slide("0f8fad5b-d9cb-469f-a165-70867728950e", "uploads/cleaned/a.png", None, settings, datetime.now(timezone.utc))

注意事项:
    - 不做整图读入：复制按 1MB 分块流式进行，边写边算 MD5。
    - cleanedPath 必须落在 UPLOAD_CLEAN_DIR 之内（防目录穿越），越界/不存在统一 CLEANED_PATH_INVALID(10002)。
    - 关闭 PIL 的像素上限保护（Image.MAX_IMAGE_PIXELS = None），否则病理大图会被当成「解压炸弹」拒绝。
    - 落盘成功后默认删掉上游 cleaned 文件（DELETE_CLEANED_AFTER_STORE=false 可关），避开两份 GB 级副本。
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.errors import (
    ArtifactError,
    ErrorCode,
    MediaError,
    StorageError,
    ValidationError,
    VirtualStainingError,
)

# 流式复制缓冲区 1MB：兼顾大图吞吐与内存占用
_COPY_CHUNK_BYTES = 1024 * 1024
# 磁盘余量系数：目标盘至少留出文件体积的 10%，避免写盘中途写满
_DISK_HEADROOM_FACTOR = 1.1
# 病理切片尺寸远超 PIL 默认上限（约 1.78 亿像素），必须关掉防爆破限制才能懒读尺寸
Image.MAX_IMAGE_PIXELS = None

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StoredSlide:
    """一次落盘的结果（写入 task.json 的 storagePath / md5 / sizeBytes / width / height / retainUntil）。"""

    storage_path: str
    md5: str
    size_bytes: int
    width: int
    height: int
    retain_until: datetime


def validate_cleaned_path(cleaned_path: str, settings: Settings) -> Path:
    """校验上游交付路径：必须在 UPLOAD_CLEAN_DIR 内且是存在的文件，返回解析后的绝对路径。

    示例:
        >>> validate_cleaned_path("a.png", settings)  # 相对路径按 UPLOAD_CLEAN_DIR 解析

    注意事项:
        - 不合法统一抛 ArtifactError（错误码 10002），消息里不回显目录之外的解析结果。
        - 受理入口与落盘阶段都会调用：前者快速失败，后者防「受理后文件被挪走」。
    """
    if not isinstance(cleaned_path, str) or not cleaned_path.strip():
        raise ValidationError("cleanedPath 必须是非空字符串")
    base = Path(settings.upload_clean_dir).resolve()
    raw = Path(cleaned_path)
    # 相对路径按上传目录解析，绝对路径直接归一化（消解 .. 与符号链接）
    source = raw.resolve() if raw.is_absolute() else (base / raw).resolve()
    if not source.is_relative_to(base):
        raise ArtifactError(f"cleanedPath 不在允许的上传目录内: {cleaned_path}")
    if not source.is_file():
        raise ArtifactError(f"cleanedPath 不存在或不是文件: {cleaned_path}")
    return source


def store_slide(
    task_id: str,
    cleaned_path: str,
    expected_md5: str | None,
    settings: Settings,
    now: datetime,
) -> StoredSlide:
    """把去标识化影像流式复制到任务目录，校验 MD5 并读取宽高。

    参数:
        task_id: 任务 ID（同时是任务目录名）。
        cleaned_path: 上游交付路径（须在 UPLOAD_CLEAN_DIR 内）。
        expected_md5: 上游给的 MD5；给了就比对，不符抛 10003；为 None 只计算回填。
        settings: 全局配置。
        now: 当前时间（用于计算 retainUntil）。

    返回:
        StoredSlide：落盘路径、实算 MD5、字节数、宽高、保留截止时间。

    示例:
        >>> stored = store_slide(tid, p, None, settings, datetime.now(timezone.utc))
        >>> stored.size_bytes > 0
        True

    注意事项:
        - 先写 slide.part 并校验 MD5/可解码，最后 os.replace 原子改名；任何失败都会清掉 part。
        - 落盘文件名沿用源扩展名（slide.tif / slide.png ...），下游按 storagePath 读取。
        - 成功落盘后默认删掉源 cleaned 文件（settings.delete_cleaned_after_store=True）：
          失败路径不删（留证据可重试）；删不掉只记 warning，不影响本次落盘结果。
    """
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValidationError("taskId 必须是非空字符串")
    try:
        canonical_id = str(uuid.UUID(task_id))
    except (ValueError, AttributeError) as exc:
        raise ValidationError(f"taskId 必须是标准 UUID: {task_id!r}") from exc
    if canonical_id != task_id:
        raise ValidationError(f"taskId 必须是小写标准 UUID: {task_id!r}")
    if expected_md5 is not None and (
        not isinstance(expected_md5, str) or not expected_md5.strip()
    ):
        raise ValidationError("expectedMd5 必须是非空字符串或 None")

    source = validate_cleaned_path(cleaned_path, settings)
    try:
        size_bytes = source.stat().st_size
    except OSError as exc:
        raise ArtifactError(f"cleanedPath 无法读取: {cleaned_path}: {exc}") from exc
    if size_bytes <= 0:
        raise MediaError(f"影像文件为空（0 字节），无法解析: {cleaned_path}")

    slide_dir = Path(settings.storage_root) / task_id / "slide"
    try:
        slide_dir.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(slide_dir).free
    except OSError as exc:
        raise StorageError(f"创建任务存储目录失败: {exc}") from exc
    if free_bytes < int(size_bytes * _DISK_HEADROOM_FACTOR):
        raise StorageError(
            f"磁盘剩余空间不足：需要约 {int(size_bytes * _DISK_HEADROOM_FACTOR)} 字节，剩余 {free_bytes} 字节",
            code=ErrorCode.STORAGE_FULL,
        )

    part_path = slide_dir / "slide.part"
    final_path = slide_dir / f"slide{source.suffix.lower()}"
    digest = hashlib.md5()
    try:
        # 1MB 分块流式复制：大图不整图入内存
        with open(source, "rb") as fin, open(part_path, "wb") as fout:
            while True:
                chunk = fin.read(_COPY_CHUNK_BYTES)
                if not chunk:
                    break
                digest.update(chunk)
                fout.write(chunk)
            fout.flush()
            os.fsync(fout.fileno())
    except OSError as exc:
        _discard(part_path)
        raise StorageError(f"影像落盘失败: {exc}") from exc

    md5_hex = digest.hexdigest()
    if expected_md5 is not None and md5_hex != expected_md5.strip().lower():
        _discard(part_path)
        raise ArtifactError(
            f"MD5 校验不一致：期望 {expected_md5.strip().lower()}，实际 {md5_hex}",
            code=ErrorCode.MD5_MISMATCH,
        )

    try:
        width, height = _read_image_size(part_path)
    except MediaError:
        # 坏图在改名之前就清掉 part，避免失败任务目录残留客户影像
        _discard(part_path)
        raise
    try:
        os.replace(part_path, final_path)
    except OSError as exc:
        _discard(part_path)
        raise StorageError(f"影像落盘改名失败: {exc}") from exc

    # 落盘成功：默认顺手删掉上游 cleaned 文件（省一份 GB 级副本，D-11）
    if settings.delete_cleaned_after_store:
        try:
            source.unlink()
        except FileNotFoundError:
            pass  # 已被别的流程删掉：同样算达成目的
        except OSError as exc:
            # 删不掉只是多占一份空间（上游 7 天 TTL 兜底），不能把已成功落盘的任务判失败
            _logger.warning("落盘成功后删除 cleaned 文件失败: %s: %s", source, exc)

    return StoredSlide(
        storage_path=str(final_path),
        md5=md5_hex,
        size_bytes=size_bytes,
        width=width,
        height=height,
        retain_until=now + timedelta(days=settings.retain_days),
    )


def read_region(
    storage_path: str | Path,
    x: int,
    y: int,
    w: int,
    h: int,
    level: int = 0,
) -> np.ndarray:
    """按坐标读取影像的一块区域，返回 numpy 数组（裁剪后不做任何缩放）。

    参数:
        storage_path: 落盘后的影像路径（slide.<ext>）。
        x, y: 左上角坐标（像素，从 0 开始）。
        w, h: 读块宽高（必须 > 0 且不越界）。
        level: 金字塔层级，本期只支持 0。

    返回:
        numpy.ndarray，形状 (h, w) 或 (h, w, 3)，取决于影像本身通道数。

    示例:
        >>> patch = read_region(storage_path, 0, 0, 512, 512)
        >>> patch.shape[:2]
        (512, 512)

    注意事项:
        - 只读需要的区域（PIL crop），不整图入内存。
        - 越界抛 ValidationError(10001)；level != 0 抛 UNSUPPORTED_PYRAMID_LEVEL(20002)。
    """
    for name, value in (("x", x), ("y", y), ("w", w), ("h", h), ("level", level)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValidationError(f"{name} 必须是整数，当前值: {value!r}")
    if w <= 0 or h <= 0:
        raise ValidationError(f"w/h 必须为正整数，当前值: w={w}, h={h}")
    if x < 0 or y < 0:
        raise ValidationError(f"x/y 不能为负，当前值: x={x}, y={y}")
    if level != 0:
        raise VirtualStainingError(
            f"本期只支持金字塔 level=0，收到 level={level}",
            code=ErrorCode.UNSUPPORTED_PYRAMID_LEVEL,
        )

    path = Path(storage_path)
    if not path.is_file():
        raise MediaError(f"影像文件不存在: {path}")
    try:
        with Image.open(path) as img:
            width, height = img.size
            if x + w > width or y + h > height:
                raise ValidationError(
                    f"读取区域越界: ({x}, {y}, {w}, {h}) 超出影像 {width}x{height}"
                )
            region = img.crop((x, y, x + w, y + h))
            return np.asarray(region)
    except OSError as exc:
        raise MediaError(f"影像读取失败: {path}: {exc}") from exc


def _read_image_size(path: Path) -> tuple[int, int]:
    # 懒加载：PIL 只读文件头，不整图解码
    try:
        with Image.open(path) as img:
            width, height = img.size
    except (OSError, ValueError) as exc:
        raise MediaError(f"影像无法解析为图片: {path}: {exc}") from exc
    if width <= 0 or height <= 0:
        raise MediaError(f"影像尺寸非法: {width}x{height}")
    return width, height


def _discard(path: Path) -> None:
    # 清理半截文件属尽力而为：清理失败不影响「向上抛出的原始错误」
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
