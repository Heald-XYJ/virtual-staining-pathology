"""任务相关的入参模型（字段与《虚拟染色平台功能设计文档》对齐）。

示例:
    >>> from backend.app.schemas.tasks import SubmitTaskRequest
    >>> req = SubmitTaskRequest(upload_id="u1", cleaned_path="a.tif", model_version="v1")
    >>> req.tile_size is None
    True

注意事项:
    - 这里只放数据结构，不做校验；入参黑盒校验在 api.routes / TaskService 边界统一做一次。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 等待状态下可提交的四种取值：
#   queue / switch_cpu —— 「无空闲 GPU」时的两种选择
#   repair_driver      —— 「有卡但驱动异常」时选：修好驱动后重新检测、继续用 GPU
#   recheck            —— 「网络检测失败」时选：重新检测运行环境
# 每个等待状态允许哪些取值由 task_service._ALLOWED_CHOICES 约束（不是所有状态都能选全部）
CHOICE_QUEUE = "queue"
CHOICE_SWITCH_CPU = "switch_cpu"
CHOICE_REPAIR_DRIVER = "repair_driver"
CHOICE_RECHECK = "recheck"
CHOICES: tuple[str, ...] = (
    CHOICE_QUEUE,
    CHOICE_SWITCH_CPU,
    CHOICE_REPAIR_DRIVER,
    CHOICE_RECHECK,
)


@dataclass(frozen=True)
class SubmitTaskRequest:
    """`POST /api/tasks` 的入参。

    属性:
        upload_id: 上游上传记录 ID（必填）。
        cleaned_path: 上游去标识化后的本地文件路径（必填）。
        model_version: 模型版本号（选填，不传/null 取 Settings.model_version_default）。
        render_params: 渲染参数集合（选填）。
        md5: 上游给出的完整性校验值（选填，带了就比对）。
        tile_size: 切块边长（选填，默认取 Settings.tile_size）。
        overlap: 重叠像素（选填，默认取 Settings.tile_overlap）。
        pyramid_level: 金字塔层级（选填，默认 0，本期只支持 0）。
    """

    upload_id: str
    cleaned_path: str
    model_version: str | None = None
    render_params: dict = field(default_factory=dict)
    md5: str | None = None
    tile_size: int | None = None
    overlap: int | None = None
    pyramid_level: int | None = None
