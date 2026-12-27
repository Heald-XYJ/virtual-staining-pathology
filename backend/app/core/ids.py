"""任务 ID 生成。

示例:
    >>> from backend.app.core.ids import new_task_id
    >>> len(new_task_id())
    36

注意事项:
    - 统一走 uuid4 小写带连字符，全局唯一，不查重（碰撞概率可忽略）。
"""

from __future__ import annotations

import uuid


def new_task_id() -> str:
    """生成全局唯一任务 ID（UUID v4，小写带连字符的 36 位字符串）。

    示例:
        >>> import re
        >>> bool(re.fullmatch(r"[0-9a-f-]{36}", new_task_id()))
        True
    """
    return str(uuid.uuid4())
