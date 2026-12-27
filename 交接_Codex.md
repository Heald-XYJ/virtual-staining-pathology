# 交接给 Codex（2026-12-22）

> 本文是 DSH 会话的迁移交接说明。Codex 不会继承 DSH 的对话历史，当前任务的范围修正、
> 流程图确认和未决问题都汇总在这里。**先读本文，再读约束文件和设计文档。**

---

## 一、当前身份与任务

用户负责「虚拟染色平台」中的以下模块，负责人列中写的是「越轩」：

- GPU 资源检查与调度
- 大图存储、任务 ID 与预处理切割

用户明确：**不负责格式/大小校验，从「运行环境检测」开始**；随后补充说明**下游部分也由其负责**。
据此，当前范围理解为：从运行环境检测开始，到图片预处理与切割为止（见下面 8 个功能）。
如果范围理解有偏差，先向用户确认，不要自行扩大。

**不在范围内**：上传图片并提交、图片格式/大小校验、校验失败提示、模型调用与渲染、
按坐标回填与拼接、重叠融合去缝、颜色一致性检查、生成效果图、结果查看与下载。

---

## 二、流程图（2026-12-08 由用户提供的截图确认）

```
上传图片 → 格式/大小校验
    ├─ 不通过 → 提示「格式/大小异常，请重新选择」
    └─ 通过 → 运行环境检测（CPU / GPU / 网络）
          ├─ 无 GPU → 切换至 CPU 模式（自动降级）        ← 模块负责人：越轩
          └─ 有 GPU → 是否有空闲 GPU？
                ├─ 有空闲 → 大图存储及预处理 → 生成任务 ID → 图片切割 → [模型调用…]
                └─ 无空闲 → 提示「当前无空闲 GPU」→ 客户选择？
                      ├─ 排队等待 → 加入队列等待（有空闲后继续）
                      └─ 切换 CPU → 切换至 CPU 模式
```

用户对流程图的澄清：

- 左上角「用 AI 处理（取文字、翻译等）」是微信自带功能，**不属于本项目**。
- 「CPU / GPU / 网络」是**运行环境检测框里的标注**，运行环境检测必须覆盖这三项。
- 最后一个节点是「生成任务 ID」。

---

## 三、范围内功能（来自设计文档 `功能设计文档` 工作表）

> 设计文档共 28 行。这里整理与当前范围相关的 8 个功能；完整字段请以 xlsx 原文为准。

| # | 功能 | 入参（要点） | 出参（要点） | 验收要点 |
|---|---|---|---|---|
| 1 | GPU 资源检测（静态能力） | 无（服务启动时读取本机硬件） | `hasGpu`、`gpuModel`、`vramTotal`、`cudaVersion`，写入全局配置 | 无 GPU 进入「切换至 CPU 模式」分支；有 GPU 记录型号/显存；**启动时只检测一次** |
| 2 | 空闲 GPU 判断（动态状态） | `taskId`、`hasGpu`、`runningCount`、`concurrentLimit` | `taskId`、`available`、`decision`（执行/排队/切CPU） | 有空闲直接执行；无空闲返回「当前无空闲 GPU」提示；并发上限用计数器控制，不超限 |
| 3 | 无空闲 GPU 提示与客户选择 | `taskId`、`available=false`、`reason="当前无空闲GPU"` | `taskId`、`choice`（排队等待/切换CPU） | 提示文案准确；两个选项可点击；选择排队 → 入队；选择 CPU → 进入 CPU 模式 |
| 4 | 切换至 CPU 模式（自动降级） | `taskId`、`device=cpu` | `taskId`、`device`、`estimatedTime`（选填） | CPU 模式下任务可完整执行；结果标注推理设备为 CPU；界面提示「CPU 模式速度较慢」 |
| 5 | 加入队列等待 | `taskId`、`queuePosition`（选填）、`priority`（选填） | `taskId`、`status`（queued/running）、`device`（gpu/cpu） | 入队显示排队位置/状态；GPU 空闲自动开始；**FIFO，不饥饿** |
| 6 | 大图存储 | `taskId`、`cleanedPath`、`md5` | `taskId`、`storagePath`、`md5`、`retainUntil` | 完整落盘并记录 MD5；支持按坐标随机读块；超保留期自动清理；去标识化后存储 |
| 7 | 生成任务 ID | `storagePath`、`modelVersion`、`renderParams` | `taskId`（UUID v4）、`createdAt` | 全局唯一；关联原图路径、模型版本、参数、状态；凭 ID 可查全流程 |
| 8 | 图片预处理与切割 | `taskId`、`storagePath`、`tileSize`（默认 512）、`overlap`（64~100）、`pyramidLevel` | `taskId`、`tiles`（`tileId/x0/y0/x1/y1/level/tilePath`） | 切块尺寸/通道/归一化与模型输入规格一致；每块有坐标；重叠区 10%~20%；边缘块补齐并标记；跳过背景块时坐标留空位 |

设计文档原文的负责人列：大图存储写「凡锴」，生成的 ID 和切割负责人空；用户后来口述
「下游部分是我负责的」，因此负责人列可能需要更新，**改动前向用户确认**。

### 范围外的下游功能（不要实现，除非用户另行指派）

- 模型调用（负责人：悦君、佩淇）
- 渲染失败自动重试、重试仍失败返回原因
- 按坐标回填与拼接、重叠融合去缝、颜色一致性检查、生成效果图
- 结果查看与下载、图片下载、任务报告

---

## 四、本次平台任务里已确认的结论

1. 项目已从「扩散模型研究」转入「虚拟染色平台 Web 开发」阶段；没有平台业务代码。
2. 早期研究文档是历史档案，**不要恢复训练或旧研究待办**。
3. 运行环境检测包括 **CPU / GPU / 网络**，不仅是 GPU。
4. 用户不负责上传与格式/大小校验；范围从运行环境检测开始。
5. 用户口述下游部分也由其负责；当前按「到图片预处理与切割为止」理解，待最终确认。
6. 约束文件：中文注释、新增成员默认私有、公有接口校验、禁止过度工程化、不可吞错、
   大图分块 512×512、测试放 `tests/` 等（详见约束文件）。

---

## 五、未决问题（**开始写代码前先问用户，不要自行假设**）

1. **`taskId` 到底在哪里生成？有文档冲突。**
   - 设计文档「上传图片并提交」的出参里已有 `taskId`；流程图却把「生成任务 ID」放在
     大图存储之后、图片切割之前，设计文档第 7 行入参还要求 `storagePath`、`modelVersion`。
   - 需要和「上传图片」负责人（凡锴）确认：上游是只返回 `uploadId`，还是已经生成 `taskId`？
   - 当前倾向：上游只返回 `uploadId` + `cleanedPath`，本模块生成 `taskId` 并回填；但未确认。
2. **`concurrentLimit` 从哪里来、按什么算？** 设计文档没有定义。是固定配置？按显存估算？
   单任务峰值显存是多少？这是「空闲 GPU」判定的关键口径。
3. **单 GPU 还是多 GPU？** 设计文档写的是「单机 GPU」，出参 `available` 是 bool；
   如果实际有多卡，需要改成可用卡数量/卡列表。
4. **队列持久化**：队列存内存还是数据库？服务重启后任务怎么恢复？如何避免僵尸任务和饥饿？
5. **自动降级与客户主动切 CPU 是否要区分状态？** 前者是环境不可逆限制，后者是用户选择
   （可能可回退到排队）。当前倾向区分，需确认。
6. **网络检测的频率与失败分支**：启动时一次，还是每个任务轻量检测一次？
   网络不通时应该拒绝任务、重试，还是仍允许本地排队？设计文档没有定义网络检测的字段和错误分支。
7. **「有 GPU 但驱动异常/显存不可用」算不算无 GPU？** 走自动降级 CPU，还是任务失败？
8. **存储与排队谁先？** 客户选择排队时，先落盘再排队，还是轮到再落盘？
   （倾向先落盘，配合保留期清理，避免大文件传输阻塞；未确认。）
9. **CPU 任务是否也要排队？** GPU 队列与 CPU 队列是共用一条 FIFO，还是两条独立队列？
   CPU 并发上限是否需要单独控制？
10. **`modelVersion` / `renderParams` 从哪里取？** 「生成任务 ID」的入参需要它们，
    但它们由上游还是模型配置提供？需要和模型负责人（悦君、佩琪）对齐。
11. **大图保留策略**：`retainUntil` 的默认时长、清理任务周期、清理失败如何处理。
12. **模型输入规格**：设计文档的模型调用写 `512×512×3 RGB`，但本项目输入 A 是灰度图，
    切片通道数/归一化方式需与模型负责人确认（冻结模型输入规格是整体设计的前置项）。

---

## 六、现有文件与位置

项目根目录：`D:\AIGC\virtual_staining\`

| 文件/目录 | 用途 |
|---|---|
| `AGENTS.md` | Codex 自动读取的入口文件（本次迁移生成） |
| `交接_Codex.md` | 本文件 |
| `Agent-Constraints.md` | 项目强制约束（英文 MUST/MUST NOT） |
| `全局约束.md` | 项目约束中文详版 |
| `虚拟染色平台功能设计文档.xlsx` | 功能设计表；含 `功能设计文档`（28 行）与 `流程图`（嵌入图片）两个工作表 |
| `PROJECT_STATE.md`、`问题清单.md`、`研究路线参考.md`、`MIGRATION.md` | 早期研究阶段的历史记录，**不是当前待办** |
| `项目报告.md`、`项目报告.pdf` | 早期研究报告 |
| `project/` | 早期研究脚本（训练/推理/评估），仅作参考，不要擅自改动 |
| `交图_中文版/`、`虚拟染色效果图_交付包.zip` | 早期效果图交付物，与当前平台开发无关 |

读取 xlsx 的脚本：`D:\AIGC\read_design_doc.py`（需要 openpyxl，`.pylibs` 中没有）。
本会话曾用下面的解释器成功读取：
`C:\Users\zyx\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`。

---

## 七、环境与配置

- 工作区根：`D:\AIGC`；项目目录：`D:\AIGC\virtual_staining`。
- 已是 Git 仓库（`main` 分支），详见第九节。
- Python 约定：运行前 `$env:PYTHONPATH='D:\AIGC\.pylibs'`（PowerShell）。
  `.pylibs` 含 numpy / PIL / pypdf / markdown，**不含 openpyxl**。
- Codex：Windows 版 OpenAI.Codex 已安装（版本 26.1215.9514.0），`codex` 命令不在 PATH；
  ccswitch 已把 `~/.codex/config.toml` 配成 `custom` provider、模型
  `deepseek-v4.1-flash-1214`。**不要改 ccswitch 配置，不要把密钥写进项目或提交到仓库。**
- 已有平台业务代码（`backend/`）与单元测试（`tests/`，138 个 unittest），详见第九节。

---

## 八、建议的下一步

1. 读完本文与两份约束文件，向用户复述「从运行环境检测到图片切割」的范围与不负责的部分。
2. 先问用户第五节中影响架构的问题，优先：`taskId` 归属、`concurrentLimit` 口径、
   单/多 GPU、队列持久化、网络检测、自动/主动降级的区分。
3. 用户确认后再产出**模块详细设计**：接口定义（入参/出参/错误码）、任务状态机、
   并发与队列规则、存储目录结构与保留清理、切块与坐标元数据、网络/GPU/CPU 检测和失败分支。
4. 设计确认后再写代码骨架与测试；不要跳过设计直接堆实现。
5. 所有新增代码都要遵守约束：中文注释、私有默认、显式异常、大图分块、测试隔离、
   `ruff`/`mypy`/`pytest` 检查。

---

## 九、Git 与协作现状（2026-12-27 更新）

- 仓库：本地 `D:\AIGC\virtual_staining\.git`，分支 `main`；提交身份 `uvjgd <2856377984@qq.com>`（仓库级配置）。
- remotes：
  - `origin` = `https://github.com/Heald-XYJ/virtual-staining-pathology.git`（原仓库，**没有写权限**，只 fetch）。
  - `fork` = `https://github.com/uvjgd/virtual-staining-pathology.git`（你的 fork，可 push；`main` 跟踪 `fork/main`）。
- 已推送到 fork 的提交：`2cc65a9`（后端骨架 + 调度/预处理模块）、`649679d`（D-14 渲染入口直调）。
- 代理：本仓库单独配了 `http.proxy` / `https.proxy = http://127.0.0.1:10808`（直连 github DNS 被污染，必须走代理；代理没开时 fetch/push 会超时）。
- 凡锴（`yan519-5`）协作流程：她 fork 到自己账号 → 推 `feat/upload-validate` → 向 `uvjgd/virtual-staining-pathology:main` 提 PR → 我们在 fork 里合并（冲突三件套 `backend/app/__main__.py`、`core/errors.py`、`core/config.py` 由我们统一）→ 最后由 owner 向原仓库提总 PR。
- 待办清单：`明日待办_2026-12-27.md`；模块详细设计：`docs/调度与预处理模块详细设计.md`（v0.6）。
- **2026-12-27 合并完成**：本地 `main` 已用 `git merge --no-ff` 合入凡锴的 `feat/upload-validate`（`bcbe0c5`），合并提交 `81391ca`（冲突 9 处已解：6 个 `__init__.py` + `core/config.py` + `core/errors.py` + `tests/test_cleanup.py`），已推 `fork/main`。
- 合并后的形态：
  - 唯一入口 `python -m backend.app --host 127.0.0.1 --port 8000`（`backend.app.api.server` 仍可作模块入口，转调统一入口）；
  - 同一进程同一端口 9 条路由 = 上传校验 5 条（`/api/uploads*` → `api.upload_api.handle_upload_request`）+ 调度预处理 4 条；
  - 错误码两段并存：`1xxxx–9xxxx`（`ErrorCode` IntEnum，调度侧）+ `50001–50099`（`CODE_*` 常量，上传侧），HTTP 层按路径映射两种错误体；
  - 配置两套并存：`Settings`（`load_settings`）+ `UploadConfig`（`from_env`），共用 `UPLOAD_CLEAN_DIR`。
- 质量门（2026-12-27 全绿）：`ruff check` 0、`ruff format` 已跑、`mypy backend` 27 个源文件 0 错、`pytest tests` 185 passed + 73 subtests、`unittest discover` 138 OK。
- 端到端联调（2026-12-27 已过）：真起 `python -m backend.app`，合成 1400×1000 PNG → `POST /api/uploads` → `PUT` 分片 → `complete` → `validate`（`valid=true`、绝对 `cleanedPath`）→ `POST /api/tasks`（不传 `modelVersion`，回落 `v1`）→ GPU（RTX 5060）`storing → tiling → ready` → `tiles/manifest.json` + `tiles/L0/*.png` 9 块 → cleaned 文件按 D-11 已删。
- 注意（沙箱跑测试）：Windows 上 pytest 的 `tmp_path` 与 HTTP 回环端口在沙箱内会被拒（`WinError 5 / 10013`），跑测试要 `require_escalated`。
- 目录默认值已统一（2026-12-27）：`core/config.py` 引入 `_PROJECT_ROOT`，`Settings.storage_root` / `upload_clean_dir` 与 `UploadConfig` 的 `upload_root / tmp_dir / clean_dir` 都按项目根解析（相对路径也按项目根），默认值共用一份；新增 3 个用例（cwd 无关 / 绝对路径保留 / 两套配置算出同一目录）。
- 端到端回归已固化（2026-12-27）：新增 `tests/test_e2e_pipeline.py` —— 同一个 server 实例（9 条路由）走完 上传创建/分片/完成/校验 → `POST /api/tasks`（带 md5，不传 modelVersion 回落 v1）→ 轮询到 `ready` → 核对 `tiles/manifest.json`（6 块、512×512、tileSpec.channels=1）+ cleaned 已按 D-11 删除 + `gpuRunning=1`。质量门：pytest 189 passed + 73 subtests、unittest 140 OK、ruff 0、mypy 0。
- 未做：owner `Heald-XYJ` 向原仓库提总 PR（我们 `fork/main` 已就绪）；凡锴的 `refs/pull/*` 为空（她没在 GitHub 点 Create PR，我们直接按分支合并）。
