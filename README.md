# virtual-staining-pathology

> **未染色病理切片 → H&E 虚拟染色**：用深度学习把未染色图像转换为模拟 H&E 染色效果，并提供 Web 上传、分块推理、拼接渲染与结果浏览的端到端原型平台。

> [!IMPORTANT]
> **非临床声明**：本项目为**科研与技术验证用途**，模型输出仅作研究参考，**不构成病理诊断**，不得用于任何临床决策。真实病理诊断必须由具备执业资质的病理医师结合患者全部临床资料独立完成。项目当前不用于临床环境，也未获得任何医疗器械注册或临床准入资质。

---

## 1. 项目定位

**做什么**：把未染色（un-stained）病理切片图像，通过深度学习模型转换为模拟 H&E 染色的图像；以 B/S 网页为入口，完成上传校验 → 分块推理 → 拼接渲染 → 结果查看与反馈的闭环。

**不做什么**：
- 不做临床诊断、不替代病理医师、输出不作为诊断依据；
- 不训练模型——模型训练在 AutoDL 云端完成，本仓库的部署侧**只做推理**；
- 不处理多染色类型转换（如 H&E→IHC），当前只聚焦"未染色 → H&E"这一条任务；
- 不在仓库中存放任何真实患者数据、模型权重或日志（见第 6 节）。

---

## 2. 架构概览

系统分四层，病理专家闭环与质量合规贯穿全程：

```mermaid
flowchart LR
    subgraph L1["应用层 · Web 前端"]
        A1[上传与校验]
        A2[进度与状态]
        A3[原图/结果对比浏览]
        A4[问题反馈]
    end

    subgraph L2["服务层 · Python 推理服务"]
        B1[任务调度与状态机]
        B2[大图存储与切块]
        B3[分块推理与重试]
        B4[拼接融合与颜色校正]
    end

    subgraph L3["模型层 · 推理引擎"]
        C1[权重加载]
        C2[tile-to-tile 渲染]
        C3[GPU / CPU 降级]
    end

    subgraph L4["数据层 · 训练数据与资产"]
        D1[配准后的配对图像]
        D2[版本化数据集]
    end

    TRAIN[AutoDL 云端训练]

    A1 --> B1 --> B2 --> C2 --> B4 --> A3
    C1 --> C2
    C3 --> C2
    D1 --> D2 --> TRAIN
    TRAIN -. 产出权重 .-> C1
    A4 -. 问题回流 .-> D1

    E[病理专家盲评与验收] -. 质量闭环 .-> D1
    E -. 验收 .-> A3
```

**关键流程说明**
- 模型是 **tile-to-tile 转换器**：切割与拼接在服务层完成，不在模型内部。
- 切块默认 `512×512`，重叠 `64~100px`，按坐标回填而非按完成顺序，重叠区加权融合。
- `taskId` 作为全局主键贯穿上传、切块、推理、拼接各环节。
- 单块失败可重试、GPU 不足排队或切 CPU 降级，失败原因写入任务状态。

完整的功能模块、入参/出参字段链、负责人与工时见 [`docs/功能设计文档`](docs/)（待入库）；端到端流程图见 `虚拟染色项目流程图_V3`（待入库）。

---

## 3. 技术栈

| 层次 | 技术 |
| --- | --- |
| 前端 | Web（B/S 架构，浏览器访问；框架待定，Vue / React 二选一） |
| 推理服务 | Python + Web 框架（服务层：任务调度、切块、拼接、状态机） |
| 影像处理 | SimpleITK / OpenCV / Pillow / NumPy |
| 模型推理 | Python 深度学习框架加载权重，GPU 优先、CPU 降级 |
| 模型训练 | **AutoDL 云端**，不在本地/部署侧训练 |
| 部署形态 | 单机 GPU 或局域网访问，浏览器打开，非公开互联网服务 |
| 代码规范 | 见 [`全局约束.md`](全局约束.md) 与 [`Agent-Constraints.md`](Agent-Constraints.md) |

---

## 4. 本地运行

> [!NOTE]
> 仓库当前处于**文档与骨架阶段**，可运行代码、依赖清单与模型权重尚未入库。以下为目标运行方式，代码落地后按此结构执行。

**前置条件**
- Python 3.10+，pip / conda 任一
- 可选 GPU（CUDA 可用）；无 GPU 时走 CPU 降级，速度较慢
- 模型权重文件（**不随仓库分发**，需按授权渠道单独获取）

**步骤（目标形态）**
```bash
# 1. 克隆仓库
git clone https://github.com/Heald-XYJ/virtual-staining-pathology.git
cd virtual-staining-pathology

# 2. 创建虚拟环境并安装依赖（requirements.txt 待入库）
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. 放置模型权重到 weights/ 目录（该目录已被 .gitignore 排除）
#    例：weights/virtual_staining_best.pth

# 4. 启动推理服务（命令待代码落地后确定）
python -m backend.app --host 127.0.0.1 --port 8000

# 5. 浏览器打开
#    http://127.0.0.1:8000
```

**跑通一张图（目标流程）**
1. 在上传页选择未染色切片图像，填写倍率等信息；
2. 系统校验格式/大小、去标识化、生成 `taskId` 并入队；
3. 大图切块 → 分块推理 → 按坐标拼接融合；
4. 前端轮询任务状态，完成后在原图/结果对比页查看；
5. 发现问题时提交反馈，进入问题回流队列攒批处理。

---

## 5. 目录结构与文件归位

目录骨架已在仓库中建立（空目录用 `.gitkeep` 占位）。新文件按下列归位，禁止随意放根目录：

```
virtual-staining-pathology/
├── frontend/                  # Web 前端（框架待定）
│   └── src/
│       ├── views/             # 页面：上传 / 进度 / 对比 / 反馈
│       ├── components/        # 通用组件
│       ├── router/            # 路由
│       ├── api/               # 后端接口封装
│       └── stores/            # 状态管理
├── backend/                   # Python 推理服务
│   └── app/
│       ├── api/               # HTTP 路由与接口
│       ├── schemas/           # 入参 / 出参模型（字段对齐功能设计文档）
│       ├── services/          # 任务调度、状态机、队列
│       ├── worker/            # 切图推理任务、GPU 调度
│       ├── core/              # 配置、常量、自定义异常
│       └── pipeline/          # 切图 / 推理 / 拼接 / 颜色一致性
├── models/                    # 模型定义与推理封装（不放权重）
│   └── architectures/
├── training/                  # AutoDL 训练脚本与配置
│   ├── configs/
│   └── scripts/
├── tests/                     # 测试（与源码隔离，镜像命名 test_*.py）
├── scripts/                   # 工具脚本
├── docs/                      # 设计文档（文本 / Markdown；大图用外链）
├── data/                      # 训练 / 验证数据（不入库）
├── weights/                   # 模型权重（不入库）
├── uploads/                   # 客户上传暂存（不入库）
├── results/                   # 推理结果（不入库）
├── CONTRIBUTING.md            # 协作规范（分支 / 提交 / PR / 归位规则）
├── .env.example               # 环境变量模板（真实 .env 不入库）
├── 全局约束.md
├── Agent-Constraints.md
├── .gitignore
└── README.md
```

**归位速查**：源码 → 对应模块目录；文档 → `docs/`；数据 / 权重 / 上传 / 结果 → 隔离目录且不提交；不确定就开 Issue 问。

多人协作的分支、提交、PR、冲突处理规则见 [`CONTRIBUTING.md`](CONTRIBUTING.md)，它同时针对"负责人被覆盖""协作图片消失"两类历史问题给出了防线。

---

## 6. 仓库内容边界（安全红线）

**绝不入库**（`.gitignore` 已配置）：
- 模型权重：`*.pth` / `*.ckpt` / `*.onnx` / `*.safetensors` / `*.pkl`，`checkpoints/` / `weights/`
- 医疗图像：`*.svs` / `*.tif` / `*.tiff` / `*.ndpi` / `*.mrxs`，`data/` / `datasets/` / `uploads/` / `results/`
- 本地环境与日志：`.env` / `*.log` / `venv/` / `.venv/`
- 前端依赖与构建产物：`node_modules/` / `dist/`

**客户上传数据**：默认去标识化、限期暂存，不进入训练集；生产数据不得推送到公共仓库。

详细规则见 [`全局约束.md`](全局约束.md) 第 7 节与 [`Agent-Constraints.md`](Agent-Constraints.md)。

---

## 7. 文档索引

| 文档 | 说明 |
| --- | --- |
| `CONTRIBUTING.md` | 协作规范：目录归位、分支 / 提交 / PR、冲突处理 |
| `全局约束.md` | 开发全局约束（中文，Ver 1.2） |
| `Agent-Constraints.md` | 面向 coding Agent 的 MUST/MUST NOT 约束（英文，Ver 1.2） |
| `.env.example` | 环境变量模板（真实 `.env` 不入库） |
| `docs/功能设计文档.xlsx` | 功能模块、入参/出参、负责人、工时、验收标准（待入库） |
| `虚拟染色项目流程图_V3` | 端到端流程图（HTML / MMD / PNG，待入库） |

---

*文档属性：本项目为科研与技术验证原型，以上为规划与实施说明；未执行真实环境测试，不构成任何临床有效性或合规准入结论。*
