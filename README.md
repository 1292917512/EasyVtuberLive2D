> **梦璃自用定制 Fork**（`1292917512/EasyVtuberLive2D`，与主人共同维护）：本分支在原作者 `yuyuyzl/EasyVtuberLive2D` 基础上内置了**可选的阿里 `--backend aliyun`（`qwen-image-3.0-pro`）后端**与 Windows Git Bash 防 WSL 劫持修复，并固定了**严格遵循官方 P-1→P0→P1→P1.5→P2→P3 标准流程**的执行口径（云端生图在 Mac 端由梦璃生成并验收后迁移至 win-pc；抠底统一用官方原版 `scripts/p0_matte_defringe.py`，浅色系/白衣角色走纯绿幕脊线反解）。
> 详细运行契约见 **[README_MENGLI.md](./README_MENGLI.md)**；下文为原作者上游说明。

# EasyVtuberLive2D

<p align="center">
  <strong>从「单图实时滤镜」到「真·4K 分层 PSD + 原生 Live2D (.moc3) 自动化管线」</strong><br/>
  <a href="https://github.com/yuyuyzl/EasyVtuber">EasyVtuber</a> 原作者终极填坑之作 · 全链路 Agent Skill（<code>easyvtuber-live2d</code>）
</p>

<p align="center">
  <a href="https://cohub.live/yuyuyzl/easyvtuber/w/easyvtuber-live2d"><strong>👉 在线实时试玩原生 .moc3 模型（零 SDK WebGL2 交互台：Lyra / Cathead / Classic + 42 层 PSD 透视拆解）</strong></a>
</p>

![EasyVtuberLive2D 8-Character Native Live2D Showcase](./assets/showcase_banner.jpg)

---

## 为什么做 EasyVtuberLive2D？（从 1.0 到原生 `.moc3` 的范式跃迁）

几年前我开源了 [**EasyVtuber**](https://github.com/yuyuyzl/EasyVtuber)，让很多人第一次用单张立绘直接开播。但在「实时神经网络渲染」的旧架构下，有三个物理天花板始终无法突破：

1. **512×512 画质锁死**：推流镜头一旦拉近人脸，线稿迅速发糊；
2. **时刻抢占游戏显卡**：直播全程每帧实时跑神经网络推理，与 3A 游戏争抢 GPU 显存；
3. **生态孤岛与假物理**：长发粘着脖子像果冻拉伸，没有真正独立的分层遮挡，也永远导不出 `.moc3` 进 **VTube Studio**。

**EasyVtuberLive2D** 选择了彻底换代的技术路线——**让 THA4 神经网络退居幕后当离线“动作老师”，把真正的 `.moc3` 交给直播舞台**：

| 维度 | EasyVtuber (1.0 实时推理) | 传统手拆 + Cubism 精绑 | **EasyVtuberLive2D (本项目)** |
| :--- | :--- | :--- | :--- |
| **输入门槛** | 单张 512² 半身图 | 画师分层 PSD | **一句话从零生图 / 单张二次元立绘 / 既有分层 PSD** |
| **母版分辨率** | `512 × 512` | 视画师原稿而定 | **`3328 × 4992` (2:3 腰上直拆) / `4096 × 4096` (胸像)** |
| **开播 AI 显存占用** | 持续占用独显算力与显存 | `0 MB` | **`0 MB`（纯原生 `.moc3` 二进制，直接拖入 VTube Studio）** |
| **遮挡与拆层质量** | 单层像素拉伸变形 | 人工重绘补全（工期按周/月计） | **未切割 4K 母版外科级重绘拆层（40+ 层实心隐藏搭接）** |
| **动态与微物理** | 无独立惯性物理 | 手工调参绑定 | **离线九轴神经蒸馏 + 四阶长发相位波浪 + 差动果冻眼 + VTS 五元音** |

---

## 核心特性与四大工程阶段

本仓库是一个符合 Agent Skills 规范的工业级自动化技能包（Skill ID：`easyvtuber-live2d`），支持**三类交付出口**，丰俭由人：

- **出口 1｜仅交付 4K 分层 PSD 三件套**：执行至 `P1.5` 盲审通过，产出 `<tag>.psd` + `layers_manifest_<tag>.json` + `<tag>_closed_mouth_composite.png`（内置纯 Python 二进制 PSD 编解码器，零外部插件依赖）；
- **出口 2｜单图 / 从零生图 → VTube Studio 正式模型**：完整跑通 `P-1 → P3` 与闭环盲审，交付即用 `*_VTS.zip`（含标准遮挡版与 `transbrow` 刘海透眉双变体）及分层 PSD；
- **出口 3｜既有分层 PSD → VTube Studio 正式模型**：跳过生图开销，经 `P1.5` 边界精修后直接进入 `P2 → P3` 蒸馏编译。

### 全链路四阶段流水线

1. **P-1 & P0｜4K 母版画质安检与绿幕窄缝反解**
   - 抠图前强制核验未抠图母版的 `4K`（`3328×4992` / `4096×4096`）`400%` 线稿锐度；
   - 针对极易糊边的浅银白发角色支持 `#00FF00` 纯绿幕生成与窄缝脊线溢色反解，自带底边 `16px` 延伸保护。
2. **P1 & P1.5｜未切割母版外科拆层与 `M0` 停点机制**
   - **拒绝喂挖碎残片**：Wave 0 `Color-ID` 仅定位部件锚框与头部倾角 $\gamma$；
   - **Wave 1a `M0` 前发总成停点**：先审过擦净叠眉、保留柔和发梢的前发总成 `M0`，再拆出完整发冠 `FrontBangs` 与 `35–50px` 纯发色根舌 `SideHairR/L`；
   - **遮挡结构原位重绘**：正面漫射去影裸脸（无残耳）、双参考图原位眉毛、按外眦结构自适应的 `16:9` 微距眼线拆分，以及 `Pendant / Ribbon [OVER Collar] OVER Neck OVER Shirt` **领口与躯干连续底材搭接**（通过 `ownership.json` 声明槽位原生兼容有领制服、无领男装、露耳短发及裤装造型）；
   - **局部外科返修**：单层瑕疵直接通过 `--only <job_tag>` 定向重抽，其余图层严格锁定 SHA-256 指纹缓存，绝不连带重扣费。
3. **P2 & P3｜THA4 非刚性九轴蒸馏与表现力物理编译**
   - **双 Pass `9×9` + 复合姿态逆场蒸馏**：利用 FISTA 去台阶优化与空间父网格，将 THA4 `mode_07` 的 2.5D 转头透视与眼口形变编译为 `11×11` 零翻面 Cubism 顶点网格；
   - **原生表现力物理（`flow_physics`）**：过肩长发四阶 Bernstein 连续惯性链（发冠锁相头骨、发梢滞留 `~233ms`）、主次高光反向差动果冻眼（`iris_jelly`）、眨眼睫毛回弹微颤（`lid_flick`，闭眼严格归零零泄漏），以及 **VTube Studio 原生 `A / I / U / E / O` 五元音口型矩阵**。
4. **反幻觉终验｜「自然 = 像 THA」黄金准则与隔离盲审**
   - **软硬门限分治**：网格翻面、闭嘴漏口、遮罩错接、哈希断链等硬错误一票否决；启发式软门限（如局部视差引起的全图 PSNR 波动）默认阻断逼迫看图，支持拼出 `① P0 原画 + ② THA4 同姿 + ③ Core 渲染` **1:1 三联板**据实裁决并写入 `gate_bypass.json` 透明披露，**绝不为刷数值分数把画面改僵改丑**；
   - **跨会话只读盲审**：强制拉起与制作上下文物理隔离的独立只读视觉 Agent，基于 `400%` 左黑底+右棋盘格无损切片、60Hz VTS 面捕闭环仿真与 16 组极限角单眼 Wink 报告完成终审签发。

---

## 快速开始（Quick Start）

### 1. 安装 Skill 到你的 Agent 环境

支持 [Cohub](https://cohub.live/referrals/EoudvMvjZZXj)、Claude Code、Codex、Cursor、Antigravity 等所有兼容 `SKILL.md` 的 Agent 环境：

```bash
# 方式 A：直接克隆至工作区 .agents/skills 目录
git clone https://github.com/yuyuyzl/EasyVtuberLive2D.git .agents/skills/easyvtuber-live2d

# 方式 B：使用 skills CLI 安装
npx skills add yuyuyzl/EasyVtuberLive2D
```

### 2. 运行零费用环境体检与离线自检

无需任何 API Key 或 GPU 权重即可验证本机环境就绪状态与确定性算子套件：

```bash
# 探测当前机器的 Python 栈 / 生图后端 / THA4 权重 / 官方 Cubism Core 状态
python .agents/skills/easyvtuber-live2d/scripts/env_doctor.py \
  --target full_moc3 --tier fullbody --quality balanced --concurrency 5

# 若仅需交付 4K 分层 PSD 三件套（纯 CPU 即可）：
python .agents/skills/easyvtuber-live2d/scripts/env_doctor.py --target p1_psd --tier fullbody

# 运行零配额、零 GPU 离线契约与二进制 PSD / .moc3 往返自检
python .agents/skills/easyvtuber-live2d/scripts/self_test.py
python .agents/skills/easyvtuber-live2d/scripts/test_v9.py
```

### 3. 交给 Agent 开跑

在会话中直接告诉你的高阶视觉 Agent：
> *“使用 `easyvtuber-live2d` 帮我把这张角色立绘做成 4K 分层 PSD 和 VTube Studio 模型（先跑 `env_doctor.py` 检查环境）。”*

---

## 运行依赖矩阵

| 交付出口 | Python 科学计算栈 | 4K 画布锁死生图后端 (`NB3Runner`) | PyTorch + THA4 `mode_07` | Node.js + 官方 Cubism Core |
| :--- | :--- | :--- | :--- | :--- |
| **仅 4K 分层 PSD 三件套** (`P-1 → P1.5`) | **必需**（纯 CPU：`numpy` / `scipy` / `opencv-python` / `Pillow`） | **必需**（显式指定 `--backend {cohub\|gemini\|openai\|command\|manual}`） | 不需要 | 不需要 |
| **既有 PSD → VTS 模型** (`P2 → P3`) | **必需** | 不需要（零生图调用） | **本机或远端/Colab GPU**（单角色采样约 3–5 分钟） | **正式终验与打包必需**（Node 18+ & `live2dcubismcore.min.js`） |
| **单图 / 从零生图 → VTS 模型** (`P-1 → P3`) | **必需** | **必需**（首选 `nano-banana-3`，自带 SHA-256 指纹防重扣缓存） | **本机或远端/Colab GPU** | **正式终验与打包必需** |

> **无本地独显用户的远程 GPU / Colab 桥接**：`P2` 蒸馏与 `P1`/`P3` 天然解耦。轻薄本用户可运行 `python scripts/export_p2_colab_bundle.py --psd job/p1/avatar.psd --manifest job/p1/layers_manifest_avatar.json --out-dir job/p2_remote` 一键导出自包含闭包与 Notebook，在 Colab 或任意云 GPU 跑完约 5 分钟采样后，将 `rig_bundle.json` + `tha4_anchors.npz` 带回本机纯 CPU 完成编译与打包。

### 推荐主力宿主环境：[Cohub](https://cohub.live/referrals/EoudvMvjZZXj)

展示页中的全部 8 个 4K 实测角色均在 [**Cohub**](https://cohub.live/referrals/EoudvMvjZZXj) 中生产与盲审完成：
- **原生 `--backend cohub` 直通 `nano-banana-3`**：安装 `@neta-art/cohub-cli` 登录即调，满足 P1 拆层严苛的 `4K CANVAS LOCK`（像素级原位擦除补全不漂移）与双参考图对比编辑，配合指纹缓存实测 7 个标准 4K 角色累计生图账单合计仅 `$17.47`（最低单角色 `$0.25`）；
- **Cohub Local + 跨会话隔离盲审**：一行挂载本机 GPU 跑 THA4 与 Cubism Core，同时在云端 Space 一条 `cohub spaces prompt --read-only` 即可拉起高阶视觉模型完成全新上下文 `400%` 切片盲审。

---

## 目录结构

```text
EasyVtuberLive2D/
├── SKILL.md                 # Agent 工作流总纲、软硬门限准则与阶段指令契约
├── README.md                # 项目说明与快速上手指南
├── references/              # 按阶段挂载的深度工程规范与排障手册
│   ├── environment_and_backends.md
│   ├── p1_split_spec_and_prompts.md
│   ├── nb3_prompts_and_recipes.md
│   ├── manifest_and_layer_spec.md
│   ├── edge_quality.md
│   ├── p1_hair_probe.md
│   ├── qc_gates_and_antipatterns.md
│   ├── p2_distill_and_colab_bridge.md
│   ├── p3_cubism_compile_and_physics.md
│   ├── v86_profiles.md
│   ├── acceptance.md
│   └── architecture_and_troubleshooting.md
└── scripts/                 # 全链路确定性算子、蒸馏器、.moc3 编译器与仿真审计套件
    ├── env_doctor.py        # 零费用跨平台环境与后端就绪探测
    ├── nb3_runner.py        # 显式多后端生图适配器 + SHA-256 指纹缓存 + 假棋盘格净化
    ├── p0_matte_defringe.py # P0 窄缝/脊线/绿幕溢色反解与底边保护
    ├── p1_parse_color_id.py # Wave 0 语义锚框与头部倾角规划
    ├── p1_pipeline.py       # Wave 1a (M0 停点) / Wave 1b / Wave 2 外科拆层主编排
    ├── p15_edges.py         # P1.5 预乘边界精修
    ├── psd_packager.py      # 纯 Python 8-bit 二进制 PSD 读写与 Manifest 校验器
    ├── p1_qc_gate.py        # P1 分离态位移压力 (G1-G8) 与双底 400% 切片生成
    ├── p1_occlusion_probe.py# P1 无标注青绿底遮挡分离与反向错位揭底显影探针
    ├── workflow.py          # P2/P3 校准配置生成、非刚性蒸馏、物理编译与审查总控
    ├── p3_compiler.py       # 原生 Live2D Cubism .moc3 / model3 / physics3 / VTS 编译
    ├── vts_sim_audit.py     # 60Hz OneEuro VTS 面捕闭环仿真与 16 组极限角 Wink 审计
    ├── package_vts.py       # 哈希链校验与 VTube Studio 即用 ZIP 签发打包
    └── self_test.py         # 零配额离线全链路自检套件
```

---

## VTube Studio 导入小贴士 & 第三方许可边界

- **导入 VTube Studio**：将产物 `*_VTS.zip` 解压后的完整 `model_<name>/` 目录放入 VTube Studio 的 `Live2DModels` 目录即可。若需在大角度侧脸转头时自由做**单眼独立 Wink**，建议在 VTS 摄像头设置中将「**同步眨眼 (Link Eye Blinking)**」改为**“从不”**。
- **第三方组件与权重授权说明**（本仓库**不内置、不分流**任何第三方模型权重或专有二进制文件）：
  1. **THA4 (`talking-head-anime-4-demo`)**：上游源码采用 MIT 许可证，但其官方 `mode_07` 预训练模型权重采用 **[CC BY-NC 4.0（非商业性使用）](https://github.com/pkhungurn/talking-head-anime-4-demo)** 许可。涉及商业场景使用前，请务必自行核实并遵守上游许可边界。
  2. **Live2D Cubism Core (`live2dcubismcore.min.js`)**：受 [Live2D Proprietary Software License Agreement](https://www.live2d.com/eula/live2d-proprietary-software-license-agreement_en.html) 约束，请从 Live2D 官方 SDK 渠道获取并遵守其使用与分发条款。

---

## English Overview

**EasyVtuberLive2D** (`easyvtuber-live2d`) is an industrial-grade AI Agent Skill created by the author of [EasyVtuber](https://github.com/yuyuyzl/EasyVtuber). Instead of running a 512×512 neural network every frame during your livestream (burning GPU VRAM and locking you out of VTube Studio), **EasyVtuberLive2D** turns a text prompt or a single anime character illustration into:

1. **A 4K (`3328×4992` or `4096×4096`) 40+ layer PSD** with full occlusion inpainting (clean shadow-free bare forehead under bangs, native dual-reference eyebrows, `C+` 3-part eye rig, and solid collar-neck-shirt overlap sandwiches);
2. **A genuine, zero-AI-VRAM native Live2D `.moc3` VTube Studio model**, distilled offline from THA4 `mode_07` non-rigid 9-axis deformations and compiled with 4-stage Bernstein long-hair wave inertia (`~233ms` tip lag), differential jelly eye highlights, blink lid-flick, and VTS 5-vowel (`A/I/U/E/O`) lip-sync.

Explore the browser-native Zero-SDK WebGL2 live `.moc3` interactive stage (Lyra, Cathead, Classic), 42-layer PSD exploder, and 9-character 60FPS Core showcase here: **[Live Interactive Showcase on Cohub](https://cohub.live/yuyuyzl/easyvtuber/w/easyvtuber-live2d)**.
