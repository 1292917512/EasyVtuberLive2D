# 运行环境、外部依赖、生图后端与跨机器执行契约（`environment_and_backends.md`）

本文件说明 `EasyVtuberLive2D`（`easyvtuber-live2d`）各阶段所需的运行依赖、生图能力契约、THA4 蒸馏环境、跨机器传递格式与第三方许可边界。**本文件陈述项目需求与已验证组合，不限制执行者根据用户实际机器与网络环境自主选择最合适的配置方式**（优先使用隔离虚拟环境，避免污染用户全局环境；涉及付费调用、大型权重下载或向远端上传用户原画素材前，须向用户说明并取得同意）。

---

## 1. 各交付目标所需的环境矩阵

先运行零费用环境探测脚本调查当前机器状态（即使尚未安装 `numpy` / `scipy` / `torch` 也可直接运行）：

```bash
python scripts/env_doctor.py --target full_moc3 --tier fullbody --quality balanced --concurrency 5
# 若用户仅需分层 PSD 三件套：
python scripts/env_doctor.py --target p1_psd --tier fullbody
```

| 阶段 / 目标 | Python 科学计算栈 | 生图后端（`NB3Runner`） | PyTorch + THA4 `mode_07` | Node.js + 官方 Cubism Core |
|---|---|---|---|---|
| **仅交付分层 PSD 三件套**（P-1 → P1.5） | 必需（纯 CPU） | 必需（或 `manual` 手工回填） | 不需要 | 不需要 |
| **既有合格 PSD → 正式 VTS 模型**（P2 → P3） | 必需 | 不需要 | 本机或任意远端 GPU 必需 | 正式终验与打包必需 |
| **单图 / 从零生图 → 正式 VTS 模型**（P-1 → P3） | 必需 | 必需 | 本机或任意远端 GPU 必需 | 正式终验与打包必需 |

> **注意**：`env_doctor.py` 检测到环境变量、CLI 或文件存在仅代表“已配置（configured）”，不代表远端 API 额度、模型权限或 GPU 推理已通过实测。此外，`env_doctor.py` 中的 `estimated_wall_time_minutes` 为无重试理想批处理纯脚本计算耗时，而含 Agent 选卡、M0/P1/P3 视觉盲审与局部 `--only` 返修的**单角色典型完整制作工时为 1.5～4 小时**（复杂半身/腰上角色约 2.5～3.5 小时）。

---

## 2. Python 运行时与基础依赖

- **所需包**：`numpy`、`scipy`、`opencv-python`（`cv2`）、`Pillow`（`PIL ≥ 9.1`）。
- **`psd-tools`（可选）**：`scripts/psd_packager.py` 与 `scripts/p1_hair_probe.py` 均已内建纯 Python 8-bit 扁平图层二进制 PSD 编解码回退（无 `psd-tools` 时自动启用 `built-in-binary-codec`，无需配置任何外部 `_vendor` 目录）。若需读取含复杂图层组或特殊压缩格式的外部设计师 PSD，可额外安装 `psd-tools`（或设 `PSD_TOOLS_VENDOR`）。
- **已验证组合（参考值，非强制锁死版本）**：
  - Python `3.10.5`、`numpy 1.26.3`、`scipy 1.12.0`、`Pillow 9.5.0`、`opencv-python 4.9.0.80`（可选 `psd-tools 1.24.0`）。
- **Windows 中文 / 含空格路径兼容性**：生产读写统一走 `PIL.Image` 与 `pathlib` / UTF-8 文件流；执行者自行编写辅助脚本时，**切勿在 Windows 中文路径上直接调用 `cv2.imread()` / `cv2.imwrite()`**（OpenCV 在 Windows ANSI 路径接口下对非 ASCII 路径会静默失败不报错），应改用 `PIL.Image` 或 `nb3_runner.load_rgba` / `save_rgba`。

---

## 3. 生图后端契约（`scripts/nb3_runner.py`）

### 3.1 为什么没有 `auto` 自动选择后端
不同 Harness 与用户机器常常同时存在多个环境变量或 CLI（例如宿主常驻 `GEMINI_API_KEY`，同时本机装有 `cohub` CLI 或自定义多模态网关），静默猜测默认后端极易误调错误接口或错误计费。**因此所有涉及生图的脚本均已禁用 `auto`**：执行者必须根据 `env_doctor.py` 与用户实际环境自行判断，通过命令行 `--backend <名称>` 或环境变量 `NB3_BACKEND=<名称>` **显式指定后端**。

### 3.2 生图模型能力要求与替换注意事项
当前经过大规模多角色实证的首选方案是 **`nano-banana-3`（NB3）**。P-1 与 P1 对底层图像编辑/生成模型有四项硬性能力依赖：
1. **严格画布像素级锁死（`CANVAS LOCK`）**：输入未切割母版裁框后，原位擦除/补全指定部件，不发生缩放、平移、居中重构图或线条粗细漂移；
2. **双参考图原位对比编辑**：Wave 2 眉毛（`[带刘海原画, 同坐标干净裸额]`）、闭眼/笑眼与口型（`[同坐标干净素脸, 原画五官]`）依赖两张同坐标参考图同时输入；
3. **4K 锐利赛璐璐线稿保持**：支持 `1:1`（`4096×4096`）、`2:3`（`3328×4992`）、`16:9` 微距等精确画幅的高分辨率输出；
4. **原生 8-bit 透明背景（或纯净底色退路）**：`nb3_runner.py` 自带 `sanitize_nb3_transparency` 假棋盘格/纯色角点自动清理兜底，但细发梢柔和半透明过渡与无光晕原墨线仍高度依赖模型原生 RGBA 能力。

若用户环境需改用其他多模态生图网关或新模型，**约束标准始终是产物质量而非服务商名称**；替换模型后须在 Wave 1a（`M0`、`FaceBase`、`Neck`）与 Wave 2（双参眉毛、闭嘴线）重点核查是否出现重居中错位、遮挡补全留洞、发梢硬切或线稿糊化。

### 3.3 已内建的五种后端适配器与配置参数

| `--backend` / `NB3_BACKEND` | 所需环境 / 参数 | 说明 |
|---|---|---|
| `cohub` | 本机已安装并登录 `cohub` CLI；默认模型 ID 为 `nano-banana-3`（可用 `--model` / `NB3_MODEL` 覆盖） | 已完成多角色全链路生产验证。**Windows 注意**：`cohub.cmd` 批处理入口需配合 `PATH` 中的 Git Bash（`bash.exe`）与同名无后缀 shim 以零转义损耗传递多行提示词（`env_doctor.py` 会自动检查 `windows_shim_missing_bash`）。 |
| `gemini` | `GEMINI_API_KEY`（或 `GOOGLE_API_KEY`），可选 `GEMINI_BASE_URL`；**必须显式指定 `--model <官方模型ID>` 或 `NB3_MODEL`** | 直接调用 Google Gemini REST `generateContent`（`responseModalities: ["TEXT", "IMAGE"]` + `imageConfig`），零第三方 SDK 依赖。不同服务商模型 ID 与商品名不同，须按实际可用模型显式指定。 |
| `openai` | `NB3_API_BASE` + `NB3_API_KEY`（或 `OPENAI_API_KEY`）；**必须显式指定 `--model <模型ID>` 或 `NB3_MODEL`** | 调用 `/chat/completions`（`modalities: ["text", "image"]` + 多图 `image_url` data URI）。普通纯文本 OpenAI Key 不可用，须确认目标网关支持多参考图输入与指定画幅高分图片输出。 |
| `command` | `NB3_CMD_TEMPLATE` | 自定义命令模板，支持占位符 `{prompt_file}`、`{image0}`、`{images}`、`{aspect}`、`{image_size}`、`{out_png}`，便于执行者接入用户自有脚本或新接口。 |
| `manual` | 无需网络密钥 | 在 `cache_dir` 导出 `*.manual_task.json`（含裁切好的参考图路径、目标画幅、完整提示词与期望输出 PNG 路径），图片就位后原命令重跑即自动命中继续。 |

- **指纹缓存与零额外扣费保护**：`NB3Runner` 按 `[backend, model, aspect, image_size, sanitize_alpha, framed_prompt, input_image_sha256_list, contract]` 计算 SHA-256 指纹写入 `<tag>.index.json`。设 `NB3_CACHE_ONLY=1` 可强制纯离线缓存运行（未命中立即报错，绝不发请求）；传 `--only <tag>` 局部重抽时，若未选中兄弟任务缺缓存或指纹过期会直接阻断，绝不静默连带重购。

---

## 4. P2 THA4 计算环境与跨机器执行契约

正式模型（非预览）必须运行 **THA4 `mode_07`** 教师神经网络采样（`--mode analytic` 仅生成几何椭球预览，`preview_only=true`，会被 `package_vts.py` 硬错误拦截，严禁冒充正式交付）。

### 4.1 本机运行所需资源
- 安装支持可用加速设备（CUDA 或 Apple Silicon MPS）的 `torch`。
- 获取官方开源项目 [`talking-head-anime-4-demo`](https://github.com/pkhungurn/talking-head-anime-4-demo) 源码（包含 `src/tha4/poser/modes/mode_07.py`）。
- 放置 `mode_07` 的 **5 个预训练权重文件**（置于 `<THA4_ROOT>/data/tha4/` 或 `<THA4_ROOT>/data/models/mode_07/`）：
  - `eyebrow_decomposer.pt`
  - `eyebrow_morphing_combiner.pt`
  - `face_morpher.pt`
  - `body_morpher.pt`
  - `upscaler.pt`
- 通过命令行 `--tha4-root <路径>`（`workflow.py`、`p2_distill_cli.py`、`env_doctor.py` 均支持）或环境变量 `THA4_ROOT` 指定根目录。
- **已验证组合（参考值，非强制版本限制）**：Windows x64、NVIDIA RTX 4090、Python `3.10.5`、`torch 1.13.1+cu117`（单次完整双视图 `9×9` + 空间父网格 + R9 口型采样约 3～5 分钟）。

### 4.2 跨机器 / 远程 GPU 执行契约
P2 蒸馏与 P1/P3 天然解耦。若当前执行机器无合适本地 GPU，可在用户拥有的任意远程 Linux GPU 服务器、云租赁实例或 Colab 上单独完成 P2，再带回本机纯 CPU 完成校准、编译与验收：
- **传入远端的唯一输入**：已完成 P1.5 精修且哈希锁定的 `<tag>.psd` + `layers_manifest_<tag>.json`（上传前须获用户授权）。
- **从远端带回的唯一输出**：成对产出的 **`rig_bundle.json`** 与 **`tha4_anchors.npz`**（置于同一目录下，内含源 PSD/Manifest SHA-256 绑定与 9 极位 THA4 Warped/Merged 真值锚点）。
- **自包含打包参考**：可调用 `python scripts/export_p2_colab_bundle.py --psd job/p1/avatar.psd --manifest job/p1/layers_manifest_avatar.json --out-dir job/p2_remote` 自动按 AST 依赖闭包打包所需全部本地脚本与参考 Notebook，也可由执行者按用户实际计算环境自行组织传输执行。
- **本机回填构建**：
  ```bash
  python scripts/workflow.py fit-profile job/p1 avatar job/fit.json
  python scripts/workflow.py build job/p1 avatar job/build --profile job/fit.json --rig job/p2_remote/rig_bundle.json --reviewed-psd <REVIEWED_PSD_SHA256>
  ```

---

## 5. P3 官方 Cubism Core 运行时环境

- `.moc3` 编译本身（`p3_compiler.py` / `moc3_writer.py`）仅需纯 Python 科学计算栈，无外部二进制依赖。
- **正式终验与打包（`runtime_audit.py`、`extended_audit.py`、`vts_sim_audit.py`、`package_vts.py`）必须具备**：
  1. `node`（Node.js 运行时，已在 Node 18+ / 26 实测）；
  2. 官方 Live2D Cubism SDK for Web 中的 **`live2dcubismcore.min.js`**（例如 Cubism Core 5.1.0），通过命令行 `--cubism-core <文件绝对路径>` 或环境变量 `CUBISM_CORE` 指定（或放置于 `~/.cache/cubism/live2dcubismcore.min.js`）。
- 缺少官方 Core 时，纯 Python `p3_verifier.py` 仅能做离线几何翻面预检，不能替代官方 `csmHasMocConsistency` 二进制一致性校验与实际贴图双采样渲染审查。

---

## 6. 阶段产物契约与跨会话续跑

所有关键产物均通过 SHA-256 哈希链防串改防陈旧：
- `job/p1/work/scene_plan.json` 绑定 `input_sha256`、`orig_sha256` 与已审 `ownership_sha256`；
- `job/p1/<tag>.psd`（含 `meta.edge_stage`）与 `layers_manifest_<tag>.json` 的 SHA-256 同时锁定 `job/fit.json`、`rig_bundle.json`、`calibrated.json` 及 `job/build/result.json`；
- 任何上游输入（如重抽某个 P1 图层生成了新 PSD）变更后，必须在新输出目录重新生成对应的 `fit.json` 与后续构建，**严禁手工篡改 JSON 内的哈希绕过校验**。

为应对长任务上下文压缩、终端会话中断或跨机器接力，建议执行者在每个角色的任务根目录维护一份简明 **`job/STATUS.md`**：

```markdown
当前阶段：P1 Wave 1a 已审 M0 / P1.5 已完成 / P2 已完成 / 待终验
显式生图后端：cohub (model: nano-banana-3)
采用母版：job/p0/art.png (sha256: ...)
当前正式分层目录与 PSD 哈希：job/p1/avatar.psd (sha256: ...)
已完成肉眼审片项：Step 0 抠底 / Wave 0 Color-ID / M0 前发总成 / P1 g7_07+g7_08+400%
待解决问题 / 软门限核查记录：无
下一步命令：...
```

---

## 7. 第三方软件与权重许可边界

面向外部或商业场景交付前，须注意并向用户如实说明以下第三方组件的授权差异：
1. **THA4（`talking-head-anime-4-demo`）**：上游源码采用 MIT 许可证，但其官方预训练模型权重采用 **[CC BY-NC 4.0（非商业性使用）](https://github.com/pkhungurn/talking-head-anime-4-demo)** 许可。本 Skill 不内置分发 THA4 权重；涉及商业用途前须由使用方单独核实相关许可边界。
2. **Live2D Cubism Core（`live2dcubismcore.min.js`）**：受 [Live2D Proprietary Software License Agreement](https://www.live2d.com/eula/live2d-proprietary-software-license-agreement_en.html) 约束，本 Skill 不内置分发该文件，须由用户从 Live2D 官方渠道获取并遵守其使用与分发条款。
