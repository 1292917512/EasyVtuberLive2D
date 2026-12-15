---
name: easyvtuber-live2d
description: 单张二次元角色图或从零生图 → 4K 工业级分层 PSD 三件套（P-1 → P1.5），或继续经 THA4 非刚性九轴/五官蒸馏（P2）与 VTS 五元音/表现力物理原生编译（P3）交付完整 Live2D / VTube Studio 模型；亦支持由既有分层 PSD 直接构建模型。
---

# EasyVtuberLive2D｜单图 / 从零生图 → 4K 分层 PSD 与原生 Live2D 工作流总纲

适用标准二次元平涂或轻赛璐璐。写实、厚涂、复杂半透明叠色不保证可自动拆分；本流程不是免审黑盒。以原画、用户直播镜头尺度和中间态/组合姿态动作为准：**运动与分离态优先，静态叠回 PSNR 只作对齐旁证**。一次只处理当前角色；保留原画、云端原始返回、历史交付和教师原始 rig；每个修订用独立新目录，禁止复制任何老角色的像素坐标、层序、色值或现场猴补丁。未验证的项目必须明确写“未验证”。

### 交付出口、路径与运行约定

- **三类交付出口**（统一由本 Skill 覆盖，无需其他副 Skill）：
  1. **仅分层 PSD 三件套**：执行第 1～2 节至 P1.5 盲审通过，交付 `<tag>.psd` + `layers_manifest_<tag>.json` + `<tag>_closed_mouth_composite.png`；
  2. **单图 / 从零生图 → 正式 VTS 模型**：完整执行第 1～4 节；
  3. **既有分层 PSD → 正式 VTS 模型**：未过 P1.5 时先按 [边界精修](references/edge_quality.md) 跑一次 `p15_edges.py`，再执行第 3～4 节。
- **路径与隔离**：所有 `scripts/` 与 `references/` 均相对本 Skill 目录解析；所有任务输入、缓存和产物写入独立任务目录（如 `job/`），**严禁写入 Skill 目录**。长任务建议维护简明 `job/STATUS.md` 记录阶段、PSD 哈希与已审项以便续跑。
- **局部打回与增量返修（`r02+`）**：对已交付模型做单层换色/补内染/调物理等定向返修时，按 [分阶段配置第 4 节](references/v86_profiles.md) 走增量路径（`p15_edges.py --only <role> --reuse-refined` + `workflow.py build --reuse-rig`），免除无关层重复精修与重复 THA4 GPU 蒸馏。
- **显式后端（无 `auto` 猜测）**：首次运行或跨环境必读 [运行环境与后端契约](references/environment_and_backends.md)，先跑 `env_doctor.py` 调查环境，再由执行者显式指定 `--backend {cohub|gemini|openai|command|manual}`（或 `NB3_BACKEND`；`gemini`/`openai` 须同时传 `--model` 或 `NB3_MODEL`）。底层架构、已废除旧补丁与症状排障速查见 [架构与排障](references/architecture_and_troubleshooting.md)。

---

## 0. 黄金标准：自然 = 像 THA（门限只是辅助定位，开工前必读）

- **头部和面部变形的目标是自然，而判断自然的最好方式就是像 THA**（同参数下 `P0 → THA4 Merged` 的画面；P1 静态拆层则对照 P0 原画与 THA 的运动结果）。脚本里的所有数值门限（PSNR/IoU、过零速度比、睫毛面积比、飞点/重叠像素、物理峰值区间、VTS 极限角漏白……）**只是辅助定位疑点的手段，绝不是目标本身**。门限过了但不像 THA = 不合格；门限没过但像 THA，先查清门限指的问题是否真实存在。
- 「像 THA」针对头脸变形，不要求后发、双尾、衣饰等附加物理逐帧贴合 THA；关物理对照头脸，开物理另看挂点、惯性与回弹。
- **软门限“不带参即阻断，带参可绕过”**：下表所列极易让执行者钻牛角尖的启发式门限，默认仍会 `exit 1` / 抛错把你拦住（逼你先看图）；但支持在命令行追加 `--bypass-gate <门限代码或前缀>`（可重复）+ `--bypass-reason "<与 THA 并排对比的结论>"` 绕过。门限规则统一定义在 [`scripts/gate_policy.py`](scripts/gate_policy.py)，报错信息会打印本条原则与可用代码。
- **被门限拦住时的唯一处理顺序**：
  1. **首先尝试解决门限提到的问题**（定位到具体图层/区域，看图确认它是不是真问题，只返工出问题的那一层/那一段）；
  2. **解决之后，必须再次和 THA 的结果并排对比**（同姿态、同参数、不裁边）；
  3. **如果你过了门限，但和 THA 产生了明显差异，并且你坚持门限本身要解决的问题并不存在，则不要应用这次变更**（保留更像 THA 的版本），用 `--bypass-gate ... --bypass-reason ...` 绕过门限进入下一步。
  - 严禁为过门限而把画面改得不像 THA：例如写脚本强拉单侧眼睑凑睫毛面积比、全图光流把刘海残差写进裸脸刷 PSNR、硬掰对称/人造微位移凑过零速度比、硬切轮廓凑零重叠。
- **可绕过的软门限代码**（前缀匹配）：

| 阶段 | 代码 | 含义 |
|---|---|---|
| P1 QC | `G1_stray_px`、`G3_bilateral_overlap`、`G7_neck_top_gap_on_chin_lift` | 孤立半透飞点、左右成对层重叠、抬下巴颈顶缝 |
| THA4 对表 | `tha4_teacher_mismatch` | Gate 3 全图对 Warped PSNR ≥26.5 / IoU ≥0.955 |
| 转头 | `zero_crossing_slope_ratio`、`local_velocity_` | 过零左右速度比 / 单顶点局部速度比 <1.30 |
| 眼 | `lash_`、`outer_hook_protrusion_` | 睫毛面积比 0.75–1.25 / 分档闭眼残余、C+ 外眦闭眼越界 |
| 嘴 | `closed_target`、`speech_`、`nonmonotonic_mouth` | 闭嘴误差/覆盖、张嘴序列面积单调性 |
| 物理 | `physics_`、`rear_wave_phase_break` | 峰值区间/饱和/残余/多频标定、后发相位跳变 |
| VTS 仿真 | `vts_G-VTS5`、`vts_extreme_wink_leak` | 1.5× 俯仰增益/双眉独立、极限角单眼 Wink 漏白 |
| 领口/挂饰 | `review_neck_gap_`、`neck_gap`、`ornament_backing_hole` | 局部闭孔 |
| 打包 | `compiler_warnings` | P3 编译器 warnings |

- **硬错误永不可绕过**：哈希/陈旧报告/错模型、非官方 Core、`preview_only`、缺 P1.5 或双采样证据、网格翻面（`grid_flips`/`triangle_flips`，含眼口专项 `eye_flips_*`/`mouth_flips_*`）与各表情档位闭嘴漏口/满开张不开（`mouth_closure_or_opening*`，均不可用 `lash_`/`speech_` 放行）、遮罩接线（`eye_clip_`/`mouth_mask`）、运行时残留参考层、`G-VTS1..4` 面捕映射错误、二进制/ZIP 校验失败、未传 `--reviewed` 等。
- **无状态绕过与落盘披露**：支持绕过的脚本（`p1_qc_gate.py`、`p15_edges.py`、`p1_pipeline.py`、`workflow.py fit-profile/teacher/build`、`runtime_audit.py`、`extended_audit.py`、`tha4_audit.py`、`p3_verifier.py`、`vts_sim_audit.py`、`package_vts.py`、`run_end_to_end.py`）在软门限 `exit 1` 前均已写出完整产物与报告，**无需为补参数重跑耗时步骤**，只在下一步命令各自传入同样的 `--bypass-gate/--bypass-reason` 即可；绕过记录写入 `result.json` 与 `<name>_gate_bypass.json`，交付时必须如实披露。

---

## 1. P-1 & P0：环境检查、母版选卡、4K 画质自检/升采样与抠底

进入本阶段前必读 [运行环境与后端契约](references/environment_and_backends.md)、[拆层规范第 0 节](references/p1_split_spec_and_prompts.md) 与 [提示配方第 2 节](references/nb3_prompts_and_recipes.md)。

- **路线 A（从零生图默认首选：单张 `2:3` `3328×4992` `4K` 腰上半身直拆）**：生 `2–4` 张候选（浅银白发/白衣强烈推荐 `#00FF00` 纯亮绿幕底，常规深色角色可用 `#FFFFFF` 纯白底），做 **`400%` 双眼并排与左右镜像核查**选卡；正视（`0°` 倾角）、睁眼微笑闭嘴、头顶留白 `~5%`、双肩双臂袖口完整且手不挡脸胸挂件、底边裁于腰线以下短裙/下装 `15%–20%`、胸前/腰间可动小件（`ribbon`、`pendant`、`coat_flap`）轮廓清晰独立；全链路走 `--tier fullbody --short-edge 3328`（零头身拼接缝）。
- **路线 B（既有全身立绘 / 纯胸像）**：既有 `2:3` 立绘升至 `4K` 后走 `--tier fullbody --short-edge 3328`（或与 `1:1` 头肩按腰腹余弦合编，严禁刚性贴胸像或肩膀横切长发）；仅用户明确只要纯胸像时用 `1:1`（`4096×4096`）+ `--tier head --short-edge 4096`。
- **抠图前 `4K` 上限画质自检铁律**：进入 P0 前，Agent 必须亲自核验**未抠图原图**分辨率与 `400%` 线稿锐度是否达到 NB3 `4K` 上限（`3328×4992` / `4096×4096`）；未达标必须在**未抠图状态**先用 `nano-banana-3`（`4K`）或 `Real-ESRGAN` 升采样达标。

```bash
python scripts/env_doctor.py --target full_moc3 --tier fullbody --quality balanced --concurrency 5
python scripts/self_test.py
python scripts/test_v9.py

# 从零生图直出 2:3 4K 母版候选（<BACKEND> 由 Agent 按环境显式指定，如 cohub / gemini / openai 等）：
python scripts/nb3_runner.py --backend <BACKEND> --cache-dir job/p_minus_1 --tag master_waist_4k --prompt-file job/master_prompt.txt --aspect 2:3 --image-size 4K --candidates 3

# P0 抠底与窄缝/脊线/绿幕反解（自带底边 16px 延伸保护）：
python scripts/p0_matte_defringe.py --input job/p_minus_1/selected_raw.png --out job/p0/art.png --preview job/p0/matte_preview.png --mode auto
```

- **Step 0 检查点**：实际读图检查 `job/p0/matte_preview.png` 三底图与发丝交叉区 `400%` 放大（窄缝通透、银白细丝不断裂、无白边/绿溢色、高光与衣料未误穿）。

---

## 2. P1 & P1.5：锚框规划、未切割 4K 母版拆层、M0 停点审片与分离态盲审

进入本阶段前**必读** [拆层规范（含四项强制肉眼清单）](references/p1_split_spec_and_prompts.md)、[提示配方](references/nb3_prompts_and_recipes.md)、[层表契约](references/manifest_and_layer_spec.md)、[门禁与反模式](references/qc_gates_and_antipatterns.md)；按需读 [边界精修](references/edge_quality.md)、[双发探针](references/p1_hair_probe.md)。

- **核心铁律摘要**：① Wave 0 Color-ID 仅定位锚框与倾角 $\gamma$，严禁喂挖碎残片给 NB3；② Wave 1a 输入未切割 4K 母版，**必须先停在 Wave 1a 审过 `M0` 前发总成**（叠眉擦净、保留发梢柔和暖调、严禁按 `R-B` 暖色删发尖），再以已审 `M0` 唯一输入跑 Wave 1b 拆出完整发冠 `FrontBangs` 与 `35–50px` 纯发色根舌 `SideHairR/L`（严禁下垫 `M0`）；③ 后发画暗部内凹面纵向发流（禁糊平灰窗帘）；④ 裸脸正面漫射去影无残耳 + 领口三明治（`Pendant / Ribbon OVER Collar OVER Neck OVER Shirt/Body`，挂件与领下底布实心零针孔）；⑤ `16:9` 微距 `C+` 眼线三分、双参零 `restroke` 原生眉、`contract_dispatch` 原生唇。

```bash
# Step 1a: Wave 0 语义定位规划（2:3 腰上/全身传 --tier fullbody --short-edge 3328；1:1 纯胸像传 --tier head --short-edge 4096）
python scripts/p1_parse_color_id.py --backend <BACKEND> --input job/p0/art.png --work-dir job/p1/work --tier fullbody --short-edge 3328

# Step 1b: 审看 job/p1/work/color_id_preview.png 确认各部件归属，复制 ownership.template.json 为 job/ownership.json 并设 reviewed: true
python scripts/review_plan.py job/p1/work job/ownership.json

# Step 1c: 运行至 Wave 1a 停点，审看 job/p1/work/w1_hair_m0_review.png（不理想则加 --only w1_hair_m0 --stop-after wave1a 重抽）
python scripts/p1_pipeline.py --backend <BACKEND> --input job/p0/art.png --out-dir job/p1 --tag avatar --tier fullbody --short-edge 3328 --quality balanced --concurrency 5 --stop-after wave1a

# Step 1d: M0 审片通过后去掉 --stop-after 续跑（Wave 1a 自动命中缓存；可选 --m0-candidate <png>），跑完 Wave 1b + Wave 2 + Wave 3 + P1.5 + QC
python scripts/p1_pipeline.py --backend <BACKEND> --input job/p0/art.png --out-dir job/p1 --tag avatar --tier fullbody --short-edge 3328 --quality balanced --concurrency 5

# Step 1e（推荐诊断，非阻塞门禁）：跨层双发探针排查潜在重复发尖
python scripts/p1_hair_probe.py --psd job/p1/avatar.psd --out job/p1/hair_probe
```

- **P1 盲审与局部重抽**：绝不只看 `qc_pass: true` 跳过肉眼审片！按 [拆层规范末节清单](references/p1_split_spec_and_prompts.md) 逐张核查 **`g7_07_hidden_overlap_margin.png` 亮黄隐藏搭接板**、**`g7_08_p0_vs_p1_diff4x.png` `|Diff|×4` 与双眼水平线板**、**`g7_06_hair_isolated_chroma.png` 青绿异色底发丝板**、`g7_01..05` 位移压力图与 `tiles_400pct/` 左黑底+右棋盘格切片。单件瑕疵用 `--only <job_tag>` 局部重抽。**仅需分层 PSD 时在此交付三件套。**

---

## 3. P2 & P3：非刚性九轴/五官蒸馏、表现力物理裁决与编译

进入本阶段前**必读** [头部与五官蒸馏](references/p2_distill_and_colab_bridge.md)、[编译、VTS 映射与表现力物理](references/p3_cubism_compile_and_physics.md)、[分阶段配置](references/v86_profiles.md)（跨机器远程 GPU 运行 P2 见 [运行环境第 4.2 节](references/environment_and_backends.md)）。

```bash
# 生成校准配置（默认开启九轴 FISTA 去台阶 + 口型下界 + VTS 五元音 + flow_physics 表现力物理）
python scripts/workflow.py fit-profile job/p1 avatar job/fit.json

# 按角色造型审阅/微调 job/fit.json → flow_physics 后构建（支持可选 --tha4-root / --cubism-core / 跨机器回填 --rig）
python scripts/workflow.py build job/p1 avatar job/build --profile job/fit.json --reviewed-psd <REVIEWED_PSD_SHA256> --gpu-fraction .22 --transbrow auto
```

- **`flow_physics` 自主裁决要点**（用户未提偏好时默认主动启用，详细参数见 [编译与物理](references/p3_cubism_compile_and_physics.md)）：
  - `rear_flow` / `rear_gain`：过肩长发默认解耦至 `RearJoint..RearFast` 四路 Bernstein 连续惯性链（冠顶锁相教师、末梢滞留 `~233ms`）；**贴头短发/波波头应关闭**以紧锁头骨，长发贴近画布左右边时可下调 `rear_gain`（`0.75–0.90`）防甩头出界；
  - `iris_jelly` / `iris_gain`：主次亮斑反向差动果冻眼；无高光极简豆豆眼、竖瞳或异形纹理误检时调低或设 `false`；
  - `lid_flick` / `flick_gain`：眨眼回弹睫毛与 `C+` 外眦微颤，**`ParamEyeOpen ≤ 0.25` 严格归零**（`closed_lid_flick_leak_px == 0`）；
  - `ahoge` / `bodice_cloth`：仅对存在突出呆毛或足够自由胸腹跨度（无 `ShirtCast_`）的角色启用，圆顶头、短胸像或硬甲角色设 `false`。

---

## 4. 终验审片（保真与惯性分治口径）、盲审契约与 VTS 打包交付

进入本阶段前**必读** [验收合同与发布边界](references/acceptance.md)。

1. **视觉审片能力与独立盲审契约（跨 Harness 通用）**：
   - **通用要求**：审片者必须真实读取查看本地无损原图与 `400%` 局部放大图（无可靠视觉读图能力时严禁自行宣称通过，须标记“待人工视觉复核”）。若委托独立子会话 / Subagent 盲审，必须使用**与制作过程隔离的全新只读上下文**，禁带诱导语、预期评分或人工红框，以客观排障清单要求逐项描述可见像素现象。
   - **已实证模型参考**：Cohub 环境下 `gpt-6.3-astra`（high）与 `gemini-4-carbon`（high）已通过盲测验证；**`deepseek-flash` 在实测盲审中存在严重结构与搭接漏检，严禁用于结构、搭接与 THA 拟真度审片**。其他 Harness 须采用等价高视觉推理模型。
2. **核验 `job/build/review/<variant>/` 报告与渲染图板**（软门限按第 0 节处理，硬错误清零）：
   - **保真与惯性分治**：**关闭物理**核验九轴对 THA4 `Warped` PSNR `≥26.5 dB` & IoU `≥0.955`（兼查 `tha4_audit.foreground_metrics`）、九轴 `11×11` 与眼口零翻面、领口与移开挂饰 `0` 漏底、`C+` 闭眼零越界；**开启物理**核验 `extended.json → motion.flow_dynamics`（Core 网格实测 `distal_net_physics_px`、`closed_lid_flick_leak_px == 0.0` 及四路后发 `rear_continuity` 滞留 `~180–260ms`、相邻排峰值跳变 `≤ 4~7` 帧，**切勿为追求含物理全幅剪影重合而砍掉长后发起步惯性**）；以及 `vts_sim.json`（`G-VTS1..5` 与 16 组极限角单眼 Wink）；
   - **必审图板**：`tha4_vs_core_9pose.png`（`0:512` 全宽不裁边）、`eyes.png`（含普通闭眼、单眼 Wink、**Smile 拉满 + 闭眼**）、`mouth.png`、`hair.png`、`hair_split.png`、`neck.png`、`filter_*.png` 双采样 `4×` 特写；遇到软门限拦截或局部疑似裂隙/叠线时，拼出 **`①P0 原画 + ②THA4 Merged 同姿 + ③Cubism Core 待审` 1:1 等比三联放大板**区分 P0 原生飞发丝与真实缺陷后再裁决。
3. **打包 VTS 交付 ZIP**：

```bash
python scripts/package_vts.py --model-dir job/build/p3/model_avatar --audit job/build/review/avatar/audit.json --reviewed --out job/release
```

透眉变体（`model_avatar_transbrow`）单独审片打包。交付 VTS ZIP、PSD 三件套、校准与审查报告，如实披露实际生图后端/调用数、绕过的软门限（如有）及未过真人摄像头项（写明“官方 Core 5.1.0 及 60Hz VTS 面捕闭环仿真通过，待 VTS 真人摄像头复核”），并提醒用户：**若需侧脸转头时自由单眼 Wink，建议在 VTS 摄像头设置中将「同步眨眼 (Link Eye Blinking)」改为“从不”**。
