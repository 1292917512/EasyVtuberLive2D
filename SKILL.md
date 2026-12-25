---

## 【本 Fork 专属契约】梦璃 × 标准流程（执行前优先阅读，不擅自改流程）

> 优先级高于下文 Cohub / nano-banana-3 特定示例，但**官方各阶段步骤、停点审片与 P0 算法本身不改不绕**。

1. **分工（主人定调 12-25）**：云端生图由梦璃在 **Mac 端通过自己的接口/模型池生成并亲眼验收**（如 `qwen-image-3.0-pro`），生成图经 SFTP 迁移到 **win-pc**（`D:\ServicesCenter\easyvtuberl2d\jobs\<角色>`）后执行 P0/P1.5/P2(THA4 3090)/P3 本地计算。`--backend aliyun`（Fork 原生封装）保留用于 win-pc 直调阿里或离线测试，但正式做形象默认走「Mac 生图 → 迁移 win-pc」。
2. **P-1 母版（严格按官方构图与画质）**：正面平视、全身完整四周留边、双手清晰展开不遮挡胸腰接缝；浅银发/白衣服角色**必须用纯绿幕 `#00FF00` 背景**。官方要求 4K（`3328×4992`）锐度——若生图后端 i2i 面积受限（阿里 `qwen-image-3.0-pro` 实测 i2i 上限 **6,553,600 像素**，2:3 最大直出 `2048×3072`，尺寸须为偶数且推荐 64 整除，**串行调用稳定、并发易触发 300s 超时或 HTTP 400**），超分须在未抠图状态下用超分模型补足锐度，**严禁低分或插值放大图直接抠底**。
3. **P0 抠底（只用官方 `scripts/p0_matte_defringe.py`，不改不换）**：白底抠白衣会穿透（白围裙/白袜被误抠成洞），**统一用绿幕母版让官方 `_matte_chroma_green` 脊线反解处理**（实测白围裙/白丝袜/白发高光 0 穿洞、无绿边）。`BiRefNet` 按官方规范仅作封闭负空间辅助先验，**绝不用其软遮罩替代官方抠图结果**。产出 `matte_preview.png` 后必须亲眼看三底与发丝细节确认无误再进 Wave 0。
4. **P1 标准停点**：Wave 0 `p1_parse_color_id.py` → 审 `color_id_preview.png` 与 `ownership.json`（设 `reviewed: true` 跑 `review_plan.py`，`part_notes` 写入梦璃英文造型约束）→ `p1_pipeline.py --stop-after wave1a` **M0 停点审片**并先验证层叠像素对齐 → 通过后再全量。**异色瞳约束**：画面左（角色右）金瞳、画面右（角色左）蓝瞳，全链路英文提示写死 `viewer's LEFT eye is amber GOLD, viewer's RIGHT eye is bright sky BLUE, never swap`。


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

## 0. 黄金标准：自然 = 像 THA（门限仅作辅助定位）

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

- **路线 A（从零生图常用：单张 `2:3` `3328×4992` `4K` 半身/全身直拆）**：生成 `2–4` 张候选（浅色发或浅色衣装宜用 `#00FF00` 纯绿底，深色造型可用 `#FFFFFF` 纯白底），经 `400%` 双眼对称与细节核查选卡。技术构图保持正面平视（`0°` 倾角）、睁眼自然闭嘴、头顶留出适当空白、双肩与双臂清晰展开且手部不遮挡脸胸关键接缝；具体服饰款式、下装类型及是否带配饰按角色设定自主决定，不必为凑图层角色额外堆砌挂饰或翻领。全链路走 `--tier fullbody --short-edge 3328`。
- **路线 B（既有立绘 / 纯胸像）**：既有 `2:3` 立绘升至 `4K` 后走 `--tier fullbody --short-edge 3328`（或与 `1:1` 头肩按腰腹余弦合编，避免刚性贴胸像或在肩部横切长发）；仅需纯胸像时使用 `1:1`（`4096×4096`）+ `--tier head --short-edge 4096`。
- **输入画质与前置升采样**：进入 P0 抠底前，核验未抠图原图的有效分辨率与 `400%` 线稿锐度达到 `4K` 档位（`3328×4992` 或 `4096×4096`）；低分素材先在未抠图状态下用 `nano-banana-3`（`4K`）或 `Real-ESRGAN` 升采样达标后再抠底。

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

## 2. P1 & P1.5：锚框规划、4K 母版拆层、M0 停点审片与分离态复核

进入本阶段前阅读 [拆层规范](references/p1_split_spec_and_prompts.md)、[提示配方](references/nb3_prompts_and_recipes.md)、[层表契约](references/manifest_and_layer_spec.md)、[门禁与反模式](references/qc_gates_and_antipatterns.md)；按需参考 [边界精修](references/edge_quality.md)、[双发探针](references/p1_hair_probe.md)。

- **阶段要点**：① Wave 0 Color-ID 仅用于定位裁切框与倾角 $\gamma$，不向 NB3 输入切割残片；② Wave 1a 输入未切割 4K 母版，先停在 Wave 1a 审看 `M0` 前发总成（叠眉擦净、保留发梢半透过渡）；有耳前垂落鬓角时以 `M0` 跑 Wave 1b 拆出 `FrontBangs` 与带 `35–50px` 纯发色根舌的 `SideHairR/L`（不在下方垫 `M0`），无垂落鬓角的露耳短发可跳过双侧鬓角并直接复用已审 `M0`；③ 后发绘制暗部内凹面纵向发流；④ 裸脸正面漫射去影并移净人耳/兽耳，领口与躯干在移开前领及可动挂饰后按归属躯干的真实底材（衣料内衬或领下露肤）连续闭合；⑤ `16:9` 微距提取眼、原生眉与原生唇（外眦有下包折片时启用 `C+` 三分，单笔利落上眼线可设 `eyeliner_hook_split: false`）。

```bash
# Step 1a: Wave 0 语义定位规划（2:3 腰上/全身传 --tier fullbody --short-edge 3328；1:1 纯胸像传 --tier head --short-edge 4096）
python scripts/p1_parse_color_id.py --backend <BACKEND> --input job/p0/art.png --work-dir job/p1/work --tier fullbody --short-edge 3328

# Step 1b: 对照 P0 审看 job/p1/work/color_id_preview.png，复制 ownership.template.json 为 job/ownership.json：
# 核定运动归属掩码（replace/masks）及按需声明 skip_jobs / part_prompts / part_notes / place_below / layer_labels / selected_candidates / collar_y / eyeliner_hook_split / back_hair_crop，设 reviewed: true
python scripts/review_plan.py job/p1/work job/ownership.json

# Step 1c: 运行至 Wave 1a 停点，审看 job/p1/work/w1_hair_m0_review.png（需重抽时加 --only w1_hair_m0 --stop-after wave1a）
python scripts/p1_pipeline.py --backend <BACKEND> --input job/p0/art.png --out-dir job/p1 --tag avatar --tier fullbody --short-edge 3328 --quality balanced --concurrency 5 --stop-after wave1a

# Step 1d: M0 审片通过后去掉 --stop-after 续跑（Wave 1a 自动命中缓存；可选 --m0-candidate <png>），完成 Wave 1b + Wave 2 + Wave 3 + P1.5 + QC
python scripts/p1_pipeline.py --backend <BACKEND> --input job/p0/art.png --out-dir job/p1 --tag avatar --tier fullbody --short-edge 3328 --quality balanced --concurrency 5

# Step 1e（推荐诊断，非阻塞门禁）：跨层双发探针排查潜在重复发尖
python scripts/p1_hair_probe.py --psd job/p1/avatar.psd --out job/p1/hair_probe

# Step 1f: 后发跨肩或身体存在遮挡交界时运行（输出 01..07 无标注青绿底分离与错位揭底板；--orig 传同画布 orig_normalized.png）
python scripts/p1_occlusion_probe.py --psd job/p1/avatar.psd --manifest job/p1/layers_manifest_avatar.json --orig job/p1/work/orig_normalized.png --out job/p1/occlusion_review
```

- **看图定归属，声明进 `ownership.json`**：脚本负责画布锁死、配准缓存与无标注显影，造型与材质判断由 Agent 在 Step 1b 看 `P0 + color_id_preview.png` 完成（详见 [拆层规范：遮挡交界复核](references/p1_split_spec_and_prompts.md#遮挡交界复核) 与 [条件提示配方](references/nb3_prompts_and_recipes.md)）：① 原画不存在的可选层写入 `skip_jobs`（无独立前领跳 `w1_collar`；无垂落鬓角短发跳 `w1_side_hair_R/L`，确认 `M0` 干净时可并跳 `w1_front_hair` 直接复用 `M0`；`fullbody` 高位短后发可设 `back_hair_crop: "head"`）；② 同色皮肤按运动归属切分（随头弯曲的颈柱归 `neck`，随胸廓/上臂运动的领下露肤与露肩归 `shirt`/`arm`；无衣领露胸造型可在 `collar_y` 填入喉窝颈根截止高度）；③ 非标准开领内衬或裤装通过 `part_prompts` / `part_notes` 声明遮挡区真实底材，外眦无下包折片的眼型可设 `eyeliner_hook_split: false`；④ 手臂前后层序按单侧独立写入 `place_below`。
- **P1 分离态复核与局部重抽**：`qc_pass: true` 仅代表几何与连通域基础检查通过，放行前须按 [拆层规范末节清单](references/p1_split_spec_and_prompts.md) 查看 `01..07` 遮挡揭底板（重点在 `03` 确认挂饰移开后无双挂件印章、通过 `selected_candidates` 选用干净候选）、`g7_07_hidden_overlap_margin.png`（含人耳对脸壳的耳根搭接余量）、`g7_08_p0_vs_p1_diff4x.png`、`g7_06_hair_isolated_chroma.png`、`g7_01..05` 与 `tiles_400pct/` 双底切片。单件返工用 `--only <job_tag>`。仅需分层 PSD 时在此交付三件套。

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
  - `skirt_flow`：摆动裙装默认 `true`（编译 `Phys_Skirt` 二段摆锤）；**长裤、西裤或贴身短裤设 `false`**，使下装归属骨盆 `BodyRoot` 平稳随动而不挂裙摆摇晃物理；
  - `iris_jelly` / `iris_gain`：主次亮斑反向差动果冻眼；无高光极简豆豆眼、竖瞳或异形纹理误检时调低或设 `false`；
  - `lid_flick` / `flick_gain`：眨眼回弹睫毛与 `C+` 外眦微颤，**`ParamEyeOpen ≤ 0.25` 严格归零**（`closed_lid_flick_leak_px == 0`）；
  - `ahoge` / `bodice_cloth`（及 `cloth_gain`）：仅对存在突出呆毛或有自由胸腹跨度（无 `ShirtCast_`）的角色启用；贴身内搭可适度下调 `cloth_gain`（如 `0.75–0.85`），圆顶头、短胸像或硬质外甲设 `false`。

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
