# 分阶段入口、校准配置与回归放行契约（`v86_profiles.md`）

`scripts/workflow.py` 不调用任何云端生成后端；全流程仅 P-1 母版生图/超分（可选 `nb3_runner.py`）与 P1（Wave 0 分割 + Wave 1a/1b/2 拆层）访问生成服务。所有修订必须输出至独立新目录，严禁覆盖或批量删除既有交付。

---

## 1. Wave 0 所有权确认与局部重抽成本控制

1. `p1_parse_color_id.py` 输出归一化母版与 `work/color_id_masks.npz`、`work/color_id_preview.png`、`work/ownership.template.json`。`feature_guard.localize` 自动校验裸脸主锚块、双眼对称支撑与倾角 $\gamma$，并将低于 `脸底 + 0.85×脸高` 的孤立低位发色碎岛归还相邻衣裙/肢体（不截断连向头部的真实长发）。
2. **开跑 Wave 1/2 前必须对照 `P0` 核验 `color_id_preview.png` 并运行 `review_plan.py`**：
   - 将 `ownership.template.json` 复制为 `job/ownership.json`，核对 `input_sha256`、`canvas_wh`、`transbrow`（布尔值）；按运动归属修正同色区域掩码（`replace` / `masks`，如把随胸廓运动的领下露肤并入 `shirt`、仅留颈柱在 `neck`），并按原画造型填写可选声明槽位：
     - `skip_jobs`：显式跳过原画不存在的可选任务（如无独立前领跳 `"w1_collar"`；露耳短发跳 `"w1_side_hair_R"` / `"w1_side_hair_L"`，双侧鬓角均跳过且 `M0` 已是完整前发时可并跳 `"w1_front_hair"` 直接复用 `M0`；全包高领跳 `"w1_neck"`）；
     - `part_prompts` / `part_notes`：为非标准开领（独立饰领下露肤、无领露肩胸）或裤装下装替换/补充特定 `job_tag` 的材质补绘描述（脚本自动包裹 `CANVAS LOCK` 与 `8-bit RGBA` 合同并计入 SHA-256 缓存指纹）；
     - `place_below` / `layer_labels`：按单侧独立声明身体部件层序（如 `{"arm_R": "shirt"}`）与自定义图层名（如 `{"skirt": "长裤_Trousers"}`）；
     - `selected_candidates`：按 `p1_diagnostics.json → candidates` 指名绑定特定缓存候选 PNG；
     - 可选几何与取样参数：`collar_y`（无领露胸角色在喉窝颈根处的变形截止画布 Y 坐标，写入 Manifest 供 P2/P3 共用，亦可在 `fit.json` 覆盖）、`eyeliner_hook_split`（单笔无外眦下包折片的眼型设 `false`）、`back_hair_crop`（`fullbody` 画布上的高位短后发设 `"head"`）。
   - 确认后设 `"reviewed": true` 并执行 `python scripts/review_plan.py job/p1/work job/ownership.json`。
   - **重要原则**：Color-ID 掩码**仅用于计算各部件裁切框、倾角 $\gamma$ 与候选可见区评分**，绝不会用来把原画切碎喂给 NB3。
3. **M0 停点审片与局部重抽（`--stop-after wave1a` / `--m0-candidate` / `--only`）**：生图命令须显式传 `--backend <BACKEND>`（或设 `NB3_BACKEND`，无 `auto` 默认猜测）。首次跑 `p1_pipeline.py` 建议传 `--stop-after wave1a`，先检查 `work/w1_hair_m0_review.png`（左深底+右青绿异色底）确认前发总成 `M0` 合格后再去掉 `--stop-after` 续跑（Wave 1a 自动命中指纹缓存，也可通过 `--m0-candidate <png>` 显式指定候选）。若审片发现单个部件需重抽（如 `w1_side_hair_R` 或 `w2_mouth_closed`），在原 `p1_pipeline.py` 命令追加 `--only w1_side_hair_R`（换新输出目录或复用同 `nb3_cache`），未选中任务严格命中指纹缓存，绝不自动连带重购其他部件。禁发新请求时设环境变量 `NB3_CACHE_ONLY=1`。

---

## 2. P2 位移场精修与 P3 表现力物理配置（`fit.json`）

`python scripts/workflow.py fit-profile job/p1 avatar job/fit.json` 自动绑定已过 P1.5 + QC 的 `source_sha256`（`psd` + `manifest`），默认生成以下 v9.4 标准校准配置（用户未提物理偏好时默认主动启用 `flow_physics`，Agent 可按角色特征直接修改子项）：

```json
{
  "source_sha256": {
    "psd": "<SHA256>",
    "manifest": "<SHA256>"
  },
  "shoulder_extrapolate": true,
  "spatial_regularize": true,
  "match_tangents": true,
  "mouth_open_floor": true,
  "vowel_lipsync": true,
  "flow_physics": {
    "rear_flow": "auto",
    "skirt_flow": true,
    "iris_jelly": true,
    "lid_flick": true,
    "ahoge": "auto",
    "bodice_cloth": "auto"
  }
}
```

| 配置项 | 作用与可选精细参数 |
|---|---|
| `shoulder_extrapolate` | `true`。保留 THA4 `512` 视口内全部实测场，仅对越过视口底边（`y > (488 - TY) / S`）的 `side_hair_R/L` 与 `back_hair` 延续最后可信切向并以 `tanh` 软斜率限幅连续外推。 |
| `spatial_regularize` | `true` 或对象 `{"guide": "front_hair", "sigma": 0.9, "cap_sigma": 1.85, "jaw_sigma": 1.25, "rear_strength": "auto"}`。采用多线程 L2 分块自由边界 FISTA 二阶曲率优化 + 教师半径硬预算投影（`≤0.56/S` px），`face` 修正同步插值至眼/眉/颈零滑移；正视 `(0,0)` 不变，`±3°` 内圈严格奇对称。 |
| `match_tangents` | `true`。对 v9 四层锁相 `9×9` rig 严格核验签名九档轴、零位零偏移以及 `±3°` 内圈奇对称切向（确保跨零点无折返跳变）。 |
| `mouth_open_floor` | `true`（默认 `0.81`）或 `(0, 1]` 浮点数。为教师口型开度进度施加线性跟手下界，配合 `.vtube.json` `MouthOpen 0.10` 输入死区消除轻说话“双重死区”。 |
| `vowel_lipsync` | `true`（默认）或 `false`。在 P3 原生直编 VTS Advanced Lipsync 五元音通道（`ParamA/I/U/E/O` + `ParamSilence`，含 `kfpos.xy` 顶点块偏移去重与说话微笑保留）；未启用麦克风时 `ParamSilence=1.0` 与常规摄像头口型误差 `<0.001 px`。可选 `mouth_anchor_form` 覆盖自动反解的原画微笑锚点（`[-0.75, +0.80]`）。 |
| `flow_physics` | `true` / `false` 或细粒度字典（支持 `rear_flow`, `rear_gain`, `skirt_flow`, `iris_jelly`, `iris_gain`, `lid_flick`, `flick_gain`, `ahoge`, `ahoge_smile_link`, `ahoge_gain`, `bodice_cloth`, `cloth_gain`）。由 Agent 结合角色发型长短、下装裙/裤类型、瞳孔亮斑、顶区呆毛与衣身跨度自主决策微调（长裤/贴身短裤设 `"skirt_flow": false`）。 |
| `collar_y`（可选） | 正浮点数（画布纵坐标）。覆盖无 `collar` 层或特殊领口角色的颈根变形截止高度（建议优先在 Wave 0 `ownership.json` 声明以同步作用于 P2 蒸馏与 P3 `NeckZ`）。 |

---

## 3. 分阶段独立排查与兼容入口

既有分层 PSD 或需逐步排查时，可按以下原子 CLI 顺序执行（不得对已有 `meta.edge_stage` 的 PSD 重复运行 `p15_edges.py`）：

```bash
# 0. （仅外部未过 P1.5 的原始扁平 PSD）执行一次 256 态简单点边缘精修与 P1 QC
python scripts/p15_edges.py --psd source/avatar.psd --manifest source/layers_manifest_avatar.json --orig source/original.png --tag avatar --out-dir job/p1

# 1. 提取五官几何曲线与锚点
python scripts/facial_geometry.py --psd job/p1/avatar.psd --manifest job/p1/layers_manifest_avatar.json --out job/p2

# 2. THA4 双视图 5x5 采样与四层锁相 9x9 蒸馏（同目录自动产出 tha4_anchors.npz）
python scripts/p2_distill_cli.py --psd job/p1/avatar.psd --manifest job/p1/layers_manifest_avatar.json --mode tha4 --gpu-fraction .22 --out job/p2/rig_bundle.json

# 3. P2 postfit 台阶消除、跨视口发束切向外推与口型下界校准
python scripts/workflow.py fit-profile job/p1 avatar job/fit.json
python scripts/postfit.py job/p2/rig_bundle.json job/fit.json job/p2/calibrated.json

# 4. P3 原生 .moc3 / .physics3.json / .vtube.json 编译
python scripts/p3_compiler.py --psd job/p1/avatar.psd --manifest job/p1/layers_manifest_avatar.json --rig job/p2/calibrated.json --out-dir job/p3 --name avatar --transbrow auto

# 5. 官方 Cubism Core 5.1.0 运行时双采样审查 + 扩展运动/教师保真审查 + 60Hz VTS 面捕闭环仿真
python scripts/runtime_audit.py --model-dir job/p3/model_avatar --composite job/p1/avatar_closed_mouth_composite.png --out job/review/avatar
python scripts/extended_audit.py job/p3/model_avatar job/review/avatar/audit.json job/p2/calibrated.json
python scripts/vts_sim_audit.py --model-dir job/p3/model_avatar --out job/review/avatar/vts_sim.json

# 6. 人工审片全部渲染图通过后打包 VTS 交付 ZIP
python scripts/package_vts.py --model-dir job/p3/model_avatar --audit job/review/avatar/audit.json --reviewed --out job/release
```

- **可选全身下摆投射阴影材料**：仅当全身模型（含 `skirt/shirt` + 暴露平涂 `leg_R/L`）确需派生衣裙下摆动态阴影时，运行 `python scripts/derive_materials.py --psd ... --manifest ... --out job/materials --cast`（或无裙上装 `--shirt-cast`），人工检查双腿无误设 `clean_legs_confirmed: true` 后向 `p3_compiler.py` / `workflow.py build` 传 `--materials job/materials/materials.json`。

---

## 4. 定向返修与增量修订分级路径（`r02+` 局部打回指南）

收到用户局部打回或审美微调反馈时，**始终在独立新目录（如 `r02/`）输出，严禁覆盖上一版已验收目录（`r01/`），也严禁手工篡改 JSON 哈希**。执行者应按改动性质选择**最小必要重算路径**，避免把单层换色/补内染退化为 49 层全量 P1.5 + 5 分钟重复 THA4 GPU 蒸馏：

| 返修类型 | 典型场景 | 最小必要重算路径 | 预计工时 |
|---|---|---|---|
| **A. 纯配置 / 物理 / 映射微调**（PSD 像素零改动） | 后发惯性增益微调、关闭短发 `rear_flow`、开关呆毛/衣身弹性 | PSD 与 P2 零重跑 → 复制/新生成 `r02/fit.json` 修改参数 → `workflow.py build r01/p1 <tag> r02/build --profile r02/fit.json --rig r01/build/p2/rig_bundle.json --reviewed-psd <R01_PSD_SHA>` | **2～5 min** |
| **B. 纯材质 RGB 或同框局部图层返修**（五官几何不变，且改动层 Alpha 未越出原网格框） | 后发内染重画配准、换发色/瞳色/衣纹、调淡腮红、局部补遮挡底色 | 仅对目标层用 NB3 重绘/配准写入 `r02/raw_p1` → **`p15_edges.py --only <改动role> --reuse-refined r01/p1/<tag>.psd`**（`--reuse-refined` 必须指向上一版已完成 P1.5 精修且带 `meta.edge_stage` 的可信 `p1` PSD，禁止传入未经精修的 `raw_p1` 或临时手工补丁 PSD；未选层无损继承旧精修结果，全盘跑 G1–G7 分离压力图并默认仅切改动层的 `tiles_400pct`）→ `workflow.py fit-profile` → **`workflow.py build ... --reuse-rig r01/build/p2/rig_bundle.json --base-psd r01/p1/<tag>.psd`**（自动核验五官几何与网格支撑框兼容性后零 GPU 秒级继承原始教师 rig，100% 保持原版动作无重蒸馏浮点漂移，`.moc3` 与 3px 扩色图集 2 秒重编并完成完整官方 Core 终验） | **10～20 min** |
| **C. 结构轮廓 / 五官几何变更**（改变了五官笔画位置、脸型/发冠高度或新增跨框长部件） | 重拆刘海分束、改脸型下巴、重画眼唇造型、新增/加长马尾 | NB3 `--only` 局部重抽 → `p15_edges.py --only <改动role> --reuse-refined r01/p1/<tag>.psd` → **必须重跑 P2 THA4 蒸馏**（`--reuse-rig` 检测到五官几何或网格框越界时也会自动拒绝并提示重跑 P2）→ 标准 P3 编译与终验 | **25～45 min** |

### B 类材质/局部返修标准命令示例（以仅重画 `back_hair` 为例）

```bash
# 1. 将新后发写入 r02/raw_p1 后，仅对 back_hair 跑 256 态拓扑精修，其余层从 r01 已精修 PSD 无损继承（自动仅导出 back_hair 的 400% 切片，全盘 G1–G7 照常执行）
python scripts/p15_edges.py --psd r02/raw_p1/avatar.psd --manifest r02/raw_p1/layers_manifest_avatar.json --orig r01/p0/art.png --tag avatar --out-dir r02/p1 --only back_hair --reuse-refined r01/p1/avatar.psd

# 2. 为 r02 新 PSD 生成校准配置（如需保留 r01 的自定义 flow_physics 参数，同步拷入 r02/fit.json）
python scripts/workflow.py fit-profile r02/p1 avatar r02/fit.json

# 3. 传入 r01 未校准的原始教师 rig_bundle.json（同目录须含 tha4_anchors.npz，勿传 calibrated.json）：自动校验几何兼容后免 GPU 继承教师场，重编图集/.moc3 并跑通全套官方 Core + VTS 闭环审计
python scripts/workflow.py build r02/p1 avatar r02/build --profile r02/fit.json --reuse-rig r01/build/p2/rig_bundle.json --base-psd r01/p1/avatar.psd --reviewed-psd <R02_PSD_SHA256>

# 4. 重点审看改动层分离态切片、受影响极限姿态的前后同姿对比图及 review/ 图板后正式打包
python scripts/package_vts.py --model-dir r02/build/p3/model_avatar --audit r02/build/review/avatar/audit.json --reviewed --out r02/release
```

- 注：`--reuse-rig` 会同步继承上一版的 `tha4_anchors.npz` 供 Gate 3 九宫格对表。局部内染/腮红/瞳色等小面积材质修订通常直接通过 `PSNR ≥ 26.5 dB`；若为大面积换发色导致与上一版锚点产生纯色差而触发软门限 `tha4_teacher_mismatch`，目视核对 `tha4_vs_core_9pose.png` 确认头脸轮廓变形与 `r01` THA4 Merged 一致后，按软门限规程传 `--bypass-gate tha4_teacher_mismatch --bypass-reason "..."` 即可，切勿只为重刷锚点色值去重跑 THA4。

---

## 5. 回归与放行条件

- 修改任何脚本后必须跑通 `python scripts/test_v9.py`、`python scripts/test_hair_probe.py` 与配置了 `CUBISM_CORE` 的 `python scripts/self_test.py`（自测内 `analytic` 模式仅验证确定性链路结构，正式角色交付必须走 `tha4` 教师并核验 `tha4_fidelity` PSNR `≥26.5 dB`、IoU `≥0.955`；该项为软门限，未过时按 SKILL 第 0 节以与 THA4 Merged 的肉眼对比裁决）。
- 自动报告默认 `release_approved=false`；`package_vts.py --reviewed` 仅在执行者亲自查看完 `400%` 分离态切片、九宫格转头轮廓（发顶与下巴零台阶）、眨眼/Wink、口型序列与双采样 `filter_*.png` 后才可传入。硬错误未清零前严禁打包交付；软门限（代码表见 SKILL 第 0 节）未过时先修复并与 THA 并排对比，若修复后反而不像 THA 且确认门限所指问题不存在，则不应用该修复，给 `package_vts.py` 追加 `--bypass-gate <代码> --bypass-reason "<THA 对比结论>"`，并在交付报告中披露 `<name>_gate_bypass.json`。
