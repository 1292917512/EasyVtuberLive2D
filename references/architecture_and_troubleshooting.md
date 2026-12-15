# 整体架构细节、内建模块分工与故障定位手册（`architecture_and_troubleshooting.md`）

本文件收录 `EasyVtuberLive2D`（`easyvtuber-live2d`）的底层工程架构总览、已全量内建的脚本职责（避免执行者重复造轮子或回退到已废除的旧补偿补丁），以及面向实际制作异常的「症状 → 优先检查 → 不要先做」诊断手册。

---

## 1. 核心架构原理与全链路数据流

实证表明：
1. 直接拿低分图（如 `1024×2048`）直拆头部，发丝高光、描边与背景挤在同一像素内物理不可分；
2. 旧版把粗糙 Color-ID 挖碎的残片喂给 NB3，并靠程序 `restroke` 重描眉毛、`lip_ribbons` 数学画唇带、按 `R-B` 暖色删发尖或把后发糊成平灰窗帘，反而会引入缺口、重影与死板笔触；
3. 即使 P1 贴图边缘极度光滑，THA4 稀疏姿态采样在组合转头（`Angle X × Angle Y`）与视口下界处仍会产生**网格位移场大台阶/硬折角**，必须在 P2 做空间位移场连续化与切向外推。

```text
从零生图（首选单张 2:3 3328×4992 4K 腰上半身母版，多候选 400% 双眼对称选卡）或既有立绘
  └── [P-1] Agent 自检未抠图原图是否达到 NB3 上限画质（4K：2:3 3328×4992 或 1:1 4096×4096 级锐利线稿）
        └── 未达标则在抠图前升采样至 4K（nano-banana-3 4K 或 Real-ESRGAN 等）
              ↓
  [P0 高清抠底：p0_matte_defringe.py（含半身触底 16px 延伸保护、白底窄缝/1px 脊线反解、浅银发/白衣高色差绿幕反解）]
        ├── [P1 拆层：p1_parse_color_id.py → review_plan.py → p1_pipeline.py]
        │     ├── Wave 0 : Color-ID 仅用于定位锚框与倾角 γ（严禁把挖碎残片喂 NB3！）
        │     ├── Wave 1a: 未切割 4K 母版直参 → M0 前发总成 + 正面漫射去影裸脸 + 16:9 过 V 尖颈柱
        │     │            + 领口三明治(Shirt/Body + FrontCollar + Ribbon) + 独立可动身体小挂件(Pendant) + 双臂/翻领/腰裙 + 内凹面后发
        │     │            （支持 --stop-after wave1a 导出 w1_hair_m0_review.png 停点审片）
        │     ├── Wave 1b: 仅以已审 M0 为输入二跳拆 FrontBangs(完整发冠顶弧) + SideHairR/L(纯发色根舌、0 双发尖)
        │     ├── Wave 2 : 16:9 微距 → C+ 外眦独立折片三分 + 双参零重描原生眉 + contract_dispatch 自动判型原生闭嘴/上下唇/口腔
        │     └── P1.5   : 256 态 (8,4) 简单点拓扑精修 + 精简分离态门禁（400% 双底切片 + 青绿异色底独立发丝审片）
        │
        ├── [P2 非刚性九轴与五官蒸馏校准：workflow.py fit-profile / postfit.py]
        │     ├── 512 双视图 THA4 mode_07 原生 9×9（81 姿×2）密集采样 + 恢复 neck XY 下颌锁相与领口归零
        │     ├── spatial_teacher      : 蒸馏 Upscaler02 非刚性 HeadZ(9档) / BodyRoot(5×5) / UpperBody(3档呼吸) + 3⁵ 复合逆场残差 JointResidual
        │     ├── 双态 2D 闭眼曲线     : 色彩无关提取 eye_wink / eye_happy_wink 亚像素曲线 y(x) 与 span_x + 面积守恒法向缎带收纳上睫毛尖刺
        │     ├── R9 二维口型与五元音  : 裸脸真值对比提取 13 档 Smile×Open 曲面、原画表情锚点与零位解耦、单拱口腔分界、下颌联动与 AIUEO 宽高比
        │     └── FISTA 有界曲率精修   : 自由边界 + 教师半径硬预算投影(≤0.56/S 画布 px)二阶曲率优化 + 视口外锁骨发束切向外推 + 0.81 口型跟手下界
        │
        └── [P3 五元音口型、表现力物理编译与闭环终验：workflow.py build → package_vts.py]
              ├── 细分中间过渡/物理子变形器 + 原生嘴直通 + face_base 下颌联动 + VTS 五元音(ParamA/I/U/E/O + ParamSilence 保留微笑，kfpos 去重) + 32K 顶点保护
              ├── 零新增拆件表现力物理（flow_physics.py，用户未提时默认启用，Agent 按角色特征自主裁决调节）
              │     • 解耦父链四路 Bernstein 连续惯性后发（冠顶 100% 锁相教师 → 肩颈承托 → 末梢悬垂滞留 ~233ms + 呼吸微风）
              │     • 虹膜高光自动识别驱动果冻眼与主次高光反向差动 + EyeOpen≤0.25 严格归零的睫毛/C+ 眼尾微颤
              │     • 顶区突出呆毛自动探测弹跳与微笑联动 + 锁死领口/挂扣/腰边的衣身局部二维弹性
              │     • 二段摆锤 Reflect=True 同相修正 + 0.5~1.6Hz 多频 Web/Python 双求解器标定
              └── 官方 Cubism Core 5.1.0 双采样审查 + 网格实测末端行程/后发相位连续性诊断 + 60Hz OneEuro 面捕闭环仿真
```

---

## 2. `scripts/` 已内建能力清单与已废除冗余项（严禁逆向复辟）

执行前优先直接调用标准脚本观察结果，**不要误以为需要自己在角色工程里重新实现下列内建算法，更不要复辟下列已废除的旧补偿手段**：

- **已全量内建于 `scripts/` 的生产模块**：
  - 生图与抠底：`nb3_runner.py`（显式多后端、并发批处理、指纹缓存、假棋盘格清理）、`p0_matte_defringe.py`、`contract_dispatch.py`、`p1_parse_color_id.py`、`review_plan.py`、`p1_pipeline.py`、`p15_edges.py`、`p1_qc_gate.py`、`p1_hair_probe.py`、`psd_packager.py`；
  - P2 蒸馏与精修：`p2_distill_cli.py`、`v9_head_distiller.py`（原生 `9×9` 双 Pass + 网格支撑带宽先行滤波 + `neck` XY 锁相）、`spatial_teacher.py`（非刚性 `HeadZ / NeckZ / BodyRoot / UpperBody` + $3^5$ `JointResidual` 单轴零残差 + 子变形器细分）、`teacher_probe.py` & `face_binding.py`（色彩无关双态 2D 闭眼曲线 `y(x)/span_x` + `softplus` 法向缎带厚度收纳 + `lower_eyelid_skin` `Open ∈ [0.16→0.04]` 提前淡出 + `C+` 横向微收 + R9 `21×21` `FaceMorpher08` 二维唇形曲面、原画微笑锚点 `mouth_anchor_form` 与 `ParamMouthForm=0.0` 自然静息解耦、双色口腔自适应单拱分界与外围透明椭圆补角、`iris_mouth_grid_change` 下颌联动及 `A/I/U/E/O` 宽高比探测）、`postfit.py`（多线程 L2 分块自由边界 FISTA 二阶曲率优化 + 教师半径硬预算投影 `≤0.56/S`、`face` 修正 100% 同步插值至眼/眉/颈零滑移、视口下界 `tanh` 外推、`mouth_open_floor`）；
  - P3 编译、物理与审计：`flow_physics.py` & `cubism_physics_sim.py`（解耦父链 `RearJoint..RearFast` 四路 Bernstein 连续后发、果冻眼高光差动、闭眼门控眼尾微颤、呆毛/衣身自动探测与 `ParamCurlSmile` 解耦微笑联动、二段 `Reflect=True` 与 `CubismWebFramework` 双求解器多频标定）、`p3_compiler.py` & `moc3_writer.py`（原生直编 `ParamA/I/U/E/O` + `ParamSilence` VTS 五元音与 `kfpos.xy` 顶点块去重、单网格 32K 顶点保护）、`workflow.py`、`runtime_audit.py`、`extended_audit.py`、`tha4_audit.py`、`motion_probe.py`、`vts_sim_audit.py`、`package_vts.py`、`gate_policy.py`。
- **已彻底移除的旧版劣化补丁（严禁手写复辟）**：
  - `lip_ribbons.py`（程序数学描死板唇带）
  - `refit.py`（按 `R-B` 暖色硬删发尖 Alpha 与旧手工返修绕路）
  - `seam_qc.py`（`blend_pure_interior` 回贴接缝补丁）
  - `surface_guard.py`（把后发涂成平灰窗帘与 5px 机械削边）
  - `neck_reserve.py` 及无条件眉毛 `restroke()`
  - 旧版误杀彩色原生眉的 `G4` 蓝通道报错与误杀内凹纵向发流的 `BH-2` 报错。

---

## 3. 常见症状定位手册（症状 → 优先检查 → 不要先做）

遇到局部视觉瑕疵或软门限提示时，先区分问题是出在**源素材拆层（P0/P1）**、**空间蒸馏支撑（P2）**还是**物理/遮罩绑定（P3）**，只定位返修出问题的那一层或配置项：

| 观察到的症状 | 优先检查与正确处理方式 | 不要先做（典型误操作） |
|---|---|---|
| 正面静止正常，抬下巴、掀刘海或歪头侧脸露出裂隙 / 白缝 / 针孔 | 查 `g7_07_hidden_overlap_margin.png` 对应交界是否有连续亮黄隐藏搭接带；查 `ownership.json` 归属及 `Collar OVER Neck OVER Shirt/Body` 三明治底布是否完整，用 `--only <tag>` 局部重抽缺余量的那一层 | 用纯色块/模糊在成品上填洞，或压缩头部转角量程掩盖漏底 |
| 前发与侧发摆动时在眼角/脸颊露出第二份重复发尖或黑弧线 | 跑 `p1_hair_probe.py` 看 `review.png` 与 `g7_06_hair_isolated_chroma.png`；核查 `w1_hair_m0_review.png` 是否干净、Wave 1b `SideHairR/L` 是否误带了内颊短钩，用 `--only w1_side_hair_R/L`（或重审 `M0`）返修 | 写脚本沿前发 Alpha 硬阈值一刀切侧发（会留下一圈 1px N 形悬空锯齿残边） |
| 半眨眼或闭眼时出现第二条浅色横边、内眼角切口或外眼角双尾叉 | 检查 `LowerEyelidMask`（下睑肤色遮片）与上下睫毛遮挡层级、`C+` `OuterCornerHook` 折点切分及 `EyeClosed/EyeSmile` 路由结果（`p1_diagnostics.json`） | 强拉单侧眼睑变形网格凑 `lash_` 面积比，或挤扁虹膜 |
| 极限抬头/组合转头时下巴、发冠外弧突然变平或出现折角台阶 | 拼出 `P0 + THA4 Merged + Core` 同姿 1:1 三联图；检查 `Face` 下颌线是否误带耳廓/颈影、`spatial_regularize` 支撑范围与视口边界 `y > (488 - TY) / S` 关系 | 对裸脸跑全图光流硬刷 PSNR，或降低整个模型的转头范围 |
| 动态下含后发的整体剪影与 THA4 零惯性剪影不重合（报 `tha4_teacher_mismatch` 或剪影差） | **先关闭物理**核对九轴头脸五官是否锁相贴合 THA4 `Merged`；开启物理时单独看 `rear_continuity` 波传播平顺度与发根冠顶是否锁紧 | 为凑含物理全幅剪影重合而削掉长后发应有的起步滞后惯性 |
| 角色为贴颈短发/波波头却出现后脑勺脱离头骨晃动，或宽大披发甩头出画布边 | 在 `job/fit.json → flow_physics` 中对贴头短发设 `"rear_flow": false`；对贴近画布边的宽披发适度下调 `"rear_gain": 0.75~0.90` | 改动底层 `v9_head_distiller` 头部主网格 |
| 默认加载或静息面捕时口型丢失原画自然微笑，或大笑时嘴角漏出底肤色 | 检查 R9 `mouth_anchor_form` 默认锚点与 `ParamMouthForm=0.0` 静息解耦状态，以及 `MouthInner` 尺寸余量与 `MouthMask` 闭合度 | 手工硬掰嘴角曲线覆盖原画默认锚点 |
| 衣领跟着头一起旋转，或移开胸前蝴蝶结/怀表挂件后胸口露出空白镂空 | 检查 Wave 0 Color-ID 中 `collar / ribbon / pendant / shirt` 划分是否把前领划进了 `neck/face`，确认 `Shirt/CoatFlap/Skirt` 已在挂件下方补齐连续实心衣褶 | 锁死身体呼吸/转身变形器或删掉挂件独立物理 |
