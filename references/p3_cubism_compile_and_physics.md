# P3｜运行时装配、头身双分辨率动态合编与 VTS 标准映射

## 编译契约

- 只在生产最终直通 RGBA PNG 时，对每个图集分配矩形内的全透明采样邻域做 3px 同岛颜色外延（4px 分配余量），含内部镂空。源层、UV、有效像素与 Alpha 保持不变。PNG 回读后必须逐字节一致；不得用清除隐藏 RGB 的有损压缩器处理。见 [边界与采样](edge_quality.md)。
- `p3_compiler.py` 接收当前版校准 rig（`calibrated.json`），校验源 PSD 与 Manifest SHA-256。先由 `face_binding.prepare` 派生眼开口、外扩白与原生嘴唇/口腔门控（强制要求原生 `mouth_closed / mouth_upper_lip / mouth_lower_lip / mouth_inner`，直通 `.moc3` 图集），再按可选 `materials.json` 添加投射阴影材料。材质变动超出眼口量测范围、改变可见头部轮廓或原有输入时回到 P1/P2。
- 变形器以实际层框为基准，父网格包含所有子姿态；**`HeadZ` 采用 `16×12` 细分父网格、`UpperBody` 采用 `12×8` 细分父网格**（取代旧版 `1×1` 粗单格，彻底消除头身反向扭转时子部件根部插值错位）。第一个绑定参数变化最快。`roles.json` 保存导出后的网格语义，不用 ArtMesh 序号硬猜。透眉版追加 0.35 半透网格，共用眉毛 UV 和变形器。贴图默认头像 2048、高清半身/腰上与全身 4096/8192（**单 ArtMesh 自动启用 `<30,000` 顶点 / `<65,000` 索引自适应网格步长保护**，绝不为塞进 uint16 顶点上限而降采样 4K 贴图；采用 `8K` 图集时须在 VTS 实测显存与加载表现）。
- 参数以实际输出 `*.cdi3.json` 为准。头部 AngleX/Y/Z，BodyAngleX/Y/Z、Breath，双眼 Open/Smile，视线 X/Y，两眉 Y/Form/Angle，MouthOpenY/Form 与 Cheek。不要把眨眼九档、头部九宫格或“九轴”混成一回事；需求含九轴时先列出实际要验收的参数、范围及联动。

## VTS 实机标定 `.vtube.json` 面捕映射规范（逆向真值对标）

经反汇编 VTube Studio 核心转换器（`ParameterSettingFactory`、`OSFConverter_Manual`、`OneEuroFilter`）与官方/商业模型标定，`p3_compiler.py::build_vtube_json` 内建以下标准映射，严禁回退为一刀切 `1:1` 量程或高口型平滑：

| 目标参数 (`OutputLive2D`) | 输入源 (`Input`) | `InputRange` | `OutputRange` | `ClampIn / Out` | `Smoothing` | 底层机制与实机校准依据 |
|---|---|---|---|---|---|---|
| `ParamEyeROpen` / `LOpen` | `EyeOpenRight` / `Left` | **`[0.12, 0.58]`** | `[0.0, 1.0]` | **`True / True`** | **`8`** | OSF 真人自然平视睁眼输出基准仅 `~0.62`（1:1 映射会致常态半眯眼）；单眼 Wink 时闭眼侧残余 `0.08–0.16` 经 `≤0.12` 死区锁死 `0.0` 彻底消隐眼白，睁眼侧掉至 `~0.45` 仍保持 `>0.70` 大睁 |
| `ParamMouthOpenY` | `MouthOpen` | **`[0.10, 0.68]`** | `[0.0, 1.0]` | **`True / True`** | **`0`** | OSF 自带 `+0.013` 偏置且微低头（`-8°~-25°`）叠加最高 `+0.10` 俯仰开口补偿；`≤0.10` 死区锁死闭嘴，官方 **`0` 平滑**绕过 1€ 慢速回落段杜绝合嘴拖尾 |
| `ParamMouthForm` | `MouthSmile` | **R9 解耦 `[0.0, 0.90]`**（无教师 `[0.30, 0.90]`） | **R9 `[-0.3235, 1.0]`**（无教师 `[0.0, 0.85]`） | **`True / True`** | **`0`** | R9 解耦下原画微笑锚定在 `anchor_form`（参数默认值），真人自然静息 `MouthSmile ≈ 0.22` 精确映射至 `ParamMouthForm = 0.0` 平嘴，低于 `0.22` 可表达轻微撇嘴，高于 `0.22` 平滑过渡至原画笑与大笑 |
| `ParamCurlSmile` | `MouthSmile` | `[0.30, 0.90]` | `[0.0, 0.85]` | `True / True` | `10` | 呆毛微笑联动独立通道，与 `ParamMouthForm` 新零位解耦，防止原画默认态或静息态误拉歪呆毛 |
| `ParamA / I / U / E / O` | `VoiceA / I / U / E / O` | `[0.0, 1.0]` | `[0.0, 1.0]` | `True / True` | **`0`** | VTS Advanced Lipsync（uLipSync）原生五元音权重输入；`MocBuilder` 自动做 `kfpos.xy` 顶点块去重 |
| `ParamSilence` | `VoiceSilence` | `[0.0, 1.0]` | `[0.0, 1.0]` | `True / True` | **`0`** | 默认 `1.0`（未开麦克风时零误差回退摄像头 `ParamMouthOpenY`）；发声时降向 `0.0` 由五元音接管开口与下颌，**同时完整保留 `ParamMouthForm` 说话微笑层** |
| `ParamEyeBallX` | `EyeRightX` | `[-1.0, 1.0]` | **`[1.0, -1.0]`** | `False / False` | **`8`** | **极性反向修正**：VTS 输出 `EyeRightX` 自带 `-1` 镜像系数，必须反向输出才能与真人/Tobii 视线及 `ParamAngleX` 同向 |
| `ParamEyeBallY` | `EyeRightY` | `[-1.0, 1.0]` | `[-1.0, 1.0]` | `False / False` | **`8`** | 降低滤波延迟，提升纵向眼神灵动度 |
| `ParamBrowRY` / `LY` | **`BrowRightY` / `LeftY`** | `[0.0, 1.0]` | `[-1.0, 1.0]` | `False / True` | **`10`** | 拆分左右独立通道，支持单眼 Wink 配合单侧挑眉 |
| `ParamBrowRForm` / `LForm` | **`BrowRightY` / `LeftY`** | `[0.0, 1.0]` | **`[-0.85, 0.85]`** | `False / True` | **`12`** | 解除旧版幅度腰斩 |
| `ParamBrowRAngle` / `LAngle` | **`BrowRightY` / `LeftY`** | `[0.0, 1.0]` | **`[-0.80, 0.80]`** | `False / True` | **`12`** | 配合 P2 眉角几何行程恢复清晰表情 |
| `ParamAngleX / Y / Z` | `FaceAngleX / Y / Z` | `X/Z [-30,30]`, **`Y [-20,20]`** | `[-30.0, 30.0]` | `False / False` | `15 / 15 / 20` | `FaceAngleY` 恢复官方 **`1.5×` 俯仰增益**，正常点头即可触发立体俯仰 |
| `ParamBodyAngleX / Y / Z` | `FaceAngleX / Y / Z` | `X/Z [-30,30]`, `Y [-25,25]` | **`[-10.0, 10.0]`** | `False / False` | **`18`** | 降低过度平滑滞后，恢复自然躯干跟随 |
| `ParamEyeRSmile` / `LSmile` | `MouthSmile` | `[0.35, 0.90]` | `[0.0, 1.0]` | `True / True` | **`10`** | 大笑联动弯眼 |

- 顶层同时显式写入 `"ModelPositionMovement": {"Use": True, "X": 6, "Y": 6, "Z": 8, "SmoothingX": 10, "SmoothingY": 10, "SmoothingZ": 10}` 与 `AutoBreath`（`BreathingFrequency: 0.35`）。

## 腰上半身单张 `2:3` 直编、头身双源合编与身体小部件物理

### 1. 腰上半身默认架构（从零首选单张 `2:3` `3328×4992` 直编；既有立绘可选双源合编）
推荐默认交付规格为**`4K` 高清腰上半身**（素材保留至腰线以下 `15%–20%`，长发保留至完整发尾）。**从零生图优先使用单张 `2:3`（`3328×4992`）`4K` 腰上半身母版走 `--tier fullbody --short-edge 3328` 直接编译**（天然单一连续衣身与连续长发，零拼接误差）；既有立绘双源合编时同样必须按以下树状变形架构在统一逻辑画布下合编为**单一 `.moc3`**：

```text
JointResidual（46×34 五轴 3⁵ 复合逆场残差：单轴严格恒等，联合极位消除串联非线性残差）
 ├─ BodyRoot（THA4 Upscaler02 5×5 非刚性转身与侧倾；无教师时回退 24×12 腰胯支点）
 │   ├─ UpperBody（THA4 呼吸非刚性场 × 轻量解析胸廓俯仰 ParamBodyAngleY；细分中间衣身/物理子网格防欠采样）
 │   │   ├─ NeckZ（非刚性颈部侧倾：上端锁下颌，下端在 collar_y 平滑归零，0 破缝）
 │   │   ├─ Shirt（锚点安全局部二维衣料弹性 ParamClothX × ParamClothY：严格锁死领口/挂扣/腰边）
 │   │   ├─ Phys_Ribbon（双节：领口蝴蝶结 ParamRibbonSwing × ParamBowTipL，差动尾端 Reflect=False）
 │   │   ├─ Phys_Pendant（顶扣单摆：胸前/衣襟/腰间独立小挂件 ParamPendantSwing）
 │   │   ├─ Phys_CoatFlap / SleeveFollow（双节：翻领与袖臂跟随，第 2 节同相增强 Reflect=True）
 │   ├─ Phys_Skirt（双节：腰下 15%–20% 裙摆 ParamSkirtSwing1 × ParamSkirtSwing2，第 2 节 Reflect=True）
 │   └─ HeadZ（THA4 9 档 neck_z 非刚性头部侧倾）
 │       ├─ 4K 高清脸/五官/前侧发贴图与 THA4 9×9 锁相网格
 │       ├─ 眼部微物理：单层虹膜亮斑自动识别果冻眼/主次高光反向差动（ParamJellyX/YR/YL）
 │       │            + EyeOpen≤0.25 严格归零的上睫毛/C+ 眼尾微颤（ParamFlickR/L）
 │       ├─ R9 嘴部与五元音：13 档解耦微笑 + 单拱口腔分界 + face_base 下颌联动 + ParamA/I/U/E/O × ParamSilence（保留微笑）
 │       └─ 前发顶区呆毛弹跳与解耦微笑联动（ParamAhoge × ParamCurlSmile）+ 刘海/侧发/双耳/马尾双节物理
 └─ RearJoint → RearBody → RearBreath → RearHead → RearSlow → RearFast → back_hair（解耦后发连续惯性链）
     └─ 冠顶 100% 锁相 HeadZ/BodyRoot 教师场 → 肩颈承托过渡 → 90×38 网格四阶 Bernstein 四路连续惯性
        （ParamRearNear / Bridge / 1 / 2）+ ParamBreath 末梢待机微风（发梢起步滞留 ~233ms，相邻排峰值跳变 ≤4 帧）
```

- **短发角色合编**：完整保留已验收高清头部的贴图、五官、THA4 变形、位移场平滑与头发物理；**严禁把整张含肩膀衬衫的高清胸像当作刚性块贴在身体上**，必须将胸像上段衣领/衬衫与超分抠图后的身体下半段融合为**同一张连续身体图层与连续变形网格**（如 `38×10` 网格，以腰为支点）。
- **长发角色合编（双马尾 / 及腰长发）**：过渡区提前至**发圈或耳后连接点**，保留超分全身图中的完整连续长发束（严禁在肩胸半腰横切拼接两段生成发束）；长发按根→中→末做头部刚性衰减与分级物理，杜绝转头时整条长发像硬木板一样带着腰部发梢刚性横扫（无发圈披肩长发须设耳后/肩上柔性权重衰减区）。

### 2. 零新增拆件表现力物理（`flow_physics.py`）与 Agent 自主决策指引
- **默认主动启用，按角色特征灵活用权**：当用户未指定物理倾向时，默认编译全套 `flow_physics`（无需额外拆件或重跑 P2）。Agent 应检查 `build_report.json → flow_physics` 与 `extended.json → motion.flow_dynamics`，按角色实际造型在 `fit.json → flow_physics` 自主调整：
  1. **解耦四路连续惯性后发（`rear_flow` / `rear_gain`）**：长后发若挂在脸部共用的 `HeadZ` 下，要么随头刚性硬甩，要么两段摆锤交界处速度峰值相差 10 帧产生“上下两截”断层。`flow_physics.py` 先解算完非刚性教师场，再将 `back_hair` 移入独立 `RearJoint..RearFast` 链，用 `90×38` 父网格与四阶 Bernstein 基混合四路递增延迟通道（`ParamRearNear/Bridge/1/2`），并对非刚性行程乘 `0.75` 归一化。**Agent 判断要点**：短发/贴颈发（`drape < 0.25 * face_h`）保持关闭以锁紧后脑；宽大披发若大幅甩头贴近画布左右边，将 `rear_gain` 调至 `0.75–0.90` 并提示直播留横向余量。
  2. **果冻眼与主次高光差动（`iris_jelly` / `iris_gain`）**：自动提取 `iris_R/L` 高亮斑连通域（主亮斑顺向、下方次亮斑反向、整体轻微剪切），扫视与眨眼睁开回弹更鲜活；无高光极简瞳、纯色暗瞳或异形瞳孔如感违和，调低 `iris_gain` 或设 `false`。
  3. **闭眼门控睫毛与 `C+` 外眦微颤（`lid_flick` / `flick_gain`）**：任何调整都必须保留 `ParamEyeOpen ≤ 0.25` 归零门控（`closed_lid_flick_leak_px == 0`），严禁污染闭眼/笑眼/Wink 弧线。
  4. **顶区呆毛弹跳与微笑联动（`ahoge` / `ahoge_smile_link` / `ahoge_gain`）**：仅作用于高出发冠主弧及 `back_hair` 顶缘之上的突出呆毛，根部在发冠处严格衰减到 0；圆滑头顶角色保持关闭。
  5. **锚点安全衣身二维弹性（`bodice_cloth` / `cloth_gain`）**：仅作用于领口/蝴蝶结/挂件顶扣以下、腰线以上的衬衫自由胸腹区；短胸像、硬质铠甲或带 `ShirtCast_` 刚性下摆投影的角色保持关闭。
  6. **下装摆锤开关（`skirt_flow`）**：默认 `true`（为 `skirt` 角色编译 `Phys_Skirt` 二段摆锤与 `ParamSkirtSwing1/2` 物理链）；当原画腰下为长裤、西裤或贴身短裤时设 `false`，使下装直接挂载于 `BodyRoot` 跟随骨盆平顺倾斜转身，避免裤腿出现百褶裙式的左右飘摆。
- **二段摆锤极性与双求解器多频标定（`cubism_physics_sim.py`）**：
  - 同向叠加网格（刘海、侧发、马尾、翻领、裙摆、袖口）的第 2 节输出必须设 **`Reflect: true`**（否则第 2 节相对角度反向，参数峰值虽大但网格位移互相抵消！仅 `Neck Ribbon` 左右差动尾端保留 `Reflect: false`）。
  - 同时使用 1:1 复刻 `CubismWebFramework` 的 `simulate_physics_web_exact`（含 `[0, 1]` 中点归一化、静息预热与重力旋转空气阻尼）与本地求解器，在 `0.5~1.6Hz` 多频扫频及 `gaze / blink / nod` 专属波形下标定（目标峰值 `~0.86`，各频段 `<5%` 饱和且急停 2 秒残余 `<5%`），并通过 `motion_probe.py` 验收**官方 Core 真实网格末端净位移**与**后发相邻排速度峰值跳变帧数**。

## 可选材料：后领、投影与夹缝

只对**确有问题**的部件运行。输入目录与前述一致，以下示例适合有独立 `collar`、`shirt`、`neck`、`skirt`、`leg_R/L` 且腿部为平涂的角色。

```bash
python scripts/derive_materials.py --psd job/p1/avatar.psd --manifest job/p1/layers_manifest_avatar.json --out job/materials --collar --cast
```

- 可只传 `--collar` 或 `--cast`。后领内衬应夹在衬衫与颈柱之间；`collar_y` 是领口真正开始遮挡的位置，不能由“脖子延长层的最底端”推算。没有独立 collar 时，按实测在材料文件中显式指定 `collar_y`，必要时提供同画布 `collar_fill`。
- 投影算法按裙边附近颜色阶跃测量阴影下沿，输出清洁后的腿和未裁剪的投影图。检查全腿透明轮廓未变、足部材质未被涂掉、没有重复阴影后，才将 `clean_legs_confirmed` 设 `true`。图案袜、纹身、强光或检测失败时禁用自动去影；人工提供已复核替代图。裙摆投影必须绑定 `Phys_Skirt`，左右各一份剪贴到对应静止腿，不能把腿拖走。无裙或无投影不必添加。
- 手工材料文件也可使用：`source_sha256` 复制对应 `geometry.json` 的同名对象；`replace` 键仅支持 `leg_R/L`、`front_hair`、`side_hair_R/L`；`skirt_cast`、`collar_fill` 指向相对材料文件位置的完整画布 RGBA PNG。对只在隐藏区露出的重复侧发，提供去掉重复笔触且不改变外轮廓和覆盖余量的替代层。审核材料、记录影响范围后，`p3_compiler.py` 追加 `--materials job/materials/materials.json`，重新执行全部审核。

## 交付

`package_vts.py` 检查运行文件 SHA-256 和审核状态，人工审片后才传 `--reviewed`。仅打包 VTS 依赖，不带 `_nophys` 副入口、调试缓存、权重或 Core。需要 Editor 项目时，传 `--quad-converter /absolute/path/to/moc2cmo_quad`，仅适用于已授权且支持 `-f <name>.moc3` 的工具。转换后的 CAFF 头不代表可编辑性已验证，需实际打开并检查层级与物理。工程可单独交付，不承诺与原生手工工程完全一致。
