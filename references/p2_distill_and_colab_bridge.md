# P2｜几何、原生 9×9 双 Pass、非刚性空间父网格与 2D 闭眼缎带蒸馏

双 Pass 先去零偏，在 **原生 `9×9`（81 姿×2：0、±3、±10、±20、±30）** 上按 Cubism 网格单元支撑带宽先行滤波逆映射（避免遮挡边界单点溅射在前景与空洞间多值跳变），再按 Jacobian 幂次溅射正向流、多重网格调和填空，并在共同可见脸区对齐裸脸与全头幅度。前/侧发壳与耳共享同一带限全头流 `shell`，`neck` 与脸/五官共用 `uf_face` 并在领口 `collar_y` 平滑归零，后发顶冠与前发壳共场锁相、下半发束保留局部较宽支撑切向，马尾接触带锁到发壳、末端自由摆动。所有头部组按 `clip(round(head_h/36),10,22)` 共格。`head_y=ax` 对应 `ParamAngleX=-30*ax`，`head_x=ay` 对应 `ParamAngleY=30*ay`；X+30 向右、Y−30 向下的脸均移各须 >1px。

`spatial_teacher.py` 在同一 THA4 `512` 视口额外采样 `Upscaler02` 的 9 档 `neck_z`、`5×5` `body_y × body_z`、3 档 `breathing` 与 **$3^5$（`head_y × head_x × neck_z × body_y × body_z`）复合姿态逆场残差**，直接蒸馏非刚性 `HeadZ / NeckZ / BodyRoot / UpperBody` 与顶层 `JointResidual`（单轴处残差严格为零；THA4 无 `body_x`，`ParamBodyAngleY` 保留轻量解析胸廓俯仰）。9 个极位/中心 Warped/Merged 预乘 RGBA、相机和尺寸存 `tha4_anchors.npz`，与 rig 成对传递。

## 输入契约

- PSD 数组与 Manifest 逐层同名同序，`canvas` 为 `[W,H]`，`head_tilt_deg` 顺屏幕 y 向下。生产前核验默认态睁眼闭嘴。`geometry.json` 保存坐标原点、局部正交基、歪头角、逐列上下沿、笔触宽度、实心核、弱段、分支、转折、弧长、虹膜中心、眼角、眉与唇线。像素中心为 `i+.5`；`xy=origin_xy+[u,v]@basis`。哈希绑定同一份 PSD 和 Manifest，勿直接改 rig 文件绕过。
- 必须唯一：`face_base`，每侧 `eye_white/iris/eye_upper_lash/eye_lower_lash/eye_closed/eye_smile/brow` 加 `_R` 或 `_L`，以及 `mouth_closed/mouth_upper_lip/mouth_lower_lip/mouth_inner/mouth_mask`。眼组为 `eye_R/L`，眉组 `brow_R/L`，嘴组 `face`。下睑肤色带、眼上影与腮红按画风配置。外部图层组不能静默丢弃；先整理成扁平图和清单。
- 读取 `facial_geometry.py` 的 trace/edges 结果。弱下唇按局部相对强度求主路径，不以 Alpha 128 断定缺失。封闭空洞不同于边界回折；眼角尖翘、唇端折笔不能算入主弧厚度。缺角色层、长段断笔、轴冲突、唇线穿越先返修而非 BBox 猜测。几何单独跑通不表示动态合格。

## 头部与教师

1. **高分母版与 THA4 512 视口解耦**：头部裁景而非全图压缩，发顶与下巴映到 512 视口 y≈64/198、脸中心 x≈256（头顶至下巴约 `134 px`）。**THA4 仅在 512 视口提供三维转头与五官运动场，而 PSD 图层与后续 P3 贴图全程保留 2K/4K 母版原始高分辨率**，使最终原生 Live2D 的静态锐度与近景细节超越 THA4 直接推理输出。对照两个输入：隐藏刘海/侧发获取被遮挡五官、完整合成获取前景发束。`mode_07` 在 X×Y 各 5 档采样；`body_y/body_z` 不是头部轴。将逆向位移转为源点前向位移，按材质有效区鲁棒拟合局部网格。头部 ±30 为 Cubism 参数，不是承诺 30 度真实三维视角；Z 独立绕颈顶。
2. **组合转头（Angle X × Angle Y + Z）自由边界有界曲率精修（`postfit.py::spatial_regularize`）与视口外肩发切向外推（`shoulder_extrapolate`）**：
   - **自由边界 + 硬位移预算投影二阶曲率 FISTA 优化**：纯 Z 轴平滑不代表 X/Y 组合转头平滑。`postfit.py` 默认开启 `spatial_regularize`，在有相机标定 `S` 的 rig 上对离散二阶差分（局部曲率）超限姿态执行多线程 L2 分块 FISTA 自由边界优化（不压平发梢正常线性切向斜率），每步严格投影回教师采样点半径预算（`≤0.56/S` 画布 px），且 **`face` 的位移修正 100% 同步插值至 `eye_R/L, brow_R/L, neck` 确保零相对滑移**；绝不跨姿态角滤波，正视 `(0,0)` 不变，`±3°` 内圈严格奇对称。
   - **仅对越过 THA4 512 视口下界（`y > (488 - TY) / S`）的发束做切向外推**：视口内完整保留实测教师场（绝不从脸颊中段强行切走外推），仅对真正越过 `512` 视口底边的长侧发/后发延续最后可信切向并以 `tanh` 软限幅外推。
3. **五官、双态 2D 闭眼曲线与 R9 二维口型/五元音实测探测（`teacher_probe.py`）**：
   - **色彩无关双态 2D 闭眼曲线**：在去刘海 `512` 教师图上自动采样眼周高分位裸脸肤色与原生 `eye_upper_lash` 主体墨色构造色彩判别向量（兼容棕红/冷灰/浅色睫毛），同时提取 `eye_wink`（普通闭眼）与 `eye_happy_wink`（笑眼闭眼）逐列亚像素中心线 `y(x)` 与横向跨度 `span_x`，尾端二次切线自然延拓，彻底取代受 NB3 高拱静态参考线主导的 1D 标量均值偏移；
   - **R9 二维唇形曲面、原画表情锚点与五元音探测（`_probe_mouth_r9`）**：无需发明颜色猜测向量，直接将 PSD 纯裸脸 `face_base` 投影至 `512` 并做 `2px` 内缩与暗描边剔除作为逐像素已知肤色真值，通过 `FaceMorpher08` 批量采样 `21×21`（`corner_raise/lower × mouth_aaa`）加独立五元音（`aaa/iii/uuu/eee/ooo`）：① 由教师唇线水平零点反解**原画表情锚点 `anchor_form ∈ [-0.75, +0.80]`**（平嘴原画自动归零）；② 在 13 档 `ParamMouthForm` 上拟合带 `c2/c4` 同号无拐点约束的偶次唇缝中心多项式、单调开度与幂次唇角包络；③ 从 `iris_mouth_grid_change` 提取下巴亚像素下移曲线 `jaw512`；④ 提取五元音相对宽高比 `vowels_wide / vowels_height`。
   - **视线与眉行程实测**：同步从教师实测 `iris_rotation_x/y`、`eyebrow_raised/lowered` 及 `mouth_aaa` 开口包络标定五官真实行程。

## 表情结构（必须保留）

- 左右独立 `ParamEye*Open × ParamEye*Smile` 9×2。白与虹膜共用一张独立、透明度为 0 的 aperture，不把可见眼白当挤压变形器；眼白边缘外扩约 2px 防漏。眼球跟视线轴，不跟眼睑压缩。高睁眼区 `o ∈ [0.80, 1.0]` 保持圆润不压睫毛；单眼完全闭合 `o = 0.0`（含单眼 Wink 与 Smile 拉满闭眼）必须确保眼白与虹膜 `0` 漏色。**上睫毛采用面积守恒法向缎带厚度映射（`_upper_lash_ribbon`）**：形态学腐蚀剥离外侧睫毛尖刺解算核心缎带厚度 $T_{\text{ref}}$，闭眼时以 `softplus` 软铰链收纳外侧尖刺并按弧长与 `_x_contract` 横向微收做面积补偿（有效面积比稳定在 `0.80–1.05`）；`lower_eyelid_skin` 在 `Open ∈ [0.16 → 0.04]` 提前归零且短下睫毛平滑过渡至眼白底缘消除内眼角浅色切口；`C+` 外眦折片共享 `_x_contract` 横向微收并按 `(1-open)^2` 收拢入闭眼弧消除外眼角双尾。
- 眉毛分左右独立升降、弧度、旋转（角度先验 `±5°` 可在零翻面前提下适度放宽至 `±7.5°`，配合 `.vtube.json` 左右独立 `BrowLeftY / BrowRightY` 支持单眼 Wink 单侧挑眉）。外眉超出脸缘或隔发双眉须返修。`ParamEyeBallX/Y` 3×3，视线行程受眼宽安全边界限制，但纵向 `sy` 须保留解剖学可读下限，避免因俯仰位移小而锁死纵向视线。
- 嘴：**原画表情锚点与面捕零位解耦（R9 13 档 `ParamMouthForm` × 16 档 `ParamMouthOpenY` + VTS 五元音）**。原画只定义角色的一个表情状态而非天然零位：当教师探测到 `r9` 数据时，原画闭嘴线精确锚定在 `ParamMouthForm = anchor_form`（并设为 `.moc3` 参数默认值，保证默认加载态静态叠回零偏差），而 `ParamMouthForm = 0.0` 重建为自然静息水平唇线（`.vtube.json` 中 `MouthSmile [0.0, 0.90] → ParamMouthForm [-0.3235, 1.0]`，使 `MouthSmile = 0.22` 自然静息恰好输出 `ParamMouthForm = 0.0`）；无 THA4 教师（`analytic` 模式）时回退 `anchor_form = 0.0`。**单拱口腔分界与椭圆补角**：`_extract_inner_divider` 自动按 `mouth_inner` 上下 `1/3` 区域双色中值自适应检测暗腔/浅舌分界线，在 `MouthGate` 内映射为随开度与微笑平滑变化的单拱曲线（两端穿出唇缝不回勾）并绑定随有效开度插值的透明度曲线；`face_binding.prepare` 同时对 `mouth_inner` 透明外围角做最近邻核心色填充（原不透明像素逐字节不变），杜绝椭圆形底材在极端大笑时漏肤。**下颌联动与五元音**：`face_base` 网格下颌权重窗直接绑定 `jaw_px` 下移曲线（与 `UV_mouth_*` 同级兄弟，不二次拖拽嘴唇）；P3 默认启用 `vowel_lipsync` 直编 `ParamA/I/U/E/O` 与 `ParamSilence`（保留说话微笑，详见 P3 文档）。遮罩保留正面积；不允许以几何退化掩盖闭合失败。

## 迁移和远程

- 远程 GPU：导出 `p2_colab_input.zip` 与 `p2_distill_colab.ipynb`。只在用户同意后上传。远端运行同一份带 `teacher_probe`、`facial_geometry`、`face_binding` 的脚本，下载 `rig_bundle.json` 和 `tha4_anchors.npz`。本机仍需原始 PSD/Manifest，下载地址、显存与耗时依环境而定。权重下载失败不能宣称已跑通。对商业用途单独核实教师权重、SDK 等许可。
- **高清头部动态合编至腰上/全身骨架**：不等于简单整数平移或把整块高清胸像（含肩膀衬衫）刚性贴到身体上！必须保留已验收的高清头部五官、脸、短发贴图、THA4 变形与物理，将胸像衣领/衬衫与超分抠图后的身体下半段合并为**单一连续身体图层**并在统一扩展画布坐标下建立以腰为支点的连续身体变形网格（`Neck` 上端锁下颌、下端锁衣领安全区；跨肩长发从发圈/耳后保留全身完整发束做分级衰减物理），最后统一编译为单个 `.moc3`（详见 [P3 编译与合编](p3_cubism_compile_and_physics.md)）。仅当全部共用头层纯整数平移且头部比例与运动结构完全不变时，才可用 `python scripts/p2_distill_cli.py --translate-from head/rig_bundle.json --psd full/avatar.psd --manifest full/layers_manifest_avatar.json --dx DX --dy DY --out full/rig_bundle.json`；任何重拆后发、补长马尾或改变头部尺寸均须在新画布头部视口重跑或按精确坐标变换校验，绝不套用其他角色的 `.npz` 或绝对坐标。
