# v9.3 提示配方库与核心确定性算子参考（`nb3_prompts_and_recipes.md`）

本文档同步 `p1_pipeline.py`（v9.3）已实装验证的 `nano-banana-3` 生产级提示词结构与核心图像处理算子规范。

---

## 1. 调用与防污染硬规则

1. **严禁向 NB3 喂 Color-ID 挖碎的残片**：
   - 实证表明，把预擦除/带锯齿切边的残片喂给 NB3 并附带 `CANVAS LOCK`，模型会把 `99.6%+` 的悬浮杂片和遮挡缺口原封不动锁死在输出层里。
   - **v9.3 唯一输入准则**：Wave 0 Color-ID **仅用于测量 `1:1 / 2:3 / 16:9` 精确整数比裁框与头部倾角 $\gamma$**；Wave 1a 一律输入**未涂改的 4K 干净母版裁框**，Wave 1b 仅输入**已通过初筛的干净前发总成 `M0`**，Wave 2 五官微距输入**同坐标 `16:9` 原画微距 + 同坐标干净裸脸微距**。
2. **锁画布与背景合同一致（严禁头尾打架）**：
   - 结构与头发层优先采用**英文置顶 `CANVAS LOCK`**（连抽发冠外弧 IoU `0.9865`，显著减少缺顶弧与重居中）；
   - 自带完整透明合同的提示词设 `contract="raw"`，`nb3_runner.py::frame_canvas_locked_prompt` 不会二次拼接冲突尾缀；
   - Windows 下所有请求 `tag` 必须满足大小写折叠（`casefold()`）唯一，多输出按 JSON `savedPaths` 全量归档。

---

## 2. P-1 母版生成 / 4K 升采样模板

- **从零生成首选：单张 `2:3`（`3328×4992`）`4K` 腰上半身母版（零拼接缝 + 完整腰裙与身体可动小部件，配合多候选 `400%` 双眼对称选卡）**：
  - 银白/浅色发或白衣角色强烈建议把背景改为 **`solid pure bright chroma green (#00FF00) background with zero cast shadow or green spill`**，常规/深色角色可用 **`solid pure flat white (#FFFFFF) background with zero drop shadow`**。
  - 构图裁在**腰线以下短裙/下装上段约 `15%–20%`**（`aspect_ratio=2:3, image_size=4K`），既天然保留单一连续衣身与过肩长发，又能让领口蝴蝶结（`ribbon`）、胸前/衣襟/腰间独立悬挂小部件（`pendant`，如怀表/星盘挂坠/流苏吊牌）、开襟外套翻片（`coat_flap`）、袖口（`arm`）与高腰裙摆（`skirt`）全部拥有清晰独立的物理摆动空间：
  ```text
  Masterpiece Japanese anime cel-shaded VTuber character waist-up portrait illustration (2:3 vertical framing), front-facing symmetric orthographic pose looking straight ahead, head upright (0 degree tilt), both eyes wide open with symmetric irises and crisp highlights, natural gentle closed-mouth smile. Clean crisp dark cel ink lineart, 2-to-3 tone flat anime cel shading without heavy painterly texture or chromatic aberration. Framing: ~5% blank headroom above the hair crown, both full shoulders, sleeves and relaxed arms cleanly visible inside frame (hands resting naturally low or outward, NEVER covering face, chest or hanging ornaments), clearly defined waistline/belt, lower edge cropped at ~15%-20% of the upper skirt/garment below the waist (thigh-root level). Any movable body small parts (such as a throat ribbon bow and a separate hanging pocket-watch / charm / tassel pendant pinned on the chest waistcoat or waist) have crisp closed silhouettes resting over clean flat garment panels. Solid pure flat white (#FFFFFF) [or bright chroma green (#00FF00) for white/silver hair] opaque background, zero background gradient, zero cast shadow, zero text or watermark.
  ```
- **备选：轻量纯头肩胸像（`1:1` `4096×4096`）或既有全身立绘重绘/升采样**：
  - 仅在用户明确要求纯胸像（或为既有低分全身图单独补绘高密头部特写）时使用 `aspect_ratio=1:1, image_size=4K`（头顶留白约 `6%`、发宽占约 `57%`、完整双肩入画、底边至胸前挂饰/上腹稍下方）；既有全身立绘优先在抠图前直接用 `nano-banana-3`（`2:3, 4K`）或 `Real-ESRGAN` 升采样至 `3328×4992+`。

---

## 3. Wave 1 头发与结构四件套生产提示词（已内建于 `p1_pipeline.py`）

### 3.1 头发两步法：`M0` 前发总成 → `FrontBangs` + `SideHairR / SideHairL`
- **置顶锁块 `HAIR_LOCK` + 公共尾块 `HAIR_COMMON`**：
  ```text
  Output ONE lossless RGBA PNG with true 8-bit alpha. Outside the requested hair alpha is zero. No checkerboard, solid background, matte, cast shadow, border or label. Preserve the exact framing, scale, pixel coordinates and blank margins of the supplied image. Do not crop, zoom, rotate or recenter.
  ```
  ```text
  Edit this illustration in place. Trace each visible ink stroke down from its root to its own point and back up from that point. Preserve the original cel colors, exact line weight, little split ends and open transparent wedges between tips. Erase only superimposed brow and lash strokes and foreign cast shadows, restoring the hair underneath. Keep the natural soft warm translucent hue of the hair tips, never solid pieces of skin. Remove all face, eyes, ears including animal ears, person, clothing, rear hair and background.
  ```
  - **第一跳 `w1_hair_m0`（输入：未切割 4K 头肩母版）**：提取完整前发总成（连续发冠顶弧、分缝、呆毛、额前刘海、眼周内颊短发丝、双侧耳前垂落侧发及附着在刘海上的单枚小发夹）。**保留发梢原有的柔和半透暖调，严禁事后按 `R-B` 暖色硬删 Alpha！**
  - **第二跳 `w1_front_hair`（唯一输入：`M0`）**：完整持有发冠连续顶弧（分缝下方实心连通无细缝/针孔）、呆毛、额前刘海与眼旁短内钩发丝，彻底擦净双侧太阳穴以下的耳前外垂长侧发。
  - **第二跳 `w1_side_hair_R / L`（唯一输入：`M0`）**：每张仅提取单侧耳前外垂长侧发束（对侧半幅全空），内侧沿眼颊呈一条平滑长弧，**零内颊短钩/零重复刘海尖**；顶端向实心发冠下方延伸 `35–50 px` 圆润无描边的纯局部发色舌片（停在远离中缝处），严禁在 `F/R/L` 下再垫 `M0`。

### 3.2 内凹面后发 `w1_back_hair`（严禁背影亮带，严禁代码糊平灰帘）
- 跨肩/及腰长后发输入完整长发画幅（如 `2:3` 4K 母版），短发输入头肩框：
  ```text
  {HAIR_LOCK} Isolate the complete rear hair as ONE finished cel behind the character. Fixed front camera: imagine the entire character, ears, front bangs, ear-front side locks and clothes moved forward and away; we see ONLY the dark INNER concave surface of the rear hair behind the head, neck and shoulders, NEVER a back-of-head outer view with bright top crown highlights. Fill the occluded center behind the face, neck and upper torso as one solid continuous concave sheet in {adaptive_nape_shadow_hue} with gentle longitudinal inner strand flow, zero enclosed holes, and zero sleeve-shaped or collar-shaped cutouts, flaring naturally into the visible lower/outer rear hair tips with their original line weight and staggered tips.
  ```

### 3.3 裸脸正面漫射去影 `w1_face_base` 与颈胸四件套三明治
- **置顶锁块 `BF_LOCK`**：锁相机、画幅与请求材质自身可见轮廓，**明确不锁遮挡物留下的缺口**。
- **`FACE BASE ONLY`**：移除全部头发、人耳与兽耳、五官及配饰；额头补为饱满平滑上凸圆顶（严禁 U 形缺口或沿发丝锯齿切口）；下颌墨线连续平滑无耳廓凸起；**正面漫射重打光洗净额头、眉弓、眼角、太阳穴与双颊上的全部刘海/侧发投射暗影**，并移除腮红交由光滑场独立拟合。
- **`NECK ONLY`（`16:9` 原图输入）**：保留左右竖向颈线与锁骨柔和体积，向上无黑线圆润伸入下颌后，**向下穿过前衣领一直延伸过 V 尖形成宽圆实心搭接**（严禁收成窄尖 V 或留固定下颌黑三角死影）。
- **`BASE GARMENT ONLY`（`Body / Shirt`）**：将整片领口内部（从后领沿直到 V 尖及双侧前领下方）补为连续不透明实心衣料内衬，并**在移除的胸前挂饰/领结原位置下方完整重建连续衣褶、门襟与滚边（彻底消灭移开挂饰露出的针孔和破洞）**。
- **`FRONT COLLAR ONLY`、`MOVABLE ORNAMENT ONLY (Ribbon)` & `MOVABLE HANGING WIDGET / PENDANT ONLY`**：`FrontCollar` 唯一持有贴肤领口锐利墨线并在躯干侧带足遮盖颈底搭接的布宽（叠于 `Neck` 之上）；领口蝴蝶结 `Ribbon` 与胸前/衣襟/腰间独立悬挂小部件 `Pendant`（怀表、吊坠、胸牌、流苏腰挂等，含顶扣挂环与细链）各自独立成层并保留环链间真实透明气隙，同时 `Shirt / CoatFlap / Skirt` 在移开挂件处完整补齐连续底布与褶皱（零针孔）。

---

## 4. Wave 2 五官 `16:9` 微距提示词与合同分流

- **置顶锁块**：`[CANVAS LOCK / 16:9]` + `(0,0)-(1000,1000)` 归一化锚点提示（严禁画辅助点字）。
- **眼部三分法 `C+`（根治闭眼外眦长刺戳脸与上翻三角角）**：
  1. `UpperLash`：沿上睑从鼻侧到外眦折点利落尖收，外眦以下转向鼻侧回卷的侧框回钩彻底擦空；
  2. `OuterCornerHook`：独立提取外眦折点以下转向鼻侧的短弧返笔，根部向上深入 `UpperLash` 下缘 `2–3` 母版像素搭接；
  3. `LowerLash`：仅取下睑底缘细线与短下睫点。
- **双参原生眉毛 `[16:9 带刘海原画, 同坐标干净裸额]`**：逐段保留原眉弧度、原画彩色/深浅墨色、笔腹宽度与柔和尖收，清零刘海发丝与底晕，**零程序 `restroke()` 重描**。
- **双参原生口型 `[同坐标干净素脸, 原画嘴]` + `contract_dispatch.py`**：
  - `MouthClosed`、`EyeClosed`、`EyeSmile` 经 `route_line_contract` 自动识别原生透明 `rgba`、纯白底 `white` 或素脸叠画 `face`，保留浅色唇珠中段不被截断，严禁唇下粉红晕染；
  - 张嘴独立直出 `MouthUpper`、`MouthLower`、`MouthInner`（共用左右嘴角与倾角 $\gamma$，口腔采用干净两色豆沙暗粉内底 + 对称浅粉圆拱舌头并外扩变形余量），原墨直通 P3 `.moc3` 图集。

---

## 5. 核心确定性算子速查

1. **P0 底边延伸 + 窄缝/脊线与绿幕色度脊线反解（`p0_matte_defringe.py`）**：半身触底自动垫 `16px` 背景防 `nonuniform border`；白底自动打通双侧墨线包夹的细长发缝白块并沿四向亮度脊线反解一像素拉链亮点；高色差绿幕底按对侧非绿前景脊线恢复 100% 亚像素银白细发丝。
2. **预乘 Alpha 空间缩放与同底色光度亚像素配准（`p1_core_ops.py::pm_crop_resize / align_photometric_stack`）**：一切微距缩回必须在预乘空间执行；五官细线在真实合成底色上做严格 MSE 不劣化校验，防止眼线被吸向邻近刘海墨线。
3. **低频半透腮红光滑场（`fit_smooth_alpha_field`）**：在远离五官 `≥9px` 的安全裸肤区采样，配合额头与鼻梁中线软零锚点求解双调和稀疏光滑 Alpha 场。
4. **单主连通域与柔影微斑清理（`keep_single_main_component / clean_soft`）**：清零主核包络外孤立飞点及 `<24px` 柔影微碎斑，`alpha == 0` 处 RGB 归零（P3 独立图集格内再做 `3px` 同岛色彩外延防双线性黑边）。
5. **P1.5 256 态 `(8,4)` 数字拓扑简单点精修（`p15_edges.py`）**：仅对局部单边做覆盖率拟合，逐像素查 256 态简单点 LUT 保护细发尖与孔洞拓扑不发生断裂。
