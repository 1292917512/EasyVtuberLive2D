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

- **从零生成常用模板：单张 `2:3`（`3328×4992`）`4K` 半身/全身母版（单一连续躯干，配合多候选 `400%` 双眼对称选卡）**：
  - 浅色发或浅色衣装建议用 **`solid pure bright chroma green (#00FF00) background with zero cast shadow or green spill`**，深色造型可用 **`solid pure flat white (#FFFFFF) background with zero drop shadow`**。
  - 服饰款式、发型长短、下装（裙装或裤装）及是否佩戴配饰均按角色设定自行替换，不必额外堆砌不需要的挂件：
  ```text
  Masterpiece Japanese anime cel-shaded VTuber character waist-up portrait illustration (2:3 vertical framing), front-facing symmetric orthographic pose looking straight ahead, head upright (0 degree tilt), both eyes wide open with symmetric irises and crisp highlights, natural gentle closed-mouth smile. Clean crisp dark cel ink lineart, 2-to-3 tone flat anime cel shading without heavy painterly texture or chromatic aberration. Framing: ~5% blank headroom above the hair crown, both full shoulders, sleeves and relaxed arms cleanly visible inside frame (hands resting naturally low or outward, never covering face, chest or key seams), clearly defined waistline, lower edge cropped below the upper portion of the lower garment (skirt or trousers). If the character design includes movable small parts (such as a tie/ribbon or a separate chest/waist pendant), render them with crisp closed silhouettes over clean underlying panels. Solid pure flat white (#FFFFFF) [or bright chroma green (#00FF00) for white/silver hair or white attire] opaque background, zero background gradient, zero cast shadow, zero text or watermark.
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
  - **第一跳 `w1_hair_m0`（输入：未切割 4K 头肩母版）**：提取完整前发总成（连续发冠顶弧、分缝、呆毛、额前刘海、眼周短发丝、耳前垂落侧发及附着在刘海上的单枚小发夹），保留发梢原有的柔和半透过渡。无耳前垂落鬓角的露耳短发若 `M0` 已是完整前发，可在 `skip_jobs` 中跳过 `w1_side_hair_R/L` 与 `w1_front_hair` 直接复用 `M0`。
  - **第二跳 `w1_front_hair`（唯一输入：`M0`）**：完整持有发冠连续顶弧（分缝下方实心连通无细缝/针孔）、呆毛、额前刘海与眼旁短内钩发丝，擦净双侧太阳穴以下的耳前外垂长侧发。
  - **第二跳 `w1_side_hair_R / L`（唯一输入：`M0`）**：每张仅提取单侧耳前外垂长侧发束（对侧半幅全空），内侧沿眼颊呈一条平滑长弧，无重复内颊短钩；顶端向实心发冠下方延伸 `35–50 px` 圆润无描边的纯局部发色舌片（停在远离中缝处），不在 `F/R/L` 下再垫 `M0`。

### 3.2 内凹面后发 `w1_back_hair`
- 跨肩/及腰长后发输入完整长发画幅（如 `2:3` 4K 母版）；`fullbody` 画布上的耳位/贴颈高位短后发可在 `ownership.json` 设 `back_hair_crop: "head"` 输入头肩框以保持取样尺度：
  ```text
  {HAIR_LOCK} Isolate the complete rear hair as ONE finished cel behind the character. Fixed front camera: imagine the entire character, ears, front bangs, ear-front side locks and clothes moved forward and away; we see ONLY the dark INNER concave surface of the rear hair behind the head, neck and shoulders, NEVER a back-of-head outer view with bright top crown highlights. Fill the occluded center behind the face, neck and upper torso as one solid continuous concave sheet in {adaptive_nape_shadow_hue} with gentle longitudinal inner strand flow, zero enclosed holes, and zero sleeve-shaped or collar-shaped cutouts, flaring naturally into the visible lower/outer rear hair tips with their original line weight and staggered tips.
  ```

### 3.3 裸脸正面漫射去影 `w1_face_base` 与颈胸/下装条件拓扑配方

`p1_pipeline.py` 默认内建**配方 A（标准开领 / V 领三明治）**，确保常规有领衬衫/制服角色零配置直跑且缓存指纹字节不变。当 Agent 在 Step 1b 看图判定角色属于**独立饰领隔开上下两片露肤（配方 B）**、**无独立前领的连续露颈肩/敞领（配方 C）**或**裤装/贴身短裤（配方 D）**时，按运动归属切好 `ownership.json` 掩码后，将下列剥离了特定服装装饰词的高约束条件配方填入 `ownership.json → part_prompts`（管线会自动为 `part_prompts` 包裹置顶 `BF_LOCK` 与尾缀 `BF_RGBA`，无需重复手写锁画布头尾；若有原画专属细节可再用 `part_notes` 补充一句）：

- **置顶锁块 `BF_LOCK`**：锁相机、画幅与请求材质自身可见轮廓，**明确不锁遮挡物留下的缺口**。
- **`FACE BASE ONLY`（全造型通用）**：移除全部头发、人耳与兽耳、五官及配饰；额头补为饱满平滑上凸圆顶（严禁 U 形缺口或沿发丝锯齿切口）；下颌墨线连续平滑无耳廓凸起；**正面漫射重打光洗净额头、眉弓、眼角、太阳穴与双颊上的全部刘海/侧发投射暗影**，并移除腮红交由光滑场独立拟合。
- **配方 A（管线默认内建）：标准开领 / V 领四件套三明治**
  - `w1_neck`：保留左右竖向颈线与锁骨柔和体积，向上无黑线圆润伸入下颌后，**向下穿过前衣领一直延伸过 V 尖形成宽圆实心搭接**（严禁收成窄尖 V 或留固定下颌黑三角死影）。
  - `w1_body` / `w1_shirt`：将整片领口内部（从后领沿直到 V 尖及双侧前领下方）补为连续不透明实心衣料内衬，并**在移除的胸前挂饰/领结原位置下方完整重建连续衣褶、门襟与滚边（零针孔）**。
  - `w1_collar` + 可选 `w1_ribbon` / `w1_pendant`：`FrontCollar` 唯一持有贴肤领口锐利墨线并在躯干侧带足遮盖颈底搭接的布宽（叠于 `Neck` 之上）；可动领饰 `Ribbon` 与独立悬挂小件 `Pendant` 各自独立成层并保留环链真实透明气隙。
- **配方 B（填入 `part_prompts`）：独立饰领 / 立领环隔开上下两片露肤**（Wave 0 须先将饰领下方随胸廓运动的露肤并入 `shirt` 掩码，仅把饰领上方颈柱留在 `neck` 掩码）：
  - `w1_neck`：
    ```text
    NECK COLUMN ONLY above the detached collar band. Match both original lateral neck contour lines and continue them smoothly upward behind the jaw to a rounded hidden cap (NO dark jaw outline stroke at the top). At the lower end, terminate in a broad rounded solid skin overlap hidden WITHIN the collar band height, never crossing below the collar band into exposed chest skin and never adding a bottom outline stroke. Relight evenly with soft frontal fill (no hard chin cast shadow or dark triangle). Remove head, chin, ears, hair, collar band, chest skin below the collar, ornaments and garment completely.
    ```
  - `w1_collar`（闭环独立饰领，上下两侧均为透明，无 V 领开窗冲突）：
    ```text
    DETACHED COLLAR BAND / CHOKER COLLAR ONLY. Isolate precisely the standalone collar band worn around the neck, owning both its upper and lower skin-facing edge strokes cleanly. Reconstruct continuous collar material and trim underneath where any front ornament, tie, bow or side hair locks crossed it, with zero pinholes. Keep all space above the upper rim and below the lower rim completely transparent. Exclude neck skin, chest skin, torso garment, hair and movable front ornaments.
    ```
  - `w1_body`（`tier=head`）或 `w1_shirt`（`tier=fullbody`，全身版末尾保留 `Exclude arms and sleeves, extending torso sides cleanly behind arm sockets.`）：
    ```text
    BASE TORSO AND EXPOSED UPPER CHEST ONLY. Preserve the entire exposed chest/clavicle skin below the detached collar band together with the attached upper torso garment as one continuous connected layer. Extend the top of the exposed chest skin smoothly upward 25-40px behind the lower rim of the removed collar band (no top outline stroke on the hidden overlap), and reconstruct uninterrupted skin or garment surface beneath any removed front ornament or hanging widget according to the actual material on each side of the garment edge, with ZERO pinholes or cutouts. Never replace exposed chest skin with fabric backing. Remove head, hair, ears, neck above the collar band, the detached collar band itself, movable ornaments and lower skirt/trousers.
    ```
- **配方 C（设 `skip_jobs: ["w1_collar"]`、填喉窝 `collar_y` 并填入 `part_prompts`）：无独立前领的连续露颈肩 / 敞领躯干**（Wave 0 将颈柱归 `neck`、胸廓露肤与无领上衣归 `shirt`、随上臂摆动的露肩归 `arm_R/L`）：
  - `w1_neck`（锁定左右外颈线精确横向跨度，防止宽男颈被模型缩窄）：
    ```text
    NECK COLUMN ONLY. Match both original outer lateral neck contour lines at their exact horizontal x-positions and full neck width (never narrow or taper the column), extending smoothly upward behind the jaw to a rounded hidden cap (NO jaw outline stroke) and extending downward ~35-50px past the base of the throat into a soft rounded overlap without shoulder flare or bottom ink outline. Relight with even soft frontal fill (zero hard chin cast shadow). Remove head, ears, hair, shoulders, chest garment and accessories.
    ```
  - `w1_shirt`（或 `w1_body`）：
    ```text
    COLLARLESS UPPER TORSO ONLY. Keep the collarless upper garment together with any torso-owned upper chest/clavicle skin up to the throat base, preserving the exact original neckline rim and trim. Reconstruct continuous solid surface beneath any removed hair locks or movable chest ornaments/pendants with zero pinholes, and extend lateral torso edges smoothly behind the arm sockets and waist hem. Remove head, hair, neck column above the throat base, arms and lower garment.
    ```
- **配方 D（填入 `part_prompts`，联动 `layer_labels` 与 P3 `fit.json → skirt_flow: false`）：长裤 / 西裤 / 贴身短裤与对应双腿**：
  - `w1_skirt`（承载角色腰胯下装主层）：
    ```text
    LOWER TROUSERS / FITTED SHORTS PELVIS & UPPER LEGS ONLY. Reconstruct the complete waist top, belt/fly area and trouser fabric hidden beneath the upper shirt hem, hands, coat flaps, hair tips or any hanging waist widget with zero cutouts or pinholes. Preserve original crease lines, cel shading and crisp outer contours; keep the gap between left and right trouser legs transparent. Exclude upper shirt, arms, hair, movable hanging widgets and separate lower leg/shoe parts below this segment.
    ```
  - `w1_leg`（当裤装下段或露腿独立标入 `leg` 时）：
    ```text
    BOTH LOWER LEGS / FOOTWEAR ONLY. Extend the upper ends smoothly upward ~80-100px behind the overlying garment hem in matching trouser/stocking/skin material with zero baked hem cast shadow and no top outline stroke; keep the central gap between left and right legs completely transparent. Exclude upper garment, pelvis piece, arms and hair.
    ```

---

## 4. Wave 2 五官 `16:9` 微距提示词与合同分流

- **置顶锁块**：`[CANVAS LOCK / 16:9]` + `(0,0)-(1000,1000)` 归一化锚点提示（严禁画辅助点字）。
- **眼线拆分（按原画外眦结构选择 `C+` 三分或二分）**：
  - 外眦有向下包框回勾折片时保持默认 `eyeliner_hook_split: true`（`UpperLash` 到外眦折点收尖 + `OuterCornerHook` 独立持有折点以下短弧返笔并向上搭接 `2–3` 母版像素 + `LowerLash` 下睑细线）；
  - 外眦为单笔利落收尾、无下包折片时在 `ownership.json` 设 `eyeliner_hook_split: false`，直接走 `UpperLash + LowerLash` 二分，避免多拆出重复眼尾短钩。
- **双参原生眉毛 `[16:9 带刘海原画, 同坐标干净裸额]`**：逐段保留原眉弧度、原画彩色/深浅墨色、笔腹宽度与柔和尖收，清零刘海发丝与底晕，不做程序化重描。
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
