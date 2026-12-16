# v9.0 P1 → P2/P3 下游数据契约、图层所有权矩阵与 Manifest 规范

在 `ownership.json` 确认马尾左右归属，基础 ID 仍是 `ponytail`。人右 R 在画面左。左右大岛分别导出 `ponytail_R → tail_R`、`ponytail_L → tail_L`，两组分别挂双节 `Phys_TailR/L`，参数 `ParamTailRSwing1/2`、`ParamTailLSwing1/2`。单尾或旧合层仍 `ponytail → tail`，两岛时分轴但共用摆动参数。身体可动小部件支持领口蝴蝶结 `ribbon → ribbon`（`Phys_Ribbon` 双节 `ParamRibbonSwing / ParamBowTipL`）与独立悬挂小挂件 `pendant → pendant`（Wave 0 深酒红 `#A00050` 自动识别 + Wave 1 `w1_pendant` 独立拆层，自动取顶扣上沿 10% 像素为支点挂 `UpperBody` 下 `Phys_Pendant / ParamPendantSwing`）。

本文档规定 P1 拆层阶段（`p1_pipeline.py`）交付物与下游 P2（THA4 `mode_07` 变形蒸馏）及 P3（原生 Cubism `.moc3` / `.cmo3` 导出器）之间的严格数据结构契约。

---

## 1. 交付三件套契约

每次 P1 完整交付必须在独立输出目录（如 `job/p1/`）产出以下三件套，并保留执行参数、`nb3_cache/` 缓存、任务索引与审片记录：

1. **`<name>.psd`**：
   - **扁平图层列表**（**严禁嵌套 PSD Layer Group 文件夹**，下游加载器遇 `l.is_group()` 会直接跳过）；
   - `8-bit RGBA`，按下方第 3 节**自底向上**顺序排列；
   - 每个图层按 `alpha > 0` 写入紧凑非零通道 bbox（全透明空层兜底 `[0,0,1,1]`），带 `luni` UTF-16BE Unicode 图层名（格式 `中文名_EnglishName`）与 PSD 原生 `clipping` 标志字节（`0` 或 `1`）；
   - 默认图层显隐（`visible`）**必须等于「睁眼 + 闭嘴」静止基准态**。
2. **`layers_manifest_<name>.json`**：严格匹配 PSD 图层顺序与元数据的 JSON 清单（Schema 见第 5 节）。
3. **`<name>_closed_mouth_composite.png`**：按 Photoshop 剪贴语义合成的默认态（睁眼 + 闭嘴）全尺寸 RGBA PNG，直接作为 THA4 老师模型的基准输入特征图。

---

## 2. 左右命名方向约定（R / L）

- **全链路统一使用「角色自身解剖学左右」**：
  - `R`（`右*`）= **角色自身的右侧** = 正面立绘**画面左侧**（$x < x_{\text{mid}}$）；
  - `L`（`左*`）= **角色自身的左侧** = 正面立绘**画面右侧**（$x > x_{\text{mid}}$）。
- 切分双侧部件（眉、眼、侧发、耳、腮红）后必须断言 `R` 的质心 $x$ 严格小于 `L` 的质心 $x$，严禁按观者左右命名。

---

## 3. 自底向上图层顺序与所有权矩阵

> **角色条件分支**：
> - **兽耳角色**（猫耳/狐耳等在头顶运动，且人耳不独立暴露做视差）：拆独立 `右/左猫耳_CatEarR/L`（`group = ear_R / ear_L`），人耳可归入 `脸_Face`；
> - **普通人类角色**（如 Haru）：必须把左右人耳从脸壳独立拆出为 `右耳_EarR`、`左耳_EarL`（`group = ear_R / ear_L`，置于 `脸_Face` 下方或对应遮挡层序），并在被脸颊遮挡的耳根处向内补画完整。

| 层序(底→顶) | 标准层名示例 | `role` | `group` (对齐 P2) | 默认可见 | `clip_to` | 必须包含 | 严禁包含 |
|---|---|---|---|---|---|---|---|
| 00 | `后发_BackHair` | `back_hair` | `back_hair` | `true` | `null` | 整块完整重画的后脑勺内层发体（含脸颈后遮挡区）与两侧自然露出发丝 | 脸颊/下颌/耳廓暗色描边、底部沿下巴切的 V 形平口、前发/侧发复制品 |
| 01–02 | `右/左猫耳_CatEarR/L`（或 `右/左耳_EarR/L`） | `ear_R` / `ear_L` | `ear_R` / `ear_L` | `true` | `null` | 完整单侧耳及向下/向内补长的耳根 | 头发残片、散落全画布的低 Alpha 幽灵点 |
| 03 | `马尾_Ponytail`（可选） | `ponytail` | `tail` | `true` | `null` | 完整马尾发束及补全至头后的根部/发绳 | 头部轮廓残线、孤立杂点 |
| 04 | `衬衫身体_Body`（或 `衬衫_Shirt`） | `body` / `shirt` | `body` / `shirt` | `true` | `null` | 后衣领与躯干基底（被脖子挡住的后领口及 V 领内衬须补全闭合） | 脖子皮肤残影、散落画布杂点 |
| 05 | `脖子_Neck` | `neck` | `neck` | `true` | `null` | 自然向下伸入前衣领实心安全区内、向上伸入下颌后方的**完整连续颈柱** + 原画颈部固有投影 | 下巴描边黑线残迹、横向拼接接缝线、越出前衣领安全区外侧的皮肤角 |
| 05b | `前衣领_Collar`（推荐开领/V领角色） | `collar` | `body` / `shirt` | `true` | `null` | 叠在 `脖子_Neck` 上方的前侧衣领及原画领口线稿（组成 `Ornament OVER Collar OVER Neck OVER Body/Shirt` 四件套三明治层级，由前衣领自身线稿决定领口可见边界，免除领口硬抠狗牙） | 混入脖子肤色或孤立残片 |
| 05c | `领结_Ribbon` / `胸前挂饰_Ornament`（可选领口蝴蝶结/飘带） | `ribbon` / `ornament` | `ribbon` / `ornament` | `true` | `null` | 独立领口蝴蝶结/丝带，保留环间真实透明气隙（下方 `Body/Shirt` 对应区域必须实心补全衣料无针孔） | 粘连衣身底布、散落杂点 |
| 05d | `独立挂件_Pendant`（可选胸前/衣襟/腰间可动小部件） | `pendant` | `pendant` | `true` | `null` | 独立悬挂于胸前、外衣翻领或腰间的怀表/星盘吊坠/胸牌/流苏挂件（含顶部挂扣与细链，链环镂空保持真透明；下方 `Shirt/CoatFlap/Skirt` 补齐连续无洞底布） | 混入领口蝴蝶结、粘连下层底布或投影 |
| 06 | `脸_Face` | `face_base` | `face` | `true` | `null` | 下巴轮廓线自身（含其抗锯齿软边）及以上的完整裸脸与完整额头（嘴区为干净皮肤） | 脖子阴影肉块、侧发/刘海冷蓝黑残边、眉毛、眼部、腮红 |
| 07–08 | `右/左腮红_BlushR/L` | `cheek_blush` | `face` | `true` | `null` | 单一纯腮红色 RGB + 全局光滑拟合的低频 Alpha 场 | 五官/眼线/虹膜抗锯齿色块、硬切台阶边、跨中线溢出 |
| 09, 11 | `右/左眼白遮罩_EyeWhiteR/L` | `eye_white_R/L` | `eye_R/L` | `true` | `null` | 干净眼白（底缘精确收于下眼线中心拟合曲线） | 睫毛黑块破洞、锯齿二值硬边 |
| 10, 12 | `右/左完整椭圆虹膜_NB3_IrisFull_NB3R/L` | `iris_R/L` | `eye_R/L` | `true` | `右/左眼白遮罩_EyeWhiteR/L` | 去掉眼皮后补全顶弧/底弧的**完整饱满椭圆虹膜**（含瞳孔高光） | 被上眼皮切平的平顶、眼皮黑线残留 |
| 13–14 | `右/左下眼睑肤色遮罩_LowerEyelidMaskR/L` | `lower_eyelid_skin_R/L` | `eye_R/L` | `true` | `null` | 仅限「眼白 $\cup$ 下眼线」外扩 `2px` 窄条（脸+腮红合成色） | 铺满大半张脸颊、遮挡腮红的冗余大肤色块 |
| 15–16 | `右/左下眼线_EyelashLowerR/L` | `eye_lower_lash_R/L` | `eye_R/L` | `true` | `null` | 下眼线笔触，被上眼线压住的外眼角末端须补成自然尖收 | 与上睫毛重复拆分的眼尾双线、飘到嘴部的杂点 |
| 16b | `右/左外眼角折片_OuterCornerHookR/L`（v9.3 `C+` 三分法推荐） | `outer_corner_hook_R/L` | `eye_R/L` | `true` | `null` | 外眦折点以下转向鼻侧回卷的独立短弧返笔，根部向上深入 `EyelashUpper` 下缘 `2–3px` 搭接 | 粘连大段上睫毛或下睑长线 |
| 17–18 | `右/左上眼线睫毛_EyelashUpperR/L` | `eye_upper_lash_R/L` | `eye_R/L` | `true` | `null` | 连续完整的上眼线与上睫毛（`C+` 模式下收止于外眦折点，折点以下侧框回钩交由 `OuterCornerHook`） | 飘到眉毛高度的孤立杂点 |
| 19–20 | `右/左眼上阴影_EyeTopShadowR/L` | `eye_open_shading_R/L` | `eye_R/L` | `true` | `null` | 睁眼时紧贴上睫毛上缘的局部阴影（闭眼/笑眼时隐藏） | 混入额头刘海大投影的像素 |
| 21–22 | `右/左闭眼线_EyeClosedR/L` | `eye_closed_R/L` | `eye_R/L` | `false` | `null` | 位于眼眶中下部的 `‿` 形自然下垂闭眼线 | 浅灰背景白雾残影、画成高位 `∩` 形笑眼 |
| 23–24 | `右/左笑眼弧线_EyeSmileR/L` | `eye_smile_R/L` | `eye_R/L` | `false` | `null` | 弯弯的 `∩` / `^` 形开心笑眼弧线 | 浅灰背景残影 |
| 25 | `嘴_闭合_MouthClosed` | `mouth_closed` | `face` | `true` | `null` | 对齐歪头角 $\gamma$ 的同画风连续闭嘴线 | 倾角跑偏、颜色过黑过粗、背景肤色残边 |
| 26–27 | `嘴_闭合备选_*_MouthClosedAlt*`（可选） | `mouth_closed_alt` | `face` | `false` | `null` | 备选闭嘴线（平口/猫嘴，P3 导出默认跳过不占贴图） | — |
| 28 | `嘴型遮罩_MouthMask` | `mouth_mask` | `face` | `false` | `null` | 张嘴开口软遮罩（上沿绝不越过上唇中心线；**按第 4 节 PS 双重剪贴公式编码 Alpha**） | 越过上唇导致半闭嘴漏粉边 |
| 29 | `口腔内部_MouthInner` | `mouth_inner` | `face` | `false` | `嘴型遮罩_MouthMask` | 比张口四周外扩 `~15px` 的原画两色柔和粉彩口腔 + $\gamma$ 轴对称圆拱舌头色块 | **原画无牙时脑补的亮白牙齿、暗红写实血盆腔壁**、唇线黑渣 |
| 30 | `下唇线_MouthLower` | `mouth_lower_lip` | `face` | `false` | `null` | 张嘴下唇线（嘴角被压处补齐收尖） | 粉色口腔底残留 |
| 31 | `上唇线_MouthUpper` | `mouth_upper_lip` | `face` | `false` | `null` | 张嘴上唇线 | 粉色口腔底残留 |
| 32–33 | `右/左眉毛_EyebrowR/L` | `brow_R` / `brow_L` | `brow_R` / `brow_L` | `true` | `null` | 严格单连通域的纯眉毛笔触 | 浅蓝/异色刘海发底光晕 |
| 34 | `刘海投影_HairShadow` | `hair_shadow` | `front_hair` | `true` | `null` | 光滑低频刘海额头投影 | 睁眼睫毛灰影（闭眼会变鬼影）、五官线条形状 |
| 35–36 | `右/左侧发_SideHairR/L` | `side_hair_R/L` | `side_hair_R/L` | `true` | `null` | 单侧独立侧发束 + 带完整深色描边的圆润闭合隐藏发根 | 侵入中央额头的第二份假刘海、沿前刘海外沿留下的 `1px` 悬空锯齿残线 |
| 37 | `前刘海_FrontBangs` | `front_hair` | `front_hair` | `true` | `null` | 前刘海纯发束（原画叠眉区已重画为纯刘海材质） | **烘焙死在贴图上的半透明原画眉毛**、与侧发重复的大面积外侧鬓角及硬切黑弧缝 |

---

## 4. Photoshop vs Live2D Cubism 剪贴蒙版 Alpha 换算规范（必读）

Photoshop 剪贴蒙版（`clipping = True`）与 Live2D Cubism 硬件遮罩（`masks`）存在一个关键渲染差异：
- **在 Photoshop 中**：剪贴基底层（Base）自身**也会被绘制到画布上**，然后被剪贴层（Clipped）以其自身 Alpha 乘上基底层 Alpha 后再叠在上面。
- **在 Live2D Cubism 中**：取决于基底层 ArtMesh 的 `opacity` 设为 `1.0` 还是 `0.0`：

### 情况 A：基底层自身可见（`opacity = 1.0`，例如 `虹膜 Iris` 剪贴到 `眼白 EyeWhite`）
- 基底层（眼白）本来就要画出来，被剪贴层（虹膜）叠在眼白内部。
- **编码方式**：PSD 中 `EyeWhite` 与 `Iris` 直接存储各自的真实物理形状 Alpha，**无需任何非线性换算**。

### 情况 B：基底层在 Cubism 中是 `opacity = 0.0` 的纯裁剪蒙版（例如 `口腔内部 MouthInner` 剪贴到 `嘴型遮罩 MouthMask`）
- 在 Cubism 运行时，`MouthMask` 设为 `opacity = 0`（只提供裁剪形状 $a_{\text{shape}} \in [0, 1]$，自身不绘制），画面只绘制一次 `MouthInner`（在该处不透明 $\alpha_{\text{inner}} = 1$），最终有效口腔不透明度为 $a_{\text{shape}}$。
- 但在 PSD / `composite_ps()` 中，`MouthMask`（`visible=True` 时）会先以颜色 $C_{\text{inner}}$ 和自身 Alpha $b$ 画一次，紧接着不透明的 `MouthInner`（颜色同为 $C_{\text{inner}}$）又以有效 Alpha $1 \cdot b = b$ 再画一次！两次叠加后的总不透明度为：
  $$a_{\text{total}} = b + b(1 - b) = 1 - (1 - b)^2$$
- **双向精确换算公式**：
  1. **P1 写入 PSD 时编码**：设真实开口形状软遮罩为 $a_{\text{shape}} \in [0, 1]$，PSD 中 `MouthMask` 的 Alpha 通道必须写入：
     $$b = 1 - \sqrt{\operatorname{clip}(1 - a_{\text{shape}},\, 0,\, 1)}$$
     且 `MouthMask` 的 RGB 填入与 `MouthInner` 一致的口腔颜色（全不透明处可填平涂口腔粉），使 PS 打开张嘴态与原画嘴逐像素一致。
  2. **P3 导出 Cubism 纯遮罩贴图时解码**：按 $a_{\text{shape}} = 1 - (1 - b)^2$ 精确还原纯形状 Alpha。

---

## 5. `layers_manifest.json` 标准 Schema

```json
{
  "psd": "avatar.psd",
  "canvas": [1024, 1024],
  "head_tilt_deg": -6.55,
  "clipping_semantics": "photoshop_base_drawn_mouthmask_sqrt_encoded",
  "layers": [
    {
      "name": "后发_BackHair",
      "role": "back_hair",
      "group": "back_hair",
      "visible_default": true,
      "clip_to": null,
      "source": "去掉全部前景层后 NB3 1:1 2K 整块重画 + 单主连通域清理",
      "bbox_xyxy": [140, 152, 870, 965]
    }
  ],
  "states": {
    "default_eye_open_mouth_closed": { "visible_overrides": {} },
    "eye_closed": { "visible_overrides": { "...睁眼层...": false, "右闭眼线_EyeClosedR": true, "左闭眼线_EyeClosedL": true } },
    "eye_smile": { "visible_overrides": { "...睁眼层...": false, "右笑眼弧线_EyeSmileR": true, "左笑眼弧线_EyeSmileL": true } },
    "mouth_open": { "visible_overrides": { "嘴_闭合_MouthClosed": false, "嘴型遮罩_MouthMask": true, "口腔内部_MouthInner": true, "下唇线_MouthLower": true, "上唇线_MouthUpper": true } }
  }
}
```

**字段硬校验**：
- 头部 `group` 枚举：`back_hair`, `tail`, `tail_R`, `tail_L`, `ear_R`, `ear_L`, `body`, `neck`, `face`, `eye_R`, `eye_L`, `brow_R`, `brow_L`, `side_hair_R`, `side_hair_L`, `front_hair`。全身追加组以 `psd_packager.FULLBODY_EXTRA_GROUPS` 为准。
- `role` 必须对齐下游 P3 的角色分类（尤其是 `SOFT_ROLES = {"cheek_blush", "hair_shadow", "eye_open_shading_R", "eye_open_shading_L", "lower_eyelid_skin_R", "lower_eyelid_skin_L", "eye_white_R", "eye_white_L", "mouth_mask"}`）。
- `bbox_xyxy` 格式为 `[x_min, y_min, x_max_exclusive, y_max_exclusive]`，必须与 PSD 内实际 `alpha > 0` 像素紧致框完全一致。
