# 梦璃自用 Fork 说明（1292917512/EasyVtuberLive2D）

上游：`yuyuyzl/EasyVtuberLive2D`（fork 自原作者仓库；上游分支保留用于比对与合并）。

## 本 Fork 针对梦璃环境做的改动
1. **新增原生 `aliyun` 生图后端**（`scripts/nb3_runner.py`）：
   - 支持 `--backend aliyun` 或环境变量 `NB3_BACKEND=aliyun`，模型默认 `qwen-image-3.0-pro`（可用 `NB3_MODEL` 覆盖）。
   - 走阿里百炼 DashScope 原生多模态接口 `/api/v1/services/aigc/multimodal-generation/generation`。
   - **关闭智能提示词扩写**（`prompt_extend=False`）与**水印**（`watermark=False`），保护像素锁与透明底提示词不被网关改写。
   - **自动尺寸对齐**：将生成结果 Lanczos 缩回输入参考图 `image0` 的精确宽高，保证下游 `macro_place` 与亚像素配准零比例偏差。
   - **凭据不落仓库**：从环境变量 `ALIYUN_API_KEY` / `DASHSCOPE_API_KEY` 读取，或通过 `ALIYUN_CREDS_FILE` 指向本地 JSON（格式 `{"api_key": "...", "base_url": "..."}`）；默认直连不走系统代理（`ALIYUN_DIRECT=0` 可关闭）。
2. **Windows Git Bash 安全解析 `find_git_bash()`**：
   - 优先使用 `C:\Program Files\Git\bin\bash.exe`，拒绝 WSL `system32\bash.exe`（后者会把 `C:/...` 当 Linux 路径导致 exit 127）。
   - 同步应用于 cohub CLI 调用与 `test_v86.py`。

## win-pc 运行环境（D:\ServicesCenter\easyvtuberl2d）
- 代码目录 `skill/` 的 `origin` 指向本仓库，`upstream` 指向上游原作者仓库。
- 阿里凭据存于仓库外的 `D:\ServicesCenter\easyvtuberl2d\secrets\aliyun_creds.json`（`.gitignore` 已排除 `secrets/`）。
- 用 `run_env.bat`（或 `run_env.ps1`）统一注入 `PATH`（Git Bash 最前）、`THA4_ROOT`、`CUBISM_CORE`、`NB3_BACKEND=aliyun`、`NB3_MODEL`、`ALIYUN_CREDS_FILE`。
