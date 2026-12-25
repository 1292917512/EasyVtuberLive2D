# 梦璃自用 Fork 说明（1292917512/EasyVtuberLive2D）

上游：`yuyuyzl/EasyVtuberLive2D`（`upstream` remote；`origin` 为本仓库）。
原则：**严格遵循官方标准工作流（P-1→P0→P1→P1.5→P2→P3）与官方脚本，不擅自改流程、不自造抠图/建模旁路。**

## 本 Fork 的代码改动（仅两处）
1. `scripts/nb3_runner.py` 新增可选后端 `aliyun`（默认模型 `qwen-image-3.0-pro`）：
   - 走 DashScope 原生接口 `/api/v1/services/aigc/multimodal-generation/generation`；
   - 关闭提示词扩写 `prompt_extend=False` 与水印 `watermark=False`；
   - 输出图缩回输入参考图精确宽高；
   - 凭据从 `ALIYUN_API_KEY` 或 `ALIYUN_CREDS_FILE`（仓库外 JSON）读取，不入库；`.gitignore` 已忽略 `secrets/`、`aliyun_creds.json`、`jobs/`、`job/`。
   - 实测参数边界（2026-12-25）：i2i 面积须在 `[262144, 6553600]` 像素之间（即最大 2560×2560）；并发请求易触发超时/400，串行稳定。
2. Windows Git Bash 解析 `find_git_bash()`：优先 `C:\Program Files\Git\bin\bash.exe`，拒绝 WSL `system32\bash.exe`（后者会导致 `cli_argv` 路径 exit 127）。

## 部署与目录（win-pc）
- 根目录：`D:\ServicesCenter\easyvtuberl2d\`
  - `venv/`：uv 托管 Python 3.12.14 独立环境（**不碰系统 Python `Python312`**；已用 7 项指纹验证系统 Python 0 改动）。
  - `skill/`：本仓库 `main` 分支克隆（`origin` = `https://github.com/1292917512/EasyVtuberLive2D.git`）。
  - `vendor/talking-head-anime-4-demo/`：THA4 源码 + `data/tha4/` 5 个官方权重（SHA-256 已核对 MATCH）。
  - `vendor/cubism/live2dcubismcore.min.js`：Live2D 官方 Cubism Core 6.0.1（官方终验 `consistency=1` 已 PASS）。
  - `models/rembg/`：模型缓存目录；`secrets/aliyun_creds.json`：本地阿里凭据（仅本机 ACL 可读）。
  - `assets/`：主人原立绘与三视图原始参考图；`jobs/`：建模工程目录。
  - `run_env.bat` / `run_env.ps1`：设置 Git Bash 前置 PATH、venv Python、`THA4_ROOT`、`CUBISM_CORE` 等环境变量（进程级生效，不改系统 PATH）。
- 运行环境注意：官方长任务/生图批跑在远端执行需前台运行或 WMI 启动（OpenSSH 会话关闭会杀掉 `Start-Process` 派生的子进程）。
