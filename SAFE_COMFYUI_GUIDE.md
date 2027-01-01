# Safe-ComfyUI 反平台审查加固说明与使用指南

- **加固模块版本**：`safe_comfyui v0.7.0`
- **基线版本**：ComfyUI `0.50.0`（commit `efec4b05cdedf766eaa4cb76135dc22fc35a6a48`）
- **内置默认对称密码**：`114514`（明文内建于程序，用于反制自动化巡查与反哈希；产物/日志/权重按不同密钥域派生，开箱即用、跨重启无缝读取）
- **加密格式版本**：
  - `SCFS v1.0.0`：输入/输出产物与用户工作流密文格式（ChaCha20-Poly1305 AEAD）
  - `SCLG v1.0.0`：分帧加密日志落盘格式（ChaCha20-Poly1305 AEAD）
  - `SENC v1.0.0`：模型权重反哈希对称加密容器格式（随机盐 + `scrypt` + 包裹 DEK + 乱序逐张量 ChaCha20-Poly1305）
- **相关文档**：
  - 前置可行性探测报告：`docs/feasibility-report.md`
  - 架构设计文档：`docs/design.md`

---

## 1. 安装与环境准备

`cryptography` 已直接写入 `ComfyUI/requirements.txt`，安装步骤与官方 ComfyUI **完全一致**：

1. 创建并激活 Python 3.12 虚拟环境：
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux:
   source .venv/bin/activate
   ```
2. 按硬件环境安装官方 PyTorch（GPU CUDA 版或 CPU 版）。
3. 安装 ComfyUI 与内置插件依赖（显式使用 PyPI 官方源）：
   ```bash
   pip install -i https://pypi.org/simple -r ComfyUI/requirements.txt
   # 按服务器 CUDA 版本安装 llama-cpp-python（cu130 / cu128 / cu131）：
   pip install -i https://pypi.org/simple -r ComfyUI/custom_nodes/ComfyUI-llama-cpp/requirements_cu130.txt
   ```
4. 验证版本号：
   ```bash
   python ComfyUI/main.py --safe-version
   # 输出: Safe-ComfyUI 0.7.0 (ComfyUI 0.50.0)
   ```

---

## 2. 核心加固特性（v0.2.0）

1. **完全不影响日常使用（工作流、产物与元数据全部保留）**：
   - `user/`（工作流 JSON、设置）、`output/`（图片/视频/音频/3D/文本产物）、`input/`（上传图片）均自动以 `SCFS` 密文落盘。
   - 采用确定性内建密码（默认 `114514`）派生密钥，**重启 ComfyUI 后此前保存的工作流与产物均可透明读取**。
   - 由于磁盘文件已加密，默认**保留产物中的 ComfyUI prompt/workflow 元数据**，通过 HTTPS 界面下载或解密脚本还原后的图片可直接拖回 ComfyUI 恢复工作流（如需剥离元数据可传 `--safe-strip-metadata` 或 `--disable-metadata`）。
2. **标准输出脱敏 + 加密日志落盘**：
   - 终端 `stdout`/`stderr` 与 `/internal/logs` 实时脱敏 prompt（替换为 `[REDACTED]`）。
   - 磁盘 `comfyui_detail.log` 保留完整日志，但以 `SCLG` 分帧 AEAD 密文落盘，硬盘上无任何明文，事后可用脚本一键解密查看。
3. **模型权重反哈希加密（默认密码 `114514`）**：
   - 权重经 `.senc` 加密后文件哈希彻底变化且无法被 `safetensors`/`torch.load` 直接解析。
   - 启动 ComfyUI **无需传任何密钥参数**即可自动使用默认密码 `114514` 内存解密加载 `.senc` 权重（也支持通过 `--safe-weight-key-file` 覆盖）。
4. **强制 HTTPS 访问**：
   - 强制 `TLSv1.2+` 与 HSTS，彻底禁用明文 HTTP / `ws://`；无证书时自动生成含 SAN 的自签名证书，传入自有证书异常时 fail-closed 拒启。

---

## 3. 新增与修改的代码清单

### 新增模块与脚本
- `ComfyUI/safe_comfyui/__init__.py`：`v0.2.0` 配置管理、默认密码 `114514` 与 HKDF 分域密钥派生
- `ComfyUI/safe_comfyui/encrypted_store.py`：`SCFS v1.0.0` 持久化密文存储、纯内存模式与单文件加解密 API
- `ComfyUI/safe_comfyui/encrypted_log.py`：`SCLG v1.0.0` 分帧加密日志处理器与解密 API
- `ComfyUI/safe_comfyui/redactor.py`：提示词提取登记、流式日志与异常/接口脱敏器
- `ComfyUI/safe_comfyui/senc_weights.py`：`SENC v1.0.0` 权重加解密引擎与 CLI（`encrypt` / `decrypt` / `verify` / `rewrap` / `keygen`）
- `ComfyUI/safe_comfyui/tls_manager.py`：强制 TLS/HTTPS 凭据管理与 HSTS 中间件
- `ComfyUI/safe_comfyui/repo_providers.py`：多平台（HuggingFace / ModelScope / GitHub / 通用 Git）与 Civitai（`civitai.com` / `civitai.red`）仓库解析、双模式筛选与上传适配器
- `ComfyUI/safe_comfyui/model_hub.py`：本地模型扫描、主远程仓库三态合并（同步/仅远端/仅本地）与双层并行下载/上传管理器
- `ComfyUI/safe_comfyui/model_hub_routes.py`：模型仓库 HTTP API 路由
- `ComfyUI/safe_comfyui/web/model_hub.js` & `model_hub.css`：ComfyUI 侧边栏「模型仓库」前端选项卡扩展
- `ComfyUI/custom_nodes/ComfyUI-GGUF/`：内置安全加固版 `ComfyUI-GGUF` 插件（支持明文 `.gguf`、`SENC` 加密 `.senc` 及 `SCFS` 加密 `.gguf` 纯内存解密加载）
- `ComfyUI/custom_nodes/ComfyUI-Easy-Use/`：内置 `ComfyUI-Easy-Use` 工作流效率套件
- `ComfyUI/custom_nodes/ComfyUI-VideoHelperSuite/`：内置 `ComfyUI-VideoHelperSuite` 视频/音频/图像序列处理插件
- `ComfyUI/custom_nodes/ComfyUI-llama-cpp/`：内置 `ComfyUI-llama-cpp`（`lihaoyun6`）本地 GGUF LLM/VLM 多模态推理插件（模型目录 `ComfyUI/models/LLM`）
- `ComfyUI/custom_nodes/ComfyUI-DD-Translation/`：内置 `ComfyUI-DD-Translation` 简体中文界面与第三方节点翻译插件
- `ComfyUI/custom_nodes/ComfyUI-qwenmultiangle/`：内置 Qwen-Image 3D 交互式变角度/多角度相机控制插件（含中文翻译与示例工作流）
- `workflows/qwen-image-2.1/` & `workflows/qwen-image-2511/`：Qwen-Image 2.1 与 Qwen-Image-Edit 2511 官方示例工作流与模型说明
- `scripts/safe_crypto.py`：一键与目录通配符批量加解密工具（支持权重/产物/工作流/日志）
- `safe_crypto.bat`：Windows 快捷入口（双击可进入中文交互式一键菜单，也支持直接传命令行参数）

### 修改的 ComfyUI 核心源码
- **启动与配置**：`main.py`、`comfy/cli_args.py`、`requirements.txt`
- **日志与脱敏**：`app/logger.py`、`execution.py`、`comfy_execution/jobs.py`、`comfy_api_nodes/util/request_logger.py`
- **HTTPS 与路由**：`server.py`、`api_server/routes/internal/internal_routes.py`
- **产物与元数据节点**：`nodes.py`、`comfy_extras/nodes_images.py`、`comfy_extras/nodes_video.py`、`comfy_extras/nodes_audio.py`、`comfy_extras/nodes_save_3d.py`、`comfy_extras/nodes_text.py`、`comfy_extras/nodes_chat.py`、`comfy_extras/nodes_cond.py`、`comfy_extras/nodes_dataset.py`、`comfy_extras/nodes_lora_extract.py`、`comfy_extras/nodes_model_merging.py`、`comfy_extras/nodes_train.py`、`comfy_api/latest/_ui.py`、`comfy_api/latest/_input_impl/video_types.py`、`app/chat.py`
- **用户数据/数据库/资产**：`app/user_manager.py`、`app/app_settings.py`、`app/database/db.py`、`app/model_state.py`、`comfy/model_state.py`、`comfy/anonymous_file.py`、`app/deploy_to_cloud.py`、`app/asset_export.py`、`app/assets/*`
- **权重加载**：`folder_paths.py`、`comfy/utils.py`

---

## 4. 启动参数与用法

### 4.1 常用启动命令

```bash
# 默认启动（加密落盘 + 保留元数据 + 加密日志 + 默认权重密码 114514 + 自动 HTTPS）
python ComfyUI/main.py --listen 0.0.0.0 --port 8188

# 使用自有 TLS 证书启动
python ComfyUI/main.py --listen 0.0.0.0 --port 8188 \
  --tls-certfile /path/to/fullchain.pem \
  --tls-keyfile /path/to/privkey.pem

# 纯内存模式（连同 output/user 也不写硬盘，重启后清空）
python ComfyUI/main.py --safe-io-mode memory --listen 0.0.0.0 --port 8188
```

### 4.2 新增 CLI 参数一览

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--enable-safe-mode` / `--disable-safe-mode` | 默认开启 | 开启或关闭安全加固模式 |
| `--safe-io-mode {encrypted,memory}` | `encrypted` | `encrypted`：密文落盘（跨重启可读）；`memory`：纯内存 |
| `--safe-memory-temp` / `--no-safe-memory-temp` | `--safe-memory-temp` | 临时文件与预览图仅存内存 |
| `--safe-strip-metadata` | 关闭 | 如需剥离产物元数据，可显式开启此项（或用 `--disable-metadata`） |
| `--safe-store-key <密码>` | `114514` | 自定义 `SCFS` 产物与 `SCLG` 日志加密密码 |
| `--safe-weight-key-file <路径>` | 默认用 `114514` | 自定义 `.senc` 权重解密密码文件 |
| `--safe-tls-dir <路径>` | `user/__tls` | 自动生成自签名 TLS 证书的目录 |
| `--safe-hf-token <TOKEN>` | 回退 `HF_TOKEN` | HuggingFace Access Token（仅存内存并自动脱敏） |
| `--safe-hf-endpoint <URL>` | 回退 `HF_ENDPOINT` | 自定义 HuggingFace 镜像/Endpoint（如 `https://hf-mirror.com`） |
| `--safe-ms-token <TOKEN>` | 回退 `MODELSCOPE_API_TOKEN` | ModelScope Access Token |
| `--safe-github-token <TOKEN>` | 回退 `GITHUB_TOKEN` | GitHub Personal Access Token |
| `--safe-git-token <TOKEN>` | — | 通用 Git 平台 Access Token |
| `--safe-civitai-token <TOKEN>` | 回退 `CIVITAI_API_KEY` | Civitai API Token（支持 `civitai.com` 与 `civitai.red`） |
| `--safe-primary-repo <仓库>` | — | 主远程仓库地址（前端只读，用于 `scy_models/` 三态同步与一键下载/上传） |
| `--safe-primary-repo-provider` | `auto` | 主远程仓库平台（`auto`/`huggingface`/`modelscope`/`github`/`git`） |
| `--safe-primary-repo-revision` | 默认分支 | 主远程仓库分支/Revision |
| `--safe-download-concurrency <N>` | `3` | 多文件并发下载上限 |
| `--safe-download-chunks <N>` | `6` | 单文件 Range 分片并行下载路数 |
| `--safe-version` | — | 打印 `Safe-ComfyUI 0.7.0` 后退出 |

---

## 5. 一键加解密与目录通配符批量脚本用法

在仓库根目录 `D:\safe-comfyui` 下，既可以直接双击/运行 `safe_crypto.bat` 进入交互式一键菜单，也可以在命令行中传入参数（Linux/Windows 通用 `python scripts/safe_crypto.py ...`）：

### 5.1 单文件一键加解密（默认密码 `114514`）
```powershell
# 加密单个权重（自动识别为 SENC，输出 model.senc）
.\safe_crypto.bat encrypt D:\safe-comfyui\ComfyUI\models\checkpoints\model.safetensors

# 解密单个权重（自动还原为 model.safetensors）
.\safe_crypto.bat decrypt D:\safe-comfyui\ComfyUI\models\checkpoints\model.senc

# 一键解密 ComfyUI 加密日志查看明文
.\safe_crypto.bat decrypt D:\safe-comfyui\ComfyUI\comfyui_detail.log -o D:\comfyui_detail.plain.log

# 一键解密单张加密产物图片
.\safe_crypto.bat decrypt D:\safe-comfyui\ComfyUI\output\ComfyUI_00001_.png -o D:\preview.png
```

### 5.2 目录 + 通配符批量加解密
```powershell
# 递归加密 models 目录下所有 .safetensors 权重（加密后保留原文件；加 --delete-source 可自动删原文件）
.\safe_crypto.bat encrypt D:\safe-comfyui\ComfyUI\models -p "*.safetensors" -r

# 支持多个通配符条件（例如同时匹配 .safetensors 和 .pt）
.\safe_crypto.bat encrypt D:\safe-comfyui\ComfyUI\models -p "*.safetensors" -p "*.pt" -r

# 批量解密 output 目录中所有 ComfyUI_*.png 到新目录（保持子目录结构）
.\safe_crypto.bat decrypt D:\safe-comfyui\ComfyUI\output -p "ComfyUI_*.png" -r -o D:\decrypted_output

# 批量解密所有 .senc 权重回 .safetensors
.\safe_crypto.bat decrypt D:\safe-comfyui\ComfyUI\models -p "*.senc" -r -o D:\decrypted_models

# 仅预览将处理哪些文件（不实际写入磁盘）
.\safe_crypto.bat encrypt D:\safe-comfyui\ComfyUI\models -p "*.safetensors" -r --dry-run
```

> **幂等保护**：重复对已加密文件执行 `encrypt` 会自动跳过；对普通明文文件执行 `decrypt` 也会自动跳过，不会破坏文件。

---

## 6. 运行自动化自检测试

```powershell
D:\safe-comfyui\.venv\Scripts\python.exe -m pytest D:\safe-comfyui\ComfyUI\tests-unit\safe_comfyui_test -v
```
