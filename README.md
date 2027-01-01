# Safe-ComfyUI

**Safe-ComfyUI**（当前版本：`v0.7.0`）是基于官方 [ComfyUI](https://github.com/comfyanonymous/ComfyUI)（`0.50.0`）的个人隐私与存储安全加固版本，面向不可信云主机环境下的个人部署场景，提供产物密文持久化、全类型产物元数据注入、加密日志落盘、控制台脱敏、权重反哈希对称加密（支持 safetensors/torch/GGUF）、内置加固版 `ComfyUI-GGUF` 插件、强制 HTTPS 访问，以及侧边栏多平台/Civitai 并行权重拉取与主远程仓库双向同步，同时保留完整的工作流保存与日常使用体验。

---

## 免责条款（Disclaimer）

> **请在使用、部署或分发本项目前仔细阅读以下条款：**
>
> 1. **仅限合法合规用途**：本项目仅用于**个人隐私保护、数据防泄漏与信息安全技术研究**。严禁将本项目用于任何违反中华人民共和国法律法规、服务器所在国家/地区法律法规、或任何适用的国际法律的活动（包括但不限于生成、存储、传播违法违规、侵权、色情暴力、欺诈或危害公共安全的内容）。
> 2. **用户自负全部责任**：使用本项目所产生的一切行为、生成内容、部署配置及法律后果均由**使用者本人独立承担**。项目作者及贡献者不对使用者的任何直接或间接行为承担任何法律责任或连带责任。
> 3. **平台服务条款合规**：使用者在第三方云平台或托管环境部署本项目前，应自行了解并遵守对应平台的服务协议（ToS）与可接受使用政策（AUP）；因违反第三方平台条款导致的账号封禁、数据损失或纠纷由使用者自行承担。
> 4. **安全边界与无担保声明**：本项目按“现状（AS IS）”提供，不作任何明示或暗示的担保（包括但不限于适销性、特定用途适用性或绝对安全性）。本项目的加密与脱敏机制主要面向防自动化静态扫描与基础隐私保护，**无法防御操作系统级内存转储、内核级监控、Swap/休眠文件落盘或未加固第三方自定义节点的明文写入**。
> 5. **上游许可**：本项目基于 ComfyUI 开发，核心代码遵循原项目对应的开源协议；因使用或修改本项目导致的任何数据损坏、业务中断或财产损失，作者及贡献者概不负责。
>
> **下载、安装、运行或修改本项目即视为您已充分阅读、理解并同意接受本免责条款的全部内容。**

---

## 核心特性（v0.7.0）

- **内置插件全量安全加固（v0.7.0 新增）**：
  - **`ComfyUI-VideoHelperSuite` 加固**：所有视频/动图/首帧 PNG 产物经 `SCFS` 加密落盘（内存模式零落盘），支持 `--safe-strip-metadata` 元数据剥离，临时 `metadata.txt` 与编码中间产物优先走 `/dev/shm` 并在完成后立即销毁；输入读取及 `/vhs/viewvideo`、`/vhs/viewaudio`、`/vhs/queryvideo` 预览路由透明解密，且强制路径收敛防目录穿越。
  - **`ComfyUI-Easy-Use` 加固**：`saveText` / `saveImageLazy` / `removeLocalImage` / 缩略图保存路由全面接入 `SCFS` 与元数据剥离；`portraitMaster`、`wildcards`、`translate` 提示词接入 `redactor` 脱敏防终端泄漏；`RMBG-1.4` / `Fooocus InpaintHead` 改为 `comfy.utils.load_torch_file(..., safe_load=True)` 安全加载。
  - **`ComfyUI-llama-cpp` 加固**：支持 `.senc` / `SCFS` 加密 `.gguf` LLM 与 `mmproj` 权重透明解密加载（Linux 优先 `/dev/shm` 内存盘，卸载与退出时自动清除）、修复 `gguf_layers.py` 边界与解析缺陷、强制 `models/LLM` 目录防穿越校验，并接入提示词脱敏。
  - **`ComfyUI-qwenmultiangle` & `ComfyUI-DD-Translation`**：已审计确认零额外风险（3D 预览图复用已加固的 V3 `ImageSaveHelper`，翻译插件无运行时落盘）。
- **内置常用插件与 Qwen-Image 2.1 / 2511 框架及官方工作流（v0.6.0）**：
  - 集成 `ComfyUI-Easy-Use`、`ComfyUI-VideoHelperSuite`、`ComfyUI-llama-cpp`（`lihaoyun6/ComfyUI-llama-cpp`，支持 `ComfyUI/models/LLM` 本地 GGUF LLM/VLM 推理与提示词扩写；侧边栏模型仓库已加入 `LLM` 分类）、`ComfyUI-qwenmultiangle`（Qwen-Image 3D 多角度相机控制插件）以及 `ComfyUI-DD-Translation` 中文翻译插件（并已补全 `ComfyUI-llama-cpp` 与 `ComfyUI-qwenmultiangle` 的 `locales/zh` 简体中文翻译）。
  - 验证并归档 ComfyUI `0.50.0` 原生 **Qwen-Image 2.1** 与 **Qwen-Image-Edit 2511** 框架及全部官方示例工作流至 [`workflows/`](workflows/README.md)（亦可在 ComfyUI 侧边栏模板库直接打开）。
- **内置安全加固版 `ComfyUI-GGUF` 插件（v0.5.0）**：
  - 集成 `ComfyUI/custom_nodes/ComfyUI-GGUF`（`UnetLoaderGGUF`、`UnetLoaderGGUFAdvanced`、`CLIPLoaderGGUF`、`Dual/Triple/QuadrupleCLIPLoaderGGUF`），`gguf` 与 `protobuf` 已写入 `ComfyUI/requirements.txt`。
  - 扩展 `SENC v1.0.0` 支持对 `.gguf` 权重进行流式乱序分块 ChaCha20-Poly1305 反哈希加密（`safe_crypto.py` 及侧边栏「加密上传 `.senc`」均自动适配）；`ComfyUI-GGUF` 加载器支持原生 `.gguf`、`SENC` 加密 `.senc` 与 `SCFS` 密文 `.gguf` 纯内存透明解密加载，硬盘不落明文。
- **全产物元数据完整写入（v0.5.0 补全）**：
  - 因磁盘产物已由 `SCFS` 加密，所有产物节点（含 V1 `SaveImage` / `SaveLatent` 及 V3 `ImageSaveHelper` / `AudioSaveHelper` 驱动的 PNG、APNG、WebP、FLAC/MP3/Opus 音频、视频、SVG、3D 等）默认完整写入 `prompt`/`workflow` 元数据，下载或解密后可直接拖回 ComfyUI 恢复工作流（亦可通过 `--safe-strip-metadata` 或 `--disable-metadata` 手动关闭）。
- **侧边栏模型仓库与多平台/Civitai 并行拉取（v0.4.0）**：
  - 侧边栏新增「模型仓库」选项卡，按 ComfyUI 本地分类展示硬盘对应目录的全部权重（含 `.safetensors`、`.gguf`、`.ckpt`、`.senc`）。
  - 支持读取 **HuggingFace**（含自定义镜像如 `hf-mirror.com`）、**ModelScope（魔搭）**、**GitHub**、**通用 Git 平台** 以及 **Civitai（`civitai.com` / `civitai.red`）**；支持双读取模式（遍历常见权重扩展名 / 读取 `scy_models` 分类目录）与 Civitai Model/具体权重自动识别。
  - 支持**多文件并发 + 单文件 Range 分片并行下载**、右键菜单式目标目录选择，并可通过 `--safe-primary-repo` 启用主远程仓库三态同步（灰色仅远端一键下载、橘色仅本地一键原样或加密 `.senc` 上传）。

- **全产物与工作流加密落盘（`SCFS v1.0.0`）**：`output/`、`input/`、`user/`（工作流 JSON、用户设置等）均采用 ChaCha20-Poly1305 AEAD 加密落盘；内建默认密码 `114514`（支持自定义），跨重启透明读取，完全不影响正常使用。
- **保留产物元数据**：因落盘文件已加密，默认保留 ComfyUI 原生 `prompt`/`workflow` 元数据（通过 HTTPS 界面下载或解密还原后的图像可直接拖回 ComfyUI 恢复工作流；亦可通过 `--safe-strip-metadata` 或 `--disable-metadata` 手动关闭）。
- **控制台脱敏 + 加密日志落盘（`SCLG v1.0.0`）**：`stdout`、`stderr` 及 `/internal/logs` 实时脱敏 prompt（替换为 `[REDACTED]`）；`comfyui_detail.log` 采用分帧 ChaCha20-Poly1305 密文落盘，硬盘无明文，支持一键解密排障。
- **模型权重反哈希对称加密（`SENC v1.0.0`）**：使用随机盐 + 包裹 DEK + 乱序逐张量 ChaCha20-Poly1305 加密，彻底改变文件哈希并防止标准工具直接解析；默认对称密码为 `114514`，ComfyUI 启动后可直接在内存解密加载。
- **强制 HTTPS 访问**：强制 `TLSv1.2+` 与 HSTS，彻底关闭明文 HTTP / `ws://`；未指定证书时自动生成含 IP/DNS SAN 的自签名证书，指定证书异常时 fail-closed 拒绝启动。
- **一键与通配符批量加解密脚本**：内置 `scripts/safe_crypto.py` 与 `safe_crypto.bat`，支持单文件一键加解密及按目录 + 通配符批量处理权重（`SENC`）、产物/工作流（`SCFS`）与日志（`SCLG`）。

---

## 快速安装

安装方式与官方 ComfyUI 完全一致（`cryptography` 已写入 `ComfyUI/requirements.txt`）：

```bash
# 1. 创建并激活 Python 3.12 虚拟环境
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux: source .venv/bin/activate

# 2. 按硬件环境安装官方 PyTorch（CUDA 或 CPU 版）

# 3. 安装核心与内置插件依赖（建议使用官方 PyPI 源）
pip install -i https://pypi.org/simple -r ComfyUI/requirements.txt

# 4. 按服务器 CUDA 版本安装 ComfyUI-llama-cpp 对应的 llama-cpp-python 预编译轮子
# CUDA 13.0 (cu130):
pip install -i https://pypi.org/simple -r ComfyUI/custom_nodes/ComfyUI-llama-cpp/requirements_cu130.txt
# CUDA 12.8 (cu128):
# pip install -i https://pypi.org/simple -r ComfyUI/custom_nodes/ComfyUI-llama-cpp/requirements.txt
# CUDA 13.1 (cu131):
# pip install -i https://pypi.org/simple -r ComfyUI/custom_nodes/ComfyUI-llama-cpp/requirements_cu131.txt

# 5. 确认版本
python ComfyUI/main.py --safe-version
```

---

## 快速使用

### 启动服务
```bash
# 默认启动（加密落盘 + 保留元数据 + 加密日志 + 默认权重密码 114514 + 自动 HTTPS）
python ComfyUI/main.py --listen 0.0.0.0 --port 8188

# 使用自有 TLS 证书启动
python ComfyUI/main.py --listen 0.0.0.0 --port 8188 \
  --tls-certfile /path/to/fullchain.pem \
  --tls-keyfile /path/to/privkey.pem
```
启动后请通过 **`https://<IP>:8188`** 访问。

### 一键与目录通配符加解密脚本
Windows 可直接运行 `safe_crypto.bat`（无参数双击进入中文交互菜单），Linux/macOS/Windows 均支持命令行调用：

```bash
# 单文件一键加密/解密权重（默认密码 114514）
python scripts/safe_crypto.py encrypt ComfyUI/models/checkpoints/model.safetensors
python scripts/safe_crypto.py decrypt ComfyUI/models/checkpoints/model.senc

# 批量递归加密目录下所有 .safetensors 权重
python scripts/safe_crypto.py encrypt ComfyUI/models -p "*.safetensors" -r

# 批量解密 output 目录中的 ComfyUI_*.png 到指定目录
python scripts/safe_crypto.py decrypt ComfyUI/output -p "ComfyUI_*.png" -r -o decrypted_output

# 一键解密加密日志查看明文
python scripts/safe_crypto.py decrypt ComfyUI/comfyui_detail.log -o comfyui_detail.plain.log
```

更多参数说明、架构细节与测试方法请参阅 [SAFE_COMFYUI_GUIDE.md](SAFE_COMFYUI_GUIDE.md)。
