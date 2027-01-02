# Safe-ComfyUI

**Safe-ComfyUI**（当前版本：`v1.1.0`）是基于官方 [ComfyUI](https://github.com/comfyanonymous/ComfyUI)（`0.50.0`）的个人隐私与存储安全加固版本，面向不可信云主机环境下的个人部署场景，提供全局代码层 VFS 透明加解密防护（`vfs_guard.py`）、产物密文持久化、全类型产物元数据注入、加密日志落盘、控制台脱敏、权重反哈希对称加密（支持 safetensors/torch/GGUF）、内置加固版 `ComfyUI-GGUF` 与 `ComfyUI-Inspire-Pack` 插件、强制 HTTPS 访问，以及侧边栏双选项卡模型下载与主远程仓库双向同步/目录迁移，同时保留完整的工作流保存与日常使用体验。

---

## 免责条款（Disclaimer）

> **请在使用、部署或分发本项目前仔细阅读以下条款：**
>
> 1. **仅限合法合规用途**：本项目仅用于**个人隐私保护、数据防泄漏与信息安全技术研究**。严禁将本项目用于任何违反中华人民共和国法律法规、服务器所在国家/地区法律法规、或任何适用的国际法律的活动（包括但不限于生成、存储、传播违法违规、侵权、色情暴力、欺诈或危害公共安全的内容）。
> 2. **用户自负全部责任**：使用本项目所产生的一切行为、生成内容、部署配置及法律后果均由**使用者本人独立承担**。项目作者及贡献者不对使用者的任何直接或间接行为承担任何法律责任或连带责任。
> 3. **平台服务条款合规**：使用者在第三方云平台或托管环境部署本项目前，应自行了解并遵守对应平台的服务协议（ToS）与可接受使用政策（AUP）；因违反第三方平台条款导致的账号封禁、数据损失或纠纷由使用者自行承担。
> 4. **安全边界与无担保声明**：本项目按“现状（AS IS）”提供，不作任何明示或暗示的担保（包括但不限于适销性、特定用途适用性或绝对安全性）。本项目的加密、VFS Hook 与脱敏机制主要面向防自动化静态扫描与基础隐私保护，存在明确的技术边界（详见下方「安全风险边界」）。
> 5. **上游许可**：本项目基于 ComfyUI 开发，核心代码遵循原项目对应的开源协议；因使用或修改本项目导致的任何数据损坏、业务中断或财产损失，作者及贡献者概不负责。
>
> **下载、安装、运行或修改本项目即视为您已充分阅读、理解并同意接受本免责条款的全部内容。**

---

## ⚠️ 安全风险边界（部署前必读）

Safe-ComfyUI `v1.1.0` 提供的全局 `vfs_guard`（Python 层 I/O 代理 + `sys.addaudithook` 围栏 + Native 扩展薄封装 + 标准库目录哨兵）虽然可无需逐个手工改造即可管控纯 Python 插件及常见媒体扩展的文件行为，但仍存在以下**不可突破的技术与系统级安全边界**，请在生产或高敏环境中充分评估：

1. **C/C++/Rust 原生扩展与外部子进程的底层系统调用绕过风险**：Python 层 I/O Hook 与 `sys.addaudithook` 仅工作在 CPython 运行时层面，**无法原生拦截 C/C++/Rust 扩展（如 `llama-cpp-python`、`safetensors`、直接调用底层 C API / POSIX / Win32 syscall 的第三方插件）以及已启动的外部子进程（如 `ffmpeg`）直接发起的底层文件读写系统调用**。对于此类原生扩展，若未提供薄封装或手工加固，仍可能绕过 Python 层代理直接操作磁盘。
2. **目录哨兵的明文残留时间窗口风险**：标准库目录哨兵（`DirectorySentinel`）属于**事后近实时轮询兜底机制**。当外部子进程或原生扩展绕过 Hook 向 `output/`、`temp/` 写入明文文件时，从明文落地到被哨兵巡检发现并完成 `SCFS` 加密覆写的**极短时间窗口内，磁盘上仍可能短暂存在明文残留**（且极端高并发或文件独占锁定期间可能延后覆写）。
3. **操作系统级威胁边界**：本方案运行在用户态 Python 进程内，**无法防御操作系统级内存转储（Memory Dump / Core Dump）、虚拟内存 Swap/休眠文件落盘以及内核级监控（如 eBPF、内核驱动级文件/进程审计）**。

---

## 核心特性（v1.1.0）

- **侧边栏双选项卡重构与模型目录迁移（v1.1.0 新增）**：
  - **「模型下载」与「仓库管理」双选项卡拆分**：将远程仓库检索/分片下载与本地/主仓库三态管理分离到两个独立侧边栏选项卡，采用局部 DOM 更新与 IME 组合输入保护（传输刷新不再打断输入或丢失焦点），并修复多磁盘目录扫描（如 `models/text_encoders` 与 `models/clip`）及本地明文与远端 `.senc` 关联同步状态识别。
  - **本地与主远程仓库模型目录迁移**：支持在「仓库管理」选项卡及 `POST /safe_comfyui/models/move` 将模型在标准分类目录（`checkpoints`、`text_encoders`、`diffusion_models`、`loras`、`vae`、`LLM` 等）之间迁移；强制实施作用域规则（已同步模型锁定 `scope="both"` 同时修改本地与主仓库，未同步/未上传模型仅可修改文件存在的一侧，主仓库未就绪时 Fail-Closed 拒绝），支持 HuggingFace 服务端原子 Commit 迁移与 Git LFS 指针级零权重实体 `git mv` 迁移（采用临时 `GIT_ASKPASS` 凭据隔离及 `GIT_TERMINAL_PROMPT=0` / `GCM_INTERACTIVE=never` 禁用 Windows 凭据弹窗）。
- **内置安全加固版 `ComfyUI-Inspire-Pack`（v1.1.0 新增，基于 `v1.29.1`）**：
  - 集成并安全加固 `ComfyUI-Inspire-Pack`（依赖 `cachetools`、`webcolors` 已写入 `ComfyUI/requirements.txt`，对 `pillow_jxl` 采用可选导入兜底而不破坏 `opencv-python-headless`）。
  - 加固 `image_util.py` / `prompt_support.py`（路径穿越校验、`input`/`output`/`temp` 安全白名单、`encrypted_store` 内存/SCFS 透明读写、`yaml.safe_load`、动态提示词 `redactor` 登记与日志脱敏）、`libs/utils.py`（安全模式下阻断 `cm_global` 在线安装未审计插件）、`lora_block_weight.py`（支持 `.senc` 与 `SCFS`/纯内存 `SaveLBW` <-> `LoadLBW` 加密闭环及元数据剥离）、`regional_adapters.py`（`safe_load=True` 与加密模型兼容）以及 `/inspire/cache/*`（列表脱敏、配额上限校验 `1..1000` 与跨站保护）。
- **全局代码层 VFS 透明加解密防护（v1.0.0 引入，v1.0.1 安全审计加固，`vfs_guard.py`）**：
  - **透明 I/O 代理、内存元数据代理与细粒度策略表**：在 `ComfyUI/main.py` 执行任何 `custom_nodes` 代码前自动安装统一 Hook，拦截 `builtins.open`、`io.open`、`pathlib.Path.open/read_bytes/write_bytes`、`os.remove/unlink/replace/rename`、`shutil.copy2/copytree/move`、`PIL.Image.open/save`、`aiohttp.web.FileResponse` 及 `os.path.*` 内存元数据代理；对受控目录（`output/`、`input/`、`user/`、`temp/`、`previews/`）透明使用 `SCFSFileProxy` 加解密，并支持按调用栈识别 `custom_nodes/<插件名>` 及指定文件/类执行 `encrypt` / `memory_only` / `deny` / `allow` 四态策略（当前通过 `safe_comfyui.vfs_guard` Python API 编程配置，无独立 CLI 参数）。
  - **`sys.addaudithook` 防逃逸围栏与 `/dev/shm` 临时目录重定向**：监听 `open`、`os.remove`、`os.rename`、`shutil.copyfile`、`_winapi.CopyFile2`、`os.link`、`os.symlink`、`subprocess.Popen`、`os.system`、`os.spawn`、`os.exec` 等审计事件，阻断未显式 `allow` 的插件绕过代理向受控目录直接明文写盘、创建链接或通过子进程明文落盘；在支持可写 `/dev/shm` 的 Linux 环境自动将子进程 `TMPDIR`/`TEMP`/`TMP` 指向 `/dev/shm`（Windows 等环境安全回退）。
  - **零新增依赖的 Native 扩展薄封装与目录哨兵兜底**：在运行环境已安装 `cv2`、`imageio`、`torchaudio` 时动态挂载薄封装（含 `torchaudio.load` 与 `torchaudio.save`）而不引入任何新的第三方强依赖；同时由纯标准库 `DirectorySentinel` 后台巡检 `output/` 和 `temp/`，发现旁路落盘的非 `SCFS` 明文文件立即自动加密覆写。
  - **`v1.0.1` 安全审计加固修复**：封堵暂存/TLS 路径与子线程/路径前缀/符号链接绕过风险、优化目录哨兵大文件巡检（避免全量读盘）、补全 `torchaudio.load` 透明解密与内存模式 `os.path.*` 元数据代理。
- **内置插件全量安全加固（v0.7.0）**：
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
