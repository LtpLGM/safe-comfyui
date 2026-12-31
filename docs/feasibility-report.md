# Safe-ComfyUI 反平台审查加固可行性探测报告

> **版本**：`v0.1.0`  
> **探测目标**：`D:\safe-comfyui\ComfyUI`（ComfyUI `0.50.0`，commit `efec4b05cdedf766eaa4cb76135dc22fc35a6a48`）  
> **参考威胁模型**：`D:\safe-comfyui\docs\design.md`（v2.1.0）  
> **状态**：阶段一前置可行性探测已完成（尚未修改 `ComfyUI` 源码）

---

## 一、总体可行性结论

**结论：完全可行（FEASIBLE），且架构清晰、改造成本可控。**

通过对 `D:\safe-comfyui\ComfyUI` 完整代码库的静态审计与运行环境探测，**R1–R4 全部四项加固需求均具备直接落地的技术条件**。ComfyUI `0.50.0` 在模型加载、图像保存/元数据注入、日志拦截以及服务端 TLS 挂载方面均有较为集中的核心收口点；但在防落盘与防泄漏（R2）方面存在多个**默认开启或绕过 `--disable-metadata` 的隐蔽泄漏点**，必须在改造中一并封堵。

| 需求项 | 可行性结论 | 关键技术路径 | 风险等级 |
|---|---|---|---|
| **R1. 下载与环境探测** | 已完成 | ComfyUI `0.50.0` 已通过代理完整克隆至 `D:\safe-comfyui\ComfyUI`；需在 Stage 2 创建独立的 Python 3.12 虚拟环境 | 低 |
| **R2. 输入输出防落盘与防泄漏** | 可行 | 统一内存/密文存储层 `encrypted_store`（`SCFS` ChaCha20-Poly1305）+ 全节点元数据剥离 + Prompt 红字脱敏过滤器 `redactor` | 中（漏点多，需全覆盖） |
| **R3. 权重简单加密（反哈希）** | 可行 | 在 `folder_paths.py` 注册 `.senc` 扩展名，在 `comfy/utils.py:load_torch_file` 拦截 `SENC` 魔数并于内存解密为 `state_dict`（避开 mmap/aimdo 明文盘映射） | 低-中 |
| **R4. 强制 HTTPS 访问** | 可行 | 改造 `server.py:start_multi_address`，缺失证书时自动签发含 SAN 的自签名 X.509 证书，强制 `TLSv1.2+`，阻断一切明文 HTTP 回退 | 低 |

---

## 二、R1：ComfyUI 下载状态与环境探测结果

1. **代码库状态**：
   - 本地仓库路径：`D:\safe-comfyui\ComfyUI`
   - 版本号：`0.50.0`（`comfyui_version.py`、`pyproject.toml`）
   - 最新提交：`efec4b05cdedf766eaa4cb76135dc22fc35a6a48`（`Make ImageInvert work with masks. (#18777)`）
   - 工作区状态：干净，未做任何修改。
2. **宿主 Python 与硬件环境**：
   - 系统默认 `python` 为 `Python 3.14.6`，**未安装 `torch`、`aiohttp`、`safetensors`、`cryptography` 等 ComfyUI 依赖**。
   - 本机已安装 `uv 0.14.0` 与 `CPython 3.12.14`（满足 ComfyUI `pyproject.toml` 要求的 `>=3.10` 及 `main.py` 推荐的 `3.12+`）。
   - 显卡：`NVIDIA GeForce GTX 1650`（4 GB VRAM，CUDA 13.3 驱动）。
   - **环境前置动作**：Stage 2 实施前，须通过 `http://127.0.0.1:7897` 代理并显式指定官方 PyPI 源（`--default-index https://pypi.org/simple`，不修改 `pip.ini`/`pip.conf`）在 `D:\safe-comfyui\.venv` 创建 Python 3.12 虚拟环境安装依赖并执行验证测试。

---

## 三、R2：输入输出防落盘与防泄漏深度审计

对全仓文件的扫描共定位出 **5 大类明文落盘与 Prompt 泄漏风险面**：

### 1. 图像 / 潜空间 / 多媒体 / 文本明文落盘与元数据泄漏
- **核心节点 (`nodes.py`)**：
  - `SaveImage`（第 1669 行）与 `PreviewImage`（第 1730 行）直接调用 `img.save(...)` 将明文 PNG 写入 `output/` 与 `temp/`，默认写入 `PngInfo` 的 `prompt` 与 `extra_pnginfo`（含完整工作流）。
  - `SaveLatent`（第 510 行）写入 `.latent` 明文张量并注入 `prompt` 元数据；`LoadLatent`（第 565 行）直接读取磁盘 `.latent`。
  - `LoadImage`（第 1747 行）先尝试 `InputImpl.VideoFromFile(image_path)` 再回退 `Image.open(image_path)`；若磁盘为密文，需在内存解密后交给 `BytesIO` 解码。
- **V3 UI Helper (`comfy_api/latest/_ui.py`)**：
  - `ImageSaveHelper`（`save_images`、`save_animated_png`、`save_animated_webp`）与 `AudioSaveHelper.save_audio` 分别向 PNG `tEXt`、APNG `comf` 块、WebP `EXIF (0x0110/0x010f)` 及音频标签注入 `prompt` 与 `extra_pnginfo`。
- **扩展图像/视频/3D/文本/训练/对话节点 (`comfy_extras/` & `app/`)**：
  - **高危发现 (`comfy_extras/nodes_images.py:804`, `SaveSVGNode`)**：**未检查 `args.disable_metadata`**，直接把 `prompt` 与 `extra_pnginfo` 写入 SVG `<metadata><![CDATA[...]]></metadata>`！
  - **高危发现 (`comfy_extras/nodes_video.py:41-47`, `SaveWEBM`)**：同样**未检查 `args.disable_metadata`**，直接将 `prompt`/`extra_pnginfo` 写入容器元数据并调用 `av.open(path, mode="w")` 明文写盘；`SaveVideo`、`LoadVideo` 底层依赖 `comfy_api/latest/_input_impl/video_types.py` 直接执行文件级 `av.open`。
  - `SaveImageAdvanced`（`nodes_images.py:2103`）：支持 PNG、EXR、AVIF。其中 AVIF 通过 `av.open(output_path, mode="w", format="avif")` 直接写盘并调用 `inject_avif_metadata`（内部使用 `tempfile.mkstemp`）；EXR 开启资产系统时还会调用 `_write_asset_preview` 向 `previews/` 写预览图。
  - `SaveTextNode`（`nodes_text.py`）、`SaveGLB`（`nodes_save_3d.py`）、`save_checkpoint`/`ImageOnlyCheckpointSave`/`LoraSave`/`SaveLoRA`（`nodes_model_merging.py`、`nodes_video_model.py`、`nodes_lora_extract.py`、`nodes_train.py:1404`）、`SaveConditioning`（`nodes_cond.py:149` 直接调用 `safetensors.torch.save_file`）、`SaveImageDataSetToFolderNode`/`SaveImageTextDataSetToFolderNode`/`SaveTrainingDataset`（`nodes_dataset.py` 写明文图像、Prompt 标注 `.txt` 与分片）以及 `Chat`/`ModelState`（`nodes_chat.py`、`app/chat.py`、`app/model_state.py`、`comfy/model_state.py`、`nodes_model_state.py` 将对话全文写入 `models/model_states/*.safetensors`）均存在明文落盘或 `prompt` 元数据泄漏。
  - **输入端同步适配**：`LoadImage`/`LoadImageMask`/`LoadImageOutput`/`WebcamCapture`/`LoadLatent`/`LoadAudio`/`RecordAudio`/`LoadVideo` 及 `folder_paths.exists_annotated_filepath` 均直接对明文路径执行 `os.listdir`/`open`/`av.open`/`safetensors.torch.load_file`，在密文或纯内存模式下必须同步走 `encrypted_store` 解密读取。

### 2. HTTP 上传、用户工作流与资产数据库落盘
- **上传与查看 (`server.py`)**：
  - `POST /upload/image`（`store_image_upload`, 第 471 行）直接以 `open(filepath, "wb")` 将用户上传原图写入 `input/`。
  - `POST /upload/mask`（第 557 行）用 `Image.open` + `original_pil.save` 写明文 PNG。
  - `GET /view`（第 608 行）使用 `web.FileResponse(file)` 直接发送磁盘文件。改为密文/内存存储后，`/view` 必须在内存中解密并做元数据剥离后通过 `web.Response(body=...)` 返回。
- **用户目录 (`app/user_manager.py`, `app/app_settings.py`)**：
  - `/userdata/{file}` 使用 `tempfile.mkstemp` + `os.replace` 明文保存用户的 `workflows/*.json`（包含完整 Prompt！）与 `comfy.settings.json`。
- **数据库与副产物 (`app/database/db.py`, `app/assets/`, `app/asset_export.py`, `app/deploy_to_cloud.py`, `comfy_api_nodes/util/request_logger.py`, `api_server/routes/internal/internal_routes.py`)**：
  - 资产系统启用时会写 `user/comfyui.db`（含 `-wal` / `-shm` / `.lock` / `.bkp`）、`previews/`、`temp/uploads/`、`temp/exports/*.zip`，且 `ingest.py`/`scanner.py`/`seeder.py` 会将图像内嵌的 Prompt 元数据扫描入库。加固模式下需默认关闭资产系统，并在 `db.py` 强制将默认文件库重定向为 `sqlite:///:memory:`。
  - `app/deploy_to_cloud.py` 会在无 `client_id` 提交时向 `user/used_headlessly` 写标记文件。
  - `comfy_api_nodes/util/request_logger.py` 会将 API 请求/响应体（含 Prompt）明文写入 `temp/api_logs/*.log`。
  - `comfy/anonymous_file.py` 在 Windows 下会使用 `tempfile.gettempdir()` 创建临时文件（`aimdo-*`），加密加载链路不得触发该路径写入明文。
  - `/internal/files/{directory_type}` 直接调用 `os.scandir(directory)`，需改用 `encrypted_store.scandir_names` 以兼容纯内存与密文模式。

### 3. 标准输出、日志、异常栈与 API 响应泄漏
- **高危发现 (`main.py:21-23` + `app/logger.py:106`)**：`main.py` 在模块顶层（早于 `start_comfyui()`）即调用 `setup_logger(...)`，且默认创建并持续写入 `comfyui_detail.log`（`DETAIL` 级别）；`LogInterceptor` 会将所有 `stdout`/`stderr` 分片写入内存队列 `logs` 并推送给 `/internal/logs`、`/internal/logs/raw` 与 WebSocket `logs` 事件。因此**必须在 `main.py` 调用 `setup_logger` 之前初始化 `safe_comfyui.configure(args)`**，并在 `LogInterceptor` 中增加行缓冲/刷新聚合，防止跨多次 `write()` 拆分的 Prompt 片段绕过脱敏。
- **高危发现 (`execution.py:854-886` & `1322-1369`)**：节点执行异常时，会格式化节点的所有输入 `current_inputs`（直接包含 `CLIPTextEncode` 的 Prompt 文本！），同时输出到 `logging.error`、`traceback.format_exc()`、WebSocket `execution_error` 事件以及 `PromptQueue.history`；Prompt 校验失败时（`POST /prompt` 返回 HTTP 400）也会把 `received_value` 和校验 `details` 写入 `node_errors` 响应体并打印到 `logging.error`。
- **高危发现 (`server.py` `/queue`、`/history`、`/api/jobs`)**：`GET /queue`（`item[2]`/`item[3]`）、`GET /history` 与 `GET /api/jobs` 会原样返回 Prompt 字典与文本预览，在加固模式下均须对 Prompt 字符串输入及工作流文本做结构化脱敏（同时保留 `prompt_id` 与 `outputs` 供前端轮询）。

### 4. R2 加固技术方案
1. **统一加密虚拟存储层 (`safe_comfyui/encrypted_store.py`)**：
   - 采用 `SCFS` v1.0.0（ChaCha20-Poly1305 AEAD，256-bit 仅驻留内存的会话/主密钥），所有受保护目录（`input/`、`output/`、`temp/`、`previews/`、`user/`）在写入硬盘前**先在内存完成编码与 AEAD 加密**，硬盘上只出现 `SCFS` 密文（可选 `memory` 纯内存模式，且 `temp/`/`previews/` 默认纯内存零落盘）。
   - `LoadImage`、`LoadLatent`、`/view`、`UserManager`、`AppSettings` 均在内存解密后流转，不产生明文临时文件。
2. **全链路无条件元数据剥离**：
   - 加固模式下强制 `disable_metadata = True`，并在 `SaveImage`、`PreviewImage`、`SaveLatent`、`ImageSaveHelper`、`AudioSaveHelper`、`SaveSVGNode`、`SaveImageAdvanced`、`SaveVideo`/`SaveWEBM`、`SaveGLB`、`save_checkpoint` 与 `/upload/mask`、`/view` 中强制清空 `prompt` / `extra_pnginfo` / EXIF / XMP / SVG `<metadata>`。
3. **动态 Prompt 红字脱敏器 (`safe_comfyui/redactor.py`)**：
   - 在 `server.py:post_prompt` 接收请求的最早时机（校验之前），将 Prompt 中的所有文本输入与工作流字符串注册到线程安全的 `PromptRedactor`（全串、`>=6` 字符的非空白子句切分以及 JSON/repr 转义串）。
   - `main.py` 须在 `setup_logger` 之前调用 `safe_comfyui.configure(args)`，关闭默认 `comfyui_detail.log` 落盘；为根 `logging` 挂载 `RedactingLogFilter`；在 `LogInterceptor` 中做行缓冲聚合后再脱敏并写入 `logs` 与底层流；在 `execution.py` 异常/校验错误路径与 `server.py` `/history`、`/queue`、`/api/jobs`、`POST /prompt` 400 响应中执行结构化脱敏。

---

## 四、R3：模型权重简单加密（反哈希）与加载可行性

1. **全仓加载收口情况**：
   - ComfyUI 几乎所有模型加载器（`CheckpointLoaderSimple`、`UNETLoader`、`CLIPLoader`、`DualCLIPLoader`、`VAELoader`、`LoraLoader`、`ControlNetLoader`、`CLIPVisionLoader`、`UpscaleModelLoader`、`TAESD`）均统一经由 `folder_paths.py` 发现文件并调用 `comfy/utils.py:load_torch_file(...)` 加载。
   - **关键注意点**：当启用 DynamicVRAM（`comfy.memory_management.aimdo_enabled == True`）时，`load_torch_file` 会走 `load_safetensors` -> `comfy_aimdo.model_mmap.ModelMMAP` 直接 mmap 磁盘文件；已验证 `ModelPatcherDynamic` 与 `comfy/memory_management.py:read_tensor_file_slice_into` 在张量不携带 `_comfy_tensor_file_slice` 时会自动回退到普通 CPU->GPU 拷贝路径，因此内存解密返回的常规 CPU `state_dict` 可无缝兼容 DynamicVRAM 与 Legacy/CPU 模式。
2. **R3 方案设计 (`safe_comfyui/senc_weights.py`)**：
   - **容器格式 `.senc`（`SENC` v1.0.0）**：
     - 明文固定头：`magic = b"SENC"` + 版本 `1.0.0` + KDF 参数 + 随机 32B `salt` + 随机 12B `kek_nonce` + 用 `KEK`（`hashlib.scrypt` 派生）包裹的 32B 随机 `DEK`（`ChaCha20Poly1305`）+ `index_nonce` + 索引长度（头部不含任何模型/张量名称）。
     - **实测兼容性发现**：在本机 Python 环境中实测 `hashlib.scrypt(..., n=32768, r=8, p=1)` 默认会触发 `ValueError: [digital envelope routines] memory limit exceeded`（OpenSSL 默认 `maxmem` 上限为 32 MiB），因此实现时**必须显式传入 `maxmem=max(64 * 1024 * 1024, 256 * r * (1 << kdf_n_log2))`**。
     - AEAD 加密索引区（`K_hdr = HKDF(DEK)`）：原 `__metadata__` 及每张量的 `name`、`dtype`、`shape`、`offset`、`length`、`nonce`。
     - 加密数据区（`K_enc = HKDF(DEK)`）：打乱张量顺序后逐张量使用独立随机 96-bit `nonce` 执行 `ChaCha20Poly1305` 加密并绑定张量 `aad`。
   - **反哈希与安全特性**：同一模型每次加密均生成全新随机 `salt`、`DEK` 与 `nonce`，硬盘文件 SHA256/MD5/AutoV2 完全改变且副本间互异；`SENC` 魔数使 `safetensors.safe_open`、`safetensors.torch.load_file` 和 `torch.load` 全部直接报错拒绝；篡改任意字节均触发 `InvalidTag`。
   - **密钥安全**：支持通过 `--safe-weight-key-file` 启动时一次性读入内存 `bytearray`（UTF-8 去除末尾 `\r\n`）或程序内注册，严禁写入环境变量或命令行参数；非 TTY 无头环境下若未配置密钥，直接 fail-fast 抛出 `RuntimeError`（避免在工作线程阻塞等待输入）。
   - **验证策略（适配 `CheckpointLoaderSimple` 真实检测）**：由于 `SD15`/`SDXL` 在 `comfy/model_detection.py` 中硬编码大尺寸通道（仅 UNet 即 >1.7 GB），本机 4 GB VRAM 下将采用 `CheckpointLoaderSimple` 原生支持的轻量 **1-block `SD3`（`depth=1, hidden_size=64, in_channels=16, patch_size=2, adm_in_channels=64`）+ `first_stage_model.taesd_decoder.*`（`TAESD`）** 合成 Checkpoint（不足 1 MB），配合 `.senc` 加密的条件张量（`ConditioningLoader`）与微型 `.senc` LoRA（`LoraLoaderModelOnly`），经 `EmptySD3LatentImage -> KSampler -> VAEDecode -> SaveImage` 完成端到端加密权重加载与推理验证。

---

## 五、R4：强制 HTTPS 访问可行性

1. **现状分析**：
   - `server.py:start_multi_address` 仅当同时传入 `--tls-keyfile` 与 `--tls-certfile` 时构建 `ssl.SSLContext`，否则默认以明文 `http://` 启动；且未设置 `minimum_version = ssl.TLSVersion.TLSv1_2`，也未强制单参数传入时失败退出。
2. **R4 方案设计 (`safe_comfyui/tls_manager.py` + `server.py`)**：
   - 加固模式下**在 `PromptServer.start_multi_address` 内部强制启用 HTTPS**（防止任何调用方绕过 `main.py` 启动明文 HTTP）：
     - 同时提供 `--tls-certfile` 与 `--tls-keyfile` 时校验并加载证书链（文件缺失或损坏则直接拒绝启动，绝不降级 HTTP）。
     - 仅提供其一时直接报错退出（fail-closed）。
     - 两者均未提供时，自动调用 `cryptography.x509` 在默认 `tls_dir`（`folder_paths.get_system_user_directory("tls")`，即 `user/__tls/`，禁止通过 `/userdata` 远程访问）签发含 SAN 的自签名 TLS 证书与私钥（对非通配 `--listen` 地址按 `IPAddress` 与 `DNSName` 分类生成 SAN，并包含 `localhost`/`127.0.0.1`/`::1`；若已有未过期且 SAN 匹配的证书则复用），立即加载到 `ssl.SSLContext(PROTOCOL_TLS_SERVER)`（强制 `minimum_version = ssl.TLSVersion.TLSv1_2`）。
   - 添加 HSTS 响应头中间件（`Strict-Transport-Security` + `X-Content-Type-Options: nosniff`），同时保持 `PromptServer(None, ...)` 与 `PromptServer.__new__(PromptServer)` 等既有单元测试构造方式兼容。
   - 客户端访问 `http://` 端口将直接因 TLS 握手失败被拒绝，所有网页、API 与 WebSocket（`wss://`）均经 HTTPS 加密传输。

---

## 六、关键风险与应对措施

| 风险点 | 影响 | 应对措施 |
|---|---|---|
| **自定义节点绕过标准保存 API 自行 `open()` 写盘** | 可能绕过 `encrypted_store` | 默认支持 `--disable-all-custom-nodes`（或白名单控制）；在核心与 `comfy_extras` 全部内建保存节点完成加密存储改造 |
| **既有 `tests-unit` 单元测试直接操作明文文件及无事件循环测试桩** | 若库导入时默认开启 Safe Mode 会破坏既有测试 | 仅当以 CLI/服务端模式启动（`args_parsing=True` / `main.py`）或显式调用 `safe_comfyui.configure(...)` 时开启 Safe Mode；同时保证 `PromptServer(None, ...)` 等测试桩兼容 |
| **短词/空格切分误脱敏与中文 Prompt 漏脱敏** | 破坏系统日志或无法脱敏中文 | 在 `execution.py`/`server.py` 做结构化字段脱敏，`PromptRedactor` 改为全串、子句（按换行/逗号/分号切分 `>=6` 字符）及 JSON/repr 转义形态匹配 |
| **Windows 宿主 Python 3.14 无 PyTorch 及外网下载阻塞** | 无法直接运行 ComfyUI 与测试 | 使用 `uv` 基于 `CPython 3.12.14` 创建 `D:\safe-comfyui\.venv`，通过代理 `127.0.0.1:7897` + `--default-index https://pypi.org/simple` 安装依赖 |
| **4 GB VRAM（GTX 1650）下大模型与 `CheckpointLoaderSimple` 兼容性** | 大模型或非标准结构无法通过原版检测 | 采用 `CheckpointLoaderSimple` 原生支持的 1-block `SD3` + `TAESD`（<1 MB）及 `.senc` 条件/LoRA 权重完成全链路验证 |

---

## 七、后续实施计划（Stage 2 里程碑）

1. **M1**：搭建 `D:\safe-comfyui\.venv` 环境并实现独立加固包 `safe_comfyui/`（`__init__.py`、`redactor.py`、`encrypted_store.py`、`senc_weights.py`、`tls_manager.py`，版本号 `0.1.0`）。
2. **M2**：完成 R2 全链路集成（`app/logger.py`、`app/user_manager.py`、`app/app_settings.py`、`app/database/db.py`、`nodes.py`、`comfy_api/latest/_ui.py`、`comfy_extras/*`、`execution.py` 等）。
3. **M3**：完成 R3 权重加密发现/加载（`folder_paths.py`、`comfy/utils.py`）与 R4 强制 HTTPS 服务端及 CLI 集成（`comfy/cli_args.py`、`main.py`、`server.py`）。
4. **M4**：运行自动化单元测试与端到端反审查安全验收测试（工作区零明文扫描、元数据零泄漏检查、标准输出/日志/错误流脱敏验证、`.senc` 反哈希与推理验证、强制 HTTPS/阻断 HTTP 验证）。
