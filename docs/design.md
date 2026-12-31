# 硬件不受控平台上的生成式模型"尽力机密计算"技术方案

> 文档版本：v2.1.0
> 变更说明（相对 v1）：① 权重保护由"离线反哈希（LoRA 尺度变换 + 底座微扰 + 结构混淆）"整体替换为"静态密码加密"；② 删除实施排期与工期内容；③ 验收标准随之调整。
> v2.1.0：KMS 向不可控节点直接下发静态密码，由节点本地完成 Argon2id 派生 KEK 并解包 DEK。

本方案面向无硬件 TEE（如第三方算力租赁、普通公有云 GPU）环境，以 Z-Image 为首发适配模型，通过 **"权重静态密码加密 + 业务数据显存级隔离 + 中间件解耦"** 架构，在保证 Prompt、原图、生成图以及模型权重在不可控节点"磁盘零明文"、业务数据"CPU 内存零明文"的前提下，兼顾开发效率与跨基模（Flux、SD3.5、视频模型等）的低成本迁移能力。

---

## 一、安全目标与边界定义

### 1. 防护目标

- **业务数据高保密**：推理阶段的 Prompt、Edit 原图、最终生成图，以及 LoRA 训练阶段的训练样本，在不可控节点的磁盘、日志、网络和 CPU 内存中全程仅以密文形式存在；明文仅在 GPU 显存（VRAM）中短暂存活，用完立即覆写清零。
- **模型权重静态加密**：Z-Image 底座与 LoRA 权重在可信端以静态密码派生的密钥整体加密后再上传。不可控节点磁盘上只存在密文容器文件（`.senc`），因此：
  - 文件级哈希（SHA256 / AutoV2）只能算到随机密文，且每次加密使用随机盐与随机 nonce，同一权重的不同加密副本哈希互不相同；
  - 张量级哈希（AutoV3）无法计算——safetensors 头部与张量布局均被加密，扫描器无法解析出张量；
  - 解密结果与原始权重**逐比特一致**，画质零损耗（优于 v1 的微扰方案）。
- **防常规窃取**：阻断磁盘拷贝、网络抓包、日志泄露、gcore 内存转储及 LD_PRELOAD 拦截 cudaMemcpy 等 95% 以上的常规攻击面。

### 2. 明确接受的安全妥协（换取跨基模通用性与低成本）

| 妥协项 | 说明 |
|---|---|
| 权重在显存中为明文 | 权重解密后常驻显存参与计算，不做"计算时加密"；能读取显存的攻击者（root + GPU 调试权限）可获得权重明文 |
| 静态密码为长期密钥且下发至节点 | 密码在部署周期内固定，并由 KMS 直接下发到不可控节点内存中；任一节点内存被突破即可能泄露密码，进而影响所有使用该密码的权重副本。缓解措施：按部署环境 / 资产划分密码、密码仅在加载阶段短暂驻留、通过信封加密（DEK/KEK 分离）将轮换成本降为"仅重新包裹 DEK" |
| 元数据与超参明文传输 | 业务张量的 shape/dtype/name 及生成超参（steps/cfg/seed）明文传输，以便 CPU 预分配显存并支持任意维度模型 |
| 采用 Triton 核函数 | 使用 Python/Triton 实现显存原地加解密，放弃 C++/CUBIN 抗反编译，换取跨显卡架构（4090/A100/H100）和跨 PyTorch 版本的零编译部署 |
| CPU 侧做完整性校验 | 采用 Encrypt-then-MAC 模式，在 CPU 拷贝密文进显存前完成 MAC 校验，GPU 核函数仅执行流密码异或（ChaCha20） |

---

## 二、总体架构设计

系统划分为**可信端**（自有网关 / 本地机器 / KMS）与**不可控端**（外部 GPU 算力节点），不可控端内部采用严格的三层解耦设计：

| 层级 | 组件名称 | 核心职责 | 跨基模复用度 |
|---|---|---|---|
| 协议层 | `EncryptedTensorPayload` / `SencContainer` | 定义业务数据加密载荷格式与权重加密容器格式，隔离不同模型的张量数量与维度差异 | 100% |
| 安全中间件层 | `SecureTensorMiddleware` / `SecureWeightLoader` | 密文校验、显存预分配、Triton 原地加解密、显存强制清零；权重密文容器的流式校验与显存内解密加载 | 100% |
| 模型适配层 | `ModelAdapter` | 仅负责将显存明文张量接入具体模型的 forward / compute_loss | 按基模定制（30–50 行） |

```mermaid
flowchart LR
    subgraph T["可信端"]
        TK["Tokenizer / 预处理"]
        ENC["会话密钥加密"]
        WENC["权重静态加密工具"]
        KMS["KMS（静态密码 / 任务密钥）"]
    end
    subgraph U["不可控端"]
        subgraph CPU["CPU / 磁盘（仅密文）"]
            V["MAC 校验"]
            DISK[".senc 权重密文"]
        end
        subgraph GPU["GPU 显存（短暂明文）"]
            TR["Triton 原地解密"]
            M["Z-Image 模型"]
            TE["Triton 原地加密"]
        end
    end
    TK --> ENC -->|"EncryptedTensorPayload"| V --> TR --> M --> TE -->|"密文输出"| T
    WENC -->|".senc"| DISK -->|"密文 H2D"| TR
    KMS -->|"mTLS 下发口令/密钥"| V
```

---

## 三、核心模块详细设计

### 1. 统一加密载荷协议（Envelope）

可信端与不可控端之间（含推理网络请求与训练密文样本包）统一使用以下数据结构：

```json
{
  "version": "1.0.0",
  "meta": {
    "model_id": "z-image-turbo",
    "steps": 8,
    "seed": 42,
    "cfg": 1.0,
    "tensors_meta": {
      "qwen_ids":   { "shape": [1, 77],             "dtype": "int64",    "nonce": "<hex>" },
      "edit_image": { "shape": [1, 3, 1024, 1024],  "dtype": "bfloat16", "nonce": "<hex>" }
    }
  },
  "encrypted_session_key": "<ECDH(X25519) / RSA-OAEP 加密的一次性会话密钥>",
  "hmac": "<对 version、meta 与所有密文字节流的 HMAC-SHA256>",
  "tensors_cipher": {
    "qwen_ids": "<bytes>",
    "edit_image": "<bytes>"
  }
}
```

密钥派生约定：会话密钥 `K_s` 经 HKDF-SHA256 拆分为 `K_enc`（ChaCha20）与 `K_mac`（HMAC），**禁止同一密钥同时用于加密与 MAC**；同一 `K_enc` 下每个张量使用独立 96-bit nonce。

### 2. 显存加解密中间件（SecureTensorMiddleware）

**加密算法**：ChaCha20（IETF，96-bit nonce + 32-bit 块计数器），按 64-byte 块完全并行计算；密文与明文等长，支持 GPU 显存原地覆写（In-place），不产生双倍显存开销。非 64 字节对齐的尾块由核函数掩码处理。Triton 实现须与 CPU 侧 `cryptography` 库输出逐字节对齐（单元测试覆盖）。

**核心接口**：

- `decrypt_to_gpu(payload, key) -> dict[str, torch.Tensor]`：先在 CPU 验证 HMAC（常数时间比较）；校验通过后将 `tensors_cipher` 经 pinned memory 拷贝进显存，调用 Triton 核函数原地异或解密，按 shape/dtype 视图化返回。
- `encrypt_from_gpu(gpu_tensors, key) -> dict[str, bytes]`：在显存内对输出张量原地加密，再拷回 CPU 字节流并生成 HMAC。
- `wipe_gpu(gpu_tensors)`：遍历字典，对所有输入、中间变量和输出张量执行 `tensor.zero_()` 覆写并释放引用，随后 `torch.cuda.synchronize()` 确保清零落地。

> [!NOTE]
> PyTorch 缓存分配器回收的显存块不会自动清零，因此必须在释放引用**之前**显式 `zero_()`；中间激活张量由 Adapter 通过 forward hook 登记到 wipe 列表。

### 3. 权重静态密码加密模块（替代 v1 反哈希模块）

#### 3.1 密钥体系（信封加密）

```mermaid
flowchart TD
    P["静态密码（口令）"] -->|"Argon2id + salt"| KEK["KEK（密钥加密密钥）"]
    KEK -->|"XChaCha20-Poly1305 包裹"| WDEK["wrapped_DEK（存于容器头）"]
    DEK["DEK（每文件随机 256-bit）"] --> WDEK
    DEK -->|"HKDF"| KE["K_enc：张量数据 ChaCha20"]
    DEK -->|"HKDF"| KM["K_mac：分块 HMAC-SHA256"]
    DEK -->|"HKDF"| KH["K_hdr：头部索引 AEAD"]
```

- **静态密码**：每个模型资产（或每个部署环境）一个高熵口令（建议 ≥ 128 bit 随机，Base32 表示），由可信 KMS 保管，运行时经 mTLS **直接下发给不可控节点**。
- **KEK**：`Argon2id(password, salt, m=256MiB, t=3, p=4)` 派生，参数写入容器头，可按需调高。
- **DEK**：每个文件随机生成，用 KEK 包裹后写入容器头。
- **密码轮换**：只需用新 KEK 重新包裹 DEK、改写头部几十字节，无需重新加密数十 GB 权重。由于密码会进入节点内存，建议在节点下线、更换算力供应商或疑似泄露时立即轮换。
- **作用域隔离**：生产 / 测试、不同供应商的节点使用不同密码，单个节点泄露不波及其他环境的权重副本。

#### 3.2 加密容器格式 `.senc`

| 区段 | 内容 | 是否加密 |
|---|---|---|
| 固定头 | magic `SENC`、格式版本 `1.0.0`、KDF 参数、salt、wrapped_DEK | 明文（不含任何模型信息） |
| 索引区 | 原 safetensors 头部（张量名 / shape / dtype / 偏移）+ `__metadata__` + 每张量 nonce 与分块 MAC 列表 | AEAD 加密（`K_hdr`） |
| 数据区 | 各张量原始字节，ChaCha20 加密（`K_enc`，每张量独立 nonce），按随机顺序排列 | 加密 |
| 分块 MAC | 数据区每 16 MiB 一块的 HMAC-SHA256（`K_mac`，含块序号与张量名绑定防重排） | — |

- 张量名、形状、模型结构均不以明文出现在磁盘上，扫描器无法识别模型类型。
- 每次加密的 salt、DEK、nonce 全部随机，同一底座的不同部署副本互不相同，不存在可被收录的固定哈希。
- 可选将文件随机重分片并使用无意义文件名，进一步消除文件大小特征。

#### 3.3 离线加密工具（可信端）

```bash
senc encrypt --in z_image_turbo.safetensors --out model-01.senc --kms-key-id zimg-prod
senc encrypt --in my_lora.safetensors       --out lora-7f3a.senc --kms-key-id zimg-prod
senc verify  --in model-01.senc --ref z_image_turbo.safetensors   # 解密后逐比特比对
senc rewrap  --in model-01.senc --old-kms-key-id zimg-prod --new-kms-key-id zimg-prod-2027
```

#### 3.4 运行时加载（不可控端，SecureWeightLoader）

**默认模式：显存内解密（权重明文不经过 CPU 内存）**

1. 进程启动时通过 mTLS 从可信 KMS 拉取静态密码（KMS 校验节点证书与资产授权后下发），仅存于 `bytearray`。
2. 节点本地读取容器固定头中的 salt 与 KDF 参数，执行 Argon2id 派生 KEK，解包 wrapped_DEK 得到 DEK；**完成后立即以 `ctypes.memset` 覆写密码与 KEK**，后续只保留 DEK。多个 `.senc` 文件共用同一密码时，先批量解包全部 DEK 再销毁密码，避免密码长时间驻留。
3. 解密索引区（仅元数据，不含权重数值）。
4. 以 16 MiB 分块流式读取数据区密文 → CPU 校验分块 HMAC → pinned memory → H2D 拷贝至预分配的显存张量。
5. 复用中间件同一 Triton ChaCha20 核函数原地解密，得到显存内 `state_dict`。
6. 模型在 `meta` 设备上构建（`accelerate.init_empty_weights` / `torch.device("meta")`），再以 `load_state_dict(state_dict, assign=True)` 直接挂接显存张量；LoRA 通过 `peft.set_peft_model_state_dict` 注入。
7. 加载完成后立即销毁 DEK 及派生密钥。

**兼容模式：CPU 流式解密**（仅用于不支持 meta 构建或需要 CPU 侧转换的极少数模型）：分块解密到匿名内存（`memfd_secret` 可用时优先，否则 `mlock` 锁页防换出），直接交给 `safetensors.torch.load(bytes)` 后立即覆写缓冲区。该模式下权重明文会在 CPU 内存中短暂存在，需在部署配置中显式开启。

> [!IMPORTANT]
> 严禁将解密后的权重以任何形式写回磁盘（包括 HuggingFace 缓存目录、`torch.compile` / Triton 缓存中的常量折叠产物）；运行时需将 `HF_HOME`、`TRITON_CACHE_DIR` 指向 tmpfs 或禁用。

### 4. 运行时基础加固与密钥管理

- **防转储**：进程入口调用 `prctl(PR_SET_DUMPABLE, 0)`，禁用 core dump 并阻断非特权 ptrace（gdb/gcore）附加；`ulimit -c 0`；校验 `LD_PRELOAD` 为空，否则拒绝启动。
- **日志与缓存隔离**：关闭框架异常栈的张量打印（`torch.set_printoptions` + 自定义异常过滤器）；严禁将任何用户数据、中间文件或解密权重写入磁盘；关闭 Swap 分区。
- **密钥不入环境变量**：静态密码 / KEK / DEK 禁止通过环境变量或命令行参数传入（可被 `/proc/<pid>/environ`、`ps` 读取），只能经 mTLS 通道在内存中获取。
- **密钥生命周期**：

| 密钥 | 生成 / 来源 | 存活范围 | 销毁时机 |
|---|---|---|---|
| 权重静态密码 / KEK | 可信 KMS 经 mTLS 下发密码，节点本地派生 KEK | 解包 DEK 期间（秒级） | 全部 DEK 解包完成后立即覆写 |
| 权重 DEK | 节点本地解包 | 模型加载阶段 | 权重加载完成后立即覆写 |
| 推理会话密钥 | 可信端每请求随机生成，经服务端公钥加密下发 | 单次请求 | 响应返回后立即销毁 |
| 训练数据集密钥 | 任务启动时从可信 KMS 拉取 | 训练进程 | 进程退出即销毁 |
| 服务端解包私钥 | 部署时注入内存 | 服务进程 | 进程退出；定期轮换 |

---

## 四、核心业务链路

### 1. 推理链路（文生图 / 图生图）

```mermaid
sequenceDiagram
    participant C as 可信端
    participant H as 不可控端 CPU
    participant G as 不可控端 GPU
    C->>C: Qwen3 分词 / 原图 Resize 归一化 / 生成会话密钥并加密
    C->>H: EncryptedTensorPayload
    H->>H: 解出会话密钥，校验 HMAC
    H->>G: 密文 H2D
    G->>G: Triton 原地解密
    G->>G: ZImageAdapter 推理（Qwen3-4B → S3-DiT → VAE Decoder）
    G->>G: Triton 原地加密输出图像
    G->>H: 密文 D2H
    G->>G: finally: wipe_gpu()
    H->>C: 密文结果
    C->>C: 解密并编码 PNG/JPEG
```

1. **可信端**：使用 Qwen3 Tokenizer 将 Prompt 转为 `input_ids`（纯 CPU，耗时 < 1ms）；图生图场景下同时完成原图 Resize 与归一化；生成一次性会话密钥，加密所有张量并封装为 `EncryptedTensorPayload` 发送。
2. **不可控端（CPU）**：解出会话密钥，校验 HMAC，不解析业务数据，直接调用 `middleware.decrypt_to_gpu()`。
3. **不可控端（GPU）**：
   - Triton 核函数在显存内原地解密 `input_ids`（及原图张量）；
   - `ZImageAdapter` 将明文张量喂给常驻显存的 Qwen3-4B、S3-DiT 与 VAE（三者权重均已由 `SecureWeightLoader` 从 `.senc` 在显存内解密加载）；
   - 调用 `middleware.encrypt_from_gpu()` 在显存内原地加密输出图像并拷回 CPU；
   - 在 `finally` 块中强制执行 `middleware.wipe_gpu()` 清零本次请求涉及的所有显存。
4. **可信端**：接收密文，用会话密钥本地解密并编码为 PNG/JPEG 返回给用户。

### 2. LoRA 训练链路

1. **可信端（离线预编码与加密）**：使用 Z-Image 的 VAE Encoder 和 Qwen3-4B 将训练原图与标注文本离线编码为 Latents 与 Prompt Embeddings，用任务密钥加密打包为 `.enc` 密文数据集上传。（若可信端无 GPU，可改为仅加密原图张量与 `input_ids`，编码移至不可控端显存解密后执行。）
2. **不可控端（CPU）**：DataLoader 仅读取密文 `.enc` 文件并拼成 Batch，CPU 内存全程为密文。
3. **不可控端（GPU）**：
   - 每个 Training Step 开始前，调用 `middleware.decrypt_to_gpu()` 对当前 Batch 原地解密；
   - 明文 Batch 直接输入 S3-DiT 计算 Loss 并更新 LoRA 权重（严禁开启任何 CPU Offload）；
   - 反向传播结束后，立即 `wipe_gpu()` 清零当前 Batch 显存。
4. **训练产物保护**：LoRA checkpoint 不以明文落盘——保存时在显存内用 Triton 核函数加密，按 `.senc` 格式写出（DEK 由 KMS 为该任务新生成并包裹），可信端下载后解密；中间 checkpoint 同理。
5. **安全监控与验证**：关闭 TensorBoard/WandB 的图文上传，仅上报 Loss 等标量；禁用本地预览图落盘，如需验证效果，将生成的预览 Latent 在显存内加密回传至可信端再做 VAE 解码。

---

## 五、跨基模扩展规范

未来从 Z-Image 切换至 Flux、SD3.5 或视频模型时，**协议层、安全中间件层与 `.senc` 权重容器零修改**，仅需：用 `senc encrypt` 加密新模型权重、实现新的 `ModelAdapter`（约 30–50 行），并替换可信端对应的 Tokenizer/VAE。

```python
from abc import ABC, abstractmethod
import torch

class BaseModelAdapter(ABC):
    @abstractmethod
    def build_on_meta(self, config: dict) -> torch.nn.Module:
        """在 meta 设备上构建模型骨架，供 SecureWeightLoader 以 assign=True 挂接显存权重"""

    @abstractmethod
    def forward(self, gpu_inputs: dict[str, torch.Tensor], meta: dict) -> dict[str, torch.Tensor]:
        """接收显存明文张量，返回显存明文输出张量"""

    @abstractmethod
    def compute_loss(self, gpu_batch: dict[str, torch.Tensor], meta: dict) -> torch.Tensor:
        """接收显存明文训练 Batch，返回 Loss 标量"""
```

- **多编码器模型（如 Flux）**：可信端分别用 CLIP 和 T5 分词并加密为 `clip_ids`、`t5_ids` 放入 `tensors_cipher`，`FluxAdapter` 取出后分别送入对应编码器；各编码器权重可分别打包为独立 `.senc`。
- **视频模型**：输出张量在显存内先量化为 uint8 再调用 `encrypt_from_gpu`，降低网络传输与可信端解密带宽压力。

---

## 六、核心验收标准

### 1. 功能与画质验收

- `.senc` 解密后的底座与 LoRA 权重与原始 safetensors **逐张量逐比特一致**（`torch.equal` 全部为真）；相同 Seed 下输出图像与原版完全一致（确定性算子下像素级相同）。
- 推理 / 训练业务数据加解密链路 Triton 与 CPU 参考实现 100% 字节对齐。
- 密码轮换（`rewrap`）后旧口令无法解密、新口令可正常加载，数据区字节不变。

### 2. 安全验收

- 在不可控节点使用 tcpdump 抓包、扫描磁盘与日志文件：零明文 Prompt、原图、生成图，零明文权重。
- 对 `.senc` 文件计算 SHA256 / AutoV2，均与原始权重不同且同一权重两次加密结果互不相同；使用 safetensors 解析器及常见模型扫描器（AutoV3 等）均无法解析出任何张量。
- 在推理与训练过程中对进程执行 gcore，验证 prctl 阻断生效；即便放开权限转储 CPU 内存，检索不到明文业务数据；默认加载模式下亦检索不到权重明文片段。
- 篡改 `.senc` 任意数据块或请求载荷任意字节，加载 / 请求均被 MAC 校验拒绝，且无明文进入显存。
- 检查 `/proc/<pid>/environ`、命令行参数、HF / Triton 缓存目录，不含口令、密钥或解密权重。
- 模型加载完成后放开权限转储进程内存，检索不到静态密码、KEK 与 DEK。
- 未授权证书的节点向 KMS 请求密码被拒绝。

### 3. 性能验收

- 单次推理因显存加解密与网络传输引入的额外延迟 < 30ms。
- LoRA 训练单步吞吐损耗 < 3%。
- 权重加载阶段：`.senc` 显存内解密加载相对明文 safetensors 加载的额外耗时 ≤ 20%（主要来自分块 HMAC 校验，Triton 解密带宽远高于磁盘 I/O）。
