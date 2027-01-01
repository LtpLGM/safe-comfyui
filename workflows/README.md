# Qwen-Image 2.1 / Qwen-Image 2511 官方示例工作流

本目录收录了 ComfyUI 原生内置的 **Qwen-Image 2.1** 与 **Qwen-Image-Edit 2511** 官方示例工作流（同步自 `comfyui-workflow-templates` 与 `ComfyUI/blueprints`），可直接拖入 ComfyUI 网页画布使用，也可以直接在 ComfyUI 侧边栏「模板（Templates）」中搜索 `Qwen` 打开。

---

## 框架支持状态（Safe-ComfyUI 内置）

当前项目基线 ComfyUI `0.50.0` 已原生集成完整推理与编码框架，无需额外第三方节点即可运行官方工作流：

- **Qwen-Image 2.1 框架**：
  - 扩散模型：`ComfyUI/comfy/ldm/qwen_image21/`
  - 文本编码器：`ComfyUI/comfy/text_encoders/qwen_image21.py`、`qwen3vl.py`、`qwen35.py`
  - 核心节点：`QwenImage21Cache`、`TextEncodeQwenImage21`、`TextGenerateV2`（位于 `ComfyUI/comfy_extras/nodes_qwen.py`）
- **Qwen-Image-Edit 2511 框架**：
  - 扩散模型：`ComfyUI/comfy/ldm/qwen_image/`
  - 文本编码器：`ComfyUI/comfy/text_encoders/qwen_image.py`、`qwen_vl.py`
  - 核心节点：`TextEncodeQwenImageEditPlus`、`FluxKontextImageScale`、`FluxKontextMultiReferenceLatentMethod`、`ModelSamplingAuraFlow`、`CFGNorm`

---

## 1. Qwen-Image 2.1 官方示例工作流（`workflows/qwen-image-2.1/`）

| 文件名 | 用途 | 推荐模型权重 |
| --- | --- | --- |
| `image_qwen_image_2_1_t2i.json` | 标准文生图（含提示词扩写） | `diffusion_models/qwen_image_2.1_int8_convrot.safetensors`<br>`text_encoders/qwen3vl_8b_int8_convrot.safetensors`<br>`text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors`<br>`vae/qwen_image_2.1_vae_bf16.safetensors` |
| `image_qwen_image_2_1_turbo_t2i.json` | Turbo 快速文生图 | `diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors` + 同上编码器/VAE |
| `image_qwen_image_2_1_image_edit.json` | 指令式图像编辑 | `diffusion_models/qwen_image_2.1_int8_convrot.safetensors`<br>`text_encoders/qwen3vl_8b_int8_convrot.safetensors`<br>`text_encoders/qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors`<br>`vae/qwen_image_2.1_vae_bf16.safetensors` |
| `image_qwen_image_2_1_turbo_image_edit.json` | Turbo 快速图像编辑 | `diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors` + 同上编辑编码器/VAE |
| `image_qwen_image_2_1_background_removal.json` | 智能背景移除 / 透明通道生成 | `diffusion_models/qwen_image_2.1_int8_convrot.safetensors`<br>`text_encoders/qwen3vl_8b_int8_convrot.safetensors`<br>`vae/qwen_image_2.1_vae_bf16.safetensors` |

> 官方权重仓库参考：`Comfy-Org/Qwen-Image-2.1`（可通过 Safe-ComfyUI 侧边栏「模型仓库」直接拉取到对应分类目录，并支持加密为 `.senc` 后透明加载）。

---

## 2. Qwen-Image-Edit 2511 官方示例工作流（`workflows/qwen-image-2511/`）

| 文件名 | 用途 | 推荐模型权重 |
| --- | --- | --- |
| `image_qwen_image_edit_2511.json` | 标准图像编辑（FP8 Mixed + Lightning 4-step LoRA） | `diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors`<br>`loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors`<br>`text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors`<br>`vae/qwen_image_vae.safetensors` |
| `image_qwen_image_edit_2511_int8.json` | Int8 量化图像编辑 | `diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors` + 同上 LoRA/编码器/VAE |
| `image-qwen_image_edit_2511_lora_inflation.json` | 2511 LoRA 特效示例（Inflation） | `diffusion_models/qwen_image_edit_2511_bf16.safetensors`<br>`loras/Qwen_Image_Edit_2511-SYSTMS_INFL8.safetensors` + 同上编码器/VAE |
| `template_qwen_image_edit_2511_systms_action.json` | 2511 动作/风格 LoRA 示例（SYSTMS Action） | `diffusion_models/qwen_image_edit_2511_bf16.safetensors`<br>`loras/QWEN_EDIT_ACTION_V1.safetensors` + 同上 LoRA/编码器/VAE |
| `blueprint_image_edit_qwen_2511.json` | ComfyUI 官方 Blueprint 子图模板 | 同上 |
| `image_qwen_image_edit_2511_multiangle_camera.json` | Qwen-Image-Edit 2511 3D 变角度相机控制示例（配合 `ComfyUI-qwenmultiangle`） | 需搭配多角度 LoRA（如 `Qwen-Image-Edit-2511-Multiple-Angles-LoRA`） |

---

## 使用方式

1. **方式一（推荐）**：启动 Safe-ComfyUI 后，在浏览器中打开左侧「模板（Templates）」面板，搜索 `Qwen-Image 2.1` 或 `Qwen-Image-Edit 2511` 直接加载。
2. **方式二**：将本目录下的 `.json` 文件直接拖拽到 ComfyUI 画布中。
3. 配合内置的 `ComfyUI-GGUF` 与 `ComfyUI-llama-cpp` 插件，也可将上述工作流中的 `UNETLoader` / `CLIPLoader` 替换为 GGUF 版本以降低显存占用。
