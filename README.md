# Wan Studio · 开放式 AI 资产生成工作台

基于 **ComfyUI 原生引擎** 打造的「定制 Studio 前端 + 原生 ComfyUI 画布」双模式 AI 资产生成工作台，一套代码同时兼容 **RunPod** 与 **Google Colab**。

## 核心能力
- **🎬 Wan 2.2 I2V / 首尾帧 (FLF2V)**：14B MoE FP8 双阶段采样，上传单图自动走 `WanImageToVideo`，上传首+尾两张图自动切换 `WanFirstLastFrameToVideo`，内置 **LightX2V 4 步极速 LoRA** 开关 + 自由叠加多条自定义 LoRA（支持 High / Low / Both 阶段选择）。
- **🎨 Qwen-Image 文生图底模**：中英双语精准出图（含 4 步 Lightning 加速 LoRA），生成的角色/场景图支持**一键「设为 Wan 2.2 首帧 / 尾帧」**。
- **🧩 真·双模式开放工作流**：随时点击右上角「原生 ComfyUI 画布 ↗」进入节点连线界面，或在 Studio 内置的「开放工作流」Tab 直接编辑/导入/执行任意 ComfyUI API JSON。
- **🗂️ 资产库 & 🎛️ 模型/LoRA 下载中心**：生成作品与上传素材按文件夹管理；支持粘贴 HuggingFace / Civitai 链接后台直下 LoRA 与底模（HF 全程免登录，Civitai 可选填 Token）。
- **⚡ 实时遥测**：顶栏 30 分钟 GPU / VRAM / CPU 曲线监控。

## 1. RunPod 一键启动（推荐：RTX 4090 / A100，无内容限制）
在 RunPod 模板中暴露 HTTP 端口 **`7860`**（Wan Studio）与 **`8188`**（ComfyUI 原生画布），启动后执行：
```bash
git clone https://github.com/zachx121/wan-studio.git /workspace/wan-studio
cd /workspace/wan-studio
MODEL_PRESET=wan bash deploy/runpod_start.sh   # 可选 MODEL_PRESET=all 同时拉取 Wan 2.2 + Qwen-Image
```

## 2. Google Colab 一键启动（推荐 A100 / L4）
```python
!git clone https://github.com/zachx121/wan-studio.git /content/wan-studio
!MODEL_PRESET=wan AUTO_STOP_HOURS=3 python3 /content/wan-studio/deploy/colab_launch.py
```

## 3. 本地开发预览（无需 GPU，离线 UI 预览模式）
```bash
python3 -m studio.server
# 访问 http://127.0.0.1:7860
```
