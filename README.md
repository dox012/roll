# ⚪ roll - 视频滚动文档提取工具

从屏幕录制的滚动视频中提取文档文字内容，输出为 Markdown。适用于飞书等因权限限制无法直接复制的文档。

## 原理

```
录屏视频 ──→ PyAV 抽帧 ──→ SSIM 去重 ──→ 分批送视觉大模型 ──→ Markdown
           (每1秒取1帧)   (跳过没滚动的帧)   (5帧一批，视觉去重)
```

整个流程分为四个阶段：

### 1. 抽帧 (`video_reader.py`)

用 PyAV 解码视频，按时间间隔（默认 1 秒）等距采样帧。可选 `--crop` 裁剪掉浏览器边栏/工具栏等无关区域，裁剪坐标会自动 clamp 到帧尺寸范围内。

### 2. 去重 (`frame_selector.py`)

相邻帧通过 SSIM（结构相似度）对比。滚动暂停时画面几乎不变，SSIM 接近 1.0，这些帧直接跳过。只有 SSIM 低于阈值（默认 0.97，说明页面发生了滚动）的帧才保留。为了加速，对比前先将帧缩小到 1/4 分辨率。

### 3. 批量 OCR (`ocr_engine.py`)

这是核心步骤。保留下来的帧按每 5 帧一批发送给视觉大模型（Claude / Gemini 等），利用其视觉能力：

- **一次看多张截图**：模型同时看到一批连续截图，能直观识别哪些内容是重叠的
- **视觉级去重**：比文本级 diff 去重准确得多，因为大模型直接"看到"相同内容出现在不同帧中
- **保留格式**：Prompt 要求保持标题、列表、代码块等原始格式
- **跨批次衔接**：每批处理时传入上一批末尾 1500 字符作为上下文，避免批次之间重复；相邻批次共享 1 帧作为视觉衔接

### 4. 输出

所有批次结果拼接，写入 Markdown 文件。

## 安装

```bash
pip install -r requirements.txt
```

配置 API：复制 `.env.example` 为 `.env` 并填入你的配置，程序启动时会自动加载。

工具同时支持 **OpenAI 兼容**接口（如用 Gemini/Qwen 等做视觉 OCR）和 **Anthropic** 接口，由 4 个统一字段控制：

```bash
cp .env.example .env
# 然后编辑 .env：
# PROVIDER=openai                              # openai 或 anthropic
# BASE_URL=https://api.llm.mioffice.cn/v1
# API_KEY=sk-xxx
# MODEL=vertex_ai/gemini-3.1-pro-preview
```

| 字段 | 说明 |
|------|------|
| `PROVIDER` | 请求协议：`openai`（`/chat/completions`）或 `anthropic`（`/messages`） |
| `BASE_URL` | API 地址 |
| `API_KEY` | API 密钥 |
| `MODEL` | 模型名（Gemini 经 OpenAI 网关时需带 `vertex_ai/` 前缀） |

字段名也接受 `LLM_` 前缀（如 `LLM_API_KEY`），以及旧的 `ANTHROPIC_API_KEY` / `ANTHROPIC_BASE_URL` / `CLAUDE_MODEL`，作为回退仍可用。环境变量优先级高于 `.env`。

> **模型选择建议**：中文文档 OCR 实测中，`claude-opus-4-8`、`claude-sonnet-4-6` 与 `vertex_ai/gemini-3.1-pro-preview` 准确率最高。flash 档（如 `gemini-2.5-flash`）速度快但易出现识别错误甚至编造内容，重要文档不建议使用。

## 使用

```bash
# 基本用法：录屏视频 → 同名 .md 文件
python main.py -i recording.mp4

# 指定输出路径
python main.py -i recording.mp4 -o output.md

# 裁剪掉飞书侧边栏（需根据实际分辨率调整）
python main.py -i recording.mp4 --crop 200,80,1400,900

# 详细输出
python main.py -i recording.mp4 -v
```

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-i, --input` | 必填 | 视频文件路径 |
| `-o, --output` | `<输入文件名>.md` | 输出文件路径 |
| `--interval` | `1.0` | 采样间隔（秒），越小帧越多、越精细但 API 调用越多 |
| `--ssim-threshold` | `0.97` | SSIM 去重阈值，越高保留的帧越多 |
| `--crop` | 无 | 裁剪区域 `x,y,w,h`，用于去掉 UI 边框 |
| `--batch-size` | `5` | 每次 API 调用处理的帧数 |
| `-v, --verbose` | 否 | 显示逐帧处理进度 |

## 录屏建议

- **匀速缓慢滚动**，让每一屏内容至少停留 1-2 秒
- 分辨率越高文字越清晰，识别越准
- 如果文档有侧边栏/评论栏，用 `--crop` 裁掉或录屏前收起
