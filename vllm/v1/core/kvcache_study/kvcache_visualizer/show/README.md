# show/ —— 卡④ 逐层填充流程动图（PPT 演示用）

页面里「④ 逐层填充流程（prefill + 1 次 decode · SIM 48 步）」的**逐帧录制**，
48 帧 = 24 步 prefill + 24 步 decode，18.2 秒，循环播放。

## 文件

| 文件 | 内容 | 规格 |
|---|---|---|
| `card4_flow_2048_break.gif` | **故障场景**：blockSize 2048 → K(1) 跨 2 格覆盖 ssm(2)∪ssm(3) → decode 反咬 → NaN → 输出 `1!!!!!!!!!` | 1400×738 · 48 帧 · 18.2s · 5.0 MB |
| `card4_flow_2048_break.mp4` | 同上，视频版（更清晰、体积 1/4） | 2014×1062 · H.264 · 30fps · 1.4 MB |
| `card4_flow_1024_safe.gif` | **对照组**：blockSize 1024 → K(1) 只占 1 格、与 ssm 同步进 → 零覆盖 → 输出 `1+14=15` | 1400×738 · 48 帧 · 18.2s · 4.9 MB |
| `card4_flow_1024_safe.mp4` | 同上，视频版 | 2014×1062 · H.264 · 30fps · 1.1 MB |
| `card4_capture.py` | 采帧脚本：连浏览器 CDP，驱动卡④滑杆逐格推进截图 | — |
| `card4_animate.py` | 合成脚本：PNG 序列 → GIF（逐帧时长）+ MP4（时长精确） | — |

## 放进 PPT

- **GIF**：直接拖进幻灯片，放映（F5）时自动循环，无需点击；编辑视图里是静态的。
- **MP4**：`插入 → 视频 → 此设备`，再把「视频格式 → 开始」设为**自动**。
  文字比 GIF 锐利，体积只有 1/4；老版本 Office / 网页预览里可能不播放。
- **建议两页对照**：先 1024 绿版（安全），再 2048 红版（故障）——
  唯一变量是 blockSize，因果链一眼可见。
- 要现场交互：打开 `http://localhost:8000/` → Hybrid 混合 · qwen35 → 卡④，
  有 `▶ 播放`（800ms/步）、`⏭ 跳 decode`、1024/2048 切换。

## 重新生成

前置：页面服务在跑（`backend_fastapi/` 下 `python main.py serve`），
且浏览器 CDP 端口可连（默认 49432；`--port` 可换）。

```powershell
# 在 kvcache_visualizer/ 下
python show/card4_capture.py _frames --bs 2048     # 或 --bs 1024 / --mode REAL
python show/card4_animate.py _frames show/card4_flow_2048_break.gif show/card4_flow_2048_break.mp4
```

节奏可调：`--hold-first 900 --step-ms 320 --hold-last 2600`；
画幅可调：`--gif-width 1400 --mp4-width 2014`。中间帧目录 `_frames/`（约 13 MB）用完可删。

依赖：`pillow`、`imageio-ffmpeg`、`websockets`（装在 `vide` 环境即可）。

## 制作原理

不重绘任何图元——直接连 DSH 浏览器的 CDP 端口，在真实页面里把卡④的
`#q35fRange` 滑杆推到 0..47，每步 `Page.captureScreenshot` 裁剪卡片区域（2× 采样后缩放）。
所以每帧就是页面当时的真实渲染：badge、红斜纹覆盖、▛▟ 反咬标记、日志逐条出现、
末帧的红/绿终态横幅，全是页面自己画的。

为让 48 帧等高等宽（否则播放时外框抖动、早期帧会漏出下一张卡），
采帧前会临时注入 CSS 把日志区（212 px）与终态横幅槽位（34 px）的高度钉住，
仅影响截图，不改动仓库里的前端源码。
