"""card4_animate.py — 把卡④的 48 帧 PNG 合成为 GIF / MP4（PPT 用）。

节奏：首帧停一下让人看清基线 → 逐帧等速推进 → 末帧长停展示终态与横幅。

用法（vide 环境，在 kvcache_visualizer/ 下执行）：
    python show/card4_capture.py _frames                 # 先采 48 帧
    python show/card4_animate.py _frames show/card4_flow_2048_break.gif show/card4_flow_2048_break.mp4

可调：--hold-first / --step-ms / --hold-last / --gif-width / --mp4-width / --colors
"""

import argparse
import pathlib
import subprocess
import sys

from PIL import Image

import imageio_ffmpeg


def schedule(n, hold_first, step, hold_last):
    """每帧显示时长(ms)：首帧/中间/末帧三段。"""
    if n == 1:
        return [hold_last]
    return [hold_first] + [step] * (n - 2) + [hold_last]


def load_frames(frame_dir, width, colors):
    paths = sorted(pathlib.Path(frame_dir).glob("f*.png"))
    if not paths:
        raise SystemExit(f"{frame_dir} 里没有 f*.png")
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        nh = round(h * width / w)
        im = im.resize((width, nh), Image.LANCZOS)
        imgs.append(im.convert("P", palette=Image.ADAPTIVE, colors=colors))
    return imgs, len(paths)


def write_gif(imgs, durations, out):
    imgs[0].save(out, save_all=True, append_images=imgs[1:],
                 duration=durations, loop=0, optimize=True, disposal=2)
    return pathlib.Path(out)


def write_mp4(frame_dir, durations, out, width, fps=30):
    """ffmpeg concat demuxer：按每帧 duration 拼时间轴，避免长视频被均匀 fps 破坏节奏。"""
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    frame_dir = pathlib.Path(frame_dir).resolve()
    paths = sorted(frame_dir.glob("f*.png"))
    concat = frame_dir / "_concat.txt"
    lines = []
    for p, d in zip(paths, durations):
        lines.append(f"file '{p.as_posix()}'")
        lines.append(f"duration {d / 1000.0:.3f}")
    lines.append(f"file '{paths[-1].as_posix()}'")  # concat 末帧需重复一次
    concat.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
           "-f", "concat", "-safe", "0", "-i", str(concat),
           "-vf", f"scale={width}:-2:flags=lanczos,fps={fps},format=yuv420p",
           "-c:v", "libx264", "-crf", "18", "-preset", "medium",
           "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    return pathlib.Path(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frame_dir")
    ap.add_argument("gif")
    ap.add_argument("mp4", nargs="?")
    ap.add_argument("--hold-first", type=int, default=900)
    ap.add_argument("--step-ms", type=int, default=320)
    ap.add_argument("--hold-last", type=int, default=2600)
    ap.add_argument("--gif-width", type=int, default=1400)
    ap.add_argument("--mp4-width", type=int, default=2014)
    ap.add_argument("--colors", type=int, default=200)
    args = ap.parse_args()

    imgs, n = load_frames(args.frame_dir, args.gif_width, args.colors)
    durations = schedule(n, args.hold_first, args.step_ms, args.hold_last)
    total = sum(durations) / 1000.0
    print(f"[frames] {n} · {imgs[0].size[0]}x{imgs[0].size[1]} · 总时长 {total:.1f}s")

    gif = write_gif(imgs, durations, args.gif)
    print(f"[gif] {gif}  {gif.stat().st_size / 1e6:.2f} MB")

    if args.mp4:
        mp4 = write_mp4(args.frame_dir, durations, args.mp4, args.mp4_width)
        print(f"[mp4] {mp4}  {mp4.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    sys.exit(main())
