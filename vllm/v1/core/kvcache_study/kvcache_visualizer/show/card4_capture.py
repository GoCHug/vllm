"""card4_capture.py — 把卡④「逐层填充流程（SIM 48 步）」逐帧截下来变成 PNG 序列。

思路：直接连 DSH 浏览器(Edge headless)的 CDP 端口，在页面里驱动卡④的
`#q35fRange` 滑杆走 0..47 步，每步用 Page.captureScreenshot 裁剪卡片区域。
这样拿到的是页面真实渲染结果（与屏幕上看到的一致），不用重画任何图元。

用法（vide 环境，在 kvcache_visualizer/ 下执行）：
    python show/card4_capture.py _frames                      # 2048 故障场景(默认)
    python show/card4_capture.py _frames --bs 1024            # 1024 安全场景
    python show/card4_capture.py _frames --port 65360 --url http://localhost:8000/

输出：<输出目录>/f000.png ... f047.png + rect.json（卡片在页面里的坐标）
"""

import argparse
import base64
import json
import math
import pathlib
import sys
import time
import urllib.parse
import urllib.request

from websockets.sync.client import connect

NPREF, NDEC = 24, 24
NSTEP = NPREF + NDEC  # 48


class CDP:
    """极简 CDP 客户端：只发命令、按 id 等结果，事件一律丢弃。"""

    def __init__(self, ws):
        self.ws = ws
        self._id = 0

    def send(self, method, **params):
        self._id += 1
        self.ws.send(json.dumps({"id": self._id, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") != self._id:
                continue  # 事件或别的响应，忽略
            if "error" in msg:
                raise RuntimeError(f"{method}: {msg['error']}")
            return msg.get("result", {})

    def js(self, expr):
        r = self.send("Runtime.evaluate", expression=expr, returnByValue=True)
        if r.get("exceptionDetails"):
            raise RuntimeError(f"JS 异常: {r['exceptionDetails']}")
        return r["result"].get("value")


def new_tab(port, url):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/json/new?{urllib.parse.quote(url, safe='')}",
        method="PUT",
    )
    return json.load(urllib.request.urlopen(req, timeout=15))


def close_tab(port, tid):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/json/close/{tid}", timeout=10)
    except Exception:
        pass


SETUP_JS = """
(() => {
  const tab = [...document.querySelectorAll('#navTabs button')]
                .find(b => b.textContent.includes('qwen35'));
  if (!tab) return 'no-tab';
  tab.click();
  return 'tab-ok';
})()
"""

def pick_js(bs, mode):
    """切到指定 blockSize / 模式（1024=安全对齐, 2048=K(1) 跨格覆盖的故障场景）。"""
    return f"""
(() => {{
  let card = document.getElementById('q35CardFlow');
  if (!card) return 'no-card';
  const b = card.querySelector('[data-bs="{bs}"]');
  if (b) b.click();
  card = document.getElementById('q35CardFlow');
  const m = card.querySelector('[data-md="{mode}"]');
  if (m) m.click();
  card = document.getElementById('q35CardFlow');
  if (!card) return 'no-card';
  const on = card.querySelector('[data-bs].on');
  return 'ready bs=' + (on ? on.textContent : '?');
}})()
"""

MEASURE_JS = """
(() => {
  const c = document.getElementById('q35CardFlow');
  const r = c.getBoundingClientRect();
  return JSON.stringify({
    x: r.x + window.scrollX, y: r.y + window.scrollY,
    w: r.width, h: r.height,
    text: (document.getElementById('q35fHead') || {}).textContent || ''
  });
})()
"""


def step_js(i):
    return f"""
(() => {{
  const r = document.getElementById('q35fRange');
  r.value = {i};
  r.dispatchEvent(new Event('input', {{bubbles: true}}));
  return (document.getElementById('q35fProg')||{{}}).textContent || '';
}})()
"""


def pin_height_js(h):
    """兜底：把卡④的最小高度钉死，让 48 帧裁剪框恒定。"""
    return f"""
(() => {{
  let s = document.getElementById('card4-pin');
  if (!s) {{
    s = document.createElement('style');
    s.id = 'card4-pin';
    document.head.appendChild(s);
  }}
  s.textContent = '#q35CardFlow {{ min-height: {h}px; }}';
  return 'pinned {h}px';
}})()
"""


def fix_layout_js():
    """把随步骤增长的容器高度固定下来，卡片自然等高、且不留大片空卡片：

    - #q35fLog 是最近 10 条事件的列表，早先步骤条目少 → 高度只有几十像素；
    - #q35fBanner 只在第 48 步出现 → 会顶高卡片。
    两者都钉住后，日志在自己框内从空长满，卡片外框全程不动。
    """
    return """
(() => {
  let s = document.getElementById('card4-fix');
  if (!s) {
    s = document.createElement('style');
    s.id = 'card4-fix';
    document.head.appendChild(s);
  }
  s.textContent = `
    #q35fLog { height: 212px; overflow: hidden; }
    #q35fBanner { min-height: 34px; }
  `;
  return 'layout-fixed';
})()
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--port", type=int, default=49432)
    ap.add_argument("--url", default="http://localhost:8000/")
    ap.add_argument("--only", default="", help="只截这些步, 逗号分隔(调试用)")
    ap.add_argument("--settle", type=float, default=0.14, help="每步等待渲染秒数")
    ap.add_argument("--bs", default="2048", choices=["1024", "2048"],
                    help="1024=安全对齐 / 2048=K(1) 跨格覆盖(默认, 故障场景)")
    ap.add_argument("--mode", default="SIM", choices=["SIM", "REAL"])
    args = ap.parse_args()

    out = pathlib.Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    only = {int(x) for x in args.only.split(",") if x.strip()} if args.only else None

    tab = new_tab(args.port, args.url)
    tid, ws_url = tab["id"], tab["webSocketDebuggerUrl"]
    print(f"[cdp] tab={tid}")
    try:
        with connect(ws_url, max_size=64 * 1024 * 1024) as ws:
            c = CDP(ws)
            c.send("Page.enable")
            c.send("Runtime.enable")
            # 固定视口 + dpr=1，截图再用 scale=2 放大，保证文字锐利
            c.send("Emulation.setDeviceMetricsOverride",
                   width=1440, height=1000, deviceScaleFactor=1, mobile=False)
            c.send("Page.navigate", url=args.url)
            time.sleep(4.0)  # 等 Vue 挂载 + manifest 拉取 + 首屏渲染

            title = c.js("document.title")
            print(f"[page] {title}")

            print(f"[setup] tab: {c.js(SETUP_JS)}")
            time.sleep(1.2)
            print(f"[setup] card: {c.js(pick_js(args.bs, args.mode))}")
            time.sleep(0.8)

            # 卡④高度会随日志条/终态横幅增长：先把这两处钉住，让外框全程等高。
            print(f"[layout] {c.js(fix_layout_js())}")
            time.sleep(0.2)
            c.js(step_js(NSTEP - 1))
            time.sleep(0.35)
            h_last = json.loads(c.js(MEASURE_JS))["h"]
            c.js(step_js(0))
            time.sleep(0.35)
            rect = json.loads(c.js(MEASURE_JS))
            if abs(rect["h"] - h_last) > 1:
                # 兜底：仍有高度差就退回到钉最小高度
                c.js(pin_height_js(math.ceil(max(rect["h"], h_last))))
                time.sleep(0.35)
                rect = json.loads(c.js(MEASURE_JS))
                print(f"[layout] fallback min-height={rect['h']:.0f}")
            print(f"[rect] x={rect['x']:.0f} y={rect['y']:.0f} "
                  f"w={rect['w']:.0f} h={rect['h']:.0f} (末步 {h_last:.0f})")
            clip = {"x": rect["x"], "y": rect["y"],
                    "width": rect["w"], "height": rect["h"], "scale": 2}

            steps = range(NSTEP) if only is None else sorted(only)
            for i in steps:
                prog = c.js(step_js(i))
                time.sleep(args.settle)
                shot = c.send("Page.captureScreenshot", format="png", clip=clip,
                              captureBeyondViewport=True)
                (out / f"f{i:03d}.png").write_bytes(base64.b64decode(shot["data"]))
                if i % 8 == 0 or i == NSTEP - 1:
                    print(f"[frame] {i:02d} -> {prog}")
            (out / "rect.json").write_text(json.dumps(rect, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
            print(f"[done] {len(list(out.glob('f*.png')))} frames -> {out}")
    finally:
        close_tab(args.port, tid)


if __name__ == "__main__":
    sys.exit(main())
