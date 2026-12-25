"""Core ASCII art rendering engine derived from EXP_Python.py."""

from __future__ import annotations

import base64
import html
import io
import json
import math
from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_CHARS = " .:;i!+*oxOX#%MW@"

_ARANGE_256 = np.arange(256, dtype=np.float64)
_GAMMA_07_LUT = np.rint(255 * (_ARANGE_256 / 255.0) ** 0.7).astype(np.uint8)

CHAR_PRESETS: dict[str, str] = {
    "Classic (Default)": DEFAULT_CHARS,
    "Detailed": " .'`^\",:;Il!i><~+_-?][}{1)(|\\/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "Blocks": " ░▒▓█",
    "Compact": " .:-=+*#%@",
    "Binary": " 01",
    "Matrix": " .,:;+*?%S#@",
}


@dataclass
class AsciiFrame:
    """Single rendered ASCII frame."""

    lines: list[str]
    rgb: np.ndarray | None  # Shape (rows, cols, 3) uint8 in RGB order, or None for mono

    @property
    def cols(self) -> int:
        return len(self.lines[0]) if self.lines else 0

    @property
    def rows(self) -> int:
        return len(self.lines)

    def to_plain_text(self) -> str:
        return "\n".join(self.lines)


def validate_chars(chars: str) -> str:
    """Validate and return ASCII character ramp."""
    if len(chars) < 2:
        raise ValueError("Character palette must contain at least 2 characters.")
    if not chars.isascii() or not chars.isprintable():
        raise ValueError("Character palette must contain only printable ASCII characters.")
    return chars


def build_palette(chars: str, invert: bool = False) -> np.ndarray:
    """Build a 256-entry lookup table from dark to bright (uint8 for ASCII, U1 for Unicode)."""
    if len(chars) < 2:
        raise ValueError("Character palette must contain at least 2 characters.")
    ramp = chars[::-1] if invert else chars
    indices = np.linspace(0, len(ramp) - 1, 256).round().astype(int)
    if ramp.isascii():
        return np.frombuffer(ramp.encode("ascii"), dtype=np.uint8)[indices]
    return np.array(list(ramp), dtype="U1")[indices]


def render_ascii_frame(
    frame_bgr: np.ndarray,
    palette: np.ndarray,
    width: int = 100,
    max_height: int | None = None,
    aspect: float = 2.0,
    levels: list[np.ndarray] | None = None,
    fill: bool = False,
    color: bool = True,
) -> AsciiFrame:
    """Convert a BGR OpenCV frame into an AsciiFrame."""
    if width < 1:
        raise ValueError("Width must be at least 1.")
    if not math.isfinite(aspect) or aspect <= 0:
        raise ValueError("Aspect ratio must be a positive finite number.")

    h, w = frame_bgr.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Empty frame received.")

    if fill and max_height is not None and max_height > 0:
        ratio = width / (max_height * aspect)
        cw = min(w, max(1, round(h * ratio)))
        ch = min(h, max(1, round(w / ratio)))
        x, y = (w - cw) // 2, (h - ch) // 2
        frame_bgr = frame_bgr[y : y + ch, x : x + cw]
        size = (width, max_height)
    else:
        if max_height is not None and max_height > 0:
            scale = min(width / w, aspect * max_height / h)
        else:
            scale = width / w
        size = (max(1, round(w * scale)), max(1, round(h * scale / aspect)))

    small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    # Smooth the black and white points across frames to avoid flickering.
    low, high = np.percentile(gray, [1, 99])
    target = np.array([min(low, 65.0), max(high, 190.0)], dtype=np.float64)
    if levels is not None:
        if levels:
            target = 0.85 * levels[0] + 0.15 * target
        levels[:] = [target]
    low, high = target

    if high <= low + 1e-6:
        high = low + 1.0

    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    sharp = cv2.addWeighted(gray, 1.75, blur, -0.75, 0)
    tone = np.clip((_ARANGE_256 - low) / (high - low), 0, 1)
    mapped_gray = np.rint(255 * (tone ** 0.85)).astype(np.uint8)[sharp]

    glyphs = palette[mapped_gray]
    cols = size[0]
    if glyphs.dtype == np.uint8:
        flat = glyphs.tobytes().decode("ascii")
        lines = [flat[i : i + cols] for i in range(0, len(flat), cols)]
    else:
        lines = ["".join(row.tolist()) for row in glyphs]

    rgb_out: np.ndarray | None = None
    if color:
        bgr_boosted = cv2.LUT(small, _GAMMA_07_LUT)
        rgb_out = cv2.cvtColor(bgr_boosted, cv2.COLOR_BGR2RGB)

    return AsciiFrame(lines=lines, rgb=rgb_out)


def frame_to_html(
    ascii_frame: AsciiFrame,
    invert: bool = False,
    font_size_px: int = 10,
    mono_color: str | None = None,
) -> str:
    """Render an AsciiFrame as styled HTML <pre> with run-length color grouping."""
    bg = "#f8fafc" if invert else "#0b0f17"
    default_fg = mono_color or ("#0f172a" if invert else "#38bdf8")

    if ascii_frame.rgb is None:
        escaped = html.escape(ascii_frame.to_plain_text())
        return (
            f'<pre style="background:{bg};color:{default_fg};margin:0;padding:12px;'
            f"font-family:'JetBrains Mono','Fira Code','Cascadia Mono',Consolas,monospace;"
            f'font-size:{font_size_px}px;line-height:1.15;overflow-x:auto;'
            f'border-radius:10px;border:1px solid rgba(148,163,184,0.2);">{escaped}</pre>'
        )

    html_lines: list[str] = []
    rgb = ascii_frame.rgb
    for r_idx, line in enumerate(ascii_frame.lines):
        row_rgb = rgb[r_idx]
        spans: list[str] = []
        run_color: tuple[int, int, int] | None = None
        run_chars: list[str] = []

        for c_idx, ch in enumerate(line):
            if ch == " ":
                cur_color = None
            else:
                r, g, b = int(row_rgb[c_idx, 0]), int(row_rgb[c_idx, 1]), int(row_rgb[c_idx, 2])
                cur_color = (r, g, b)

            if cur_color == run_color:
                run_chars.append(ch)
            else:
                if run_chars:
                    text = html.escape("".join(run_chars))
                    if run_color is None:
                        spans.append(text)
                    else:
                        spans.append(
                            f'<span style="color:rgb({run_color[0]},{run_color[1]},{run_color[2]})">{text}</span>'
                        )
                run_color = cur_color
                run_chars = [ch]

        if run_chars:
            text = html.escape("".join(run_chars))
            if run_color is None:
                spans.append(text)
            else:
                spans.append(
                    f'<span style="color:rgb({run_color[0]},{run_color[1]},{run_color[2]})">{text}</span>'
                )

        html_lines.append("".join(spans))

    body = "\n".join(html_lines)
    return (
        f'<pre style="background:{bg};color:{default_fg};margin:0;padding:12px;'
        f"font-family:'JetBrains Mono','Fira Code','Cascadia Mono',Consolas,monospace;"
        f'font-size:{font_size_px}px;line-height:1.15;overflow-x:auto;'
        f'border-radius:10px;border:1px solid rgba(148,163,184,0.2);">{body}</pre>'
    )


def frames_to_canvas_payload(
    frames: list[AsciiFrame],
    fps: float,
    invert: bool = False,
    aspect: float = 2.0,
) -> dict:
    """Serialize ASCII frames into a compact JSON-serializable payload for HTML5 Canvas playback."""
    if not frames:
        raise ValueError("No frames to serialize.")

    cols = frames[0].cols
    rows = frames[0].rows
    color = frames[0].rgb is not None

    encoded_frames: list[dict] = []
    for frame in frames:
        item: dict = {"t": frame.lines}
        if color and frame.rgb is not None:
            item["c"] = base64.b64encode(frame.rgb.tobytes()).decode("ascii")
        encoded_frames.append(item)

    return {
        "cols": cols,
        "rows": rows,
        "fps": fps,
        "color": color,
        "invert": invert,
        "aspect": aspect,
        "frames": encoded_frames,
    }


def build_canvas_player_html(payload: dict, height_px: int = 560, standalone: bool = False) -> str:
    """Build an interactive HTML5 Canvas ASCII video player."""
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    bg = "#f8fafc" if payload["invert"] else "#0b0f17"
    panel_bg = "#e2e8f0" if payload["invert"] else "#111827"
    text_col = "#0f172a" if payload["invert"] else "#e5e7eb"
    border_col = "rgba(15,23,42,0.15)" if payload["invert"] else "rgba(148,163,184,0.22)"
    mono_fg = "#0f172a" if payload["invert"] else "#38bdf8"

    wrapper_open = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>ASCII Video Player</title></head><body style='margin:0;padding:16px;"
        f"background:{bg};color:{text_col};font-family:system-ui,-apple-system,sans-serif;'>"
        if standalone
        else ""
    )
    wrapper_close = "</body></html>" if standalone else ""

    return f"""{wrapper_open}
<div id="ascii-player-root" style="display:flex;flex-direction:column;gap:10px;width:100%;box-sizing:border-box;color:{text_col};font-family:system-ui,-apple-system,sans-serif;">
  <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:10px 12px;background:{panel_bg};border:1px solid {border_col};border-radius:10px;">
    <button id="btn-play" style="padding:6px 14px;border-radius:7px;border:none;background:#2563eb;color:#fff;font-weight:600;cursor:pointer;">Pause</button>
    <button id="btn-restart" style="padding:6px 10px;border-radius:7px;border:1px solid {border_col};background:transparent;color:{text_col};cursor:pointer;">Restart</button>
    <input id="scrubber" type="range" min="0" max="0" value="0" style="flex:1;min-width:140px;cursor:pointer;">
    <span id="frame-label" style="font-variant-numeric:tabular-nums;font-size:13px;min-width:95px;text-align:right;">0 / 0</span>
    <label style="display:flex;align-items:center;gap:5px;font-size:13px;">
      <input id="chk-loop" type="checkbox" checked> Loop
    </label>
    <button id="btn-fs" style="padding:6px 10px;border-radius:7px;border:1px solid {border_col};background:transparent;color:{text_col};cursor:pointer;">Fullscreen</button>
  </div>
  <div id="canvas-wrap" style="background:{bg};border:1px solid {border_col};border-radius:10px;padding:8px;overflow:auto;max-height:{max(260, height_px - 80)}px;text-align:center;">
    <canvas id="ascii-canvas" style="display:block;margin:0 auto;max-width:100%;height:auto;"></canvas>
  </div>
</div>
<script>
(function() {{
  const data = {payload_json};
  const canvas = document.getElementById("ascii-canvas");
  const ctx = canvas.getContext("2d", {{ alpha: false }});
  const btnPlay = document.getElementById("btn-play");
  const btnRestart = document.getElementById("btn-restart");
  const btnFs = document.getElementById("btn-fs");
  const scrubber = document.getElementById("scrubber");
  const frameLabel = document.getElementById("frame-label");
  const chkLoop = document.getElementById("chk-loop");
  const wrap = document.getElementById("canvas-wrap");

  const total = data.frames.length;
  scrubber.max = Math.max(0, total - 1);

  const cellW = 8;
  const cellH = Math.max(8, Math.round(cellW * data.aspect));
  canvas.width = data.cols * cellW;
  canvas.height = data.rows * cellH;

  // Decode base64 RGB frames lazily and cache Uint8Array
  const decodedRgb = new Array(total);
  function getRgb(idx) {{
    if (!data.color) return null;
    if (!decodedRgb[idx]) {{
      const bin = atob(data.frames[idx].c);
      const arr = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
      decodedRgb[idx] = arr;
    }}
    return decodedRgb[idx];
  }}

  const bgColor = "{bg}";
  const monoColor = "{mono_fg}";
  const fontSize = Math.max(7, Math.min(Math.round(cellW / 0.6), Math.round(cellH * 0.9)));
  const fontSpec = "bold " + fontSize + "px 'JetBrains Mono', 'Fira Code', Consolas, monospace";

  let current = 0;
  let playing = true;
  let lastTime = performance.now();
  const frameMs = 1000 / Math.max(0.5, data.fps);

  function drawFrame(idx) {{
    const frame = data.frames[idx];
    const rgb = getRgb(idx);
    ctx.fillStyle = bgColor;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.font = fontSpec;
    ctx.textBaseline = "top";

    if (!rgb) {{
      ctx.fillStyle = monoColor;
      for (let r = 0; r < data.rows; r++) {{
        const line = frame.t[r];
        for (let c = 0; c < line.length; c++) {{
          const ch = line[c];
          if (ch !== " ") ctx.fillText(ch, c * cellW, r * cellH);
        }}
      }}
    }} else {{
      let p = 0;
      let pr = -1, pg = -1, pb = -1;
      for (let r = 0; r < data.rows; r++) {{
        const line = frame.t[r];
        const y = r * cellH;
        for (let c = 0; c < line.length; c++) {{
          const ch = line[c];
          if (ch !== " ") {{
            const cr = rgb[p], cg = rgb[p + 1], cb = rgb[p + 2];
            if (cr !== pr || cg !== pg || cb !== pb) {{
              ctx.fillStyle = "rgb(" + cr + "," + cg + "," + cb + ")";
              pr = cr; pg = cg; pb = cb;
            }}
            ctx.fillText(ch, c * cellW, y);
          }}
          p += 3;
        }}
      }}
    }}
    scrubber.value = idx;
    frameLabel.textContent = (idx + 1) + " / " + total;
  }}

  function tick(now) {{
    if (playing && total > 1) {{
      if (now - lastTime >= frameMs) {{
        lastTime = now - ((now - lastTime) % frameMs);
        if (current + 1 < total) {{
          current += 1;
          drawFrame(current);
        }} else if (chkLoop.checked) {{
          current = 0;
          drawFrame(current);
        }} else {{
          playing = false;
          btnPlay.textContent = "Play";
        }}
      }}
    }}
    requestAnimationFrame(tick);
  }}

  btnPlay.addEventListener("click", () => {{
    if (!playing && current >= total - 1) current = 0;
    playing = !playing;
    lastTime = performance.now();
    btnPlay.textContent = playing ? "Pause" : "Play";
  }});

  btnRestart.addEventListener("click", () => {{
    current = 0;
    lastTime = performance.now();
    drawFrame(current);
    if (!playing) {{
      playing = true;
      btnPlay.textContent = "Pause";
    }}
  }});

  scrubber.addEventListener("input", (e) => {{
    current = parseInt(e.target.value, 10) || 0;
    drawFrame(current);
  }});

  btnFs.addEventListener("click", () => {{
    if (!document.fullscreenElement) {{
      wrap.requestFullscreen?.();
    }} else {{
      document.exitFullscreen?.();
    }}
  }});

  drawFrame(0);
  if (total <= 1) {{
    playing = false;
    btnPlay.textContent = "Static";
    btnPlay.disabled = true;
  }}
  requestAnimationFrame(tick);
}})();
</script>
{wrapper_close}"""


def wrap_standalone_html(player_html: str, invert: bool = False) -> str:
    """Wrap an embedded player snippet as a standalone downloadable HTML document."""
    bg = "#f8fafc" if invert else "#0b0f17"
    text_col = "#0f172a" if invert else "#e5e7eb"
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>ASCII Video Player</title></head><body style='margin:0;padding:16px;"
        f"background:{bg};color:{text_col};font-family:system-ui,-apple-system,sans-serif;'>"
        f"{player_html}</body></html>"
    )


def export_ascii_gif(
    frames: Iterable[AsciiFrame],
    fps: float,
    invert: bool = False,
    aspect: float = 2.0,
    cell_w: int = 7,
) -> bytes:
    """Render AsciiFrames to an animated GIF (or static GIF for 1 frame) using Pillow."""
    pil_frames: list[Image.Image] = []
    bg = (248, 250, 252) if invert else (11, 15, 23)
    mono_fg = (15, 23, 42) if invert else (56, 189, 248)
    cell_h = max(8, round(cell_w * aspect))
    font_size = max(8, min(round(cell_w / 0.6), round(cell_h * 0.9)))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()

    for frame in frames:
        img_w = max(1, frame.cols * cell_w)
        img_h = max(1, frame.rows * cell_h)
        canvas = Image.new("RGB", (img_w, img_h), bg)
        draw = ImageDraw.Draw(canvas)

        for r_idx, line in enumerate(frame.lines):
            y = r_idx * cell_h
            for c_idx, ch in enumerate(line):
                if ch == " ":
                    continue
                if frame.rgb is not None:
                    r, g, b = (
                        int(frame.rgb[r_idx, c_idx, 0]),
                        int(frame.rgb[r_idx, c_idx, 1]),
                        int(frame.rgb[r_idx, c_idx, 2]),
                    )
                    col = (r, g, b)
                else:
                    col = mono_fg
                draw.text((c_idx * cell_w, y), ch, fill=col, font=font)
        pil_frames.append(canvas)

    if not pil_frames:
        raise ValueError("No frames to export.")

    buf = io.BytesIO()
    duration_ms = max(20, int(round(1000.0 / max(1.0, fps))))
    if len(pil_frames) == 1:
        pil_frames[0].save(buf, format="GIF")
    else:
        pil_frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
        )
    return buf.getvalue()


def generate_demo_frames(num_frames: int = 72, width: int = 320, height: int = 180) -> tuple[list[np.ndarray], float]:
    """Generate a vibrant procedural BGR animation for instant out-of-the-box demoing."""
    y_grid, x_grid = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (x_grid / width) * 2.0 - 1.0
    ny = ((y_grid / height) * 2.0 - 1.0) * (height / width)

    frames: list[np.ndarray] = []
    for i in range(num_frames):
        t = (i / num_frames) * 2.0 * math.pi

        # Moving plasma interference pattern
        wave1 = np.sin(nx * 4.5 + t)
        wave2 = np.cos(ny * 5.0 - t * 1.5)
        wave3 = np.sin((nx * 3.0 + ny * 3.0) + t * 2.0)
        plasma = (wave1 + wave2 + wave3) / 3.0

        r = np.clip((0.5 + 0.5 * np.sin(plasma * 2.5 + t)) * 220, 0, 255)
        g = np.clip((0.5 + 0.5 * np.sin(plasma * 2.5 + t + 2.094)) * 220, 0, 255)
        b = np.clip((0.5 + 0.5 * np.sin(plasma * 2.5 + t + 4.188)) * 240, 0, 255)
        frame = np.stack([b, g, r], axis=-1).astype(np.uint8)

        # Shaded orbiting sphere
        cx = int(width * (0.5 + 0.28 * math.cos(t)))
        cy = int(height * (0.5 + 0.22 * math.sin(t * 2.0)))
        radius = int(min(width, height) * 0.22)
        dist_sq = (x_grid - cx) ** 2 + (y_grid - cy) ** 2
        mask = dist_sq <= radius ** 2
        if np.any(mask):
            nz = np.sqrt(np.maximum(0.0, 1.0 - dist_sq[mask] / (radius ** 2)))
            lx = (x_grid[mask] - cx) / radius
            ly = (y_grid[mask] - cy) / radius
            shade = np.clip(0.25 + 0.75 * (lx * -0.45 + ly * -0.55 + nz * 0.7), 0.1, 1.0)
            frame[mask, 0] = np.clip(shade * 255, 0, 255).astype(np.uint8)
            frame[mask, 1] = np.clip(shade * 245, 0, 255).astype(np.uint8)
            frame[mask, 2] = np.clip(shade * 180, 0, 255).astype(np.uint8)

        # Crisp orbiting ring & label
        cv2.circle(frame, (width // 2, height // 2), int(min(width, height) * 0.36), (255, 255, 255), 2)
        cv2.putText(
            frame,
            "ASCII",
            (width // 2 - 42, height // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        frames.append(frame)

    return frames, 24.0
