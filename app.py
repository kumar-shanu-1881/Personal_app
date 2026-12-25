"""Streamlit web application for converting videos and images into colored ASCII art."""

from __future__ import annotations

import hashlib
import io
import math
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps, ImageSequence

from ascii_engine import (
    CHAR_PRESETS,
    DEFAULT_CHARS,
    AsciiFrame,
    build_canvas_player_html,
    build_palette,
    export_ascii_gif,
    frame_to_html,
    frames_to_canvas_payload,
    generate_demo_frames,
    render_ascii_frame,
    wrap_standalone_html,
)

st.set_page_config(
    page_title="ASCII Video Studio",
    page_icon="🎞️",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
      .ascii-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(37, 99, 235, 0.16);
        color: #60a5fa;
        border: 1px solid rgba(96, 165, 250, 0.35);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _resize_max_dim(frame_bgr: np.ndarray, max_dim: int = 360) -> np.ndarray:
    """Downscale oversized frames before caching to stay fast and memory-light."""
    h, w = frame_bgr.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return frame_bgr
    scale = max_dim / largest
    return cv2.resize(
        frame_bgr,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _encode_preview_jpeg(frame_bgr: np.ndarray) -> bytes:
    """Encode a fast JPEG thumbnail via OpenCV for the Frame Inspector tab."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if ok:
        return buf.tobytes()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    bio = io.BytesIO()
    Image.fromarray(rgb).save(bio, format="JPEG", quality=75)
    return bio.getvalue()


def _decode_gif_frames(gif_bytes: bytes, max_frames: int) -> tuple[list[np.ndarray], float, int]:
    """Decode animated or static GIF bytes reliably via Pillow."""
    with Image.open(io.BytesIO(gif_bytes)) as im:
        durations: list[int] = []
        frames: list[np.ndarray] = []
        total_src = getattr(im, "n_frames", 1)
        step = max(1, math.ceil(total_src / max_frames))

        for idx, page in enumerate(ImageSequence.Iterator(im)):
            if idx % step != 0:
                continue
            if len(frames) >= max_frames:
                break
            durations.append(int(page.info.get("duration", im.info.get("duration", 80)) or 80))
            rgb = np.array(page.convert("RGB"), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            frames.append(_resize_max_dim(bgr))

    if not frames:
        raise ValueError("No readable frames found in the GIF.")

    avg_ms = sum(durations) / len(durations) if durations else 80.0
    fps = 1000.0 / max(20.0, avg_ms)
    return frames, fps, total_src


def _decode_video_frames(
    video_bytes: bytes,
    suffix: str,
    max_frames: int,
    target_fps_cap: float,
) -> tuple[list[np.ndarray], float, int]:
    """Decode video bytes into sampled BGR frames, effective FPS, and total source frames."""
    if suffix.lower() == ".gif":
        return _decode_gif_frames(video_bytes, max_frames=max_frames)

    tmp_path = ""
    cap = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video. Try MP4, WebM, MOV, AVI, or GIF.")

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(src_fps) or src_fps <= 0 or src_fps > 120:
            src_fps = 24.0

        total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Sample frames to stay within target_fps_cap and max_frames for cloud efficiency
        step = max(1, int(round(src_fps / target_fps_cap))) if src_fps > target_fps_cap else 1
        effective_fps = src_fps / step

        frames: list[np.ndarray] = []
        idx = 0
        while len(frames) < max_frames:
            if idx % step != 0:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(_resize_max_dim(frame))
            idx += 1

        if not frames:
            raise ValueError("No readable video frames found.")

        return frames, effective_fps, max(total_est, idx)
    finally:
        if cap is not None:
            cap.release()
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _decode_image_frame(image_bytes: bytes) -> list[np.ndarray]:
    """Decode uploaded image bytes (with EXIF orientation support) into a BGR frame."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            im = ImageOps.exif_transpose(im)
            rgb = np.array(im.convert("RGB"), dtype=np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return [_resize_max_dim(bgr)]
    except Exception:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode the uploaded image. Try PNG, JPG, WEBP, or BMP.")
        return [_resize_max_dim(img)]


@st.cache_data(show_spinner=False, max_entries=1)
def decode_media_cached(
    source_key: str,
    _media_bytes: bytes | None,
    suffix: str,
    is_image: bool,
    max_frames: int,
    target_fps_cap: float,
) -> tuple[list[np.ndarray], float, int]:
    """Decode & cache compact source frames separately so style tweaks don't re-decode video."""
    if source_key == "demo":
        raw_frames, base_fps = generate_demo_frames(num_frames=min(max_frames, 72))
        return raw_frames, base_fps, len(raw_frames)
    if is_image:
        assert _media_bytes is not None
        return _decode_image_frame(_media_bytes), 1.0, 1
    assert _media_bytes is not None
    return _decode_video_frames(_media_bytes, suffix=suffix, max_frames=max_frames, target_fps_cap=target_fps_cap)


@st.cache_data(show_spinner=False, max_entries=2)
def render_ascii_cached(
    source_key: str,
    _raw_frames: list[np.ndarray],
    width: int,
    max_height: int | None,
    aspect: float,
    chars: str,
    invert: bool,
    fill: bool,
    color: bool,
    max_frames: int,
    target_fps_cap: float,
) -> list[AsciiFrame]:
    """Convert decoded BGR frames into AsciiFrame objects."""
    palette = build_palette(chars, invert=invert)
    levels: list[np.ndarray] = []
    return [
        render_ascii_frame(
            bgr,
            palette=palette,
            width=width,
            max_height=max_height,
            aspect=aspect,
            levels=levels,
            fill=fill,
            color=color,
        )
        for bgr in _raw_frames
    ]


def main() -> None:
    st.markdown('<span class="ascii-badge">STREAMLIT + OPENCV ASCII ENGINE</span>', unsafe_allow_html=True)
    st.title("ASCII Video & Image Studio")
    st.caption(
        "Convert photos, GIFs, and videos into RGB or monochrome ASCII art. "
        "Open the sidebar (top-left arrow on mobile) to adjust width, colors, and palettes."
    )

    local_video = Path(__file__).resolve().with_name("video.mp4")

    # Sidebar holds style & tuning controls so uploads stay visible on the main page (especially on smartphones).
    with st.sidebar:
        st.header("ASCII Style")
        width = st.slider("Columns (width)", min_value=24, max_value=180, value=80, step=4)
        aspect = st.slider("Cell aspect ratio (height / width)", min_value=1.0, max_value=3.0, value=2.0, step=0.1)

        preset_name = st.selectbox("Character palette preset", list(CHAR_PRESETS.keys()) + ["Custom"])
        if preset_name == "Custom":
            chars = st.text_input("Characters (dark to bright)", value=DEFAULT_CHARS)
        else:
            chars = CHAR_PRESETS[preset_name]
            st.code(chars, language=None)

        col_a, col_b = st.columns(2)
        with col_a:
            color = st.toggle("RGB Color", value=True)
            invert = st.toggle("Invert (Light BG)", value=False)
        with col_b:
            fill = st.toggle("Crop to Fill", value=False)

        max_height: int | None = None
        if fill:
            max_height = st.slider("Target rows", min_value=16, max_value=90, value=36, step=2)

        st.divider()
        st.header("Playback & Limits")
        speed = st.slider("Speed multiplier", min_value=0.25, max_value=3.0, value=1.0, step=0.05)
        max_frames = st.slider("Max sampled frames", min_value=24, max_value=360, value=120, step=12)
        target_fps_cap = st.slider("FPS cap", min_value=5, max_value=30, value=15, step=1)

    # Keep input selection and file uploader directly on the main page so results appear immediately below.
    source_options = ["Built-in Demo Animation", "Upload Photo", "Upload Video / GIF"]
    if local_video.is_file():
        source_options.insert(1, "Local video.mp4")

    source_choice = st.radio("Choose input source", source_options, horizontal=True)

    media_bytes: bytes | None = None
    suffix = ".mp4"
    is_image = False
    source_key = "demo"
    source_label = "Built-in Demo Animation"

    if source_choice == "Local video.mp4":
        media_bytes = local_video.read_bytes()
        source_key = f"local:{hashlib.sha256(media_bytes).hexdigest()[:16]}"
        source_label = "Local video.mp4"
    elif source_choice == "Upload Photo":
        is_image = True
        uploaded_img = st.file_uploader(
            "Upload a photo (PNG, JPG, WEBP, BMP)",
            type=["png", "jpg", "jpeg", "webp", "bmp"],
            key="photo_uploader",
        )
        if uploaded_img is not None:
            media_bytes = uploaded_img.getvalue()
            suffix = Path(uploaded_img.name).suffix or ".png"
            source_key = f"img:{hashlib.sha256(media_bytes).hexdigest()[:16]}"
            source_label = uploaded_img.name
    elif source_choice == "Upload Video / GIF":
        uploaded = st.file_uploader(
            "Upload a video or GIF (MP4, MOV, AVI, WEBM, MKV, GIF)",
            type=["mp4", "mov", "avi", "webm", "mkv", "gif"],
            key="video_uploader",
        )
        if uploaded is not None:
            media_bytes = uploaded.getvalue()
            suffix = Path(uploaded.name).suffix or ".mp4"
            source_key = f"vid:{hashlib.sha256(media_bytes).hexdigest()[:16]}"
            source_label = uploaded.name

    if source_choice in ("Upload Photo", "Upload Video / GIF") and media_bytes is None:
        st.info("Select a file above to convert it into ASCII art, or switch to **Built-in Demo Animation**.")
        return

    if len(chars) < 2:
        st.error("Character palette must contain at least 2 characters.")
        return

    try:
        with st.spinner(f"Decoding & rendering {source_label}..."):
            raw_frames, base_fps, total_src = decode_media_cached(
                source_key=source_key,
                _media_bytes=media_bytes,
                suffix=suffix,
                is_image=is_image,
                max_frames=max_frames,
                target_fps_cap=target_fps_cap,
            )
            ascii_frames = render_ascii_cached(
                source_key=source_key,
                _raw_frames=raw_frames,
                width=width,
                max_height=max_height,
                aspect=aspect,
                chars=chars,
                invert=invert,
                fill=fill,
                color=color,
                max_frames=max_frames,
                target_fps_cap=target_fps_cap,
            )
    except Exception as exc:
        st.error(f"Could not process `{source_label}`: {exc}")
        return

    playback_fps = max(0.5, base_fps * speed)
    first = ascii_frames[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Grid Size", f"{first.cols} × {first.rows}")
    m2.metric("Rendered Frames", f"{len(ascii_frames)}" + (f" / {total_src}" if total_src > len(ascii_frames) else ""))
    m3.metric("Playback Rate", f"{playback_fps:.1f} FPS" if len(ascii_frames) > 1 else "Static Image")
    m4.metric("Color Mode", "24-bit RGB" if color else "Monochrome")

    player_html: str | None = None

    if len(ascii_frames) == 1:
        tab_result, tab_export = st.tabs(["ASCII Result", "Export & Download"])
        with tab_result:
            font_px = st.slider("Preview font size (px)", min_value=5, max_value=16, value=8, step=1)
            show_original = st.checkbox("Show original photo side-by-side", value=True)
            if show_original:
                left_col, right_col = st.columns([1, 2])
                with left_col:
                    st.subheader("Original")
                    st.image(_encode_preview_jpeg(raw_frames[0]), use_container_width=True)
                with right_col:
                    st.subheader("ASCII Render")
                    st.markdown(frame_to_html(first, invert=invert, font_size_px=font_px), unsafe_allow_html=True)
            else:
                st.markdown(frame_to_html(first, invert=invert, font_size_px=font_px), unsafe_allow_html=True)

            with st.expander("Plain Text Output (copyable)"):
                st.code(first.to_plain_text(), language=None)
    else:
        tab_player, tab_inspect, tab_export = st.tabs(["Interactive Player", "Frame Inspector", "Export & Download"])

        with tab_player:
            payload = frames_to_canvas_payload(ascii_frames, fps=playback_fps, invert=invert, aspect=aspect)
            est_height = min(760, max(380, int(first.rows * 8 * aspect * 0.75) + 120))
            player_html = build_canvas_player_html(payload, height_px=est_height, standalone=False)
            components.html(player_html, height=est_height, scrolling=False)

        with tab_inspect:
            frame_idx = st.slider("Select frame", min_value=0, max_value=len(ascii_frames) - 1, value=0)
            selected_ascii = ascii_frames[frame_idx]
            font_px = st.slider("Preview font size (px)", min_value=5, max_value=16, value=8, step=1)
            show_original = st.checkbox("Show original frame side-by-side", value=True)

            if show_original:
                left_col, right_col = st.columns([1, 2])
                with left_col:
                    st.subheader("Original")
                    st.image(_encode_preview_jpeg(raw_frames[frame_idx]), use_container_width=True)
                with right_col:
                    st.subheader("ASCII Render")
                    st.markdown(frame_to_html(selected_ascii, invert=invert, font_size_px=font_px), unsafe_allow_html=True)
            else:
                st.markdown(frame_to_html(selected_ascii, invert=invert, font_size_px=font_px), unsafe_allow_html=True)

            with st.expander("Plain Text Output (copyable)"):
                st.code(selected_ascii.to_plain_text(), language=None)

    with tab_export:
        st.subheader("Download ASCII Art")
        exp_c1, exp_c2 = st.columns(2)

        with exp_c1:
            st.download_button(
                label="Download Frame 1 as .TXT",
                data=first.to_plain_text().encode("utf-8"),
                file_name="ascii_frame.txt",
                mime="text/plain",
                use_container_width=True,
            )

            if player_html is None:
                payload = frames_to_canvas_payload(ascii_frames, fps=playback_fps, invert=invert, aspect=aspect)
                player_html = build_canvas_player_html(payload, height_px=640, standalone=False)
            standalone_html = wrap_standalone_html(player_html, invert=invert)
            st.download_button(
                label="Download Standalone .HTML Player",
                data=standalone_html.encode("utf-8"),
                file_name="ascii_player.html",
                mime="text/html",
                use_container_width=True,
            )

        with exp_c2:
            if st.button("Generate Exportable .GIF", use_container_width=True):
                with st.spinner("Rendering ASCII GIF..."):
                    gif_bytes = export_ascii_gif(ascii_frames, fps=playback_fps, invert=invert, aspect=aspect)
                st.session_state["exported_gif"] = gif_bytes
                st.session_state["exported_gif_key"] = f"{source_key}:{len(ascii_frames)}:{width}:{color}:{invert}"

            expected_gif_key = f"{source_key}:{len(ascii_frames)}:{width}:{color}:{invert}"
            if (
                "exported_gif" in st.session_state
                and st.session_state.get("exported_gif_key") == expected_gif_key
            ):
                st.download_button(
                    label="Download Rendered .GIF",
                    data=st.session_state["exported_gif"],
                    file_name="ascii_animation.gif",
                    mime="image/gif",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
