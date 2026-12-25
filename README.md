# ASCII Video & Image Studio (Streamlit)

Web conversion of `EXP_Python.py` into a Streamlit app ready to deploy on **Render**.

## Files

- `app.py` — Streamlit web UI (built-in demo animation, video/GIF/image upload, HTML5 Canvas player, frame inspector, and `.txt` / `.html` / `.gif` export).
- `ascii_engine.py` — Core ASCII art conversion engine (temporal anti-flicker smoothing, unsharp edge sharpening, gamma tone mapping, RGB & monochrome rendering, HTML5 player builder, and GIF exporter).
- `EXP_Python.py` — Original Windows CMD ASCII video player script (preserved).
- `requirements.txt` — Python dependencies (`opencv-python-headless` is used for Linux/Render compatibility).
- `render.yaml` — Render Blueprint configuration.
- `.streamlit/config.toml` — Streamlit server & theme configuration.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Render

### Option A: Blueprint (`render.yaml`)
1. Push this folder to a GitHub or GitLab repository.
2. In the Render dashboard, click **New +** -> **Blueprint** and connect your repository.
3. Render automatically reads `render.yaml` and deploys the web service.

### Option B: Manual Web Service
1. Push this folder to GitHub or GitLab.
2. In the Render dashboard, click **New +** -> **Web Service** and connect your repository.
3. Use these settings:
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
