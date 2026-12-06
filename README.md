# Campus Vision AI — VehicleTrace UI refresh

This public-source project contains the merged Campus Vision operations dashboard and VehicleTrace vehicle-tracking workspace. The VehicleTrace interface has a forest-green and emerald color grade. The original features and Campus Operations view are included.

## Public website

The `site/` folder is published by GitHub Actions using `.github/workflows/pages.yml`. After GitHub Pages is enabled with **GitHub Actions** as the source, the site is available at:

<https://nishanth6609.github.io/campus-vision-ai-vehicletrace-emerald/>

Choose **VehicleTrace AI** from the workspace page to open vehicle tracking, or choose **Campus Operations** to open its separate PoC dashboard.

## VehicleTrace API

The website is static; video analysis, live tracking and search use the separate Python API. Set its address in the VehicleTrace connection row on each device. The default comes from `site/vehicletrace/config.js`. Keep the API token private and never add it to website code or this repository.

The API uses YOLO, OpenCV and ByteTrack for vehicle detection, video annotation, live camera sessions and sighting search. Uploading a video sends it to the configured API host for processing. Detection results are estimates: the score is not verified accuracy, colour is approximate, and IDs apply within one clip or live session only.

The API requires `API_ACCESS_TOKEN` in its host's private environment settings. This repository's `render.yaml` uses a generated token. The Render Free plan can sleep while idle, and its local database may not persist across restarts. Review current hosting limits before using it for real operations.

For a new Render service, deploy from the repository root. The included `CORS_ORIGINS` permits GitHub Pages (`https://nishanth6609.github.io`) and the older Netlify origin. Keep the token out of GitHub and enter it in VehicleTrace on each device. For local development, serve the site over localhost, set the API address to `http://127.0.0.1:8010`, and use the local Ollama endpoint in `.env`. HTTPS hosted pages cannot access a plain HTTP localhost API reliably; use the locally served site for local camera/Ollama workflows.

## Run for development

Install Python 3.11 and dependencies with `python -m pip install -r requirements.txt`, then start the API with `uvicorn api.main:app --host 127.0.0.1 --port 8010`. This local command is for development; the public page uses the configured HTTPS API.

Campus Operations is a PoC simulation unless connected to a compatible live data service. Do not present simulated values as live camera observations.


## Automatic AI and improved vehicle search

The VehicleTrace API now exposes `POST /api/search/natural` and `GET /api/ai/status`.
Enter a request such as "find a dark blue SUV near the north gate" in the natural-language
search box. The API converts supported details into parameterized SQLite filters and returns
only stored sightings; it does not invent camera observations. Unsupported time/appearance
details are deliberately not guessed.

AI provider selection is automatic: the API tries the local Ollama endpoint first
(`OLLAMA_BASE_URL` or the legacy `OLLAMA_URL`, default `http://127.0.0.1:11434`, model `qwen2.5:3b`), then uses
Gemini when `GEMINI_API_KEY` is configured and the internet is available, then falls back
to a small built-in parser. On Render, Ollama is normally unavailable, so configure
`GEMINI_API_KEY` in the Render service environment. Never commit API keys.

### Local offline setup (Windows 11)

1. Install Ollama from https://ollama.com/download/windows.
2. In PowerShell run `ollama pull qwen2.5:3b`.
3. Create a local `.env` from `.env.example`; set `OLLAMA_BASE_URL=http://127.0.0.1:11434`.
4. Install Python dependencies with `python -m pip install -r requirements.txt`.
5. Start the API using `uvicorn api.main:app --host 127.0.0.1 --port 8010`.
6. Serve the `site` folder locally (for example, `python -m http.server 5500 --directory site`)
   and open `http://localhost:5500/vehicletrace/`. Set the API address to
   `http://127.0.0.1:8010`. A GitHub Pages HTTPS page is not the offline interface;
   use the locally served page when disconnected from the internet.

### Online setup

Add `GEMINI_API_KEY` and optionally `GEMINI_MODEL=gemini-2.5-flash` to the Render
service environment. Keep `API_ACCESS_TOKEN` private. Pushes to main trigger the existing
GitHub Pages workflow; Render auto-deploys if its existing service is connected to this repo.

### Colour estimate

Vehicle colour now samples a body-focused central region, filters deep shadows and clipped highlights,
uses saturation-weighted circular HSV hue voting for chromatic paint, and LAB lightness for
neutral paint categories. A bounded 45-observation temporal consensus with hysteresis reduces
single-frame lighting/reflection noise and colour flicker. Accuracy still depends on camera angle,
vehicle size, detector-box quality, lighting and occlusion; it is an estimate, not paint verification. Colour remains an estimate and depends on crop quality,
camera white balance, occlusion and vehicle size; it is not a guaranteed paint identity.
