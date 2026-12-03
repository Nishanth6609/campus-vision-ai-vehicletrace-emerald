# Campus Vision AI — VehicleTrace UI refresh

This public-source project contains the merged Campus Vision operations dashboard and VehicleTrace vehicle-tracking workspace. The VehicleTrace interface has a forest-green and emerald color grade. The original features and Campus Operations view are included.

## Public website

The `site/` folder is published by GitHub Actions using `.github/workflows/pages.yml`. After GitHub Pages is enabled with **GitHub Actions** as the source, the site is available at:

<https://nishanth6609.github.io/campus-vision-ai-vehicletrace-emerald/>

Choose **VehicleTrace AI** from the workspace page to open vehicle tracking, or choose **Campus Operations** to open its separate PoC dashboard.

## VehicleTrace API

The website is static; video analysis and live tracking use the separate Python API configured in `site/vehicletrace/config.js`. That file contains only the public HTTPS API address. Keep the API token private and never add it to the website code or this repository.

The API uses YOLO, OpenCV and ByteTrack for vehicle detection, video annotation, live camera sessions and sighting search. Uploading a video sends it to the configured API host for processing. Detection results are estimates: the score is not verified accuracy, colour is approximate, and IDs apply within one clip or live session only.

The API requires `API_ACCESS_TOKEN` in its host's private environment settings. This repository's `render.yaml` uses a generated token. The Render Free plan can sleep while idle, and its local database may not persist across restarts. Review current hosting limits before using it for real operations.

For a new Render service, deploy from the repository root. The included `CORS_ORIGINS` already permits GitHub Pages (`https://nishanth6609.github.io`) and the older Netlify PoC origin. Keep the token out of GitHub and enter it in VehicleTrace on each device.

## Run for development

Install Python 3.11 and dependencies with `python -m pip install -r requirements.txt`, then start the API with `uvicorn api.main:app --host 127.0.0.1 --port 8010`. This local command is for development; the public page uses the configured HTTPS API.

Campus Operations is a PoC simulation unless connected to a compatible live data service. Do not present simulated values as live camera observations.
