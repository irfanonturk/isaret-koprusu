**Local setup and assets**

Run commands from the project root. The web application is intended for local use on Windows. Use Python 3.13 and a Node.js version supported by Vite 7, such as Node.js 22.12 or newer.

Install Python dependencies and build the interface.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
```

The source package does not contain the large or restricted assets listed below. These paths are relative to the repository root.

| Asset | Local path | Preparation |
|---|---|---|
| MediaPipe hand and pose models | `models/hand_landmarker.task`, `models/pose_landmarker_lite.task` | Run `tools/download_landmarkers.py`. |
| Recognition bundle and matching weights | One complete bundle in `models/camera_final/`, `camera_v3/`, `camera_v2/` or `research/` | Use a separately permitted compatible bundle or train the baseline described below. |
| MEB reference dictionary | `references/meb_tid_2015.pdf` | Run `tools/setup_learning_reference.py`. |
| Dictionary crop coordinates and extracted entries | `references/lesson_crops.json`, `references/lesson_entries.json` | Generate locally with the reference tools below. |
| Avatar movement library and provenance | `references/avatar_motions.json`, `references/avatar_motion_sources.json` | Build from the locally prepared AUTSL/OpenHands training features. |
| Optional Turkish speech recognition model | `models/vosk-model-small-tr-0.3/` | Obtain the matching model from the official Vosk model page and extract it under `models/`. |
| Turkish speech output | An installed Windows Turkish voice | The runtime probes the local speech engine. Recognition and text remain available if speech output is unavailable. |

Obtain data and model files under their owners' conditions. Data acquisition is an explicit setup action. The runtime does not download missing assets.

For a local installation with an existing permitted model and movement library, restore those files to the paths above. Prepare the landmark models and reference material separately.

```powershell
.\.venv\Scripts\python.exe tools/download_landmarkers.py
.\.venv\Scripts\python.exe tools/setup_learning_reference.py
.\.venv\Scripts\python.exe -m pip install -r requirements-reference-tools.txt
.\.venv\Scripts\python.exe tools/build_reference_crops.py
.\.venv\Scripts\python.exe tools/build_reference_entries.py
```

The dictionary tools require the pinned `reference-tools` extra. They extract the source locally and check its hash. They do not change the source PDF. Changes to the official source file can cause a verification failure that should be investigated.

For speech input, download `vosk-model-small-tr-0.3` from [Vosk's official model list](https://alphacephei.com/vosk/models). The extracted directory should contain the model's `am/`, `conf/` and other original folders. Typed avatar input is available without this optional speech model.

To reproduce the original baseline experiment and generate a compatible `models/research/` bundle, use the following offline research pipeline after acquiring the data. The AUTSL archive is approximately 1.48 GB and training can take substantial CPU time.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe tools/acquire_research_data.py
.\.venv\Scripts\python.exe -m isaret_koprusu.training.research_data
.\.venv\Scripts\python.exe tools/build_avatar_motions.py
.\.venv\Scripts\python.exe -m isaret_koprusu.training.research_train
.\.venv\Scripts\python.exe -m isaret_koprusu.training.research_evaluate
.\.venv\Scripts\python.exe tools/build_research_report.py
```

This baseline is different from the later `camera_final` bundle shown in the recorded local preview. Training can produce different numerical results on a different platform. Historical camera experiments also depend on their original baseline bundles and frozen records. The source package does not claim that the latest recorded camera model can be reproduced by the short install commands alone.

The runtime selects the first complete bundle in this order: `camera_final`, `camera_v3`, `camera_v2`, `research`. Preserve matching model, class, transform and policy metadata. The preflight verifies the selected bundle, model hashes, frontend files, dictionary metadata and avatar library.

```powershell
.\.venv\Scripts\python.exe tools/check_installation.py
.\UYGULAMAYI_AC.cmd
```

Open **http://127.0.0.1:8765**. Use `UYGULAMAYI_KAPAT.cmd` to stop the server. A machine-specific Windows `.lnk` file is not included in the source package. The CMD launchers resolve their own directory and can be used after moving the project.

Python unit tests create their own fixtures and do not require the full data installation. The supplied browser test server uses local reference and avatar assets, so those must be prepared before running the complete browser suite.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\tools\check_quality.ps1
```

No cloud credentials or environment file is required. `TID_CAMERA_INDEX` applies only to the legacy desktop launcher. The current web interface requests camera and microphone permission in the browser when the user chooses those actions.
