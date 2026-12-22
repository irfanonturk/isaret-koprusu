<p align="center">
  <img src="assets/isaret-koprusu.png" width="76" alt="İşaret Köprüsü logo">
</p>

<h1 align="center">İşaret Köprüsü</h1>

<p align="center">
  A local Turkish Sign Language recognition and learning prototype.<br>
  React · TypeScript · FastAPI · MediaPipe · TensorFlow · Three.js
</p>

![Live camera preview with hand landmark tracking](docs/assets/sign-to-speech.png)

<p align="center"><sub>Live camera preview and hand landmark tracking.</sub></p>

İşaret Köprüsü brings three activities into one application. Recognize a supported Turkish Sign Language word, review it before adding it to text, and hear it through offline Turkish speech. Explore reference movements and practice with a camera. Enter a supported expression by voice or text to inspect an experimental 3D avatar motion.

The application runs on the local computer. Camera frames, microphone audio and entered text are processed locally. The runtime uses no cloud speech service, telemetry or CDN.

**What you can do**

- Recognize individual words from a 50-word vocabulary using a locally trained GRU/LSTM classifier.
- Inspect a candidate and explicitly approve it before adding it to editable text or speech.
- View hand landmarks, adjust capture duration and optionally start capture with a palm-to-fist gesture.
- Browse searchable learning entries, compare reference movements and practice the selected word.
- Explore supported avatar expressions with playback speed, viewpoint and hand-detail controls.
- Use local Vosk speech input or type an expression directly.

**Avatar preview — Çay**

![Experimental avatar motion for Çay](docs/assets/demo.gif)

The clip shows the supported word **Çay** (tea). The avatar is an experimental visualization. It has not been independently validated as TİD instruction or continuous sentence translation.

<sub>Avatar and learning-skeleton movements are adapted from AUTSL/OpenHands pose data. Source credits, the archive license and the transformations are recorded in [third-party notices](THIRD_PARTY_NOTICES.md#motion-visualizations).</sub>

**Built with**

| Part | Technologies |
|---|---|
| Interface | React, TypeScript, Vite, CSS, Lucide |
| Local API | Python, FastAPI, Uvicorn |
| Vision | OpenCV, MediaPipe hand and pose landmarks |
| Word recognition | TensorFlow/Keras, GRU and LSTM, NumPy |
| Avatar | Three.js and procedural geometry |
| Speech | Vosk Turkish recognition, Windows Turkish speech synthesis |
| Reference reader | PDF.js |
| Quality checks | unittest, Ruff, Playwright, axe-core, Prettier, TypeScript |

**Run locally**

The full application has been tested on Windows with Python 3.13. Frontend builds require Node.js 20.19+ or 22.12+. Turkish speech output requires an installed Windows Turkish voice.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
npm.cmd ci --prefix frontend
npm.cmd run build --prefix frontend
```

The source distribution excludes dataset archives, model weights, derived motion assets and the MEB dictionary. Prepare the required local assets using the [setup guide](docs/SETUP.md), then run the preflight and launcher.

```powershell
.\.venv\Scripts\python.exe tools/check_installation.py
.\UYGULAMAYI_AC.cmd
```

The interface opens at **http://127.0.0.1:8765**. Close the local server with `UYGULAMAYI_KAPAT.cmd`. Closing the browser tab alone leaves the server running. No API key or `.env` file is required.

**Learning and practice**

![Learning reference and camera practice](docs/assets/learning.png)

<details>
<summary>More screenshots</summary>

![Side view of the experimental avatar motion for Sen](docs/assets/avatar.png)

![Mobile learning interface](docs/assets/mobile.png)

</details>

**Architecture**

```text
frontend/src/                    React screens, camera hooks and 3D presentation
src/isaret_koprusu/
  domain/                        Values and dependency contracts
  application/                   Recognition workflow, confirmation and policies
  infrastructure/                Model, vision, speech and filesystem adapters
  presentation/                  Local HTTP and legacy desktop interfaces
  training/                      Offline data preparation and experiments
  web_bootstrap.py               Runtime composition and local launcher
tests/                           Hardware-free Python tests
frontend/e2e/                    Browser workflow tests
tools/                           Setup, verification and reporting utilities
```

The backend follows Clean Architecture principles. The domain and application layers do not import device, ML or UI adapters. The launcher connects concrete dependencies through constructor injection. Camera, model and speech resources have explicit shutdown paths. See the [architecture guide](docs/ARCHITECTURE.md).

SOLID principles are reflected in separated responsibilities, narrow recognition and speech contracts, replaceable adapters and constructor injection. The architecture guide maps each principle to concrete code and tests.

**Development checks**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\tools\check_quality.ps1
```

Browser tests additionally require the local reference assets described in the setup guide. They use a separate test server and synthetic media devices.

```powershell
Set-Location frontend
npx playwright install chromium
npm run test:e2e
```

**Scope and evaluation**

This prototype recognizes isolated words from a fixed vocabulary. Continuous signing, unrestricted speech-to-sign translation and classroom teaching effectiveness have not been validated. Dataset benchmark results do not establish accuracy with a new person on a live camera. See the [evaluation notes](docs/EVALUATION.md) for the recorded metrics and their limits.

The AUTSL/OpenHands research data, MEB reference material and externally provided models retain their own terms. They are acquired separately. See [third-party notices](THIRD_PARTY_NOTICES.md).

**Author**

Developed by **İrfan Öntürk**. [GitHub](https://github.com/irfanonturk)
