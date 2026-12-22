**Local development tools**

Run these utilities from the project root. Acquisition commands use the network only when explicitly invoked. The running application does not download missing assets.

| Tool | Purpose |
|---|---|
| `check_quality.ps1` | Ruff, Python tests, dependency consistency, frontend formatting, TypeScript and production build. |
| `check_installation.py` | Offline checks for the selected recognition bundle, frontend files and reference assets. No device or neural-network initialization. |
| `stop_local.py` | Stop the authenticated local application instance. |
| `download_landmarkers.py` | Obtain MediaPipe hand and pose model artifacts from their official source. |
| `setup_learning_reference.py` | Obtain and verify the fixed MEB reference PDF for local reading. |
| `build_reference_crops.py` | Generate dictionary crop metadata and local inspection sheets. Requires the `reference-tools` extra. |
| `build_reference_entries.py` | Extract local dictionary explanations and illustration metadata. Requires the `reference-tools` extra. |
| `acquire_research_data.py` | Explicit acquisition of the numeric AUTSL/OpenHands archive and fixed-revision metadata. Dataset conditions apply. |
| `build_avatar_motions.py` | Derive local avatar motions and provenance from training data. Generated assets are excluded from the source package. |
| `verify_runtime.py` | Exercise a running local server with the actual model, blank images and in-memory Turkish speech. No physical camera or playback. |
| `verify_camera_model.py` | Check camera-model inference parity and frozen research integrity. |
| `benchmark_tracking.py` | Measure local tracking performance with the available technical fixtures. |

The training commands write versioned research outputs. Read the [setup guide](../docs/SETUP.md) before running training or acquisition. Existing frozen experiments should be preserved when preparing a public source package.
