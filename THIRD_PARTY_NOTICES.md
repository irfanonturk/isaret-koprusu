**Third-party code, data and assets**

Dependencies, pretrained models, datasets and reference documents retain their own terms. The source package excludes dataset archives, trained model weights, motion-coordinate files and dictionary material. The README includes rendered motion visualizations described below.

| Component | Role | Source and terms |
|---|---|---|
| AUTSL | Source data for the 50-word experiments | [Ankara University CVML](https://cvml.ankara.edu.tr/datasets/). Academic and research use. Commercial use is not permitted. |
| OpenHands numeric AUTSL archive | Training landmarks and metadata | [Zenodo record](https://zenodo.org/records/6674324), whose metadata lists CC BY 4.0, and [OpenHands](https://github.com/AI4Bharat/OpenHands). Original dataset conditions should also be reviewed. |
| MEB Turkish Sign Language Dictionary | Local learning reference | [MEB catalogue](https://orgm.meb.gov.tr/icdep/z-kitaplar). The original PDF, illustrations, entry descriptions and screenshots containing dictionary excerpts are not bundled. |
| MediaPipe | Pretrained hand and pose landmark models | [MediaPipe](https://github.com/google-ai-edge/mediapipe), Apache-2.0 source. Model artifacts are obtained separately. |
| TensorFlow / Keras | Model training and inference | Apache-2.0 |
| OpenCV | Frame decoding and image processing | Apache-2.0 |
| React / ReactDOM / Vite / Lucide | Interface and build tooling | MIT / ISC as specified by the respective packages |
| Three.js | 3D rendering | MIT |
| FastAPI / Uvicorn | Local application server | MIT / BSD-3-Clause |
| Vosk and its Turkish model | Optional local speech recognition | [Official model list](https://alphacephei.com/vosk/models). The small Turkish model is listed under Apache-2.0. |
| Windows speech engine and voices | Local Turkish speech output | Supplied separately by Microsoft. Voices are not bundled. |
| PDF.js | Local dictionary rendering | Apache-2.0. A notice is preserved in `docs/licenses/PDFjs-LICENSE.txt`. |
| Pillow / pdfplumber | Legacy desktop images and optional reference tools | Their original package licenses apply. |

The generated avatar movement library is derived from the training portion of the AUTSL/OpenHands numeric archive. It is not distributed in this source package. The same applies to source provenance files, extracted dictionary entries, feature caches and trained model weights. Public availability of an upstream archive does not by itself settle the redistribution scope of all derived assets.

<a id="motion-visualizations"></a>

**Motion visualizations**

The rendered learning skeletons, avatar screenshots and avatar GIF use movement sequences adapted from the AUTSL training split, provided through Gokul NC and Premkumar Selvaraj's [OpenHands v1: Labelled ISLR datasets - Poses](https://doi.org/10.5281/zenodo.6674324). That archive is labeled [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) in its record metadata. AUTSL is credited to Ozge Mercan Sincan and Hacer Yalim Keles.

Transformations include selecting motion segments, normalizing landmarks, mapping them to a schematic skeleton or procedural avatar, and rendering the resulting frames in the project interface. These visualizations are not original AUTSL participant photographs or videos. They do not imply endorsement by the dataset authors.

[AUTSL's original conditions](https://cvml.ankara.edu.tr/datasets/) describe academic and research use and exclude commercial use. [OpenHands](https://github.com/AI4Bharat/OpenHands#datasets-used) also directs users to check each underlying dataset's terms. The archive's CC BY label is recorded here without treating it as a waiver of the original dataset conditions. Public display permission for these particular adaptations has not been confirmed directly with the AUTSL owner. No permission or license for third-party material is granted by this project's author.

Research references are retained for the material used by the project.

- Sincan, O. M. and Keles, H. Y. (2020). AUTSL: A Large Scale Multi-modal Turkish Sign Language Dataset and Baseline Methods. IEEE Access.
- Selvaraj, P., Nc, G., Kumar, P. and Khapra, M. (2022). [OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages](https://aclanthology.org/2022.acl-long.150/). ACL.

These references credit the underlying research resources. Project development is attributed to İrfan Öntürk.
