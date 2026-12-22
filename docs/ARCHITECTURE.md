**Backend architecture**

The Python backend follows Clean Architecture principles. Policy and workflow code is separated from concrete device, model and presentation adapters. The React application is a separate HTTP client.

```mermaid
flowchart TD
    Frontend[React interface] --> API[Presentation and local API]
    API --> App[Application workflows]
    App --> Domain[Domain values and contracts]
    Infra[Infrastructure adapters] --> App
    Infra --> Domain
    Bootstrap[web_bootstrap.py composition root] --> API
    Bootstrap --> Infra
    Bootstrap --> App
```

The arrows show source-level dependencies. The runtime can call an infrastructure adapter through an injected contract without making the domain import that adapter.

| Layer | Responsibilities | Examples |
|---|---|---|
| `domain/` | Core values and narrow dependency contracts | Word vocabulary, clip results, learning entries and ports |
| `application/` | Use cases, confirmation, recognition policy and resource coordination | `CommunicationService`, `CandidateConfirmation`, `PracticeService`, `LocalRuntime` |
| `infrastructure/` | Concrete models, landmark extraction, speech and filesystem integration | `RobustCameraModel`, `ResearchPoseExtractor`, `WindowsWaveSynthesizer`, `VoskTurkish` |
| `presentation/` | Local HTTP boundary, request validation and UI adapters | FastAPI `create_app` and the legacy desktop window |
| Composition roots | Assemble concrete implementations and manage application startup | `web_bootstrap.py` and legacy `bootstrap.py` |
| `training/` | Explicit offline preparation and experiments | Feature preparation, GRU/LSTM training, validation selection and evaluation |

`CommunicationService` receives recognizer, transcriber, speech synthesizer and tracker dependencies through its constructor. Tests can provide in-memory implementations. Importing domain or application code does not open a camera or load a neural network.

The web composition root selects the actual model bundle and creates its vision and speech adapters. `LocalRuntime` coordinates their lifecycle. The local API validates requests and returns results to the frontend. The recognition loop and confirmation policy remain outside the React components and HTTP request boundary.

The architecture test checks domain and application source imports against concrete adapter layers and device, model and UI frameworks. Behavioral tests additionally exercise cancellation, concurrency, confirmation and resource shutdown. The checks enforce specific boundaries and do not claim to prove every architectural property.

The historical entry points `app.py`, `pipeline.py` and `tid/` remain as compatibility bridges. Publication preparation preserves their behavior and the frozen training code.

SOLID principles can be described through the following concrete design choices.

| Principle | Evidence in this codebase |
|---|---|
| Single Responsibility | The HTTP boundary, pending-candidate confirmation, recognition policy, vision extraction and speech adapters are separate modules. A change to HTTP request handling does not require moving recognition rules into the request handler. |
| Open/Closed | `CommunicationService` uses recognition and speech contracts. A compatible adapter can be connected at the composition root while keeping that service's workflow unchanged. |
| Liskov Substitution | Hardware-free tests replace recognition, tracking and speech dependencies with implementations that return the expected domain results. This demonstrates substitution for the behaviors exercised by those tests. |
| Interface Segregation | `VideoRecognizer`, `SpeechTranscriber`, `WaveSynthesizer` and `HandTracker` in `application/communication.py` each define a small capability. A speech adapter does not have to implement camera operations. |
| Dependency Inversion | Application workflows receive dependencies through their constructors. The web composition root imports the concrete adapters and supplies them. Domain and application modules do not import infrastructure or presentation implementations. |

The import-boundary test supports the dependency-direction claim. Behavioral tests support the documented substitution and lifecycle cases. They do not constitute a formal proof of every SOLID property.
