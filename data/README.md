# Local data

This directory holds locally acquired research assets and generated feature caches.

- `autsl/` stores the AUTSL/OpenHands numeric archive, metadata and acquisition records.
- `research/` stores the 50-word scope, sample manifest and prepared 32 × 225 features.
- `camera_robust/` stores training features for the supported-word and outside-vocabulary experiment.
- `manifest.example.csv` illustrates the legacy manifest format for separately permitted data.
- Older scope catalogs and synthetic speech fixtures are historical development outputs.

Dataset files and caches are excluded from the source distribution. Obtain data from its owners and follow their usage conditions. The running application keeps camera frames, microphone audio and entered text in memory.

See [asset setup](../docs/SETUP.md) and [third-party notices](../THIRD_PARTY_NOTICES.md).
