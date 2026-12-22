**Dependency maintenance**

Publication preparation updated Vite to 7.3.8 and the transitive semver package to 6.3.2. The updated npm lockfile produced no known vulnerability findings in the preparation audit. Audit results are time-dependent and should be checked again when dependencies change.

Pillow 13.0.0 has an outstanding ImageMath integer-division/modulo advisory, [CVE-2026-137940](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9). At preparation time the advisory listed no patched release. The project's source does not use ImageMath. Pillow is used by the legacy desktop interface and offline icon/reference utilities. It has been retained to preserve those features. This dependency finding has not been suppressed or described as fixed.

The optional PDF reference utilities declare `pdfplumber` through the `reference-tools` extra. Install `requirements-reference-tools.txt` when regenerating dictionary metadata. That extra is not required for the normal runtime once the local metadata files exist.

The API runtime, camera recognition policies, model weights and frozen experiment records were not modified during publication preparation. The UI change darkened outlined-button text to improve its contrast.
