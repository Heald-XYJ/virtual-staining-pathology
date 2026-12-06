# Agent Constraints (Ver 1.2)

This file defines the mandatory constraints for the Virtual Histological Staining project, applicable to all modules and code files. Only MUST and MUST NOT constraints are stated here.

**Project baseline**: Python is the primary language for algorithms and inference services (with SimpleITK / OpenCV / Pillow / NumPy for image processing); the frontend is Web-based (B/S architecture, browser access). Model training runs on AutoDL; deployment performs inference only. The repository is hosted on a public GitHub repository.

---

## 1. Coding and Organization

- MUST follow the community conventions of the language in use: PEP 8 for Python (`snake_case` for functions/variables, `PascalCase` for classes, `UPPER_CASE` for constants).
- MUST follow the official style guide of the chosen frontend framework (Vue / React, etc.), keeping component and file naming consistent.
- MUST keep a single consistent style within the repository; MUST NOT mix multiple naming conventions.

## 2. Comment Rules

- MUST write comments in Chinese.
- MUST use docstrings (Python `docstring` / frontend `JSDoc`) for public APIs, covering purpose, examples, and notes.
- MUST use inline comments (`#` or `//`) for internal implementation, explaining "why" rather than "what".

## 3. Visibility Constraints

- MUST default the visibility of all newly added functions, methods, and class members to private (leading `_` in Python, `private` in TypeScript). MUST make them public only when explicitly marked as public in interface definitions, API documentation, or a public manifest.
- MUST change the visibility of existing functions, methods, or class members only when explicitly declared.

## 4. Parameter Validation

- MUST perform black-box parameter safety validation for public interfaces.
- MUST perform white-box parameter safety validation for public functions.
- MUST NOT perform parameter safety validation for private functions.
- MUST prioritize simplicity and MUST NOT duplicate validation.
- Project-specific: MUST validate format, size, and de-identification status on Web upload endpoints (external input); MUST validate once at the service boundary in the inference chain and MUST NOT repeat validation in internal functions.

## 5. No Over-Engineering

- MUST follow Occam's Razor principle: *"Entities must not be multiplied beyond necessity."*
- MUST NOT add architecture in advance for "future possibilities".
- MUST NOT introduce excessive abstraction layers.
- MUST NOT over-decouple.
- MUST NOT create extension points far exceeding real usage.
- MUST NOT let common/shared libraries grow out of control.
- MUST NOT over-inflate tests and CI.
- MUST NOT add patterns for the sake of adding patterns.
- MUST use static analysis (e.g., `ruff`) to help identify redundant code and excessive abstraction.

## 6. Error Handling

- MUST use explicit exceptions (custom Python `Exception` subclasses) for recoverable errors and propagate them to the service layer for unified handling.
- MUST fail fast on unrecoverable errors (e.g., corrupted image, failed registration making results unusable) and MUST write the failure reason into the task state machine.
- MUST NOT silently swallow errors (`except: pass`, bare `except`, etc.). If an error must be ignored, MUST annotate the reason.
- Project-specific: MUST record every inference failure in task state; MUST NOT return partially rendered images or screenshots.

## 7. Safety Red Lines

- MUST NOT commit training medical images, customer uploads, or model weights to the public repository (see `.gitignore`).
- MUST de-identify customer uploads by default and retain them only for a limited period; MUST NOT include them in the training set.
- MUST NOT use bare `assert` as validation on external input; MUST NOT use `eval` / `exec` on external data.
- MUST explicitly evaluate and document the reason whenever low-level or non-safe capabilities are truly required.

## 8. Performance and Resources

- MUST NOT load whole-slide images (WSI) into memory; MUST process by tiles (default 512×512) and MUST backfill and blend overlaps by coordinates.
- MUST avoid unnecessary large-array copies on hot paths; MUST prefer views/references (e.g., NumPy views).
- GPU inference is memory-bound: MUST queue or fall back to CPU on insufficient VRAM and MUST NOT crash the process.
- MUST NOT let a single failed tile corrupt the whole-image result; failed tiles MUST be retryable.

## 9. Testing

- MUST provide unit tests for every public API.
- MUST provide doc-tests (`>>>` examples) for critical modules.
- MUST add regression tests for every fixed bug.
- MUST isolate test code from source code: tests MUST live in `tests/` and MUST NOT be mixed with production code in the same file.
- Project-specific: MUST add regression tests for registration, tiling, stitching, and color consistency.

## 10. Commit and Collaboration

- MUST follow Conventional Commits (`feat`/`fix`/`refactor`/`docs`, etc.).
- MUST run formatters and checks before and after commit: `ruff format` + `ruff check` (or `black` + `flake8`), `mypy`, and `pytest` for Python; `ESLint` / `Prettier` and corresponding tests for the frontend.

## 11. Documentation Sync

- MUST synchronously update doc-comments and README when modifying public APIs, keeping the "code as documentation" style.
