# Releases

## Release history

See the [latest GitHub release](https://github.com/Jshulgach/mavis-track/releases/latest),
[PyPI releases](https://pypi.org/project/mavis-track/#history), and
[project changelog](https://github.com/Jshulgach/mavis-track/blob/main/CHANGELOG.md)
for published versions and feature changes.

The [CI workflow](https://github.com/Jshulgach/mavis-track/actions/workflows/ci.yml)
tests Windows, Linux, Intel Mac, and Apple Silicon Mac with Python 3.10–3.12.
Each platform job builds a wheel and checks inference on the bundled hand
video, recording, replay, and export from the installed package.
Native Mac/Linux webcam permissions and visible desktop behavior remain device
checks. See [troubleshooting](troubleshooting.md) for MediaPipe's Apple Silicon
wheel metadata warning and the required native runtime validation.

## One-Time Repository Setup

For automated releases and documentation deployment:

- create GitHub environments named `testpypi`, `pypi`, and `github-pages`
- configure PyPI trusted publishing for the `Publish TestPyPI` and `Publish PyPI` workflows
- enable GitHub Pages with GitHub Actions as the deployment source

## Local Validation

Before cutting a release, run:

```bash
python -m pytest -q
mavis-track --help
mkdocs build --strict
python -m build
python -m twine check dist/*
```

## Hardware Smoke Commands

```bash
mavis-track doctor
mavis-track record --source 0 --frames 120 --save-video
mavis-track replay recordings/<session-name>
mavis-track export recordings/<session-name>
```

## TestPyPI

Use the TestPyPI workflow first for every new release series.

Expected outcome:

- sdist and wheel build successfully
- metadata passes `twine check`
- package installs from TestPyPI into a clean environment
- top-level CLI works after installation

## PyPI

Promote to PyPI after installing and smoke-testing the TestPyPI artifact. Both
upload workflows first run the full CI matrix. The PyPI workflow runs when a
GitHub release is published or when triggered manually. A push to `main` runs
CI and can deploy documentation. Already-published package files are skipped.

## Docs Deployment

The docs workflow builds the MkDocs site and publishes it to GitHub Pages.

## Release Notes

Document user-visible CLI changes, dependency changes, and backend compatibility notes in `CHANGELOG.md`.
