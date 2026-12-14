# MAVIS release checklist

The distribution is `mavis-track` and the Python import is `mavis_track`. Check
the version in `pyproject.toml` and the [PyPI release history](https://pypi.org/project/mavis-track/#history)
before preparing a release. Native Mac and Linux webcam and desktop checks are
separate from the software matrix.

CI runs automatically for pull requests and pushes to `main`, with one matrix
per PR update. Manual CI can select a platform/Python version for investigation;
the reusable validation used by publishing always runs the complete matrix.

1. Review the implementation, tests, and validation evidence for the release.
2. Run the complete CI matrix: Windows, Linux, Intel Mac, Apple Silicon Mac,
   Python 3.10–3.12. Each job builds a wheel, installs the base package,
   runs the outside-checkout consumer smoke, and tests desktop extras.
3. Verify native camera permissions, start/stop/retry, no-hand/one-hand/two-hand
   demos, video codecs, and graceful device disconnection on each desktop.
4. Verify release artifacts contain notices and Unity listener scripts, with
   no proprietary SDK headers, DLLs, libraries, extensions, or runtime datasets.
   Curated examples use `scripts/package_examples.py` and an allowlist.
5. Configure authentication for the `pypi`/`testpypi` environments using the
   API-token setup below or Trusted Publishing. Use environment approval
   protection for production publishing.
6. Publish TestPyPI through the manual workflow; test a fresh install using the
   built wheel or the TestPyPI package with dependencies from PyPI.
7. Verify the release tag matches the package version and review which artifacts
   are already present on PyPI.
8. Publish a reviewed release. Both publishing workflows depend on the complete
   CI workflow; they cannot bypass failed platform checks. An index lookup skips
   upload when all built filenames are already published. Partial uploads can
   resume without re-uploading files that already exist.
9. Update installation prose, tag notes with actual tested versions, and
   deploy documentation. Repository README corrections after publication appear
   in PyPI package metadata when included in a new package version.

OptiTrack's historical Windows success is documented separately. No OptiTrack
system is currently available for a fresh hardware retest. Do not delay the
ordinary webcam release for that equipment; keep the advanced SDK feature's
validation status explicit.

Source indices do not prove physical camera identity. Multi-camera two-hand
association, clinical angle validation, absolute precision, and synchronized
exposure claims are outside this initial release's verified capabilities.

The old Git history contains proprietary development copies. New Python and
example artifacts exclude them; do not rewrite history as part of this change.
Review any repository-history distribution obligations separately.

## GitHub release publication

The workflows use the same `uv build` and PyPA publishing action as
`python-open-ephys`, with MaViS's complete CI matrix and release checks retained.
Production is `.github/workflows/publish-pypi.yml`; the manual TestPyPI rehearsal
is `.github/workflows/publish-testpypi.yml`.

For API-token authentication, configure these GitHub Actions secrets in
`Jshulgach/mavis-track` (repository secrets or their matching environments):

| Index | Environment | Secret | Token scope |
| --- | --- | --- | --- |
| PyPI | `pypi` | `PYPI_API_TOKEN` | `mavis-track` on PyPI |
| TestPyPI | `testpypi` | `TEST_PYPI_API_TOKEN` | `mavis-track` on TestPyPI |

Create tokens on the matching index. Use an account-scoped token only for a
first upload if the project does not exist, then replace it with a project-scoped
token. A token scoped to `python-oephys` cannot upload `mavis-track`. Store token
values only in GitHub Actions secrets; never commit them or include them in logs.

The publishing action uses `__token__` and the configured secret. If the secret
is absent, it falls back to Trusted Publishing, which requires a publisher
configured on that index with owner `Jshulgach`, repository `mavis-track`, the
matching workflow filename, and the environment above. The publishing jobs retain
`id-token: write` for this fallback. See the
[PyPA publishing action authentication documentation](https://github.com/pypa/gh-action-pypi-publish#usage).

After validation, create a GitHub release tagged `v<version>` matching
`pyproject.toml`; publishing that release triggers production upload. For a
manual rerun, choose the same release tag in **Actions → Publish PyPI → Run
workflow**. Use **Publish TestPyPI** for the rehearsal. The workflows build once
with `uv build`, check metadata with Twine, and upload those artifacts only after
CI succeeds. A normal push to `main` does not publish to either index.

Already published filenames are skipped. To ship changed code or README content
for an existing version, prepare a new version and matching release tag;
rerunning an old release does not replace its files.

## Manual publication from Windows PowerShell

Run these commands from the repository checkout with Python 3.11 or 3.12 after the platform checks pass
and the new release version is set. Build once, verify the TestPyPI download,
then upload the same artifacts to PyPI. Stop if any command fails. Manual
uploads run independently of GitHub validation.

Create verified accounts and an API token for each site:
[TestPyPI tokens](https://test.pypi.org/manage/account/#api-tokens) and
[PyPI tokens](https://pypi.org/manage/account/#api-tokens). For a first project
upload, create an account-scoped token; subsequent uploads can use a token
scoped to `mavis-track`. Twine prompts for the matching site's token.
See the [PyPI token instructions](https://pypi.org/help/#apitoken) and
[official packaging guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/).

Build and check the artifacts:

```powershell
python -m venv .venv-release
$mavisReleasePython = '.\.venv-release\Scripts\python.exe'
& $mavisReleasePython -m pip install --upgrade pip build twine
$mavisVersion = & $mavisReleasePython -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])"
$mavisDist = "dist\mavis-track-$mavisVersion"
& $mavisReleasePython -m build --outdir $mavisDist
& $mavisReleasePython -m twine check "$mavisDist\*"
```

Publish to TestPyPI:

```powershell
& $mavisReleasePython -m twine upload --repository testpypi --username __token__ "$mavisDist\*"
```

Verify a fresh TestPyPI download. The package wheel comes from TestPyPI;
its dependencies come from the normal PyPI index:

```powershell
python -m venv .venv-testpypi
$mavisTestPython = '.\.venv-testpypi\Scripts\python.exe'
& $mavisTestPython -m pip download --no-deps --no-cache-dir --index-url https://test.pypi.org/simple/ --dest dist\testpypi "mavis-track==$mavisVersion"
& $mavisTestPython -m pip install --index-url https://pypi.org/simple/ "dist\testpypi\mavis_track-$mavisVersion-py3-none-any.whl"
& $mavisTestPython -m pip check
Copy-Item scripts\consumer_smoke.py "$env:TEMP\mavis-testpypi-smoke.py"
& $mavisTestPython "$env:TEMP\mavis-testpypi-smoke.py"
```

Publish the same checked artifacts to real PyPI after TestPyPI and platform
validation pass, using the PyPI token at the prompt:

```powershell
& $mavisReleasePython -m twine upload --repository pypi --username __token__ "$mavisDist\*"
```

After publication, users can install the desktop demo with
`python -m pip install "mavis-track[gui]"` and run `mavis-track demo`.
Published artifacts are immutable. Use a new package version and artifact
directory for any subsequent upload.
