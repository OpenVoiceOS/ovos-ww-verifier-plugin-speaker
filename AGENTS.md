# AGENTS.md

`ovos-ww-verifier-plugin-speaker` is an OpenVoiceOS wake word verifier. It accepts a wake word only when the voice matches an enrolled speaker.

## Map

| Path | Content |
| :--- | :--- |
| `ovos_ww_verifier_plugin_speaker/__init__.py` | `SpeakerVerifier`: config keys, profiles file, verify, enroll, remove, list |
| `ovos_ww_verifier_plugin_speaker/__main__.py` | the `ovos-speaker-enroll` command |
| `ovos_ww_verifier_plugin_speaker/version.py` | version block that the release workflows write |
| `pyproject.toml` | dependencies, the `opm.wake_word.verifier` entry point, the command |
| `tests/test_unit.py` | policy and profiles, with a mocked embedder |
| `tests/test_ovoscope_e2e.py` | the verifier in a real listener loop, with a fake embedder |
| `tests/test_e2e.py` | the default model on the committed voices, with a model download |
| `tests/test_ovoscope_models_e2e.py` | each model of `speakeronnx` in the listener loop, with a download of each model |
| `tests/fixtures/` | committed synthetic voices |
| `docs/` | user documentation, with `docs/index.md` as the reading order |

## Setup and test

`.github/workflows/build_tests.yml` installs the built package with the `test` extra and prereleases, then runs `pytest tests/` on each Python version of its matrix.

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
.venv/bin/pytest tests/
```

For a run with no model download:

```bash
.venv/bin/pytest tests/test_unit.py tests/test_ovoscope_e2e.py
```

Check the documentation against the source:

```bash
python3 docs/check_examples.py
```

## Rules

- Pull requests go to `dev`. The test, license, OPM, repository health, release preview and label workflows run on them.
- Do not edit `version.py`. The release workflows write it.
- `opm_check.yml` reports if the plugin manager finds a wake word verifier. It reports an error when the plugin import takes more than 6000 ms. The job can pass with these errors, so read its report on the pull request. Keep the `speakeronnx` import inside the methods that use it.
- `tests/test_unit.py` pins the defaults of `model`, `threshold`, `fail_open`, `sample_rate`, `sample_width` and `channels`, and words of the reject log line.
- CI does not synthesize audio. `tests/generate_fixtures.py` makes the fixtures on a developer machine, with `edge-tts` and `ffmpeg`.
- When you change a config key, a default, a command argument, a log line or a public method, change the pages too. `docs/check_examples.py` reports a difference.
