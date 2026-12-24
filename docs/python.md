# Python
<!-- agent-hint
covers: the SpeakerVerifier class, its public methods, and how to load it with ovos-plugin-manager
source: ovos_ww_verifier_plugin_speaker/__init__.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: enrollment.md, ../README.md
-->

This page lists what you can call from your own Python code. The [README](../README.md#example) has a full example.

## SpeakerVerifier

`SpeakerVerifier` is a `HotWordVerifier` of `ovos-plugin-manager`. The `config` dictionary takes the keys in the [README](../README.md#configuration), except `enabled`.

| Call | Returns |
| :--- | :--- |
| `SpeakerVerifier(config=None)` | a verifier object |
| `verify(chunk)` | `True` to accept the audio, `False` to reject it |
| `enroll(name, wav_paths)` | the stored profile, a NumPy vector |
| `remove_profile(name)` | `True` when the profile existed, else `False` |
| `list_profiles()` | the list of enrolled names |

- `verify` takes raw PCM bytes, with no WAV header. The `sample_rate`, `sample_width` and `channels` keys describe them.
- `enroll` takes a list of WAV file paths. It raises an error when it cannot read a file or load the model.
- An object reads the profiles file at its first `verify` call and keeps the result. `enroll` and `remove_profile` on the same object make it read the file again.

## Load it with the plugin manager

The plugin has the entry point `ovos-ww-verifier-speaker` in the group `opm.wake_word.verifier`:

```python
from ovos_plugin_manager.wakewords import load_wake_word_verifier_plugin

SpeakerVerifier = load_wake_word_verifier_plugin("ovos-ww-verifier-speaker")
verifier = SpeakerVerifier(config={"fail_open": False})
```

---
[← Prev](models.md) · [Home](index.md)
