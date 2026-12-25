# Enrollment
<!-- agent-hint
covers: the ovos-speaker-enroll command, the recordings, the profiles file, and how to list and remove a speaker
source: ovos_ww_verifier_plugin_speaker/__main__.py, ovos_ww_verifier_plugin_speaker/__init__.py
generated: no
verify: python3 docs/check_examples.py
see: listener.md, models.md
-->

This page shows how to add, list and remove the voices that the verifier accepts.

## Enroll a speaker

```bash
ovos-speaker-enroll Alice alice1.wav alice2.wav alice3.wav
```

1. Record one or more WAV files of one person.
2. Run the command with the name of the person and the files. Use the same user account that runs the listener.
3. Restart OpenVoiceOS. A listener that runs keeps the profiles that it read before.

The command prints these lines:

```text
Enrolled '<name>' from <number> clip(s).
Profile dim=<size>  norm=<length>
Profiles saved to: <path>
Enrolled speakers: <list of names>
```

## Arguments

| Argument | Default | Effect |
| :--- | :--- | :--- |
| `name` | required | The name of the speaker. |
| `wavs` | required | One or more WAV files. |
| `--model` | `wespeaker-resnet34` | A `speakeronnx` model alias, or the path of an `.onnx` file. |
| `--profiles-path` | the default profiles file | The file that holds the profiles. |

The command does not read `mycroft.conf`. When your `mycroft.conf` sets `model` or `profiles_path`, give the same value with `--model` or `--profiles-path`.

## Recordings

- Use PCM WAV files. `speakeronnx` mixes stereo to mono and changes the sample rate to the rate of the model.
- Use 5 to 30 seconds of speech for each person, in total.
- More clips give a better profile.

The verifier stores one profile for each name. The profile is the mean of the embeddings of the clips, scaled to length 1. When you enroll a name a second time, the command replaces the profile of that name.

## The profiles file

The default file is `~/.local/share/ovos_speaker_verifier/profiles.json`. When the environment sets `XDG_DATA_HOME`, the plugin uses that folder in place of `~/.local/share`.

The file is a JSON object. Each key is a name, and each value is a list of numbers. The file holds no audio.

To use a different file, give its full path in `profiles_path`. The plugin does not expand `~` in that value.

## List and remove speakers

The command has no option to list or remove speakers. Use Python:

```python
from ovos_ww_verifier_plugin_speaker import SpeakerVerifier

verifier = SpeakerVerifier()
print(verifier.list_profiles())
verifier.remove_profile("Alice")
```

`SpeakerVerifier()` uses the default profiles file. For a different file, pass `{"profiles_path": "<full path>"}`. Restart OpenVoiceOS after you remove a speaker.

---
[Home](index.md) · [Next →](listener.md)
