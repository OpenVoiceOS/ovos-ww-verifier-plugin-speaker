# ovos-ww-verifier-plugin-speaker
<!-- agent-hint
covers: what the speaker verifier does, how to install and enroll, and each config key with its default
source: ovos_ww_verifier_plugin_speaker/__init__.py, pyproject.toml, tests/test_e2e.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

An [OpenVoiceOS](https://github.com/OpenVoiceOS) wake word verifier plugin that checks who said the wake word. You enroll the voices of your household. When a different voice says the wake word, the listener drops the activation. The voice comparison runs on your device, with [speakeronnx](https://github.com/TigreGotico/speakeronnx).

## Install

```bash
uv pip install --prerelease=allow ovos-ww-verifier-plugin-speaker "ovos-dinkum-listener>=0.6.0a1"
```

`--prerelease=allow` lets uv install prereleases. PyPI has only prereleases of this plugin, and `ovos-dinkum-listener` loads verifiers from the prerelease 0.6.0a1.

Run the command in the environment that runs OpenVoiceOS. The first use of a speaker model downloads it from Hugging Face.

## Enroll a speaker

```bash
ovos-speaker-enroll Alice alice1.wav alice2.wav alice3.wav
```

Run the command as the user that runs the listener. Then restart OpenVoiceOS. See [Enrollment](docs/enrollment.md).

## Configuration

The listener runs each installed verifier, also one with no section in `mycroft.conf`. This section changes the settings of this plugin:

```json
{
  "listener": {
    "ww_verifiers": {
      "ovos-ww-verifier-speaker": {
        "threshold": 0.45,
        "fail_open": false
      }
    }
  }
}
```

With `fail_open` set to `false`, the assistant ignores the wake word until you enroll a speaker. With the default `true` and no enrolled speaker, the verifier accepts each voice. Restart OpenVoiceOS after you change this section.

Each key is optional:

| Key | Default | Effect |
| :--- | :--- | :--- |
| `model` | `wespeaker-resnet34` | A `speakeronnx` model alias, or the path of an `.onnx` file. See [Models and thresholds](docs/models.md). |
| `threshold` | `0.45` | The lowest cosine similarity that accepts a voice. |
| `fail_open` | `true` | The result when no speaker is enrolled, or when the verifier cannot compute an embedding. |
| `per_profile_thresholds` | `{}` | A threshold for each name, in place of `threshold`. |
| `profiles_path` | `~/.local/share/ovos_speaker_verifier/profiles.json` | The file that holds the profiles. `XDG_DATA_HOME` replaces `~/.local/share`. |
| `sample_rate` | `16000` | Sample rate of the microphone audio, in Hz. |
| `sample_width` | `2` | Bytes for each sample of the microphone audio. |
| `channels` | `1` | Channels of the microphone audio. |
| `enabled` | `true` | The listener reads this key. `false` stops the verifier and keeps it installed. |

## Example

Run this from a clone of this repository, which has synthetic test voices in `tests/fixtures/`:

```python
import wave

from ovos_ww_verifier_plugin_speaker import SpeakerVerifier

verifier = SpeakerVerifier({"profiles_path": "./example/profiles.json", "fail_open": False})
verifier.enroll("Alice", ["tests/fixtures/speaker_a_enroll_1.wav",
                          "tests/fixtures/speaker_a_enroll_2.wav"])

for clip in ["tests/fixtures/speaker_a_verify.wav", "tests/fixtures/speaker_b_guest.wav"]:
    with wave.open(clip, "rb") as wav:
        print(verifier.verify(wav.readframes(wav.getnframes())))
```

The first clip has the enrolled voice, and the second clip has a different voice. The script prints these values, and the log lines of the plugin can appear between them:

```text
True
False
```

## Documentation

| Page | What you get there |
| :--- | :--- |
| [Enrollment](docs/enrollment.md) | the command, the recordings, the profiles file, and how to remove a speaker |
| [In the listener](docs/listener.md) | what a rejected wake word does, the log lines, and what the verifier does not check |
| [Models and thresholds](docs/models.md) | how to choose a speaker model and set the threshold |
| [Python](docs/python.md) | the class and its methods |
| [Make OVOS Answer Only Your Voice](https://openvoiceos.github.io/beta-technical-manual/answer-only-your-voice/) | the setup walk-through in the OpenVoiceOS technical manual |

## Credits

Developed by [TigreGótico](https://tigregotico.pt) for [OpenVoiceOS](https://openvoiceos.org).

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

## License

Apache-2.0, see [LICENSE](./LICENSE).
