# Models and thresholds
<!-- agent-hint
covers: the speaker model, its license, how to change it, and how to set the acceptance threshold
source: ovos_ww_verifier_plugin_speaker/__init__.py, TigreGotico/speakeronnx:speakeronnx/embedder.py
generated: no
verify: python3 docs/check_examples.py
see: enrollment.md, listener.md
-->

This page shows how to choose the speaker model and the score that accepts a voice.

## The model

The default model is `wespeaker-resnet34`, a WeSpeaker ResNet34 model. Its license is CC-BY-4.0. The first use downloads it from the Hugging Face repository `Wespeaker/wespeaker-voxceleb-resnet34-LM`.

The `model` key accepts an alias of [speakeronnx](https://github.com/TigreGotico/speakeronnx), or the path of an `.onnx` file. A model from a path gets 80 filterbank features of 16 kHz audio, so the file must accept that input.

This command prints the aliases of the installed `speakeronnx`:

```bash
python -c "import speakeronnx; print(*speakeronnx.MODEL_REGISTRY, sep='\n')"
```

The [speakeronnx model page](https://github.com/TigreGotico/speakeronnx/blob/dev/docs/models.md) gives the license of each model, and tells you when to use a `-v2` alias.

## Change the model

A profile is valid only for the model that made it.

1. Enroll each person again, and add `--model <alias>` to the command.
2. Remove each profile that you do not enroll again. See [Enrollment](enrollment.md#list-and-remove-speakers).
3. Set `model` in `mycroft.conf` to the same alias.
4. Set `threshold` for that model.
5. Restart OpenVoiceOS.

## Set the threshold

The score is the cosine similarity between the wake word audio and a profile. The verifier accepts a voice when the score of a profile is equal to or higher than its threshold. A higher threshold rejects more guests, and also more of your own wake words.

**Each model has its own score scale.** The default `0.45` is for `wespeaker-resnet34`. A different model needs a different value.

1. Enroll the speakers.
2. Say the wake word as an enrolled person, and then ask a guest to say it.
3. Read the scores in the [log lines](listener.md#log-lines).
4. Choose a value between the two groups of scores.

For a microphone that is far from the speaker, or for a noisy room, a lower value can be necessary.

To give one person a different threshold, use `per_profile_thresholds`:

```json
{
  "listener": {
    "ww_verifiers": {
      "ovos-ww-verifier-speaker": {
        "threshold": 0.45,
        "per_profile_thresholds": {"Alice": 0.5}
      }
    }
  }
}
```

A low threshold for one name also accepts other voices that reach that score against that profile.

---
[← Prev](listener.md) · [Home](index.md) · [Next →](python.md)
