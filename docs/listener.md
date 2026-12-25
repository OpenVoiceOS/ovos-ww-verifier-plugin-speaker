# In the listener
<!-- agent-hint
covers: when ovos-dinkum-listener calls the verifier, what each result does, the log lines, and the limits
source: ovos_ww_verifier_plugin_speaker/__init__.py, OpenVoiceOS/ovos-dinkum-listener:ovos_dinkum_listener/voice_loop/voice_loop.py, OpenVoiceOS/ovos-dinkum-listener:ovos_dinkum_listener/service.py, OpenVoiceOS/ovos-config:ovos_config/mycroft.conf
generated: no
verify: python3 docs/check_examples.py
see: enrollment.md, models.md
-->

This page shows when `ovos-dinkum-listener` calls the verifier and what the result does.

## When the verifier runs

```mermaid
flowchart LR
    A[The engine detects the wake word] --> B{Speaker verifier}
    B -->|True| C[The listener starts to record]
    B -->|False| D[The listener drops the detection]
```

The verifier gets the last microphone chunks up to the detection. It gets at most `listener.wakeword_chunks_to_save` chunks, 15 by default.

The default configuration sets `listener.vad_pre_wake_enabled` to `true`. With this setting, the audio starts after the voice activity detector finds speech. The verifier can then get less audio than the wake word engine got.

A rejected wake word gives no `recognizer_loop:wakeword` message, no listen sound and no recording. No skill sees the activation.

## The result

| Speaker | Enrolled speakers | `fail_open` | Result |
| :--- | :--- | :--- | :--- |
| an enrolled person | one or more | any | accepted |
| a different person | one or more | any | rejected |
| any person | none | `true` | accepted |
| any person | none | `false` | rejected |

`fail_open` also decides the result when the verifier cannot compute an embedding. This occurs when the model cannot load, or when the audio is not usable, for example very short audio.

## Log lines

The plugin writes one `INFO` line for each comparison:

```text
speaker verifier accepted <name> (score <score>, threshold <threshold>)
speaker verifier rejected unknown speaker (best match <name> score <score>, threshold <threshold>)
```

The first line names the first profile in the file that reaches its threshold. The second line names the profile with the highest score. The plugin writes no line when no speaker is enrolled, or when it cannot compute an embedding.

## More than one verifier

The listener runs each installed verifier that does not have `"enabled": false`. A wake word passes only when no verifier returns `False`.

## What the verifier does not check

The verifier checks the voice of the wake word only:

- It does not check the command after the wake word.
- A `mycroft.mic.listen` message starts a recording with no check.
- In continuous mode (`listener.continuous_listen`) and in hybrid mode (`listener.hybrid_listen`), the listener records speech that has no wake word. The verifier does not check that speech.
- It does not check stop words, other hotwords, or the word that ends sleep mode.
- It does not detect a recording or a synthetic copy of an enrolled voice.

The verifier returns `True` or `False`. It does not tell skills who spoke.

---
[← Prev](enrollment.md) · [Home](index.md) · [Next →](models.md)
