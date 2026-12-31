# stt-service

Speech to text for the microphone and for audio documents, using Cohere Transcribe 2 (Apache 2.0) on [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT) with Metal. A 9-second clip takes about 0.3 s on an M4.

Two models fit. The start script takes the 2B file when it is in `model/`, and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) otherwise. nova runs the 2B since 2026-12-31, the Studio runs Nano. The 2B makes fewer mistakes (Greek 4.6 % of words against 7.8 %, English 4.2 % against 5.2 %, about half as many in noise) and needs 2 to 3 times as long. To go back to Nano, move the 2B file out of `model/` and restart the service.

It answers whisper.cpp's `POST /inference`, so `GHOST_STT_URL` points at it as it pointed at `whisper-server`. The model knows 14 languages (en fr de it es pt el nl pl zh ja ko vi ar). Speech in any other language comes out as wrong text.

## Files on the service machine

| Path | What it holds |
|---|---|
| `~/Data/AI/stt-service/app/stt_service.py` | This code |
| `~/Data/AI/stt-service/start-stt-service.sh` | launchd entry point: binds the tailnet address |
| `~/Data/AI/stt-service/lib/` | The `transcribe_cpp` Python package, unpacked from its wheel |
| `~/Data/AI/stt-service/native/` | The runtime library |
| `~/Data/AI/stt-service/model/` | The weights: the 2B (2.4 GB) and/or Nano (528 MB), and Smart Turn (11 MB) |
| `~/Data/AI/Logs/stt-service.log` | Lengths, times and exception types, never the words |

## Set up

```
S=~/Data/AI/stt-service; mkdir -p "$S"/{app,lib,native,model}
R=https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0
curl -L $R/transcribe-native-0.6.0-macos-arm64-metal.tar.gz | tar -xz -C "$S/native"
curl -LO $R/transcribe_cpp-0.6.0-py3-none-any.whl && unzip transcribe_cpp-0.6.0-py3-none-any.whl -d "$S/lib"
curl -L -o "$S/model/cohere-transcribe-2.0-nano-Q8_0.gguf" https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q8_0.gguf
# the 2B, only where it should be served:
curl -L -o "$S/model/cohere-transcribe-2.0-Q8_0.gguf" https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/resolve/main/cohere-transcribe-2.0-Q8_0.gguf
curl -L -o "$S/model/smart-turn-v3.2-Q8_0.gguf" https://huggingface.co/handy-computer/smart-turn-v3.2-gguf/resolve/main/smart-turn-v3.2-Q8_0.gguf
```

The package and the runtime must be the same version. SHA-256: 2B `5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca`, Nano `2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89`, Smart Turn `23ff4cde7f41b2466cfe39ef273ef67d84c00fe203a732b808eafceecdb25982`.

Copy `stt_service.py` to `app/` and `deploy/start-stt-service.sh` to `$S/`. Fill `__USER__` and `__HOME__` in `deploy/com.local.stt-service.plist`, install it to `/Library/LaunchDaemons/` owned by root, then run `sudo launchctl bootstrap system /Library/LaunchDaemons/com.local.stt-service.plist`. Restart it with `sudo launchctl kickstart -k system/com.local.stt-service`.

## Back to Whisper

Whisper was removed from the service machine on 2026-12-22, so going back means installing it again: `brew install whisper.cpp`, the `ggml-large-v3-q5_0.bin` and `ggml-silero-v5.1.2.bin` weights, and a launchd job that runs `whisper-server` on port 8090 with `--vad -vp 300 -vsd 500 -vt 0.35`. The voice activity detection is required; the measurements are in `docs/reference/voice/voice_loop.html` (§4SL). Stop this service first, both use port 8090.

## API

- `GET /health` answers `{"ok": true}`. The model has transcribed a test clip before the port opens.
- `POST /inference`, multipart: `file` (16 kHz mono 16-bit WAV) and optionally `language` (`auto` or a code from the list above). With `turn=1` the answer also has `"ended"`: whether the speaker seems to have finished, from [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) and the punctuation (about 0.02 s, on the CPU). It is a hint for how long to wait: on read sentences cut in the middle it said "finished" for 67% in English and 52% in Greek, against 95% of whole ones. Other fields are ignored. It answers `{"text": "..."}`, with `"truncated": true` when the model ran into its output cap. Errors are a 4xx or 5xx with `{"error": "..."}`. There is no key: like the server it replaced, it trusts the tailnet.
