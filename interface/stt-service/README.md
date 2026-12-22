# stt-service

Speech to text for the microphone and for audio documents, using [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M parameters, Apache 2.0) on [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT) with Metal. A 9-second clip takes about 0.2 s on an M4.

It answers whisper.cpp's `POST /inference`, so `GHOST_STT_URL` points at it as it pointed at `whisper-server`. The model knows 14 languages (en fr de it es pt el nl pl zh ja ko vi ar). Speech in any other language comes out as wrong text.

## Files on the service machine

| Path | What it holds |
|---|---|
| `~/Data/AI/stt-service/app/stt_service.py` | This code |
| `~/Data/AI/stt-service/start-stt-service.sh` | launchd entry point: binds the tailnet address |
| `~/Data/AI/stt-service/lib/` | The `transcribe_cpp` Python package, unpacked from its wheel |
| `~/Data/AI/stt-service/native/` | The runtime library |
| `~/Data/AI/stt-service/model/` | The weights: Nano (528 MB) and Smart Turn (11 MB) |
| `~/Data/AI/Logs/stt-service.log` | Lengths, times and exception types, never the words |

## Set up

```
S=~/Data/AI/stt-service; mkdir -p "$S"/{app,lib,native,model}
R=https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0
curl -L $R/transcribe-native-0.6.0-macos-arm64-metal.tar.gz | tar -xz -C "$S/native"
curl -LO $R/transcribe_cpp-0.6.0-py3-none-any.whl && unzip transcribe_cpp-0.6.0-py3-none-any.whl -d "$S/lib"
curl -L -o "$S/model/cohere-transcribe-2.0-nano-Q8_0.gguf" https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q8_0.gguf
curl -L -o "$S/model/smart-turn-v3.2-Q8_0.gguf" https://huggingface.co/handy-computer/smart-turn-v3.2-gguf/resolve/main/smart-turn-v3.2-Q8_0.gguf
```

The package and the runtime must be the same version. SHA-256: Nano `2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89`, Smart Turn `23ff4cde7f41b2466cfe39ef273ef67d84c00fe203a732b808eafceecdb25982`.

Copy `stt_service.py` to `app/` and `deploy/start-stt-service.sh` to `$S/`. Fill `__USER__` and `__HOME__` in `deploy/com.local.stt-service.plist`, install it to `/Library/LaunchDaemons/` owned by root, then run `sudo launchctl bootstrap system /Library/LaunchDaemons/com.local.stt-service.plist`. Restart it with `sudo launchctl kickstart -k system/com.local.stt-service`.

## Back to Whisper

Both use port 8090, so only one may be installed. Whisper's job is kept as `com.local.whisper-server.plist.off`, which launchd ignores:

```
cd /Library/LaunchDaemons
sudo launchctl bootout system/com.local.stt-service; sudo mv com.local.stt-service.plist com.local.stt-service.plist.off
sudo mv com.local.whisper-server.plist.off com.local.whisper-server.plist; sudo launchctl bootstrap system /Library/LaunchDaemons/com.local.whisper-server.plist
```

## API

- `GET /health` answers `{"ok": true}`. The model has transcribed a test clip before the port opens.
- `POST /inference`, multipart: `file` (16 kHz mono 16-bit WAV) and optionally `language` (`auto` or a code from the list above). With `turn=1` the answer also has `"ended"`: whether the speaker seems to have finished, from [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) and the punctuation (about 0.02 s, on the CPU). It is a hint for how long to wait: on read sentences cut in the middle it said "finished" for 67% in English and 52% in Greek, against 95% of whole ones. Other fields are ignored. It answers `{"text": "..."}`, with `"truncated": true` when the model ran into its output cap. Errors are a 4xx or 5xx with `{"error": "..."}`. There is no key: like the server it replaced, it trusts the tailnet.
