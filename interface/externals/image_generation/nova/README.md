# Image node on nova (Qwen-Image-2.1 Turbo, or FLUX.2 klein 9B with a LoRA)

One server, two model families, chosen by `IMAGE_NODE_FAMILY` in the service file. Both run 4-bit
through mflux / MLX with the same HTTP API as the image node on ghost (`~/Data/AI/ImgGen/server.py`
there). Installed as the LaunchDaemon `com.local.image-node`, bound to the tailnet address
`100.64.0.2:8000`.

- **`qwen` (the default of the file; served since 2026-12-23, except one hour on 12-24):**
  Qwen-Image-2.1 Turbo with the Heretic (refusal-ablated) text encoder, 8 steps. Every section
  below without "klein" in its title describes this family.
  Since 2026-12-24 12:24 the service file points `IMAGE_NODE_MODEL` at the Sakura folder
  instead of the Heretic one (see "Sakura text encoder"); the picture model is the same.
- **`klein-9b` (served 2026-12-24 from about 10:10 to 11:10, then dropped by the operator):**
  FLUX.2 klein 9B, 4 steps, with the SNOFS LoRA applied when the model is built. See "klein 9B"
  below, which also says why it was dropped.

Until 2026-12-23 this node served FLUX.2 klein 4B. The klein server file is kept as
`server.py.pre-qwen-20261223`; its weights were deleted, so it cannot run without downloading
them again (see Rollback).

This folder in the agent's repository (`interface/externals/image_generation/nova/`) is the source;
the node runs a copy in `~/Data/AI/image-node/` on nova. After a change here: copy `server.py`
there and restart the service (see Service). The address `100.64.0.2` in this copy is a placeholder
for nova's tailnet address.

## Sakura text encoder (served since 2026-12-24)

`~/Data/AI/Models/sakura-qwen21-q4` on nova: the stock Turbo picture model and decoder at 4-bit
(`OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit`, as links into `qwen-image-2.1-turbo-stock-q4`, which
must stay on disk) with the Sakura text encoder
(`webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF`, file
`Sakura-TextEncoder-Qwen3VL-8B-Uncensored-bf16.safetensors`) saved at 4-bit by
`~/Data/AI/Models/sakura-src/export_text_encoder.py` (peak 3.2 GB, under a minute).

- Sakura's own picture model is the stock Turbo model, only compressed, and its GGUF files are not
  read by mflux; the stock 4-bit picture model is byte-identical to the one in the Heretic folder.
- Measured (1152x768, 8 steps): 143 s and 151 s for new pictures, 199 s for a one-picture edit,
  peak 7.9 to 9.1 GiB, no swap growth. With the same prompts and seeds the Heretic, official and
  Sakura encoders gave nearly the same pictures on three neutral prompts. Not measured: restricted
  prompts.
- `/health` names the encoder of the folder it serves: "Qwen-Image-2.1 Turbo Sakura" here,
  "Qwen-Image-2.1 Turbo Heretic" for the Heretic folder, and the folder's own name in brackets for
  a folder that names neither (`_qwen_label` in `server.py`).
- Published as `Sakura-Qwen-Image-2.1-Turbo-Uncensored-mflux-4bit` on Hugging Face.
- Back to Heretic: remove the `IMAGE_NODE_MODEL` key from the service file (copy without it:
  `com.local.image-node.plist.pre-sakura-20261224`), then `launchctl bootout` and `bootstrap`.

## Files

| File | What it is |
|---|---|
| `server.py` | the server (FastAPI + uvicorn, one process, one render at a time) |
| `start-image-node.sh` | entry point for launchd or a run by hand |
| `ctl.sh` | start / stop / status by hand, with a log (`test-run.log`); not for use while the service runs |
| `test_node.py` | checks every request type and prints time, peak memory and swap |
| `com.local.image-node.plist` | copy of the installed LaunchDaemon |
| `*.pre-qwen-20261223` | the klein versions of `server.py`, `README.md`, `test_node.py` |
| `tmp/` | reference pictures while a render runs (emptied at start) |

Python: `~/Data/AI/.imagegen.venv` (mflux 0.25.0, mlx, fastapi, uvicorn).
Model: `~/Data/AI/Models/qwen-image-2.1-turbo-heretic-q4` (10 GB: transformer 3.96, text encoder
4.89, VAE 1.29). No network is used (`HF_HUB_OFFLINE=1`).

## The model

- Source: `vanch007/Qwen-Image-2.1-Turbo-Heretic-mlx-bf16`, revision `5c27ad64`, public, Qwen
  Research License (non-commercial). It is the official 8-step Turbo transformer and VAE with the
  text encoder replaced by `pottokao/Qwen-Image-2.1-Text-Encoder-Heretic` (Qwen3-VL-8B with
  refusals removed by directional ablation). The transformer is not finetuned.
- The 4-bit folder was saved here from that 33 GB download with mflux's own quantization, one
  shard at a time (the download was deleted afterwards). Two keys mflux 0.25.0 expects were added
  to `text_encoder/config.json` (`rope_scaling`, `rope_theta`, same values as the repo's
  `rope_parameters`).
- Steps: the checkpoint is distilled to **8 steps** on fixed sigma nodes (`sample_sigmas` in
  `model_index.json`), guidance 1. For another count mflux samples the same curve at evenly
  spaced points (it does not cut the schedule short). Measured: 6 steps are clean and slightly
  softer, 4 steps leave a grid pattern.

## The key

Same as ghost: header `X-Ghost-Key`. The server reads `GHOST_API_KEY` from the environment, else
the file `~/Data/AI/.ghost_api_key`, else it refuses to start. `/health`, `/ready` and `/props`
need no key.

## Service

    sudo launchctl kickstart -k system/com.local.image-node      # restart
    sudo launchctl bootout system/com.local.image-node           # stop (stays installed; starts again at boot)
    sudo launchctl bootstrap system /Library/LaunchDaemons/com.local.image-node.plist     # start again

Log: `~/Data/AI/Logs/image-node.log` (one `stages:` line per render: seconds, footprint and MLX
peak of every stage). A start takes about 15 s: the port opens at once, then a 256x256 picture is
rendered as a check, and only then `/ready` answers true.

Test (the service must be running; pictures go to `test-out-qwen/`; about 30 minutes):

    ~/Data/AI/.imagegen.venv/bin/python test_node.py --out test-out-qwen
    ~/Data/AI/.imagegen.venv/bin/python test_node.py --only health,new

## Settings (environment; for the service, add them to the plist's `EnvironmentVariables`)

| Name | Default | Meaning |
|---|---|---|
| `GHOST_API_KEY` | file `~/Data/AI/.ghost_api_key` | the key; `''` turns auth off |
| `IMAGE_NODE_HOST` | `0.0.0.0` | as ghost. The service sets `tailnet` = the tailnet address only |
| `IMAGE_NODE_PORT` | `8000` | |
| `IMAGE_NODE_FAMILY` | `qwen` | `qwen` or `klein-9b`. Another value stops the start |
| `IMAGE_NODE_MODEL` | `~/Data/AI/Models/qwen-image-2.1-turbo-heretic-q4`; for klein `~/Data/AI/Models/flux2-klein-9b-q4` | the model folder |
| `IMAGE_NODE_LORA` | none | klein only: one LoRA file, applied at build time and never merged into the weights |
| `IMAGE_NODE_LORA_SCALE` | `1.0` | klein only: 0 to 2 |
| `IMAGE_NODE_STEPS` | `8`; for klein `4` | default step count, 4 to 8. For Qwen `6` saves about 35 s a picture |
| `IMAGE_NODE_VAE_ENCODE_TILE` | `512` | klein only: reference pictures are encoded in tiles of this many pixels; `0` = untiled |
| `IMAGE_NODE_BUSY_WAIT_S` | `780` | how long a second request queues before `503 GPU busy` |
| `IMAGE_NODE_GEN_TIMEOUT_S` | `600` | a render past this stops at its next step, `504` |
| `IMAGE_NODE_MAX_REFERENCES` | `3` | 1 to 3. One reference is an edit (full size). Several are photos of subjects, read small (see Memory) |
| `IMAGE_NODE_MULTI_REF_RES` | `512` | with several references, each is read at this many pixels squared of area (384 to 768) |
| `IMAGE_NODE_MLX_CACHE_GB` | `1` | MLX buffer cache limit |
| `IMAGE_NODE_SWAP_ABORT_MB` | `700` | swap growth during one render that stops it with `507` |
| `IMAGE_NODE_SWAP_EXIT_MB` | `1400` | swap growth during one render that ends the process |
| `IMAGE_NODE_IDLE_RESTART_GIB` | `3.0` | idle footprint at which the process ends itself so that launchd starts a fresh one; `0` = never |
| `IMAGE_NODE_IDLE_RESTART_QUIET_S` | `600` | the restart waits until no request arrived or ended for this long (at least 30) |

A request may also send `steps` (4 to 8; other values are clamped).

## Timings (measured through the service, 1152x768, 8 steps)

| Request | Seconds |
|---|---|
| new picture | 148-152 |
| edit with one reference | 200 |
| largest portrait / square shapes | 147-151 (768x1152, 928x928) |

A step takes about 17 s (20 s with a reference); the rest is about 12 s (prompt 2 s, decode 8 s).

## Memory

Nothing of the model stays loaded between requests. Idle, the process holds 0.4 GiB after a start
and 1.4-1.8 GiB after renders. For each request the server builds the model object with lazy
weights and runs what mflux's `--low-ram` runs:

1. the text encoder (4.9 GB) reads the prompt, and for an edit the reference picture, and is
   dropped before the steps;
2. the transformer (4.0 GB) is read during the first step and dropped before the decode;
3. the VAE decodes in float32, which needs about 7 GiB for a few seconds;
4. the object is discarded.

Keeping the transformer loaded would put the decode on top of it (over 11 GiB; a run without
`--low-ram` pushed 1.5 GB into swap). Reading the weights again each time costs a few seconds.

| Request | Peak footprint |
|---|---|
| new picture | 7.1-7.3 GiB |
| edit with one reference | 8.5 GiB |
| two FULL-size references (the first version) | 10.9 GiB, swap grew 1.2 GB, stopped by the guard with `507` |
| two references at 512 (since 2026-12-24) | 7.8 GiB, 173 s, no swap growth |
| three references at 512 | steps at 7.4 GiB footprint, 188 s, no swap growth (measured outside the service) |

**Several references (2026-12-24).** With one reference the picture is an edit: the reference is
fitted to the render size and mflux reads it at about 1 MP. With two or three, each is a photo of
something to draw: it keeps its own shape, mflux reads each at `IMAGE_NODE_MULTI_REF_RES` squared
(`output_resolution`), the output size does not follow any of them, and the prompt should name them
"image 1", "image 2" (mflux tags them that way). Why: given two portraits joined into one strip
the model copied the strip, 3 of 3; given the same two as separate references it drew one scene,
4 of 4. The file before this change is `server.py.pre-multiref-20261224`.

## Transparent pictures

`transparent: true` wraps the prompt in the model's own wording for RGBA pictures. The answer is
an RGBA PNG when at least 1% of the pixels came out see-through, otherwise RGB. Measured: a
sticker request gave a clean cut-out (31% see-through). A full scene with the flag (a teapot on a
table by a window) came back with one part of its background cut out, so the flag suits single
subjects, not scenes. Without the flag the PNG is always RGB.

## Differences from ghost

| | ghost | nova | why |
|---|---|---|---|
| Model | Qwen-Image 2.1 Turbo, `sd-cli` process per picture | Qwen-Image-2.1 Turbo with the Heretic text encoder, 4-bit, mflux in one process, weights read per request | 16 GB machine, MLX |
| Steps | always 12, `steps` ignored | 8; `steps` honoured from 4 to 8; default by `IMAGE_NODE_STEPS` | the checkpoint's own schedule |
| Guidance | clamped to 1.0 | always 1.0 | distilled model |
| `negative_prompt` | used only above guidance 1, so never | accepted, never used | same effect |
| `transparent` | RGBA through a prompt template | the same, and RGB when nothing came out see-through | see above |
| References | 1 at most | up to 3: one full-size (an edit) or several small ones | two full-size ones do not fit in memory |
| First reference | fitted to the render size (crop or white bars) | same | the agent pastes parts of the result back |
| Body cap | 24 MB | 56.5 MB | up to three references |
| Sizes | 256-1152 per side, 1152x768 pixels, /32 | same | the agent's texts name this budget |
| Render limit | 750 s, process killed | 600 s, checked between steps | a thread cannot be killed |
| Busy wait | 780 s, then `503 GPU busy, retry shortly` | same | |
| Client leaves | `sd-cli` killed at once | stops at the next step (up to ~20 s) | same reason |
| Out of memory | `507` from sd-cli's output, NvMap retry | `507` when swap grows 700 MB in one render; process ends at 1400 MB | no NvMap here; other services share the machine |
| `501` editing unavailable | when the vision projector is missing | never | no separate file for edits |
| PNG | RGBA | RGB; RGBA only for a see-through result | |
| `/health` | `ok`, `ready`, `load_error` | the same three, plus `model`, `busy`, `footprint_gib`, `swap_used_mb`, `last_render` | for the test script |

## klein 9B (served for one hour on 2026-12-24)

**Dropped the same day.** The operator: "i don't like klein, faceswaps don't work and i got out of
memory errors". The log shows one `507` at 10:53: a one-picture edit grew swap by 0.9 GB in its
first step and the guard stopped it. The service file has no family setting again, so the node
serves Qwen-Image. The klein files stay on nova; to serve klein again, set the two values below.

Service file settings: `IMAGE_NODE_FAMILY=klein-9b` and
`IMAGE_NODE_LORA=~/Data/AI/Models/snofs-klein9b/Klein9b/klein_snofs_v1_4.safetensors` (written
as a full path).

- **Model:** `mflux-community/flux2-klein-9b-mflux-q4` in `~/Data/AI/Models/flux2-klein-9b-q4`
  (8.9 GB, public, not gated). The base model is under the FLUX Non-Commercial License.
- **LoRA:** SNOFS v1.4 for klein 9B from its author's repository `Ashen3/SNOFS` (1.09 GB,
  sha256 `512c7f1d...`). Its licence allows local use and forbids merging it into another weights
  file and passing it on, so the server builds the model with `bake_lora=False` and the file is not
  in this repository. The licence text is beside the file on nova.
- **Why this model:** the operator asked for it as the main model. It draws nudity without the
  refusals of plain klein, and a new picture takes 107 s against 150 s.

Measured through the service on 2026-12-24 (1152x768, 4 steps, LoRA scale 1.0, swap never grew):

| Request | Seconds | Peak footprint |
|---|---|---|
| new picture | 107 | 9.1 GiB |
| edit with one reference (full size) | 225 | 10.5 GiB |
| two references (each scaled to 512 x 512 of area) | 176 | 10.0 GiB |
| three references | 210 | 10.5 GiB |
| two references at FULL size, outside the service | 401 | 12.0 GiB, swap grew 1.6 GB |

A step takes 25 s for a new picture, 54 s with one full-size reference, 42 s and 51 s with two and
three small ones. Start-up render (256x256): 22 s. This family uses about 2 GiB more than Qwen at
every request type.

How it differs from the Qwen family inside the server:

- two mflux classes, `Flux2Klein` for a new picture and `Flux2KleinEdit` when the request has
  references; both are built per request with lazy weights, as for Qwen;
- the text encoder is dropped right after the prompt is encoded, one stage before mflux's memory
  saver would drop it, so the references are encoded without it;
- klein reads a reference at the size of its file. With several references the server scales each
  down to `IMAGE_NODE_MULTI_REF_RES` squared of area itself (Qwen gets mflux's
  `output_resolution` for the same purpose);
- reference pictures are VAE-encoded in tiles, and the latents are cast back to the model's
  precision (the tiled encoder returns float32, which made every step slower on klein 4B);
- no transparent output: `transparent: true` is accepted and the PNG is opaque. The agent's
  launcher sets `GHOST_IMAGE_TRANSPARENT=0` so its texts say so.

Seen in the test pictures: sign text spelled right; an edit ("change the coat to yellow") changed
the coat and also redrew the shop front, so edits do not keep the rest of the picture exactly; with
two and three photos of people the scene is one shared place, and the likeness is good for a
distinctive face and weaker for a plain one. Not tested: face swap, adding a subject to an existing
picture, long runs (idle footprint over many renders).

At start the klein family renders twice at 256x256, a new picture and then an edit of it (51 s
together): the two request types use different mflux classes, so both are proven before the node
says ready.

**Idle restart.** The idle footprint rises by about 0.08 GiB with every render until the process
restarts, in both families (seen in the log since 2026-12-23; not MLX's buffer cache, cause not
found). With klein's higher peaks this leaves less room, so the server ends itself when it holds
`IMAGE_NODE_IDLE_RESTART_GIB` (3.0, about 23 renders after a start) and has been quiet for
`IMAGE_NODE_IDLE_RESTART_QUIET_S` (10 minutes); launchd starts it again, ready in about a minute.
It never does this with a request rendering, queued or uploading. One second before it ends it
answers `503 node warming up`; if a request came in that second the restart is called off, so the
client's next try is served. A restart that could not win back 0.5 GiB over what a fresh process
holds is never due, and `ctl.sh start` turns the restart off (nothing would start the process again). A request that arrives in that minute is retried by the
agent's client after 10 s and 35 s, which is shorter than the restart, so such a request can fail;
the quiet time is there to make that rare. The log line starts with `IDLE RESTART`.
One real two-photo request on 2026-12-24 grew swap by 0.3 GB at its highest point, inside the
guard's 0.7 GB.

Back to Qwen: remove `IMAGE_NODE_FAMILY` and `IMAGE_NODE_LORA` from the service file, restart the
service, and put the agent's launcher back (`start-ghost-agent.sh.pre-klein9b-20261224`). The
server file before this change is `server.py.pre-klein9b-20261224` on nova.

## Rollback to klein 4B

The klein weights are gone, so a rollback needs them again:

1. download FLUX.2 klein 4B 4-bit in mflux format to
   `~/Data/AI/Models/flux2-klein-4b/flux2-klein-4b-mflux-q4` (about 5 GB);
2. `cp server.py.pre-qwen-20261223 server.py` (and the README and test script likewise);
3. `sudo launchctl kickstart -k system/com.local.image-node`.
