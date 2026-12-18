# PO-token helper (`com.local.ghost-pot`)

The YouTube route (`knowledge_base(action='transcribe', filename='<youtube url>')`,
code in `src/ghost_agent/memory/youtube_ingest.py`) runs yt-dlp over Tor. YouTube
answers a bare Tor exit with "Sign in to confirm you're not a bot"; a
proof-of-origin (PO) token minted by solving BotGuard locally gets ~4 in 10
circuits through, and the agent rotates circuits until one passes.

* Server: [bgutil-ytdlp-pot-provider](https://github.com/Brainicism/bgutil-ytdlp-pot-provider)
  `server/`, built with `npm install && npx tsc`, installed at `~/Data/AI/PotProvider`
  (`UPSTREAM_COMMIT` records the commit). The matching yt-dlp plugin
  (`bgutil-ytdlp-pot-provider` on PyPI) is installed beside yt-dlp in the yt-dlp
  venv, `~/Data/AI/.ytdlp.venv` (Python 3.11+; not the agent venv, whose
  Python 3.10 cannot run current yt-dlp releases).
* Listens on `127.0.0.1:4416` only. yt-dlp passes its per-attempt Tor proxy in
  each request, so the helper's own fetches ride that circuit — no direct egress.
* Health: `curl -s http://127.0.0.1:4416/ping`. Override the URL for the agent
  with `GHOST_YT_POT_URL`; if the daemon is down the agent tries to spawn the
  server from `GHOST_YT_POT_DIR` (default the path above) as a fallback.
* Update: `bin/update-youtube-stack.sh` (the helper and the yt-dlp venv move
  together — YouTube rotates its challenge): it builds the helper beside the
  live one, upgrades yt-dlp + solver scripts + plugin in the yt-dlp venv, swaps,
  restarts `system/com.local.ghost-pot` and verifies one resolve over Tor.
  `--verify`, `--rollback`, `--plan`, `--which-python`.
