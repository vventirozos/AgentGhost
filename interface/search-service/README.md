# search-service

A small read-only service that runs web searches through the Brave Search API and serves the results as JSON over the tailnet.

The agent holds no Brave key and sends nothing to Brave. This service holds the key and uses the normal internet, by the operator's choice. The agent is not connected to it yet: nothing in `src/` calls it.

## What Brave sees

Brave sees every search text, the API key's account and this machine's IP address. It also guesses a city and postcode from that address; the service drops those before answering. Searches that must not be tied to the account don't belong here.

## Routes

All are `GET`. Every route except `/health` needs the header `X-Search-Service-Key`.

| Route | Answer |
|---|---|
| `/health` | `{"ok": true}`. Open, and says nothing else |
| `/v1/search?q=…` | Results, see below |
| `/v1/quota` | The plan's limit, what Brave last said remains, when it resets, and counts since the service started |

### `/v1/search` parameters

| Name | Values | Default |
|---|---|---|
| `q` | The search text, up to 400 characters and 50 words | required |
| `count` | 1 to 20 | 10 |
| `offset` | 0 to 9 (pages) | 0 |
| `freshness` | `pd`, `pw`, `pm`, `py` (past day, week, month, year) or `YYYY-MM-DDtoYYYY-MM-DD` | none |
| `safesearch` | `off`, `moderate`, `strict` | `moderate` |
| `country`, `search_lang` | Two-letter codes | Brave's choice |

### A good answer

```json
{"ok": true, "engine": "brave", "cached": false, "more": true, "quota_remaining": 1998,
 "results": [{"title": "…", "url": "https://…", "description": "…", "age": "3 weeks ago", "date": "2026-11-13"}]}
```

`age` and `date` appear only when Brave dates the page. `searched_for` appears when Brave corrected the spelling. Titles and descriptions are plain text: Brave's `<strong>` marks and HTML entities are removed.

### A refusal

`{"ok": false, "kind": "…", "text": "…"}`, with the HTTP status and, where it helps, a `Retry-After` header.

| `kind` | Status | Meaning |
|---|---|---|
| `bad_request` | 400 | A parameter is missing or out of range. No Brave call was spent |
| `unauthorized` | 401 | The service key is missing or wrong |
| `quota` | 429 | The month's Brave quota is used up. Nothing is sent to Brave until it resets |
| `rate` | 429 | Brave is limiting the request rate, after one retry |
| `busy` | 429 | The request waited 8 seconds for its turn |
| `key` | 502 | Brave refused the API key |
| `upstream` | 502 | Brave was unreachable or its answer was unreadable |
| `timeout` | 504 | Brave took more than 10 seconds |

## Quota and pacing

The key's plan allows one call a second and 2,000 a month. The service:

- sends one call at a time, at least 1.05 seconds apart, so a burst of searches queues instead of failing;
- answers an identical search from memory for 15 minutes, at no cost;
- reads the remaining quota from Brave's own headers after every call and keeps it in `data/quota.json`, so a restart does not forget a spent month.

## Files on the service machine

| Path | What it holds |
|---|---|
| `~/Data/AI/search-service/app/service.py` | This code |
| `~/Data/AI/search-service/data/quota.json` | Limit, remaining and reset time, mode 0600. No search text |
| `~/Data/AI/.brave_api_key` | The Brave key, 0600. Never leaves this machine |
| `~/Data/AI/.search_service_key` | The key a caller presents. Also on the agent machine |
| `~/Data/AI/Logs/search-service.log` | One line per search: result count, time, cached or not, quota left. No search text and no key |

## Replacing the Brave key

In a real terminal, so the key stays out of any transcript:

```
ssh -t nova '~/Data/AI/search-service/setup-brave-key.sh'
ssh nova 'sudo launchctl kickstart -k system/com.local.search-service'
```

## Running it

`com.local.search-service` is a system LaunchDaemon with `RunAtLoad` and `KeepAlive`, on port 8098. `start-search-service.sh` waits for the tailnet address and binds only that.

```
sudo launchctl print system/com.local.search-service
sudo launchctl kickstart -k system/com.local.search-service
```

To deploy, copy `service.py` to `app/` and run the `kickstart` line. If the plist changes, use `bootout` then `bootstrap`. Replace `__USER__` and `__HOME__` in the plist template before installing it. The code needs only Python's standard library.

## Limits

- Web results only: no news, video or image verticals.
- 2,000 searches a month is small for deep research, which can spend 20 or more on one question.
- The cache is in memory and empties at restart.
- The plan returns no extra snippets, so each result has one short description.
