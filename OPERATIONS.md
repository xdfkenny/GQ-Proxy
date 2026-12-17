# GQ-Proxy operations and alerts

This document covers the optional alert bridge and everyday operation. For
architecture and setup, see [README.md](README.md).

## Services

With `docker compose up -d --build`, two containers start:

| Service | Container | Role |
| --- | --- | --- |
| `gqproxy` | `gqproxy` | SeedLink/CAPS/USGS ingest, detection engine, native relay on `:38000`, dashboard/API on `:8720` |
| `alerts` | `gqproxy-alerts` | `tools/discord_alerts.py` reading earthquakes over the native protocol and posting to Discord |

The alert bridge is optional; run only `gqproxy` if you do not need Discord
notifications.

```bash
docker compose ps
docker compose logs -f gqproxy
docker compose logs -f alerts
```

## Archive invariant

A local quake that has a solution is archived before it leaves the live set,
whatever removed it: expiry, a rejected solution, a cluster decaying below
`CLUSTER_MIN_SIZE`, or a merge into a cluster with no solution. Guard:
`tests/test_archive_on_remove.py`.

## Discord alert bridge

`tools/discord_alerts.py` evaluates each earthquake and sends at most one
message per event, deduplicating reports that arrive under different IDs or
revisions. Defaults target Caracas; override `ref_lat`, `ref_lon` and
`ref_label` in `data/discord_alerts.json` for another location.

Configure the webhook in either way:

```bash
# Environment variable
export GQPROXY_DISCORD_WEBHOOK="https://discord.com/api/webhooks/..."
# Or a file mounted in the data volume
echo "https://discord.com/api/webhooks/..." > data/discord_webhook.txt
```

Never commit the webhook file. `data/` is ignored by git.

Default rules:

| Rule | Fires when | Severity | Discord |
| --- | --- | --- | --- |
| `damaging-nearby` | M≥4.5, ≤250 km, MMI≥5.5 at reference | critical | `@here` |
| `strong-nearby` | M≥5.0, ≤500 km, MMI≥2.5 at reference | critical | `@here` |
| `felt-nearby` | M≥3.5, ≤400 km, MMI≥3.0 at reference | warning | posted |
| `moderate-nearby` | M≥4.0, ≤300 km, MMI≥3.0 at reference | warning | posted |
| `well-observed` | M≥4.5 with ≥8 stations | info | log only |
| `major-worldwide` | M≥5.0 anywhere | info | log only |
| `source-down` | proxy link lost for 2 minutes | warning | posted |

Useful commands:

```bash
python -u tools/discord_alerts.py --rules
python -u tools/discord_alerts.py --check
python -u tools/discord_alerts.py --status
python -u tools/discord_alerts.py --dry-run --seconds 30
python -u tools/discord_alerts.py --test-alert strong-nearby
```

`--test-alert` posts one real message marked `TEST ALERT`. Logs are written to
`data/discord_alerts.log` and `data/discord_alerts.jsonl`. Events already in
the engine at startup are treated as history, so a restart does not replay old
alerts.

## Security notes

- The dashboard/API and native protocol have no authentication. Bind them to
  loopback or a trusted LAN, or put an authenticating reverse proxy in front.
- Keep webhooks, API tokens and SSH credentials in environment variables or
  untracked files, never in `config.json`.
- Helper scripts in `tools/` that talk to remote hosts read credentials from
  the environment only.
