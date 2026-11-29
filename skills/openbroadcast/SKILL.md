---
name: openbroadcast
description: Control OpenBroadcast (AI camera/microphone/speaker effects for AMD GPUs) through its local MCP gateway — toggle and tune effects, switch devices and resolutions, and batch-process media files.
---

# OpenBroadcast agent skill

OpenBroadcast exposes a Model Context Protocol server on the local machine only.

## Connect

```json
{ "mcpServers": { "openbroadcast": { "type": "http", "url": "http://127.0.0.1:18100/gateway" } } }
```

* The server binds the first free port in 18100-18109. If 18100 fails, read
  `%APPDATA%\openbroadcast\gateway.json` (Linux: `~/.config/openbroadcast/gateway.json`), base64-decode it and
  use its `port`.
* Check that the server reports its name as `openbroadcast` before sending anything.
* Clients without Streamable HTTP can use the stdio bridge: `OpenBroadcastCLI.exe --mcp-stdio`
  (or `python -m openbroadcast --mcp-stdio`). The app must already be running; start it hidden with
  `OpenBroadcast.exe --launch-hidden`, and tell the user first that you are starting it.

## Tools

| tool | use |
|---|---|
| `get_broadcast_state` | current effects per section (`effectType`: camera/microphone/speaker/all) |
| `set_effects` | batch `{effectId, enabled, params}` changes, or `{action: "restore_previous_live"}` |
| `describe_effects` | labels, descriptions, params, badges |
| `list_devices` / `set_active_device` / `set_camera_resolution` | devices; ids come from a fresh `list_devices` |
| `submit_file_processing` | one local file + effects; reuse the returned `batchId` for more files |
| `wait_for_processing_update` | first call = snapshot; then pass `cursor` to wait for status changes |
| `get_file_processing_jobs` / `control_file_processing_jobs` | inspect, pause/resume queue, cancel/retry jobs |
| `get_effect_status` / `toggle_effect` | single-effect helpers (UI semantics: conflicts are turned off) |

## Effects

Camera: `background_blur {strength 0-1, mode performance|quality}`, `background_replace {imagePath}`,
`background_remove`, `virtual_key_light {warmth 0-1, strength, environmentPath}`, `vignette {strength, faceTracking}`,
`video_noise_removal {strength}`, `video_super_resolution {outputWidth|outputHeight, mode}`,
`video_frame_generation {multiplier 2|4, model performance|balanced|quality}`, `eye_contact {naturalGaze, strength}`,
`auto_frame {zoom 0-1}`.

Microphone: `noise_removal {strength}`, `room_echo_removal {strength}`, `studio_voice {micProfile default|bright|full|warm}`.

Speaker: `speaker_noise_removal {strength}`, `speaker_echo_removal {strength}` (not available for files).

Incompatible: blur/replace/remove are exclusive; `studio_voice` conflicts with `noise_removal` and
`room_echo_removal`. `set_effects` skips conflicts and lists them in `skipped[]`; file submissions apply the first
of a conflicting pair and report the rest in `skippedEffects`.

## Rules

* `set_effects` reports only exceptions: `failed[]` (`device_not_selected`, `file_not_found`, `timeout`,
  `unavailable`, `failed`) and `skipped[]`. Trust the returned `state`.
* `background_replace.imagePath` must be an existing local absolute path (.png .jpg .jpeg .mp4 .mov .mkv).
* Never resume a queue the user paused, and never retry a job the user cancelled, without asking first.
* Error code `-32602` = fix your arguments; `-32603` with `retryable: true` = try again shortly;
  `-33201` = ask the user to pick a device.
