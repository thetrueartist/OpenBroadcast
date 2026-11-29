"""MCP tool implementations (same public contract as the NVIDIA Broadcast 2.3
agent gateway, so existing skills/agents can drive this app)."""
from __future__ import annotations

import os
from typing import Any, Callable

from ..branding import APP_NAME
from ..core import catalog

INVALID_PARAMS = -32602
INTERNAL = -32603
DEVICE_NOT_SELECTED = -33201
FILE_INVALID_INPUT = -33001
FILE_PATH_NOT_FOUND = -33002
FILE_EFFECT_UNSUPPORTED = -33003
FILE_JOB_NOT_FOUND = -33004


class ToolError(Exception):
    def __init__(self, code: int, message: str, data: dict | None = None, retryable: bool = False,
                 suggested_fix: str = ""):
        super().__init__(message)
        self.code = code
        self.data = data or {}
        self.retryable = retryable
        self.suggested_fix = suggested_fix

    def payload(self) -> dict:
        err = {"code": self.code, "message": str(self), "retryable": self.retryable}
        if self.suggested_fix:
            err["suggestedFix"] = self.suggested_fix
        if self.data:
            err["data"] = self.data
        return {"error": err}


SECTION_OF_KIND = {"camera": catalog.CAMERA, "microphone": catalog.MICROPHONE, "speaker": catalog.SPEAKER}
BG_EXT = (".png", ".jpg", ".jpeg", ".mp4", ".mov", ".mkv")


def _effect_param_schema(spec: catalog.EffectSpec) -> dict:
    props = {p.name: p.schema() for p in spec.params}
    return {"type": "object", "properties": props, "additionalProperties": False}


def _effects_items_schema(file_mode: bool = False) -> dict:
    ids = [e.id for e in catalog.EFFECTS if (e.file_supported or not file_mode)]
    item = {"type": "object", "properties": {"effectId": {"type": "string", "enum": ids},
                                             "params": {"type": "object", "additionalProperties": True}},
            "required": ["effectId"], "additionalProperties": False}
    if not file_mode:
        item["properties"]["enabled"] = {"type": "boolean"}
        item["required"] = ["effectId", "enabled"]
    return item


def instructions() -> str:
    lines = [f"{APP_NAME} agent gateway. Control live camera / microphone / speaker effects, devices and "
             "file processing.", "", "Effects (id { params }):"]
    for e in catalog.EFFECTS:
        ps = ", ".join(f"{p.name}: {p.type}" + (f" {p.min}-{p.max}" if p.min is not None else "")
                       + (f" {p.enum}" if p.enum else "") for p in e.params)
        lines.append(f"- [{e.section}] {e.id} {{ {ps} }}")
    lines.append("")
    lines.append("Incompatible groups; set_effects skips conflicts:")
    for g in catalog.INCOMPATIBLE_GROUPS:
        lines.append("- " + " + ".join(g))
    return "\n".join(lines)


def _validate_bg_path(p: str) -> None:
    if not isinstance(p, str) or not p:
        raise ToolError(INVALID_PARAMS, "imagePath must be a non-empty string")
    if p.startswith("\\\\") or p.startswith("//"):
        raise ToolError(INVALID_PARAMS, "UNC, device and extended-length paths are not allowed")
    if not os.path.isabs(p) or len(p.encode()) > 259:
        raise ToolError(INVALID_PARAMS, "imagePath must be a local absolute path of at most 259 bytes")
    if not p.lower().endswith(BG_EXT):
        raise ToolError(INVALID_PARAMS, f"imagePath must end with one of {', '.join(BG_EXT)}")


class Tools:
    def __init__(self, engine):
        self.engine = engine
        self.defs: list[dict] = []
        self.handlers: dict[str, Callable[[dict], Any]] = {}
        self._register()

    def _add(self, name, title, description, input_schema, handler, read_only=False, destructive=False,
             idempotent=None, output_schema=None):
        ann = {"title": title, "readOnlyHint": read_only, "destructiveHint": destructive, "openWorldHint": False}
        if idempotent is not None:
            ann["idempotentHint"] = idempotent
        d = {"name": name, "description": description, "inputSchema": input_schema, "annotations": ann}
        d["outputSchema"] = output_schema or {"type": "object", "additionalProperties": True}
        self.defs.append(d)
        self.handlers[name] = handler

    # ------------------------------------------------------------ register
    def _register(self) -> None:
        self._add("get_broadcast_state", "Read Broadcast state",
                  f"Read current {APP_NAME} effect state. Use for later current-state questions; do not answer "
                  "them from prior tool results.",
                  {"type": "object", "properties": {"effectType": {"type": "string", "enum": [
                      "camera", "microphone", "speaker", "all"], "description": "Section filter."}},
                   "additionalProperties": False}, self.get_broadcast_state, read_only=True)
        self._add("set_effects", "Change Broadcast effects",
                  "Change Live effects or restore those suspended by Files processing. Batch changes in one call.",
                  {"type": "object", "properties": {
                      "effects": {"type": "array", "minItems": 1, "items": _effects_items_schema()},
                      "action": {"type": "string", "enum": ["restore_previous_live"]}},
                   "additionalProperties": False}, self.set_effects, destructive=True, idempotent=True)
        self._add("describe_effects", "Describe effects",
                  "Describe effects. Use only when the user asks what an effect does.",
                  {"type": "object", "properties": {
                      "effectId": {"type": "string", "enum": [e.id for e in catalog.EFFECTS]},
                      "section": {"type": "string", "enum": list(catalog.SECTIONS)}},
                   "additionalProperties": False}, self.describe_effects, read_only=True)
        self._add("submit_file_processing", "Process media file",
                  "Submit one local media file. Reuse the returned batchId on related submissions, then call "
                  "wait_for_processing_update once for the batch.",
                  {"type": "object", "properties": {
                      "_version": {"type": "integer", "enum": [1]},
                      "batchId": {"type": "string"},
                      "inputPath": {"type": "string"},
                      "effects": {"type": "array", "minItems": 1, "maxItems": 32,
                                  "items": _effects_items_schema(True)},
                      "outputFolder": {"type": "string"}, "outputPath": {"type": "string"}},
                   "required": ["inputPath", "effects"], "additionalProperties": False},
                  self.submit_file_processing, destructive=True, idempotent=False)
        self._add("get_file_processing_jobs", "List file-processing jobs",
                  "Get one file-processing job or list recent jobs.",
                  {"type": "object", "properties": {
                      "_version": {"type": "integer", "enum": [1]}, "jobId": {"type": "string"},
                      "status": {"type": "string", "enum": ["queued", "in_progress", "completed", "failed",
                                                            "cancelled"]},
                      "limit": {"type": "integer", "minimum": 1, "maximum": 200},
                      "offset": {"type": "integer", "minimum": 0}}, "additionalProperties": False},
                  self.get_file_processing_jobs, read_only=True)
        self._add("wait_for_processing_update", "Wait for file-processing updates",
                  "Return a batch snapshot immediately without cursor; with cursor, wait until a job status or "
                  "queue pause state changes. Progress-only updates do not wake it.",
                  {"type": "object", "properties": {
                      "_version": {"type": "integer", "enum": [1]}, "batchId": {"type": "string"},
                      "cursor": {"type": "string"},
                      "timeoutMs": {"type": "integer", "minimum": 1000, "maximum": 300000}},
                   "required": ["batchId"], "additionalProperties": False},
                  self.wait_for_processing_update, read_only=True)
        self._add("control_file_processing_jobs", "Control file-processing jobs",
                  "Pause or resume the shared file-processing queue, cancel jobs, or retry eligible failed jobs.",
                  {"type": "object", "properties": {
                      "_version": {"type": "integer", "enum": [1]},
                      "action": {"type": "string", "enum": ["pause", "resume", "cancel", "retry"]},
                      "jobIds": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                      "all": {"type": "boolean"}}, "required": ["action"], "additionalProperties": False},
                  self.control_file_processing_jobs, destructive=True, idempotent=False)
        self._add("list_devices", "Broadcast: List devices",
                  "List devices by kind. Call before switching devices or when the user asks what is available.",
                  {"type": "object", "properties": {"kind": {"type": "string", "enum": [
                      "camera", "microphone", "speaker", "all"]}}, "additionalProperties": False},
                  self.list_devices, read_only=True)
        self._add("set_active_device", "Broadcast: Switch device",
                  "Switch the active camera, microphone, or speaker. For cameras, optionally set resolution in "
                  "the same call.",
                  {"type": "object", "properties": {
                      "kind": {"type": "string", "enum": ["camera", "microphone", "speaker"]},
                      "deviceId": {"type": "string"}, "width": {"type": "integer"}, "height": {"type": "integer"},
                      "frameRate": {"type": "number"}}, "required": ["kind", "deviceId"],
                   "additionalProperties": False}, self.set_active_device, destructive=True, idempotent=True)
        self._add("set_camera_resolution", "Broadcast: Set camera resolution",
                  "Change resolution on the active camera. If switching cameras too, use set_active_device with "
                  "resolution instead.",
                  {"type": "object", "properties": {
                      "deviceId": {"type": "string"}, "width": {"type": "integer"}, "height": {"type": "integer"},
                      "frameRate": {"type": "number"}}, "required": ["deviceId", "width", "height"],
                   "additionalProperties": False}, self.set_camera_resolution, destructive=True, idempotent=True)
        # Stream Deck style helpers
        self._add("get_effect_status", "Get effect status", "Return whether one effect is enabled.",
                  {"type": "object", "properties": {"effectId": {"type": "string", "enum": [
                      e.id for e in catalog.EFFECTS]}}, "required": ["effectId"], "additionalProperties": False},
                  self.get_effect_status, read_only=True)
        self._add("toggle_effect", "Toggle effect", "Toggle one effect on or off (conflicting effects are "
                  "turned off, like the app UI).",
                  {"type": "object", "properties": {"effectId": {"type": "string", "enum": [
                      e.id for e in catalog.EFFECTS]}}, "required": ["effectId"], "additionalProperties": False},
                  self.toggle_effect, destructive=True, idempotent=False)

    # ------------------------------------------------------------- effects
    def get_broadcast_state(self, args: dict) -> dict:
        return self.engine.effect_state(args.get("effectType") or "all")

    def set_effects(self, args: dict) -> dict:
        st = self.engine.state
        if "action" in args and "effects" in args:
            raise ToolError(INVALID_PARAMS, "Pass either 'effects' or 'action', not both")
        if args.get("action") == "restore_previous_live":
            restored = st.restore_live()
            if restored and self.engine.files is not None:
                self.engine.files.pause()
            return {"success": True, "event": "live_effects_restored" if restored else "no_change",
                    "state": self._public_state()}
        effects = args.get("effects")
        if not effects:
            raise ToolError(INVALID_PARAMS, "effects is required")
        if st.has_live_snapshot():
            st.restore_live()
            if self.engine.files is not None:
                self.engine.files.pause()
        failed, skipped = [], []
        applied = 0
        for item in effects:
            eid = item.get("effectId")
            if eid not in catalog.BY_ID:
                raise ToolError(INVALID_PARAMS, f"Unknown effectId '{eid}'")
            if "enabled" not in item:
                raise ToolError(INVALID_PARAMS, f"'enabled' is required for {eid}")
            enabled = bool(item["enabled"])
            spec = catalog.BY_ID[eid]
            if not self.engine.device_selected(spec.section):
                failed.append({"effectId": eid, "reason": "device_not_selected", "deviceType": spec.section,
                               "requiresUserInput": True})
                continue
            params = item.get("params") or {}
            try:
                params = catalog.validate_params(eid, params) if enabled else {}
            except ValueError as e:
                raise ToolError(INVALID_PARAMS, str(e))
            if enabled and eid == "background_replace":
                path = params.get("imagePath") or st.effect(eid).get("imagePath")
                if path:
                    _validate_bg_path(path)
                if not path or not os.path.isfile(path):
                    failed.append({"effectId": eid, "reason": "file_not_found", "imagePath": path,
                                   "requiresUserInput": True})
                    continue
            if enabled and eid == "video_super_resolution" and params:
                from ..video.effects import vsr_output_size
                cur = st.effect(eid)
                w = int(params.get("outputWidth", cur.get("outputWidth", 0)) or 0)
                h = int(params.get("outputHeight", cur.get("outputHeight", 0)) or 0)
                cam = self.engine.video.capture if self.engine.video else None
                sw, sh = (cam.width, cam.height) if cam and cam.width else (1280, 720)
                if vsr_output_size(sw, sh, w, h) is None:
                    raise ToolError(INVALID_PARAMS, "Output must keep the source aspect ratio, upscale it, keep the "
                                                    "short edge at 2160 or below and stay within 4096 per dimension")
            try:
                res = st.set_effect(eid, enabled, params, exclusive=False)
            except Exception:  # noqa: BLE001
                failed.append({"effectId": eid, "reason": "failed"})
                continue
            if not res["applied"]:
                skipped.append({"effectId": eid, "conflictsWith": res["conflictsWith"]})
                continue
            applied += 1
        if applied == 0:
            if failed and all(f["reason"] == "device_not_selected" for f in failed):
                raise ToolError(DEVICE_NOT_SELECTED, "No effect could be applied: no device is selected",
                                {"failed": failed}, suggested_fix="Select a device with set_active_device.")
            if failed and all(f["reason"] == "file_not_found" for f in failed):
                raise ToolError(INVALID_PARAMS, "Background source file not found", {"failed": failed},
                                suggested_fix="Ask the user for an existing local image or video file.")
            if skipped and not failed:
                raise ToolError(INTERNAL, "No effect could be applied (requested effects conflict)",
                                {"skipped": skipped})
            raise ToolError(INTERNAL, "No effect could be applied", {"failed": failed, "skipped": skipped},
                            retryable=True)
        out: dict = {"success": not failed and not skipped, "state": self._public_state()}
        if failed:
            out["failed"] = failed
        if skipped:
            out["skipped"] = skipped
        return out

    def _public_state(self) -> dict:
        s = self.engine.effect_state("all")
        s.pop("warnings", None)
        return s

    def describe_effects(self, args: dict) -> dict:
        eid, section = args.get("effectId"), args.get("section")
        out = []
        for e in catalog.EFFECTS:
            if eid and e.id != eid:
                continue
            if section and e.section != section:
                continue
            out.append(e.describe(True))
        return {"effects": out}

    def get_effect_status(self, args: dict) -> dict:
        eid = args["effectId"]
        st = self.engine.effect_state(catalog.BY_ID[eid].section)
        return {"effectId": eid, **st[catalog.BY_ID[eid].section][eid]}

    def toggle_effect(self, args: dict) -> dict:
        eid = args["effectId"]
        cur = self.engine.state.effect(eid).get("enabled", False)
        res = self.engine.set_effect_ui(eid, not cur)
        return {"effectId": eid, "enabled": not cur, "disabled": res.get("disabled", [])}

    # --------------------------------------------------------------- files
    def _files(self):
        fp = self.engine.files
        if fp is None:
            raise ToolError(-33005, "File processor not ready", retryable=True)
        return fp

    def submit_file_processing(self, args: dict) -> dict:
        from ..files.processor import FileError
        if args.get("outputFolder") and args.get("outputPath"):
            raise ToolError(INVALID_PARAMS, "Pass outputFolder or outputPath, not both")
        try:
            for e in args.get("effects", []):
                if e.get("effectId") == "background_replace":
                    _validate_bg_path((e.get("params") or {}).get("imagePath", ""))
                if e.get("effectId") in catalog.BY_ID and not catalog.BY_ID[e["effectId"]].file_supported \
                        and len(args.get("effects", [])) == 1:
                    raise ToolError(FILE_EFFECT_UNSUPPORTED, "Speaker effects are not supported for file "
                                                             "processing")
            job = self._files().submit(args["inputPath"], args["effects"], args.get("batchId"),
                                       args.get("outputFolder"), args.get("outputPath"))
        except FileError as e:
            raise ToolError(e.code, str(e), e.data)
        return job.public()

    def get_file_processing_jobs(self, args: dict) -> dict:
        fp = self._files()
        if args.get("jobId"):
            j = fp.get(args["jobId"])
            if j is None:
                raise ToolError(FILE_JOB_NOT_FOUND, f"File-processing job '{args['jobId']}' not found")
            return j.public()
        limit = int(args.get("limit", 50))
        offset = int(args.get("offset", 0))
        jobs, total = fp.list(args.get("status"), limit, offset)
        return {"jobs": [j.public() for j in jobs], "total": total, "limit": limit, "offset": offset}

    def wait_for_processing_update(self, args: dict) -> dict:
        fp = self._files()
        bid = args["batchId"]
        if not fp.batch(bid):
            raise ToolError(FILE_JOB_NOT_FOUND, f"No file-processing batch '{bid}'")
        cursor = args.get("cursor")
        ended = "snapshot"
        if cursor is not None:
            try:
                cur = int(cursor)
            except ValueError:
                raise ToolError(INVALID_PARAMS, "Invalid cursor")
            timeout = min(int(args.get("timeoutMs", 120000)), 300000) / 1000
            before = {j.id: j.status for j in fp.batch(bid)}
            paused_before = fp.paused
            status = fp.batch_status(fp.batch(bid), fp.paused)
            if status in ("completed", "failed", "cancelled", "mixed", "paused_by_user"):
                ended = "batch_ended" if status != "paused_by_user" else "status_changed"
            else:
                import time as _t
                deadline = _t.monotonic() + timeout
                v = cur
                while True:
                    remaining = deadline - _t.monotonic()
                    if remaining <= 0:
                        ended = "timeout"
                        break
                    v = fp.wait_for_update(v, remaining)
                    after = {j.id: j.status for j in fp.batch(bid)}
                    if after != before or fp.paused != paused_before:
                        st2 = fp.batch_status(fp.batch(bid), fp.paused)
                        ended = "batch_ended" if st2 in ("completed", "failed", "cancelled", "mixed") \
                            else "status_changed"
                        break
        jobs = fp.batch(bid)
        status = fp.batch_status(jobs, fp.paused)
        summary = {"total": len(jobs), "queued": 0, "inProgress": 0, "completed": 0, "failed": 0, "cancelled": 0}
        for j in jobs:
            key = {"in_progress": "inProgress"}.get(j.status, j.status)
            summary[key] = summary.get(key, 0) + 1
        out = {"batchId": bid, "cursor": str(fp.version), "status": status, "endedBecause": ended,
               "summary": summary, "jobs": [j.public() for j in jobs]}
        if status == "paused_by_user":
            out["message"] = ("The user stopped file processing. Ask the user in the conversation before "
                              "resuming; only after an explicit yes call control_file_processing_jobs with "
                              "action 'resume'.")
        return out

    def control_file_processing_jobs(self, args: dict) -> dict:
        fp = self._files()
        action = args["action"]
        ids, all_ = args.get("jobIds"), bool(args.get("all"))
        if action in ("pause", "resume"):
            if ids or "all" in args:
                raise ToolError(INVALID_PARAMS, "pause/resume are queue-wide and take no jobIds or all")
            ev = fp.pause() if action == "pause" else fp.resume()
            return {"event": ev, "jobIds": [], "jobs": []}
        if bool(ids) == all_:
            raise ToolError(INVALID_PARAMS, "Pass exactly one of jobIds or all:true")
        if ids:
            missing = [i for i in ids if fp.get(i) is None]
            if missing:
                raise ToolError(FILE_JOB_NOT_FOUND, "One or more file-processing jobs were not found",
                                {"jobIds": missing})
        jobs = fp.cancel(ids, all_) if action == "cancel" else fp.retry(ids, all_)
        if not jobs:
            return {"event": "no_change", "jobIds": [], "jobs": []}
        ev = "jobs_cancelled" if action == "cancel" else "jobs_requeued"
        return {"event": ev, "jobIds": [j.id for j in jobs],
                "jobs": [{"id": j.id, "batchId": j.batchId, "status": j.status, "progress": j.progress}
                         for j in jobs]}

    # ------------------------------------------------------------- devices
    def list_devices(self, args: dict) -> dict:
        return self.engine.list_devices(args.get("kind") or "all")

    def _find_device(self, kind: str, device_id: str) -> dict:
        key = {"camera": "cameras", "microphone": "microphones", "speaker": "speakers"}[kind]
        devs = self.engine.list_devices(kind).get(key, [])
        for d in devs:
            if d["id"] == device_id:
                return d
        raise ToolError(INVALID_PARAMS, f"Device '{device_id}' not found. Call list_devices with kind='{kind}' to "
                                        "get valid IDs.", {"availableDevices": devs})

    def _match_resolution(self, cam: dict, w: int, h: int, fps) -> dict:
        rows = [r for r in cam.get("availableResolutions", []) if r["width"] == w and r["height"] == h]
        if not rows:
            raise ToolError(INVALID_PARAMS, f"{w}x{h} is not available on {cam['name']}",
                            {"availableResolutions": cam.get("availableResolutions", [])})
        if fps is None:
            rates = sorted({r["frameRate"] for r in rows})
            if len(rates) > 1:
                raise ToolError(INVALID_PARAMS, f"{w}x{h} is available at multiple frame rates ("
                                + ", ".join(f"{r}fps" for r in rates) + "). Ask the user which frame rate to use "
                                "— do not pick a default.",
                                {"requiresUserInput": True, "reason": "ambiguous_frame_rate", "width": w,
                                 "height": h, "frameRateOptions": rows})
            return rows[0]
        for r in rows:
            if abs(r["frameRate"] - float(fps)) < 0.5:
                return r
        return dict(rows[0], requestedFrameRate=fps)

    def set_active_device(self, args: dict) -> dict:
        kind = args["kind"]
        dev = self._find_device(kind, args["deviceId"])
        has_res = any(k in args for k in ("width", "height", "frameRate"))
        if has_res and kind != "camera":
            raise ToolError(INVALID_PARAMS, f"Resolution arguments are only valid for cameras, not {kind}. Omit "
                                            "resolution fields when switching a " + kind + ".")
        res_row = None
        if has_res:
            if "width" not in args or "height" not in args:
                raise ToolError(INVALID_PARAMS, "width and height are both required")
            res_row = self._match_resolution(dev, int(args["width"]), int(args["height"]), args.get("frameRate"))
        if dev.get("active") and not has_res:
            return {"success": True, "alreadyActive": True,
                    "message": f"{dev['name']} is already the active {kind} — no change made.",
                    "device": {"id": dev["id"], "name": dev["name"]}}
        self.engine.set_active_device(kind, dev["id"])
        if res_row:
            self.engine.set_camera_resolution(res_row["width"], res_row["height"], res_row["frameRate"])
        out = {"success": True, "message": f"Switched {kind} to {dev['name']}",
               "device": {"id": dev["id"], "name": dev["name"]}, "deviceConfirmed": True}
        if res_row:
            out["resolution"] = self._confirm_resolution(res_row, args.get("frameRate"))
            if not out["resolution"]["confirmed"]:
                out["success"] = False
                out["message"] = (f"Switched camera to {dev['name']}, but the requested resolution was not applied. "
                                  "The camera may not support it — see resolution.actual or call list_devices.")
                out["state"] = {"cameras": self.engine.list_devices("camera").get("cameras", [])}
            elif "requestedFrameRate" in out["resolution"]:
                out["frameRateMismatch"] = True
        return out

    def _confirm_resolution(self, row: dict, requested_fps) -> dict:
        import time as _t
        cap = self.engine.video.capture if self.engine.video else None
        deadline = _t.monotonic() + 4.0
        while cap is not None and _t.monotonic() < deadline:
            if cap.is_open and (cap.width, cap.height) == (row["width"], row["height"]):
                break
            _t.sleep(0.1)
        if cap is None or not cap.is_open:
            return {"confirmed": True, "width": row["width"], "height": row["height"], "frameRate": row["frameRate"]}
        if (cap.width, cap.height) != (row["width"], row["height"]):
            return {"confirmed": False, "requested": {"width": row["width"], "height": row["height"],
                                                      "frameRate": requested_fps or row["frameRate"]},
                    "actual": {"width": cap.width, "height": cap.height, "frameRate": round(cap.fps)}}
        res = {"confirmed": True, "width": cap.width, "height": cap.height, "frameRate": round(cap.fps)}
        if requested_fps and abs(round(cap.fps) - float(requested_fps)) >= 1:
            res["requestedFrameRate"] = requested_fps
        return res

    def set_camera_resolution(self, args: dict) -> dict:
        sel = self.engine.state.section(catalog.CAMERA)["device"]
        if not sel or not self.engine.device_selected(catalog.CAMERA):
            raise ToolError(INVALID_PARAMS, "No camera is selected", {"reason": "device_not_selected",
                                                                      "deviceType": "camera",
                                                                      "requiresUserInput": True})
        if args["deviceId"] != sel:
            raise ToolError(INVALID_PARAMS, "deviceId must be the active camera; use set_active_device to switch")
        dev = self._find_device("camera", sel)
        row = self._match_resolution(dev, int(args["width"]), int(args["height"]), args.get("frameRate"))
        self.engine.set_camera_resolution(row["width"], row["height"], row["frameRate"])
        r = self._confirm_resolution(row, args.get("frameRate"))
        out = {"success": r["confirmed"], "device": {"id": dev["id"], "name": dev["name"]}, "resolution": r}
        if not r["confirmed"]:
            out["state"] = {"cameras": self.engine.list_devices("camera").get("cameras", [])}
        return out
