"""Generate a small self-contained HTML replay viewer."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from typing import Any

from vla_runtime.core.replay import ReplayReader


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _clamp_channel(value: Any) -> int:
    number = float(value)
    if number <= 1.0:
        number *= 255.0
    return max(0, min(255, int(round(number))))


def _downsample_frame(frame: Any, max_edge: int) -> list[list[list[int]]] | None:
    if not isinstance(frame, list) or not frame or not isinstance(frame[0], list) or not frame[0]:
        return None
    height = len(frame)
    width = len(frame[0])
    if width <= 0 or height <= 0:
        return None
    scale = max(1.0, max(width, height) / float(max_edge))
    out_width = max(1, int(math.ceil(width / scale)))
    out_height = max(1, int(math.ceil(height / scale)))
    preview: list[list[list[int]]] = []
    for y in range(out_height):
        src_y = min(height - 1, int(y * height / out_height))
        row: list[list[int]] = []
        for x in range(out_width):
            src_x = min(width - 1, int(x * width / out_width))
            pixel = frame[src_y][src_x]
            if not isinstance(pixel, list):
                pixel = [0, 0, 0]
            channels = [_clamp_channel(channel) for channel in pixel[:3]]
            while len(channels) < 3:
                channels.append(0)
            row.append(channels)
        preview.append(row)
    return preview


def _summarize(records: list[dict[str, Any]], events: list[dict[str, Any]]) -> dict[str, Any]:
    rejection_counts = Counter((record.get("rejection_reason") or "none") for record in records)
    policy_names = sorted(
        {
            str(record.get("guarded_action", {}).get("source_policy") or record.get("raw_action", {}).get("source_policy"))
            for record in records
            if record.get("guarded_action") or record.get("raw_action")
        }
    )
    step_events = [event for event in events if event.get("event_type") == "step"]
    latencies = [float(event.get("inference_latency_ms", 0.0)) for event in step_events]
    timestamps = [int(record.get("timestamp_ms", 0)) for record in records if record.get("timestamp_ms") is not None]
    duration_ms = max(timestamps) - min(timestamps) if len(timestamps) >= 2 else 0

    return {
        "episode_id": records[0].get("episode_id", "") if records else "",
        "step_count": len(records),
        "event_count": len(events),
        "duration_ms": duration_ms,
        "avg_latency_ms": (sum(latencies) / len(latencies)) if latencies else 0.0,
        "max_latency_ms": max(latencies) if latencies else 0.0,
        "policies": policy_names,
        "rejections": dict(sorted(rejection_counts.items())),
        "event_types": dict(sorted(Counter(event.get("event_type", "unknown") for event in events).items())),
    }


def build_replay_payload(log_dir: str | Path, *, max_preview_edge: int = 96) -> dict[str, Any]:
    root = Path(log_dir)
    replay_dir = root / "replay"
    reader = ReplayReader(replay_dir)
    records = reader.timeline()
    events = _load_jsonl(root / "events.jsonl")
    step_event_by_id = {
        int(event["event_id"]): event for event in events if event.get("event_type") == "step" and "event_id" in event
    }

    rendered_records: list[dict[str, Any]] = []
    for record in records:
        frames = reader.load_frames(record)
        step_event = step_event_by_id.get(int(record.get("event_id", -1)), {})
        rendered_records.append(
            {
                "episode_id": record.get("episode_id"),
                "event_id": record.get("event_id"),
                "step_index": record.get("step_index"),
                "timestamp_ms": record.get("timestamp_ms"),
                "instruction": record.get("instruction"),
                "task_id": record.get("task_id"),
                "observation_hash": record.get("observation_hash"),
                "rejection_reason": record.get("rejection_reason"),
                "inference_latency_ms": step_event.get("inference_latency_ms", 0.0),
                "policy_name": step_event.get("policy_name")
                or record.get("guarded_action", {}).get("source_policy")
                or record.get("raw_action", {}).get("source_policy"),
                "raw_action": record.get("raw_action"),
                "guarded_action": record.get("guarded_action"),
                "rgb_front_preview": _downsample_frame(frames.get("rgb_front"), max_preview_edge),
            }
        )

    return {
        "log_dir": str(root.resolve()),
        "summary": _summarize(records, events),
        "records": rendered_records,
        "events": events,
    }


def render_replay_report(payload: dict[str, Any]) -> str:
    payload_json = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VLA Replay Report</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f4efe6;
      --panel: #fffaf2;
      --ink: #1f1a17;
      --muted: #6b6259;
      --line: #dfd2c3;
      --accent: #a6471a;
      --accent-soft: #f2d8c8;
      --bad: #9d2f2f;
      --good: #215732;
      font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: radial-gradient(circle at top, #fff7ea 0%, var(--bg) 55%, #eadbca 100%);
      color: var(--ink);
    }}
    header {{
      padding: 24px 28px 16px;
      border-bottom: 1px solid var(--line);
      background: rgba(255, 250, 242, 0.82);
      backdrop-filter: blur(6px);
      position: sticky;
      top: 0;
      z-index: 2;
    }}
    h1 {{
      margin: 0 0 6px;
      font-size: 28px;
    }}
    .subtitle {{
      color: var(--muted);
      font-size: 14px;
    }}
    .summary {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      padding: 20px 28px;
    }}
    .card {{
      border: 1px solid var(--line);
      border-radius: 16px;
      background: var(--panel);
      padding: 14px 16px;
      box-shadow: 0 10px 30px rgba(70, 42, 16, 0.06);
    }}
    .label {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .value {{
      font-size: 22px;
      font-weight: 700;
    }}
    .layout {{
      display: grid;
      grid-template-columns: minmax(260px, 360px) 1fr;
      gap: 18px;
      padding: 0 28px 28px;
    }}
    .list-panel, .detail-panel {{
      border: 1px solid var(--line);
      border-radius: 18px;
      background: var(--panel);
      overflow: hidden;
      box-shadow: 0 10px 30px rgba(70, 42, 16, 0.06);
    }}
    .panel-title {{
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      font-weight: 700;
    }}
    .toolbar {{
      display: grid;
      gap: 10px;
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      background: #fff5eb;
    }}
    .toolbar.two-up {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
    .control {{
      display: grid;
      gap: 4px;
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}
    .control input, .control select {{
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 9px 10px;
      font: inherit;
      color: var(--ink);
      background: var(--panel);
    }}
    .steps {{
      max-height: 70vh;
      overflow: auto;
    }}
    .empty-state {{
      color: var(--muted);
      padding: 20px 16px;
      font-size: 14px;
    }}
    .step-button {{
      width: 100%;
      text-align: left;
      border: 0;
      border-bottom: 1px solid var(--line);
      background: transparent;
      padding: 12px 16px;
      cursor: pointer;
    }}
    .step-button:hover, .step-button.active {{
      background: #fff0e4;
    }}
    .step-title {{
      font-weight: 700;
      margin-bottom: 4px;
    }}
    .step-meta {{
      color: var(--muted);
      font-size: 13px;
    }}
    .badge {{
      display: inline-block;
      margin-top: 6px;
      padding: 3px 8px;
      border-radius: 999px;
      font-size: 12px;
      background: var(--accent-soft);
      color: var(--accent);
    }}
    .badge.bad {{
      background: #f3d9d9;
      color: var(--bad);
    }}
    .detail-body {{
      padding: 18px;
      display: grid;
      gap: 18px;
    }}
    canvas {{
      width: min(100%, 320px);
      image-rendering: pixelated;
      border: 1px solid var(--line);
      border-radius: 12px;
      background: #120e0b;
    }}
    pre {{
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      background: #fbf5ee;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 12px;
      font-size: 12px;
      line-height: 1.45;
    }}
    .events {{
      margin: 0 28px 28px;
    }}
    .event-list {{
      display: grid;
      gap: 8px;
      padding: 16px;
    }}
    .event-item {{
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px 12px;
      background: #fbf5ee;
    }}
    .event-item strong {{
      display: block;
      margin-bottom: 4px;
    }}
    @media (max-width: 960px) {{
      .layout {{
        grid-template-columns: 1fr;
      }}
      .steps {{
        max-height: 40vh;
      }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Replay Timeline</h1>
    <div class="subtitle" id="subtitle"></div>
  </header>
  <section class="summary" id="summary"></section>
  <section class="layout">
    <div class="list-panel">
      <div class="panel-title">Steps <span id="step-count"></span></div>
      <div class="toolbar">
        <label class="control">
          <span>Search</span>
          <input id="step-search" type="search" placeholder="step, task, policy, rejection">
        </label>
        <div class="toolbar two-up" style="padding:0; border:0; background:transparent;">
          <label class="control">
            <span>Policy</span>
            <select id="step-policy-filter"></select>
          </label>
          <label class="control">
            <span>Rejection</span>
            <select id="step-rejection-filter"></select>
          </label>
        </div>
      </div>
      <div class="steps" id="steps"></div>
    </div>
    <div class="detail-panel">
      <div class="panel-title">Selected Step</div>
      <div class="detail-body">
        <canvas id="preview"></canvas>
        <pre id="detail-json"></pre>
      </div>
    </div>
  </section>
  <section class="events card events">
    <div class="panel-title">Events <span id="event-count"></span></div>
    <div class="toolbar">
      <div class="toolbar two-up" style="padding:0; border:0; background:transparent;">
        <label class="control">
          <span>Event Type</span>
          <select id="event-type-filter"></select>
        </label>
        <label class="control">
          <span>Search</span>
          <input id="event-search" type="search" placeholder="event_type, reason, policy">
        </label>
      </div>
    </div>
    <div class="event-list" id="events"></div>
  </section>
  <script id="payload" type="application/json">{payload_json}</script>
  <script>
    const payload = JSON.parse(document.getElementById("payload").textContent);
    const summaryRoot = document.getElementById("summary");
    const stepsRoot = document.getElementById("steps");
    const eventsRoot = document.getElementById("events");
    const detailRoot = document.getElementById("detail-json");
    const subtitle = document.getElementById("subtitle");
    const canvas = document.getElementById("preview");
    const stepCount = document.getElementById("step-count");
    const eventCount = document.getElementById("event-count");
    const stepSearchInput = document.getElementById("step-search");
    const stepPolicyFilter = document.getElementById("step-policy-filter");
    const stepRejectionFilter = document.getElementById("step-rejection-filter");
    const eventTypeFilter = document.getElementById("event-type-filter");
    const eventSearchInput = document.getElementById("event-search");
    const ctx = canvas.getContext("2d");
    let filteredRecords = [...payload.records];
    let filteredEvents = [...payload.events];
    let selectedEventId = payload.records.length ? payload.records[0].event_id : null;

    function addCard(label, value) {{
      const card = document.createElement("div");
      card.className = "card";
      card.innerHTML = `<span class="label">${{label}}</span><span class="value">${{value}}</span>`;
      summaryRoot.appendChild(card);
    }}

    function renderSummary() {{
      subtitle.textContent = payload.log_dir;
      addCard("Episode", payload.summary.episode_id || "n/a");
      addCard("Steps", String(payload.summary.step_count));
      addCard("Events", String(payload.summary.event_count));
      addCard("Duration", `${{payload.summary.duration_ms}} ms`);
      addCard("Avg Latency", `${{payload.summary.avg_latency_ms.toFixed(2)}} ms`);
      addCard("Policies", payload.summary.policies.join(", ") || "n/a");
    }}

    function populateSelect(select, values, allLabel) {{
      select.innerHTML = "";
      const allOption = document.createElement("option");
      allOption.value = "";
      allOption.textContent = allLabel;
      select.appendChild(allOption);
      values.forEach((value) => {{
        const option = document.createElement("option");
        option.value = value;
        option.textContent = value;
        select.appendChild(option);
      }});
    }}

    function renderFrame(frame) {{
      if (!frame || !frame.length || !frame[0].length) {{
        canvas.width = 1;
        canvas.height = 1;
        ctx.clearRect(0, 0, 1, 1);
        return;
      }}
      const height = frame.length;
      const width = frame[0].length;
      canvas.width = width;
      canvas.height = height;
      const image = ctx.createImageData(width, height);
      let offset = 0;
      for (const row of frame) {{
        for (const pixel of row) {{
          image.data[offset++] = pixel[0];
          image.data[offset++] = pixel[1];
          image.data[offset++] = pixel[2];
          image.data[offset++] = 255;
        }}
      }}
      ctx.putImageData(image, 0, 0);
    }}

    function selectStepByEventId(eventId) {{
      const selected = filteredRecords.find((record) => record.event_id === eventId) || filteredRecords[0];
      if (!selected) {{
        renderFrame(null);
        detailRoot.textContent = "No steps match the current filters.";
        selectedEventId = null;
        return;
      }}
      selectedEventId = selected.event_id;
      for (const [buttonIndex, button] of [...document.querySelectorAll(".step-button")].entries()) {{
        const record = filteredRecords[buttonIndex];
        button.classList.toggle("active", Boolean(record) && record.event_id === selected.event_id);
      }}
      renderFrame(selected.rgb_front_preview);
      detailRoot.textContent = JSON.stringify(selected, null, 2);
    }}

    function filterRecords() {{
      const query = stepSearchInput.value.trim().toLowerCase();
      const policy = stepPolicyFilter.value;
      const rejection = stepRejectionFilter.value;
      filteredRecords = payload.records.filter((record) => {{
        if (policy && record.policy_name !== policy) {{
          return false;
        }}
        const normalizedRejection = record.rejection_reason || "accepted";
        if (rejection && normalizedRejection !== rejection) {{
          return false;
        }}
        if (!query) {{
          return true;
        }}
        const haystack = [
          record.step_index,
          record.event_id,
          record.instruction,
          record.task_id,
          record.policy_name,
          normalizedRejection,
        ].join(" ").toLowerCase();
        return haystack.includes(query);
      }});
    }}

    function filterEvents() {{
      const query = eventSearchInput.value.trim().toLowerCase();
      const eventType = eventTypeFilter.value;
      filteredEvents = payload.events.filter((event) => {{
        if (eventType && event.event_type !== eventType) {{
          return false;
        }}
        if (!query) {{
          return true;
        }}
        return JSON.stringify(event).toLowerCase().includes(query);
      }});
    }}

    function renderSteps() {{
      stepsRoot.innerHTML = "";
      stepCount.textContent = `(${{filteredRecords.length}}/${{payload.records.length}})`;
      if (!filteredRecords.length) {{
        stepsRoot.innerHTML = `<div class="empty-state">No steps match the current filters.</div>`;
        renderFrame(null);
        detailRoot.textContent = "No steps match the current filters.";
        selectedEventId = null;
        return;
      }}
      payload.records.forEach((record, index) => {{
        if (!filteredRecords.some((candidate) => candidate.event_id === record.event_id)) {{
          return;
        }}
        const button = document.createElement("button");
        button.className = "step-button";
        const badgeClass = record.rejection_reason && record.rejection_reason !== "waiting_for_policy" ? "badge bad" : "badge";
        button.innerHTML = `
          <div class="step-title">Step ${{record.step_index}} · Event ${{record.event_id}}</div>
          <div class="step-meta">${{record.policy_name || "unknown"}} · latency ${{Number(record.inference_latency_ms || 0).toFixed(2)}} ms</div>
          <span class="${{badgeClass}}">${{record.rejection_reason || "accepted"}}</span>
        `;
        button.addEventListener("click", () => selectStepByEventId(record.event_id));
        stepsRoot.appendChild(button);
      }});
      selectStepByEventId(selectedEventId);
    }}

    function renderEvents() {{
      eventsRoot.innerHTML = "";
      eventCount.textContent = `(${{filteredEvents.length}}/${{payload.events.length}})`;
      if (!filteredEvents.length) {{
        eventsRoot.innerHTML = `<div class="empty-state">No events match the current filters.</div>`;
        return;
      }}
      filteredEvents.forEach((event) => {{
        const item = document.createElement("div");
        item.className = "event-item";
        item.innerHTML = `
          <strong>${{event.event_type}}</strong>
          <div>${{event.logged_at || ""}}</div>
          <pre>${{JSON.stringify(event, null, 2)}}</pre>
        `;
        eventsRoot.appendChild(item);
      }});
    }}

    function applyFilters() {{
      filterRecords();
      filterEvents();
      renderSteps();
      renderEvents();
    }}

    function installControls() {{
      populateSelect(stepPolicyFilter, payload.summary.policies || [], "All policies");
      populateSelect(stepRejectionFilter, Object.keys(payload.summary.rejections || {{}}), "All rejections");
      populateSelect(eventTypeFilter, Object.keys(payload.summary.event_types || {{}}), "All events");

      for (const control of [stepSearchInput, stepPolicyFilter, stepRejectionFilter, eventTypeFilter, eventSearchInput]) {{
        control.addEventListener("input", applyFilters);
        control.addEventListener("change", applyFilters);
      }}
    }}

    renderSummary();
    installControls();
    applyFilters();
  </script>
</body>
</html>
"""


def write_replay_report(
    log_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    max_preview_edge: int = 96,
) -> Path:
    root = Path(log_dir)
    destination = Path(output_path) if output_path is not None else root / "replay_report.html"
    payload = build_replay_payload(root, max_preview_edge=max_preview_edge)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_replay_report(payload), encoding="utf-8")
    return destination
