/* Render the published reports/metrics.json embedded in data.js. No dependencies. */
(function () {
  "use strict";

  const data = window.SVC_DATA;
  if (!data) {
    document.getElementById("generated-at").textContent =
      "data.js is missing — run scripts/build_web.py from the repository root.";
    return;
  }

  const fixed = (value, digits = 3) =>
    value === null || value === undefined ? "n/a" : Number(value).toFixed(digits);
  const signed = (value) => (value > 0 ? `+${value}` : `${value}`);
  const rate = (value) => fixed(value, 3);

  function node(tag, text, className) {
    const element = document.createElement(tag);
    if (text !== undefined && text !== null) element.textContent = String(text);
    if (className) element.className = className;
    return element;
  }

  function fillTable(id, headers, rows, totalRow) {
    const table = document.getElementById(id);
    table.replaceChildren();
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    headers.forEach((label) => headRow.appendChild(node("th", label)));
    thead.appendChild(headRow);
    const tbody = document.createElement("tbody");
    rows.forEach((cells) => {
      const tr = document.createElement("tr");
      cells.forEach((cell) => {
        const structured = cell && typeof cell === "object" && "text" in cell ? cell : null;
        const value = structured ? structured.text : cell;
        const td = node("td", structured && structured.link ? null : value, structured && structured.cls);
        if (structured && structured.link) {
          const link = node("a", value);
          link.href = structured.link;
          link.target = "_blank";
          link.rel = "noopener";
          td.appendChild(link);
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    if (totalRow) {
      const tr = document.createElement("tr");
      tr.className = "total";
      totalRow.forEach((cell) => tr.appendChild(node("td", cell)));
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
  }

  function fillKv(id, items) {
    const container = document.getElementById(id);
    container.replaceChildren();
    const dl = document.createElement("dl");
    dl.className = "kv";
    items.forEach(([label, value]) => {
      const row = document.createElement("div");
      row.append(node("dt", label), node("dd", value));
      dl.appendChild(row);
    });
    container.appendChild(dl);
  }

  document.getElementById("generated-at").textContent =
    `Published metrics generated at ${data.generated_at} · detector ${data.config.detector.model}`;

  // KPIs
  const count = data.counting;
  const ann = data.annotation;
  const pipeline = data.speed.aggregate.stages.pipeline_ms;
  const kpis = [
    ["Counting WAPE", rate(count.overall.wape), `${count.overall.pairs} (clip, class) pairs`],
    ["Counting MAE", fixed(count.overall.mae, 2), "mean absolute count error"],
    [
      "Exact pairs",
      `${Math.round(count.overall.exact_match_rate * count.overall.pairs)}/${count.overall.pairs}`,
      "zero total error",
    ],
    ["Annotation F1@0.5", rate(ann.overall.f1), `${ann.frames.evaluated} evaluated frames`],
    ["Pre-label acceptance", rate(ann.human_effort.acceptance_rate), "accepted / non-skipped"],
    [
      "Pipeline speed",
      `${fixed(pipeline.mean_ms, 2)} ms`,
      `${fixed(pipeline.fps, 1)} FPS · CPU-only`,
    ],
  ];
  const kpiRoot = document.getElementById("kpis");
  kpis.forEach(([label, value, sub]) => {
    const card = document.createElement("div");
    card.className = "kpi";
    card.append(node("div", label, "label"), node("div", value, "value"), node("div", sub, "sub"));
    kpiRoot.appendChild(card);
  });

  // Counting error
  fillTable(
    "counting-table",
    [
      "Clip", "Line", "Class", "GT IN", "GT OUT", "GT total",
      "Pred IN", "Pred OUT", "Pred total", "Signed", "Abs", "Rel.", "In/out exact",
    ],
    count.pairs.map((p) => [
      p.video_id, p.line_id, p.label, p.gt_in, p.gt_out, p.gt_total,
      p.pred_in, p.pred_out, p.pred_total,
      { text: signed(p.signed_error), cls: p.abs_error ? "bad" : "" },
      p.abs_error,
      p.relative_error === null ? "n/a" : rate(p.relative_error),
      { text: p.direction_exact_match ? "yes" : "no", cls: p.direction_exact_match ? "ok" : "bad" },
    ]),
    [
      "All pairs", "—", "—", "—", "—", count.overall.total_gt,
      "—", "—", count.overall.total_pred,
      signed(count.overall.total_signed_error), count.overall.total_abs_error,
      rate(count.overall.wape), "—",
    ]
  );

  // Annotation quality + effort
  const perClassRows = Object.entries(ann.per_class).map(([label, m]) => [
    label, m.gt_boxes, m.pred_boxes, m.tp, m.fp, m.fn,
    rate(m.precision), rate(m.recall), rate(m.f1),
    m.mean_matched_iou === null ? "n/a" : rate(m.mean_matched_iou),
    fixed(m.count_mae, 2),
  ]);
  const o = ann.overall;
  fillTable(
    "annotation-table",
    ["Class", "GT", "Pred", "TP", "FP", "FN", "Precision", "Recall", "F1", "Mean IoU", "MAE/frame"],
    perClassRows,
    [
      "micro overall", o.tp + o.fn, o.tp + o.fp, o.tp, o.fp, o.fn,
      rate(o.precision), rate(o.recall), rate(o.f1),
      o.mean_matched_iou === null ? "n/a" : rate(o.mean_matched_iou),
      fixed(o.count_mae, 2),
    ]
  );
  const effort = ann.human_effort;
  fillKv("effort-list", [
    ["Accepted frames", effort.accepted_frames],
    ["Corrected frames", effort.corrected_frames],
    ["Skipped frames", effort.skipped_frames],
    ["Acceptance rate", rate(effort.acceptance_rate)],
    ["Median review s/frame", fixed(effort.median_review_seconds, 2)],
    ["Mean review s/frame", fixed(effort.mean_review_seconds, 2)],
  ]);

  // Speed
  fillTable(
    "speed-table",
    ["Stage", "Frames", "Mean ms", "p50 ms", "p95 ms", "FPS"],
    Object.entries(data.speed.aggregate.stages).map(([stage, s]) => [
      stage, s.frames, fixed(s.mean_ms, 2), fixed(s.p50_ms, 2), fixed(s.p95_ms, 2),
      fixed(s.fps, 1),
    ])
  );
  document.getElementById("speed-note").textContent =
    "Headline stage is pipeline_ms = inference + ByteTrack + line counting, excluding model " +
    "load/download and overlay encoding. total_ms adds decode and overlay rendering/encoding. " +
    "Warm-up frames excluded from measured stages.";

  // Environment + VLM
  const env = data.speed.environment;
  fillKv("env-list", [
    ["Platform", env.platform],
    ["Python", env.python],
    ["CPU count", env.cpu_count],
    ["GPU", env.gpu || "none detected"],
    ["CUDA", env.cuda || "n/a"],
    ["Torch device", env.torch_device],
    ["Models", data.speed.models.join(", ")],
    ["Detector", `${data.config.detector.model} · imgsz ${data.config.detector.imgsz} · conf ${data.config.detector.conf}`],
    ["Counting", `${data.config.counting.mode} · hysteresis ${data.config.counting.hysteresis_px} px`],
  ]);
  fillTable(
    "vlm-table",
    ["Clip", "Model", "Quant.", "Device", "Frames", "Parse failures", "Mean s/frame", "Median", "p95"],
    data.vlm.runs.map((r) => [
      r.video_id, r.model, r.quantization, r.device, r.frames_written,
      { text: r.parse_failures, cls: r.parse_failures ? "bad" : "" },
      fixed(r.mean_latency_s, 2), fixed(r.median_latency_s, 2), fixed(r.p95_latency_s, 2),
    ])
  );

  // Dataset
  fillTable(
    "dataset-table",
    ["Clip", "Classes", "Primary line", "Video", "Source (Pexels)"],
    data.dataset.videos.map((v) => [
      v.id,
      v.classes.join(", "),
      `${v.primary_line} (${v.lines[0].in_side})`,
      `${v.fps} fps · ${v.width}x${v.height}`,
      { text: v.source_url, link: v.source_url },
    ])
  );
})();
