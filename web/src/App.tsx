import React, { useEffect, useRef, useState } from "react";
import type { ERPSnapshot, EpochMsg, ServerMessage, Telemetry } from "./types";

const TRACE_COLORS = ["#2dd4bf", "#38bdf8", "#818cf8", "#f472b6", "#fbbf24", "#f97316"];
const WINDOW_SAMPLES = 1000; // 4 s at 250 Hz display rate

interface Marker {
  sampleOffset: number;
  label: number;
}

export function App() {
  const traceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const erpCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const traceBufferRef = useRef<number[][]>([]);
  const artifactBufferRef = useRef<boolean[]>([]);
  const channelsRef = useRef<string[]>(["Pz", "CPz", "Cz", "Fz", "Oz", "VEOG L"]);
  const markersRef = useRef<Marker[]>([]);
  const totalSamplesRef = useRef<number>(0);

  const [status, setStatus] = useState<"connecting" | "live" | "paused" | "ended" | "disconnected">(
    "connecting"
  );
  const [speed, setSpeed] = useState<number>(1.0);
  const [dataSource, setDataSource] = useState<string>("—");
  const [decoder, setDecoder] = useState<string>("—");
  const [telemetry, setTelemetry] = useState<Telemetry | null>(null);
  const [lastEpoch, setLastEpoch] = useState<EpochMsg | null>(null);
  const [erp, setErp] = useState<{ timesMs: number[]; snapshot: ERPSnapshot } | null>(null);

  const drawTraces = () => {
    const canvas = traceCanvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = 340;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const buf = traceBufferRef.current;
    const art = artifactBufferRef.current;
    const channels = channelsRef.current;
    const nCh = channels.length;
    const rowH = h / nCh;
    const leftPad = 56;
    const plotW = w - leftPad - 8;

    // Subtle horizontal baselines & labels.
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let c = 0; c < nCh; c++) {
      const yMid = (c + 0.5) * rowH;
      ctx.strokeStyle = "#162030";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(leftPad, yMid);
      ctx.lineTo(w - 8, yMid);
      ctx.stroke();

      ctx.fillStyle = TRACE_COLORS[c % TRACE_COLORS.length];
      ctx.fillText(channels[c], 8, yMid + 4);
    }

    if (buf.length < 2) return;
    const startIdx = Math.max(0, buf.length - WINDOW_SAMPLES);
    const visible = buf.length - startIdx;
    const dx = plotW / WINDOW_SAMPLES;

    // Artifact highlight bands.
    ctx.fillStyle = "rgba(249, 115, 22, 0.14)";
    for (let i = 0; i < visible; i++) {
      if (art[startIdx + i]) {
        ctx.fillRect(leftPad + i * dx, 0, Math.max(2, dx + 1), h);
      }
    }

    // Event trigger vertical lines.
    const oldestGlobal = totalSamplesRef.current - visible;
    for (const m of markersRef.current) {
      const xOff = m.sampleOffset - oldestGlobal;
      if (xOff < 0 || xOff >= WINDOW_SAMPLES) continue;
      const x = leftPad + xOff * dx;
      ctx.strokeStyle = m.label === 1 ? "rgba(45, 212, 191, 0.8)" : "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = m.label === 1 ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    // Channel traces (auto-scaled gently to ±40 uV per lane; VEOG ±150 uV).
    for (let c = 0; c < nCh; c++) {
      const yMid = (c + 0.5) * rowH;
      const scaleUv = channels[c].includes("EOG") ? 150 : 40;
      const gain = (rowH * 0.42) / scaleUv;

      ctx.strokeStyle = TRACE_COLORS[c % TRACE_COLORS.length];
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let i = 0; i < visible; i++) {
        const val = buf[startIdx + i][c] ?? 0;
        const x = leftPad + i * dx;
        const y = yMid - Math.max(-rowH * 0.46, Math.min(rowH * 0.46, val * gain));
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  };

  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/ws/stream`);
    wsRef.current = ws;

    ws.onopen = () => setStatus("live");
    ws.onclose = () => setStatus("disconnected");
    ws.onerror = () => setStatus("disconnected");

    ws.onmessage = (evt) => {
      const msg = JSON.parse(evt.data) as ServerMessage;
      if (msg.type === "hello") {
        setDataSource(msg.data_source);
        setDecoder(msg.decoder);
        channelsRef.current = msg.channels;
      } else if (msg.type === "chunk") {
        channelsRef.current = msg.channels;
        for (const sample of msg.samples) {
          traceBufferRef.current.push(sample);
          artifactBufferRef.current.push(msg.artifact_in_chunk);
          totalSamplesRef.current += 1;
        }
        if (traceBufferRef.current.length > WINDOW_SAMPLES + 200) {
          const drop = traceBufferRef.current.length - WINDOW_SAMPLES;
          traceBufferRef.current.splice(0, drop);
          artifactBufferRef.current.splice(0, drop);
        }
        for (const ev of msg.events) {
          // Display buffer is downsampled 2x from 500 Hz -> 250 Hz.
          markersRef.current.push({ sampleOffset: Math.floor(ev.sample_idx / 2), label: ev.label });
        }
        if (markersRef.current.length > 80) {
          markersRef.current.splice(0, markersRef.current.length - 80);
        }
        setTelemetry(msg.telemetry);
        setDecoder(msg.telemetry.decoder);
        setDataSource(msg.telemetry.data_source);
        drawTraces();
      } else if (msg.type === "epoch") {
        setLastEpoch(msg);
        setErp({ timesMs: msg.times_ms, snapshot: msg.erp });
      } else if (msg.type === "stream_end") {
        setStatus("ended");
      } else if (msg.type === "reset_ack") {
        traceBufferRef.current = [];
        artifactBufferRef.current = [];
        markersRef.current = [];
        totalSamplesRef.current = 0;
        setLastEpoch(null);
        setErp(null);
        setStatus("live");
        drawTraces();
      }
    };

    return () => ws.close();
  }, []);

  useEffect(() => {
    const canvas = erpCanvasRef.current;
    if (!canvas || !erp) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.floor(rect.width));
    const h = 210;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const pad = { l: 48, r: 16, t: 18, b: 26 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const times = erp.timesMs;
    if (times.length < 2) return;
    const tMin = times[0];
    const tMax = times[times.length - 1];
    const xOf = (t: number) => pad.l + ((t - tMin) / (tMax - tMin)) * pw;

    const yLim = 14;
    const yOf = (uv: number) => pad.t + ph * 0.5 - (Math.max(-yLim, Math.min(yLim, uv)) / yLim) * (ph * 0.45);

    // P300 window shading [250, 500] ms.
    ctx.fillStyle = "rgba(45, 212, 191, 0.09)";
    ctx.fillRect(xOf(250), pad.t, xOf(500) - xOf(250), ph);

    // Zero axes.
    ctx.strokeStyle = "#2a3548";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, yOf(0));
    ctx.lineTo(w - pad.r, yOf(0));
    ctx.moveTo(xOf(0), pad.t);
    ctx.lineTo(xOf(0), h - pad.b);
    ctx.stroke();

    const chColors: Record<string, string> = { Pz: "#2dd4bf", Cz: "#38bdf8", Fz: "#f472b6" };
    for (const ch of erp.snapshot.channels) {
      const color = chColors[ch] || "#e2e8f0";
      const tgt = erp.snapshot.target[ch] || [];
      const nt = erp.snapshot.nontarget[ch] || [];

      ctx.save();
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.4;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      nt.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(times[i]), yOf(v)) : ctx.lineTo(xOf(times[i]), yOf(v))));
      ctx.stroke();
      ctx.restore();

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      tgt.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(times[i]), yOf(v)) : ctx.lineTo(xOf(times[i]), yOf(v))));
      ctx.stroke();
    }

    ctx.fillStyle = "#8b9ab2";
    ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
    [-200, 0, 250, 500, 800].forEach((t) => {
      if (t >= tMin && t <= tMax) ctx.fillText(`${t}ms`, xOf(t) - 14, h - 8);
    });
    ctx.fillText(`+${yLim}uV`, 6, pad.t + 10);
    ctx.fillText(`0uV`, 12, yOf(0) + 4);
    ctx.fillText(`-${yLim}uV`, 6, h - pad.b - 4);
  }, [erp]);

  const sendCtrl = (payload: Record<string, unknown>) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(payload));
    }
  };

  const togglePlay = () => {
    if (status === "live") {
      sendCtrl({ action: "pause" });
      setStatus("paused");
    } else {
      sendCtrl({ action: "play" });
      setStatus("live");
    }
  };

  const setReplaySpeed = (nextSpeed: number) => {
    setSpeed(nextSpeed);
    sendCtrl({ speed: nextSpeed });
  };

  const probPct = lastEpoch ? Math.round(lastEpoch.prob_rare_target * 100) : 0;

  return (
    <div className="app">
      <header className="header">
        <div className="title-group">
          <h1>CausalEEG</h1>
          <span className={`badge ${status === "live" ? "live" : status === "disconnected" ? "warn" : ""}`}>
            {status.toUpperCase()}
          </span>
          <span className="badge">{dataSource}</span>
          <span className="badge">{decoder}</span>
        </div>
        <div className="controls">
          <button onClick={togglePlay}>{status === "live" ? "Pause" : "Play"}</button>
          <button onClick={() => sendCtrl({ action: "reset" })}>Reset</button>
          {[
            { label: "1x", value: 1.0 },
            { label: "4x", value: 4.0 },
            { label: "MAX", value: 0.0 },
          ].map((opt) => (
            <button
              key={opt.label}
              className={speed === opt.value ? "active" : ""}
              onClick={() => setReplaySpeed(opt.value)}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </header>

      <div className="grid-main">
        <section className="card">
          <div className="card-header">
            <span>Causal Stream — Pz / CPz / Cz / Fz / Oz / VEOG L (0.5–40 Hz + 60 Hz notch + CAR)</span>
            <span>4 s window @ 250 Hz display</span>
          </div>
          <canvas ref={traceCanvasRef} style={{ height: 340 }} />
        </section>

        <aside className="card">
          <div className="card-header">
            <span>P(Rare_Target)</span>
            <span>{lastEpoch ? `code ${lastEpoch.event_code}` : "awaiting trigger"}</span>
          </div>
          <div className="prob-value">{lastEpoch ? `${probPct}%` : "—"}</div>
          <div className="prob-bar">
            <div className="prob-fill" style={{ width: `${probPct}%` }} />
          </div>
          <div className="meta-row">
            <span>Ground truth</span>
            <span>
              {lastEpoch
                ? `${lastEpoch.label === 1 ? "Rare_Target" : "Frequent"}${lastEpoch.has_artifact ? " (ARTIFACT)" : ""}`
                : "—"}
            </span>
          </div>

          <div className="card-header" style={{ marginTop: 8 }}>
            <span>Stage Latency (ms)</span>
            <span>rolling p50 / p95 / p99</span>
          </div>
          <table className="latency-table">
            <thead>
              <tr>
                <th>Stage</th>
                <th>p50</th>
                <th>p95</th>
                <th>p99</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>filter</td>
                <td>{telemetry?.filter_ms.p50.toFixed(3) ?? "—"}</td>
                <td>{telemetry?.filter_ms.p95.toFixed(3) ?? "—"}</td>
                <td>{telemetry?.filter_ms.p99.toFixed(3) ?? "—"}</td>
              </tr>
              <tr>
                <td>epoch</td>
                <td>{telemetry?.epoch_ms.p50.toFixed(3) ?? "—"}</td>
                <td>{telemetry?.epoch_ms.p95.toFixed(3) ?? "—"}</td>
                <td>{telemetry?.epoch_ms.p99.toFixed(3) ?? "—"}</td>
              </tr>
              <tr>
                <td>infer</td>
                <td>{telemetry?.infer_ms.p50.toFixed(3) ?? "—"}</td>
                <td>{telemetry?.infer_ms.p95.toFixed(3) ?? "—"}</td>
                <td>{telemetry?.infer_ms.p99.toFixed(3) ?? "—"}</td>
              </tr>
            </tbody>
          </table>

          <div className="stat-grid" style={{ marginTop: 6 }}>
            <div className="stat-box">
              <div className="num">{telemetry?.emitted_epochs ?? 0}</div>
              <div className="lbl">Epochs</div>
            </div>
            <div className="stat-box">
              <div className="num">{telemetry?.artifacts_flagged ?? 0}</div>
              <div className="lbl">Artifacts</div>
            </div>
            <div className="stat-box">
              <div className="num">{telemetry?.dropped_frames ?? 0}</div>
              <div className="lbl">Dropped</div>
            </div>
          </div>
        </aside>
      </div>

      <section className="card">
        <div className="card-header">
          <span>Grand-Average ERP — Pz (teal) · Cz (blue) · Fz (pink) · solid = Target, dashed = Frequent</span>
          <span>
            {erp ? `n_target=${erp.snapshot.n_target} · n_frequent=${erp.snapshot.n_nontarget}` : "waiting for epochs"}
          </span>
        </div>
        <canvas ref={erpCanvasRef} style={{ height: 210 }} />
      </section>
    </div>
  );
}
export default App;
