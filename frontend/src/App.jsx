import { useEffect, useRef, useState } from "react";
import {
    Activity, AlertTriangle, ArrowDownToLine, ArrowLeft, ArrowRight, ArrowUpRight, Bot,
    CheckCircle2, ChevronDown, CircleHelp, Clock3, Columns2, Crosshair,
    Database, FileText, FileVideo2, Filter, Gauge, LayoutDashboard, MapPin, ScanSearch, Search,
    ShieldAlert, ShieldCheck, Video, X,
} from "lucide-react";

const API = "/api";
const PAGE_SIZE = 300;
const SAMPLE_HOLD_MS = 500;
const VERDICT_COLORS = { tp: "#7be3b3", fp: "#ff7b6b", other: "#9aa7b4", found: "#e6f1f5", missed: "#ffc857" };

async function getJson(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(detail.detail || `Request failed (${response.status})`);
    }
    return response.json();
}

async function getAllRows(runId, resource, key, pageSize = PAGE_SIZE) {
    let offset = 0;
    let total = 0;
    const rows = [];
    do {
        const page = await getJson(`${API}/runs/${encodeURIComponent(runId)}/${resource}?limit=${pageSize}&offset=${offset}`);
        rows.push(...page[key]);
        total = page.total;
        offset += page[key].length;
    } while (offset < total && offset > 0);
    return rows;
}

// Rows from the most recent analyzed sample at or before `at`, held for SAMPLE_HOLD_MS.
function latestSample(rows, at) {
    let frame = null;
    for (const row of rows) {
        if (row.timestamp_ms <= at && at - row.timestamp_ms <= SAMPLE_HOLD_MS && (frame === null || row.frame_number > frame)) frame = row.frame_number;
    }
    return frame === null ? [] : rows.filter((row) => row.frame_number === frame);
}

function verdictColor(verdict) {
    return verdict === "tp" ? VERDICT_COLORS.tp : verdict?.startsWith("fp:") ? VERDICT_COLORS.fp : VERDICT_COLORS.other;
}

function prepareCanvas(canvas, rectangle) {
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(rectangle.width * ratio);
    canvas.height = Math.round(rectangle.height * ratio);
    canvas.style.width = `${rectangle.width}px`;
    canvas.style.height = `${rectangle.height}px`;
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, rectangle.width, rectangle.height);
    return context;
}

function formatClock(milliseconds) {
    const total = Math.max(0, Math.floor((milliseconds || 0) / 1000));
    return `${String(Math.floor(total / 60)).padStart(2, "0")}:${String(total % 60).padStart(2, "0")}`;
}

// Uses the scenario's own UTC offset instead of the viewer's time zone.
function scenarioClock(start, milliseconds) {
    const [hours, minutes, seconds] = start.slice(11, 19).split(":").map(Number);
    const day = Math.floor(hours * 3600 + minutes * 60 + seconds + (milliseconds || 0) / 1000) % 86400;
    return `${String(Math.floor(day / 3600)).padStart(2, "0")}:${String(Math.floor(day % 3600 / 60)).padStart(2, "0")}`;
}

const VIEW_TITLES = { overview: "Situation room", events: "Event log", frames: "Frame index", search: "Evidence search", report: "Analysis report" };
const SUGGESTED_QUESTIONS = ["What objects were seen?", "Were there any alerts?", "Summarize this run", "How is the battery?"];
const VERIFIED_QUESTIONS = ["How accurate was detection?", "What was the camera doing?", "Were there any alerts?", "Summarize this run"];
const FALLBACK_ANSWER = "I couldn't answer that right now. The alerts, event log, frame index and analysis report for this run are still available; please try again or pick a suggested question.";
const HELP_TEXT = "Offline replay of stored analyses. Text scenarios use simulated frames and telemetry; video runs use real footage with simulated telemetry. Entity IDs are associations, not verified identities.";

function assetError(asset) {
    return asset === "annotated"
        ? "The annotated export could not be played. Try the source video with sampled overlays."
        : "The source video could not be played. Check the asset and your browser's video codec support.";
}

function App() {
    const [runs, setRuns] = useState([]);
    const [runId, setRunId] = useState("");
    const [run, setRun] = useState(null);
    const [detections, setDetections] = useState([]);
    const [events, setEvents] = useState([]);
    const [alerts, setAlerts] = useState([]);
    const [view, setView] = useState("overview");
    const [objectFilter, setObjectFilter] = useState("all");
    const [query, setQuery] = useState("");
    const [startSeconds, setStartSeconds] = useState("");
    const [endSeconds, setEndSeconds] = useState("");
    const [searchResults, setSearchResults] = useState(null);
    const [question, setQuestion] = useState("");
    const [answer, setAnswer] = useState(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");
    const [notice, setNotice] = useState("");
    const [sourceMode, setSourceMode] = useState("source");
    const [videoTime, setVideoTime] = useState(0);
    const [videoSize, setVideoSize] = useState({ width: 0, height: 0 });
    const [selectedEntity, setSelectedEntity] = useState(null);
    const [compareMode, setCompareMode] = useState("off");
    const [truth, setTruth] = useState({ runId: "", rows: [] });
    const videoRef = useRef(null);
    const canvasRef = useRef(null);
    const truthCanvasRef = useRef(null);
    const pendingSeek = useRef(null);

    useEffect(() => {
        let alive = true;
        getJson(`${API}/runs`)
            .then(({ runs: available }) => {
                if (!alive) return;
                setRuns(available);
                const preferred = available[0];
                if (preferred) setRunId(preferred.id);
                else setLoading(false);
            })
            .catch((reason) => {
                if (alive) {
                    setError(reason.message);
                    setLoading(false);
                }
            });
        return () => { alive = false; };
    }, []);

    useEffect(() => {
        if (!runId) return undefined;
        let alive = true;
        setLoading(true);
        setError("");
        setRun(null);
        setDetections([]);
        setEvents([]);
        setAlerts([]);
        setSearchResults(null);
        setStartSeconds("");
        setEndSeconds("");
        setAnswer(null);
        setVideoTime(0);
        setObjectFilter("all");
        setSourceMode("source");
        setSelectedEntity(null);
        setCompareMode("off");
        pendingSeek.current = null;
        Promise.all([
            getJson(`${API}/runs/${encodeURIComponent(runId)}`),
            getAllRows(runId, "detections", "detections"),
            getJson(`${API}/runs/${encodeURIComponent(runId)}/events?limit=500`),
            getJson(`${API}/runs/${encodeURIComponent(runId)}/alerts?limit=500`),
        ]).then(([metadata, detectionData, eventData, alertData]) => {
            if (!alive) return;
            setRun(metadata);
            setDetections(detectionData);
            setEvents(eventData.events);
            setAlerts(alertData.alerts);
            setLoading(false);
        }).catch((reason) => {
            if (alive) {
                setError(reason.message);
                setLoading(false);
            }
        });
        return () => { alive = false; };
    }, [runId]);

    useEffect(() => {
        if (compareMode === "off" || !runId || truth.runId === runId) return undefined;
        let alive = true;
        getAllRows(runId, "ground_truth", "ground_truth", 500)
            .then((rows) => { if (alive) setTruth({ runId, rows }); })
            .catch((reason) => { if (alive) setError(reason.message); });
        return () => { alive = false; };
    }, [compareMode, runId, truth.runId]);

    const truthRows = truth.runId === runId ? truth.rows : [];

    const drawOverlay = () => {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || !video.videoWidth || !video.videoHeight) return;
        const rectangle = video.getBoundingClientRect();
        const context = prepareCanvas(canvas, rectangle);
        const truthCanvas = compareMode === "split" ? truthCanvasRef.current : null;
        const truthRectangle = truthCanvas?.parentElement.getBoundingClientRect();
        const truthContext = truthCanvas ? prepareCanvas(truthCanvas, truthRectangle) : null;
        if (sourceMode !== "source") return;
        const at = Math.round(video.currentTime * 1000);
        // Boxes are stored in source-image pixels; the browser video may be downscaled.
        const fit = (area) => {
            const scale = Math.min(area.width / video.videoWidth, area.height / video.videoHeight);
            const width = video.videoWidth * scale;
            const height = video.videoHeight * scale;
            return {
                x: (area.width - width) / 2, y: (area.height - height) / 2, width, height,
                sx: width / (run?.width || video.videoWidth), sy: height / (run?.height || video.videoHeight)
            };
        };
        const visible = (item) => objectFilter === "all" || item.object_type === objectFilter;
        const drawTruth = (target, area) => {
            target.setLineDash([5, 4]);
            for (const item of latestSample(truthRows, at)) {
                if (!visible(item)) continue;
                target.strokeStyle = item.matched ? VERDICT_COLORS.found : VERDICT_COLORS.missed;
                target.globalAlpha = item.matched ? 0.75 : 1;
                target.lineWidth = item.matched ? 1.25 : 2;
                target.strokeRect(area.x + item.x1 * area.sx, area.y + item.y1 * area.sy, (item.x2 - item.x1) * area.sx, (item.y2 - item.y1) * area.sy);
            }
            target.setLineDash([]);
            target.globalAlpha = 1;
        };
        const main = fit(rectangle);
        const checking = compareMode !== "off";
        context.font = checking ? "600 10px ui-monospace, monospace" : "600 12px ui-monospace, monospace";
        for (const item of latestSample(detections, at)) {
            if (!visible(item)) continue;
            const x = main.x + item.x1 * main.sx;
            const y = main.y + item.y1 * main.sy;
            const width = (item.x2 - item.x1) * main.sx;
            const height = (item.y2 - item.y1) * main.sy;
            const hue = checking ? verdictColor(item.verdict) : item.object_type === "person" ? "#b2f0d1" : item.object_type === "truck" ? "#64d0b2" : "#7be3b3";
            const identity = item.entity_id != null ? `E${item.entity_id}` : item.track_id != null ? `T${item.track_id}` : "untracked";
            const label = !checking ? `${item.object_type.toUpperCase()} ${identity} ${Number(item.confidence).toFixed(2)}`
                : item.verdict?.startsWith("fp:") ? `FP ${item.object_type} · ${item.verdict.slice(3).replaceAll("_", " ")}` : null;
            context.globalAlpha = selectedEntity != null && item.entity_id !== selectedEntity ? 0.3 : 1;
            context.lineWidth = selectedEntity != null && item.entity_id === selectedEntity ? 3 : checking ? 1.5 : 2;
            context.strokeStyle = hue;
            context.fillStyle = hue;
            context.strokeRect(x, y, width, height);
            if (!label) continue;
            const labelHeight = checking ? 15 : 20;
            const labelWidth = context.measureText(label).width + 10;
            const labelY = Math.max(main.y + labelHeight - 2, y - 4);
            context.fillRect(x, labelY - labelHeight + 2, labelWidth, labelHeight);
            context.fillStyle = "#10151e";
            context.fillText(label, x + 5, labelY - (checking ? 2 : 4));
        }
        context.globalAlpha = 1;
        if (compareMode === "overlay") drawTruth(context, main);
        if (truthContext) {
            const area = fit(truthRectangle);
            truthContext.drawImage(video, area.x, area.y, area.width, area.height);
            drawTruth(truthContext, area);
        }
    };

    useEffect(() => {
        drawOverlay();
        const observer = new ResizeObserver(() => drawOverlay());
        if (videoRef.current) observer.observe(videoRef.current);
        return () => observer.disconnect();
    }, [detections, sourceMode, objectFilter, videoSize, selectedEntity, view, run, compareMode, truth]);

    useEffect(() => {
        const video = videoRef.current;
        if (compareMode !== "split" || !video?.requestVideoFrameCallback) return undefined;
        let handle;
        const tick = () => { drawOverlay(); handle = video.requestVideoFrameCallback(tick); };
        handle = video.requestVideoFrameCallback(tick);
        return () => video.cancelVideoFrameCallback(handle);
    }, [compareMode, detections, truth, objectFilter, run, sourceMode, selectedEntity]);

    useEffect(() => {
        if (view !== "overview") setSelectedEntity(null);
    }, [view]);

    const seek = (milliseconds) => {
        if (milliseconds == null) return;
        pendingSeek.current = Math.max(0, milliseconds);
        setVideoTime(pendingSeek.current);
        if (videoRef.current) {
            videoRef.current.currentTime = pendingSeek.current / 1000;
            pendingSeek.current = null;
            drawOverlay();
        }
    };

    const runSearch = async (event, term = query) => {
        event?.preventDefault();
        if (!term.trim() || !runId) return;
        setError("");
        setQuery(term);
        try {
            const unit = run?.kind === "text" ? 60000 : 1000;
            const params = new URLSearchParams({ q: term.trim(), limit: "100" });
            if (startSeconds !== "") params.set("start_ms", String(Math.round(Number(startSeconds) * unit)));
            if (endSeconds !== "") params.set("end_ms", String(Math.round(Number(endSeconds) * unit)));
            const result = await getJson(`${API}/runs/${encodeURIComponent(runId)}/search?${params}`);
            setSearchResults(result);
            setView("search");
        } catch (reason) {
            setError(reason.message);
        }
    };

    const ask = async (text) => {
        if (!text.trim() || !runId) return;
        setQuestion(text);
        setAnswer({ loading: true });
        try {
            setAnswer(await getJson(`${API}/runs/${encodeURIComponent(runId)}/ask`, {
                method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: text }),
            }));
        } catch (reason) {
            console.warn("Question failed; showing the default message.", reason);
            setAnswer({ question: text, answer: FALLBACK_ANSWER, evidence: [], mode: "fallback" });
        }
    };

    const askQuestion = (event) => {
        event.preventDefault();
        ask(question);
    };

    const activeDetections = detections.filter((item) => objectFilter === "all" || item.object_type === objectFilter);
    const classes = run?.detections.map((item) => item.object_type) || [];
    const uniqueClasses = [...new Set(classes)];
    const percentAnalyzed = run?.indexed_frames ? Math.round((run.analyzed_frames / run.indexed_frames) * 100) : 0;
    const videoUrl = run && run.kind !== "text" ? `${API}/runs/${encodeURIComponent(run.id)}/video?asset=${sourceMode}` : "";
    const duration = run?.duration_ms || 0;
    const markerEvents = events.filter((item) => duration > 0 && item.timestamp_ms <= duration);
    const textMode = run?.kind === "text";
    const timeAt = (milliseconds) => textMode ? scenarioClock(run.scenario_start, milliseconds) : formatClock(milliseconds);
    const openFrame = (milliseconds) => { seek(milliseconds); setView("overview"); };
    const visibleClass = (item) => objectFilter === "all" || item.object_type === objectFilter;
    const checkSample = compareMode !== "off" ? latestSample(detections, Math.round(videoTime)).filter(visibleClass) : [];
    const truthSample = compareMode !== "off" ? latestSample(truthRows, Math.round(videoTime)).filter(visibleClass) : [];
    const toggleCompare = (mode) => { setSourceMode("source"); setCompareMode(compareMode === mode ? "off" : mode); };

    return (
        <div className="app-shell">
            <aside className="sidebar">
                <div className="brand-lockup"><div className="brand-mark"><Crosshair size={19} /></div><div><strong>FIELDWATCH</strong><span>SECURITY INTELLIGENCE</span></div></div>
                <div className="site-switch"><div className="site-dot" /><div><span className="eyebrow">MONITORING SITE</span><strong>Demo property</strong></div></div>
                <div className="nav-caption">WORKSPACE</div>
                <nav className="main-nav" aria-label="Main navigation">
                    <button className={view === "overview" ? "nav-item active" : "nav-item"} onClick={() => setView("overview")}><LayoutDashboard size={17} /> Overview</button>
                    <button className={view === "events" ? "nav-item active" : "nav-item"} onClick={() => setView("events")}><Activity size={17} /> Event log <span className="nav-count">{events.length}</span></button>
                    <button className={view === "frames" ? "nav-item active" : "nav-item"} onClick={() => setView("frames")}><FileVideo2 size={17} /> Frame index</button>
                    <button className={view === "search" ? "nav-item active" : "nav-item"} onClick={() => setView("search")}><Search size={17} /> Evidence search</button>
                    <button className={view === "report" ? "nav-item active" : "nav-item"} onClick={() => setView("report")}><FileText size={17} /> Analysis report</button>
                </nav>
                <div className="nav-caption runs-caption">ANALYSIS RUNS <span>{runs.length}</span></div>
                <div className="run-list">
                    {runs.map((item) => (
                        <button key={item.id} className={runId === item.id ? "run-item selected" : "run-item"} onClick={() => setRunId(item.id)} title={item.description || item.id}>
                            <span className="run-status"><span /></span><span className="run-item-copy"><strong>{item.title}</strong><small>{item.kind === "text" ? "Text scenario" : "Video"} · {item.analyzed_frames} frames · {item.alert_count} alert{item.alert_count === 1 ? "" : "s"}</small></span>
                        </button>
                    ))}
                </div>
                <div className="sidebar-bottom"><div className="live-state"><span className="pulse-dot" /> LOCAL ANALYSIS ARCHIVE</div><span className="sidebar-build">PIPELINE 0.1 · OFFLINE REPLAY</span></div>
            </aside>

            <main className="main-area">
                <header className="topbar">
                    <div className="breadcrumb"><span>FIELDWATCH</span><span className="crumb-slash">/</span><strong>{view === "overview" ? "Overview" : VIEW_TITLES[view]}</strong></div>
                    <div className="topbar-right"><span className="archive-chip"><Database size={14} /> PRECOMPUTED ANALYSIS</span><button className="icon-button" title="About this data" aria-label="About this data" onClick={() => setNotice(notice ? "" : HELP_TEXT)}><CircleHelp size={18} /></button></div>
                </header>

                <div className="page-content">
                    <section className="page-heading">
                        <div><div className="eyebrow">SECURITY OPERATIONS <span className="heading-separator">/</span> PROPERTY OVERVIEW</div><h1>{VIEW_TITLES[view]}</h1><p>{run ? `${run.title} · ${textMode ? "simulated text patrol" : run.source_name} · offline replay` : "Select an analysis run to inspect its evidence."}</p></div>
                        <div className="run-select-wrap"><label htmlFor="run-select">ACTIVE ANALYSIS</label><select id="run-select" value={runId} onChange={(event) => setRunId(event.target.value)}>{runs.map((item) => <option value={item.id} key={item.id}>{item.title}</option>)}</select><ChevronDown size={15} className="select-chevron" /></div>
                    </section>

                    {notice && <div className="error-banner info-banner"><CircleHelp size={17} /><span>{notice}</span><button onClick={() => setNotice("")} aria-label="Dismiss"><X size={16} /></button></div>}
                    {error && <div className="error-banner"><AlertTriangle size={17} /><span>{error}</span><button onClick={() => setError("")} aria-label="Dismiss"><X size={16} /></button></div>}
                    {!loading && run && view === "search" && <div className="search-time"><label>{textMode ? "From (minutes after start)" : "Start time (seconds)"}<input type="number" min="0" step={textMode ? "1" : "0.1"} value={startSeconds} onChange={(event) => setStartSeconds(event.target.value)} placeholder="0" /></label><label>{textMode ? "To (minutes after start)" : "End time (seconds)"}<input type="number" min="0" step={textMode ? "1" : "0.1"} value={endSeconds} onChange={(event) => setEndSeconds(event.target.value)} placeholder={textMode ? "End of patrol" : "End of video"} /></label></div>}
                    {loading && <div className="loading-state"><span className="loader" /> Loading indexed evidence…</div>}
                    {!loading && !run && <div className="empty-state"><FileVideo2 size={26} /><h2>No completed runs found</h2><p>Process a video to populate the analysis archive.</p></div>}
                    {!loading && run && view === "overview" && (
                        <>
                            <section className="metric-grid" aria-label="Run summary">
                                <Metric icon={Crosshair} label="OBJECT OBSERVATIONS" value={detections.length.toLocaleString()} detail="Across sampled frames" accent="mint" />
                                <Metric icon={FileVideo2} label="FRAMES ANALYZED" value={`${run.analyzed_frames} / ${run.indexed_frames}`} detail={textMode ? "Simulated text frames" : `${percentAnalyzed}% sampled · ${run.fps.toFixed(2)} fps source`} accent="blue" />
                                <Metric icon={Activity} label="EVENT RECORDS" value={run.event_count} detail="Evidence-linked detections" accent="gold" />
                                <Metric icon={ShieldAlert} label="SECURITY ALERTS" value={run.alert_count} detail={run.alert_count ? "Review required" : "No alert records stored"} accent={run.alert_count ? "coral" : "mint"} />
                            </section>

                            <section className="panel-card summary-card"><Bot size={18} /><div><span className="eyebrow">RUN SUMMARY · GENERATED FROM STORED RECORDS</span><p>{run.summary}</p></div></section>

                            <section className={compareMode === "split" && !textMode ? "workspace-grid split-mode" : "workspace-grid"}>
                                {textMode ? <div className="video-column"><FrameIndexView runId={runId} classes={uniqueClasses} timeAt={timeAt} compact activeTime={videoTime} onOpen={seek} objectType={objectFilter === "all" ? "" : objectFilter} onObjectType={(value) => setObjectFilter(value || "all")} /></div> : <div className="video-column">
                                    <div className="section-heading"><div><span className="eyebrow">RECORDED FLIGHT</span><h2>Video evidence</h2></div><div className="video-toolbar"><button className={sourceMode === "source" ? "seg-button active" : "seg-button"} onClick={() => { setSourceMode("source"); }}><Video size={14} /> Sampled overlay</button>{run.has_annotated_video && <button className={sourceMode === "annotated" ? "seg-button active" : "seg-button"} onClick={() => { setSourceMode("annotated"); setCompareMode("off"); }}><FileVideo2 size={14} /> Export</button>}{run.has_ground_truth && <><button className={compareMode === "overlay" ? "seg-button active" : "seg-button"} aria-pressed={compareMode === "overlay"} onClick={() => toggleCompare("overlay")}><ScanSearch size={14} /> Check vs truth</button><button className={compareMode === "split" ? "seg-button active" : "seg-button"} aria-pressed={compareMode === "split"} onClick={() => toggleCompare("split")}><Columns2 size={14} /> Side by side</button></>}</div></div>
                                    <div className={compareMode === "split" ? "compare-grid" : undefined}>
                                        <div className="video-frame" style={videoSize.width ? { aspectRatio: `${videoSize.width} / ${videoSize.height}` } : undefined}>
                                            <video ref={videoRef} src={videoUrl} controls preload="metadata" onLoadedMetadata={(event) => { setVideoSize({ width: event.currentTarget.videoWidth, height: event.currentTarget.videoHeight }); if (pendingSeek.current != null) { event.currentTarget.currentTime = pendingSeek.current / 1000; pendingSeek.current = null; } drawOverlay(); }} onTimeUpdate={(event) => { setVideoTime(event.currentTarget.currentTime * 1000); drawOverlay(); }} onSeeked={drawOverlay} onError={() => setError(assetError(sourceMode))} />
                                            {sourceMode === "source" && <canvas ref={canvasRef} className="detection-canvas" aria-label="Sampled detection overlays" />}
                                            <div className="video-tag"><span className="record-dot" /> {sourceMode !== "source" ? "ANNOTATED EXPORT" : compareMode === "split" ? "MODEL OUTPUT" : compareMode !== "off" ? "MODEL · COLOURED BY GROUND-TRUTH VERDICT" : "SOURCE + SAMPLED OVERLAY"}</div>
                                            <div className="video-timecode">{formatClock(videoTime)} <span>/ {formatClock(duration)}</span></div>
                                        </div>
                                        {compareMode === "split" && <div className="video-frame truth-frame" style={videoSize.width ? { aspectRatio: `${videoSize.width} / ${videoSize.height}` } : undefined}><canvas ref={truthCanvasRef} className="detection-canvas" aria-label="Ground-truth boxes on the same frame" /><div className="video-tag"><span className="record-dot truth-dot" /> GROUND TRUTH · ANNOTATIONS</div></div>}
                                    </div>
                                    {compareMode !== "off" && <div className="truth-legend" aria-live="polite">
                                        <span><i className="legend-box" style={{ borderColor: VERDICT_COLORS.tp }} />Correct <b>{checkSample.filter((item) => item.verdict === "tp").length}</b></span>
                                        <span><i className="legend-box" style={{ borderColor: VERDICT_COLORS.fp }} />False positive <b>{checkSample.filter((item) => item.verdict?.startsWith("fp:")).length}</b></span>
                                        <span><i className="legend-box" style={{ borderColor: VERDICT_COLORS.other }} />Not scored <b>{checkSample.filter((item) => item.verdict !== "tp" && !item.verdict?.startsWith("fp:")).length}</b></span>
                                        <span><i className="legend-box dashed" style={{ borderColor: VERDICT_COLORS.found }} />Annotated, found <b>{truthSample.filter((item) => item.matched).length}</b></span>
                                        <span><i className="legend-box dashed" style={{ borderColor: VERDICT_COLORS.missed }} />Annotated, missed <b>{truthSample.filter((item) => !item.matched).length}</b></span>
                                        <small>{truth.runId === runId ? "Pause on any moment to check that sample. Matching: same class, IoU ≥ 0.5. Grey boxes are vans, motorbikes or ignored regions." : "Loading ground truth…"}</small>
                                    </div>}
                                    <div className="video-meta"><span><Clock3 size={14} /> {run.indexed_frames.toLocaleString()} source frames</span><span><Crosshair size={14} /> Boxes may lag moving objects by up to 500 ms</span><span><MapPin size={14} /> Object ground location not inferred</span></div>
                                    <div className="timeline-card"><div className="timeline-top"><div><span className="eyebrow">EVENT TIMELINE</span><strong>{markerEvents.length} records</strong></div><span className="timeline-hint">Select a marker to seek</span></div><div className="timeline-track"><div className="timeline-progress" style={{ width: duration ? `${Math.min(100, videoTime / duration * 100)}%` : "0%" }} />{markerEvents.map((item) => <button key={item.id} className="timeline-marker" style={{ left: `${duration ? item.timestamp_ms / duration * 100 : 0}%` }} title={`${formatClock(item.timestamp_ms)} · ${item.message}`} onClick={() => seek(item.timestamp_ms)} />)}</div><div className="timeline-scale"><span>00:00</span><span>{formatClock(duration / 2)}</span><span>{formatClock(duration)}</span></div></div>
                                </div>}

                                <aside className="intel-column">
                                    <EntityHistory key={runId} runId={runId} timeAt={timeAt} textMode={textMode} onSeek={seek} onSelect={(id) => { setSelectedEntity(id); setObjectFilter("all"); }} />
                                    <div className="panel-card intelligence-card"><div className="panel-heading"><div><span className="eyebrow">MONITORING STATUS</span><h2>Run intelligence</h2></div><span className="status-pill"><span /> ARCHIVED</span></div><div className="coverage-row"><span>ANALYSIS COVERAGE</span><strong>{percentAnalyzed}%</strong></div><div className="coverage-track"><span style={{ width: `${percentAnalyzed}%` }} /></div><div className="class-breakdown">{run.detections.map((item) => <div className="class-row" key={item.object_type}><span className={`class-swatch swatch-${item.object_type}`} /><span className="class-name">{item.object_type}</span><strong>{item.observations.toLocaleString()}</strong><small>{item.provisional_entities} provisional IDs</small></div>)}</div><div className="provenance-note"><ShieldCheck size={16} /><span>{textMode ? "Frames, objects and telemetry come from simulated text descriptions; repeat visits are matched by wording." : run.has_ground_truth ? "Real footage checked box by box against dataset annotations. Camera motion is estimated from the video; battery, altitude and clock are simulated." : "Stored model outputs. IDs are provisional; telemetry and scenario time are simulated."}</span></div></div>
                                    <div className="panel-card alert-card"><div className="panel-heading"><div><span className="eyebrow">PRIORITY QUEUE</span><h2>Security alerts</h2></div><span className={alerts.length ? "alert-total hot" : "alert-total"}>{alerts.length}</span></div>{alerts.length ? alerts.slice(0, 4).map((item) => <EvidenceRow key={item.id} item={item} kind="alert" onSeek={seek} timeAt={timeAt} />) : <div className="quiet-empty"><ShieldCheck size={19} /><span>No alert records in this run</span></div>}<div className="panel-footnote">No recorded alerts does not establish that no incident occurred.</div></div>
                                    <div className="panel-card ask-card"><div className="panel-heading"><div><span className="eyebrow">EVIDENCE RETRIEVAL</span><h2>Ask this run</h2></div><Bot size={19} className="ask-icon" /></div><form className="ask-form" onSubmit={askQuestion}><input value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="e.g. What objects were in the video?" aria-label="Question about this run" /><button type="submit" disabled={!question.trim()} aria-label="Submit question"><ArrowRight size={17} /></button></form><div className="question-chips">{(run.has_ground_truth ? VERIFIED_QUESTIONS : SUGGESTED_QUESTIONS).map((text) => <button key={text} type="button" onClick={() => ask(text)}>{text}</button>)}</div>{answer && <div className="answer-block">{answer.loading ? <span className="subtle">Looking up stored evidence…</span> : <><p>{answer.answer}</p><div className="answer-evidence">{answer.evidence.slice(0, 5).map((item, index) => <button key={`${item.frame_number ?? item.object_type}-${index}`} onClick={() => item.timestamp_ms != null && seek(item.timestamp_ms)}>{item.frame_number != null ? `${timeAt(item.timestamp_ms)} · frame ${item.frame_number}` : item.label || item.object_type}</button>)}</div><span className="subtle">{answer.mode === "fallback" ? "Default message · the answer service did not respond" : "Deterministic retrieval · no LLM claim"}</span></>}</div>}</div>
                                </aside>
                            </section>
                            <section className="lower-grid"><div className="panel-card recent-card"><div className="section-heading compact"><div><span className="eyebrow">LATEST EVIDENCE</span><h2>Recent observations</h2></div><button className="text-action" onClick={() => setView("events")}>Open event log <ArrowRight size={14} /></button></div>{events.length ? events.slice(-5).reverse().map((item) => <EvidenceRow key={item.id} item={item} kind="event" onSeek={seek} timeAt={timeAt} />) : <div className="quiet-empty"><Activity size={18} /><span>No event rows recorded</span></div>}</div><div className="panel-card filter-card"><div className="section-heading compact"><div><span className="eyebrow">OBJECT FILTER</span><h2>Inspect observations</h2></div><Filter size={17} className="filter-icon" /></div><div className="filter-options"><button className={objectFilter === "all" ? "filter-chip active" : "filter-chip"} onClick={() => setObjectFilter("all")}>All classes <span>{detections.length}</span></button>{uniqueClasses.map((name) => <button className={objectFilter === name ? "filter-chip active" : "filter-chip"} key={name} onClick={() => setObjectFilter(name)}>{name}<span>{run.detections.find((item) => item.object_type === name)?.observations || 0}</span></button>)}</div><div className="filter-result">Showing <strong>{activeDetections.length.toLocaleString()}</strong> stored observations{objectFilter !== "all" && <> for <strong>{objectFilter}</strong></>}{textMode ? " in the patrol feed." : " on the video overlay."}</div><button className="wide-action" onClick={() => runSearch(null, objectFilter === "all" ? uniqueClasses[0] || "car" : objectFilter)}>Search indexed frames <Search size={16} /></button></div></section>
                        </>
                    )}

                    {!loading && run && view === "events" && <section className="panel-card table-card"><div className="section-heading compact"><div><span className="eyebrow">SOURCE-FRAME REFERENCES</span><h2>Event log</h2></div><span className="table-total">{events.length} records</span></div>{events.length ? <div className="event-table"><div className="event-table-head"><span>TIME / FRAME</span><span>TYPE</span><span>ZONE</span><span>OBSERVATION</span><span /></div>{events.map((item) => <button className="event-table-row" key={item.id} onClick={() => { seek(item.timestamp_ms); setView("overview"); }}><span><strong>{timeAt(item.timestamp_ms)}</strong><small>Frame {item.frame_number}</small></span><span><i className={`class-swatch swatch-${item.object_type}`} />{item.object_type}</span><span>{item.zone || "Unassigned"}</span><span>{item.message}<small>{(item.event_type || "event").replaceAll("_", " ")} · Entity {item.entity_id ?? "—"}</small></span><ArrowUpRight size={16} /></button>)}</div> : <div className="empty-table"><Activity size={24} /><strong>No event records</strong><span>This run contains no stored event rows.</span></div>}</section>}

                    {!loading && run && view === "frames" && <FrameIndexView key={runId} runId={runId} classes={uniqueClasses} timeAt={timeAt} onOpen={openFrame} />}

                    {!loading && run && view === "report" && <ReportView key={runId} runId={runId} onOpen={openFrame} />}

                    {!loading && run && view === "search" && <section className="search-workspace"><div className="panel-card search-card"><div className="section-heading compact"><div><span className="eyebrow">FRAME INDEX</span><h2>Search recorded evidence</h2></div><Database size={18} /></div><form className="search-form" onSubmit={runSearch}><Search size={18} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Object class or event text" aria-label="Search evidence" /><button type="submit">Search</button></form><div className="search-presets"><span>Try</span>{[...uniqueClasses.slice(0, 3), textMode ? "main gate" : "observed"].map((item) => <button key={item} type="button" onClick={() => runSearch(null, item)}>{item}</button>)}</div></div><div className="panel-card search-results"><div className="section-heading compact"><div><span className="eyebrow">MATCHED RECORDS</span><h2>{searchResults ? `${searchResults.results.length} results` : "Waiting for query"}</h2></div>{searchResults && <span className="search-kind">{searchResults.kind}</span>}</div>{searchResults?.results.length ? searchResults.results.map((item, index) => <button className="search-result" key={`${item.frame_number}-${index}`} onClick={() => { if (item.timestamp_ms != null) seek(item.timestamp_ms); setView("overview"); }}><span className="result-time"><Clock3 size={14} />{item.timestamp_ms != null ? timeAt(item.timestamp_ms) : "—"}</span><span className="result-description">{item.message || `${item.object_type} observed`}</span><span className="result-frame">Frame {item.frame_number ?? "—"} <ArrowUpRight size={13} /></span></button>) : searchResults ? <div className="empty-table"><Search size={22} /><strong>No matching stored evidence</strong><span>A miss in the index is not proof of absence from the video.</span></div> : <div className="empty-table"><Search size={22} /><strong>Search this run's index</strong><span>Results link back to recorded frame timestamps.</span></div>}</div></section>}

                    {run && <footer className="page-footer"><span><span className="footer-mark" />FIELDWATCH ANALYSIS ARCHIVE</span><span>{textMode ? "Offline replay · simulated text frames and telemetry" : "Offline replay · sample hold ≤ 500 ms · entity IDs provisional"}</span><span>{runId}</span></footer>}
                </div>
            </main>
        </div>
    );
}

function Metric({ icon: Icon, label, value, detail, accent }) {
    return <div className={`metric-card metric-${accent}`}><div className="metric-top"><span>{label}</span><Icon size={17} /></div><strong className="metric-value">{value}</strong><span className="metric-detail">{detail}</span></div>;
}

function EntityHistory({ runId, timeAt, textMode, onSeek, onSelect }) {
    const [entityPage, setEntityPage] = useState(0);
    const [entities, setEntities] = useState(null);
    const [entityId, setEntityId] = useState("");
    const [observationPage, setObservationPage] = useState(0);
    const [history, setHistory] = useState(null);
    const [error, setError] = useState("");
    const pageSize = 20;

    useEffect(() => {
        let active = true;
        setEntities(null);
        setError("");
        getJson(`${API}/runs/${encodeURIComponent(runId)}/entities?limit=${pageSize}&offset=${entityPage * pageSize}`)
            .then((result) => { if (active) setEntities(result); })
            .catch((reason) => { if (active) setError(reason.message); });
        return () => { active = false; };
    }, [runId, entityPage]);

    useEffect(() => {
        if (entityId === "") return undefined;
        let active = true;
        setHistory(null);
        setError("");
        getJson(`${API}/runs/${encodeURIComponent(runId)}/entities/${entityId}?limit=${pageSize}&offset=${observationPage * pageSize}`)
            .then((result) => { if (active) setHistory(result); })
            .catch((reason) => { if (active) setError(reason.message); });
        return () => { active = false; };
    }, [runId, entityId, observationPage]);

    const selectEntity = (value) => {
        setEntityId(value);
        setObservationPage(0);
        setHistory(null);
        onSelect(value === "" ? null : Number(value));
    };

    const changeEntityPage = (page) => {
        selectEntity("");
        setEntityPage(page);
    };

    return <section className="panel-card entity-panel" aria-label="Object intelligence">
        <div className="panel-heading"><div><span className="eyebrow">PROVISIONAL MEMORY</span><h2>Object intelligence</h2></div><Crosshair size={18} /></div>
        {error && <p className="entity-error" role="alert">{error}</p>}
        {!entities && !error && <p className="entity-note">Loading objects...</p>}
        {entities && entities.total === 0 && <p className="entity-note">No provisional entities recorded in this run.</p>}
        {entities && entities.total > 0 && <>
            <label className="entity-select">Provisional entity<select value={entityId} onChange={(event) => selectEntity(event.target.value)}><option value="">Select an object</option>{entities.entities.map((entity) => <option key={entity.entity_id} value={entity.entity_id}>E{entity.entity_id} · {entity.label || entity.object_type} · {entity.observations} observations</option>)}</select></label>
            {entities.total > pageSize && <div className="entity-pagination"><button type="button" title="Previous objects" aria-label="Previous objects" disabled={entityPage === 0} onClick={() => changeEntityPage(entityPage - 1)}><ArrowLeft size={15} /></button><span>Objects {entityPage * pageSize + 1}–{Math.min((entityPage + 1) * pageSize, entities.total)} of {entities.total}</span><button type="button" title="Next objects" aria-label="Next objects" disabled={(entityPage + 1) * pageSize >= entities.total} onClick={() => changeEntityPage(entityPage + 1)}><ArrowRight size={15} /></button></div>}
        </>}
        {entityId !== "" && !history && !error && <p className="entity-note">Loading observations...</p>}
        {history && <>
            <div className="entity-summary"><strong>E{history.entity.entity_id} · {history.entity.label || history.entity.object_type.charAt(0).toUpperCase() + history.entity.object_type.slice(1)}</strong><span>{textMode ? `${history.entity.object_type} · label from frame text` : "Provisional association"}</span><dl><div><dt>First observed</dt><dd>{timeAt(history.entity.first_seen_ms)}</dd></div><div><dt>Last observed</dt><dd>{timeAt(history.entity.last_seen_ms)}</dd></div><div><dt>Observations</dt><dd>{history.entity.observations}</dd></div></dl></div>
            <div className="entity-section-title">STORED OBSERVATIONS</div>
            <div className="entity-observations">{history.observations.map((item) => <button key={item.id} onClick={() => onSeek(item.timestamp_ms)}><span>{timeAt(item.timestamp_ms)} · frame {item.frame_number}</span><small>{item.zone || "Unassigned"}{textMode ? "" : ` · confidence ${Number(item.confidence).toFixed(2)}`}</small><ArrowUpRight size={14} /></button>)}</div>
            {history.entity.observations > pageSize && <div className="entity-pagination"><button type="button" title="Previous observations" aria-label="Previous observations" disabled={observationPage === 0} onClick={() => setObservationPage(observationPage - 1)}><ArrowLeft size={15} /></button><span>{history.offset + 1}–{history.offset + history.observations.length} of {history.entity.observations}</span><button type="button" title="Next observations" aria-label="Next observations" disabled={history.offset + history.observations.length >= history.entity.observations} onClick={() => setObservationPage(observationPage + 1)}><ArrowRight size={15} /></button></div>}
            {history.event_total > 0 && <><div className="entity-section-title">ASSOCIATED EVENTS · {history.event_total}</div><div className="entity-observations">{history.events.map((event) => <button key={event.id} onClick={() => onSeek(event.timestamp_ms)}><span>{event.message}</span><small>{timeAt(event.timestamp_ms)} · frame {event.frame_number}</small><ArrowUpRight size={14} /></button>)}</div>{history.event_total > history.events.length && <p className="entity-note">Showing the first {history.events.length} events.</p>}</>}
            <p className="entity-note">An ID is an uncertain association, not a verified identity or continuous presence.</p>
        </>}
    </section>;
}

function FrameIndexView({ runId, classes, timeAt, compact = false, activeTime = null, onOpen, objectType: controlledType, onObjectType }) {
    const [localType, setLocalType] = useState("");
    const objectType = controlledType ?? localType;
    const [page, setPage] = useState(0);
    const [data, setData] = useState(null);
    const [error, setError] = useState("");
    const pageSize = compact ? 100 : 50;
    const setObjectType = (value) => { (onObjectType || setLocalType)(value); setPage(0); };

    useEffect(() => {
        let active = true;
        setData(null);
        setError("");
        const params = new URLSearchParams({ limit: String(pageSize), offset: String(page * pageSize) });
        if (objectType) params.set("object_type", objectType);
        getJson(`${API}/runs/${encodeURIComponent(runId)}/frames?${params}`)
            .then((result) => { if (active) setData(result); })
            .catch((reason) => { if (active) setError(reason.message); });
        return () => { active = false; };
    }, [runId, objectType, page, pageSize]);

    return <section className={compact ? "panel-card frame-index compact-index" : "panel-card frame-index"}>
        <div className="section-heading compact"><div><span className="eyebrow">{compact ? "SIMULATED PATROL FEED" : "FRAME-BY-FRAME INDEX"}</span><h2>{compact ? "Text frames and telemetry" : "Indexed frames"}</h2></div><select className="frame-filter" aria-label="Filter frames by object" value={objectType} onChange={(event) => setObjectType(event.target.value)}><option value="">All frames</option>{classes.map((name) => <option key={name} value={name}>Frames with {name}</option>)}</select></div>
        {error && <p className="entity-error" role="alert">{error}</p>}
        {!data && !error && <p className="entity-note">Loading frames...</p>}
        {data && data.total === 0 && <p className="entity-note">No indexed frames match this filter.</p>}
        {data && data.total > 0 && <div className="frame-rows">{data.frames.map((frame) => <button key={frame.frame_number} className={activeTime === frame.timestamp_ms ? "frame-row selected" : "frame-row"} onClick={() => onOpen(frame.timestamp_ms)}>
            <span className="frame-time"><strong>{timeAt(frame.timestamp_ms)}</strong><small>Frame {frame.frame_number}</small></span>
            <span className="frame-copy"><strong>{frame.caption || frame.objects || (frame.analyzed ? "No objects recorded" : "Indexed, not analyzed")}</strong><small>{[frame.location && `Location: ${frame.location}`, frame.motion && `Camera: ${frame.motion}`, frame.truth_total > 0 && `Ground truth: ${frame.truth_total - (frame.truth_missed || 0)}/${frame.truth_total} found, ${frame.false_positives || 0} false positive${frame.false_positives === 1 ? "" : "s"}`, frame.battery_percent != null && `Battery ${Math.round(frame.battery_percent)}%`, frame.altitude_m != null && `Altitude ${frame.altitude_m} m`, frame.caption && frame.objects && `Objects: ${shortList(frame.objects)}`].filter(Boolean).join(" · ") || "No telemetry stored"}</small></span>
            {frame.alert_count > 0 && <span className="frame-alert"><AlertTriangle size={13} /> {frame.alert_count}</span>}
        </button>)}</div>}
        {data && data.total > pageSize && <div className="entity-pagination"><button type="button" aria-label="Previous frames" disabled={page === 0} onClick={() => setPage(page - 1)}><ArrowLeft size={15} /></button><span>{data.offset + 1}–{data.offset + data.frames.length} of {data.total}</span><button type="button" aria-label="Next frames" disabled={data.offset + data.frames.length >= data.total} onClick={() => setPage(page + 1)}><ArrowRight size={15} /></button></div>}
    </section>;
}

function EvidenceRow({ item, kind, onSeek, timeAt = formatClock }) {
    const isAlert = kind === "alert";
    return <button className={isAlert ? "evidence-row alert-evidence" : "evidence-row"} onClick={() => onSeek(item.timestamp_ms)}><span className={isAlert ? "evidence-icon danger" : "evidence-icon"}>{isAlert ? <AlertTriangle size={15} /> : <Crosshair size={15} />}</span><span className="evidence-copy"><strong>{item.message}</strong><small>{isAlert && item.severity && <span className={`severity-badge ${item.severity}`}>{item.severity}</span>}{timeAt(item.timestamp_ms)} · Frame {item.frame_number}{item.zone ? ` · ${item.zone}` : ""}</small>{item.recommendation && <small className="recommendation">Recommended: {item.recommendation}</small>}</span><ArrowUpRight size={15} className="evidence-arrow" /></button>;
}

function shortList(text, limit = 8) {
    const items = text.split(", ");
    return items.length > limit ? `${items.slice(0, limit).join(", ")} and ${items.length - limit} more` : text;
}

function percent(value) {
    return value == null ? "—" : `${Math.round(value * 100)}%`;
}

const CAUSE_TEXT = {
    background: "nothing annotated there", duplicate: "second box on an object already matched", poor_box: "box too loose or offset (IoU < 0.5)",
    wrong_class: "right place, wrong class", detected_as_other_class: "found but labelled as another class", heavily_occluded: "heavily occluded",
    tiny_under_16px: "tiny (under 16 px wide)", missed: "visible but not detected",
};

function GroundTruthCheck({ check }) {
    const classes = ["person", "car", "truck", "bus"].filter((name) => check.final[name].true_positive + check.final[name].false_positive + check.final[name].false_negative > 0);
    const causes = (key) => Object.entries(classes.reduce((total, name) => {
        for (const [cause, count] of Object.entries(check.final[name][key] || {})) total[cause] = (total[cause] || 0) + count;
        return total;
    }, {})).sort((a, b) => b[1] - a[1]);
    const all = check.final.all;
    return <section className="panel-card">
        <div className="section-heading compact"><div><span className="eyebrow">GROUND-TRUTH VERIFICATION · {check.split.toUpperCase()}</span><h2>How accurate was the model on this video?</h2></div><span className="validation-badge pass"><CheckCircle2 size={15} />F1 {percent(check.baseline.all.f1)} → {percent(all.f1)}</span></div>
        <p className="entity-note">Every one of the {check.analyzed_frames} analyzed frames was compared with the dataset's annotations (same class, IoU ≥ 0.5). {all.true_positive} of {all.true_positive + all.false_negative} annotated objects were found and {all.false_positive} detections had no matching annotation. Baseline is the original pipeline (generic YOLO11m, 0.25 confidence, confirmed tracks only).</p>
        <div className="report-table-wrap"><table className="report-table"><thead><tr><th>Class</th><th>Annotated</th><th>Found</th><th>False positives</th><th>Precision</th><th>Recall</th><th>F1 (baseline → now)</th></tr></thead><tbody>{classes.map((name) => { const item = check.final[name]; return <tr key={name}><td>{name}</td><td>{item.true_positive + item.false_negative}</td><td>{item.true_positive}</td><td className={item.false_positive > item.true_positive ? "hot-cell" : ""}>{item.false_positive}</td><td>{percent(item.precision)}</td><td>{percent(item.recall)}</td><td>{percent(check.baseline[name].f1)} → {percent(item.f1)}</td></tr>; })}<tr><td><b>all</b></td><td>{all.true_positive + all.false_negative}</td><td>{all.true_positive}</td><td>{all.false_positive}</td><td>{percent(all.precision)}</td><td>{percent(all.recall)}</td><td>{percent(check.baseline.all.f1)} → {percent(all.f1)}</td></tr></tbody></table></div>
        <div className="report-grid compact-grid">
            <div><div className="entity-section-title">WHY OBJECTS WERE MISSED</div><ul className="report-list">{causes("miss_causes").map(([cause, count]) => <li key={cause}><b>{count}</b>{CAUSE_TEXT[cause] || cause}</li>)}</ul></div>
            <div><div className="entity-section-title">WHY DETECTIONS WERE WRONG</div><ul className="report-list">{causes("false_positive_causes").map(([cause, count]) => <li key={cause}><b>{count}</b>{CAUSE_TEXT[cause] || cause}</li>)}</ul></div>
        </div>
    </section>;
}

function ReportView({ runId, onOpen }) {
    const [report, setReport] = useState(null);
    const [error, setError] = useState("");

    useEffect(() => {
        let active = true;
        getJson(`${API}/runs/${encodeURIComponent(runId)}/report`)
            .then((result) => { if (active) setReport(result); })
            .catch((reason) => { if (active) setError(reason.message); });
        return () => { active = false; };
    }, [runId]);

    if (error) return <div className="error-banner"><AlertTriangle size={17} /><span>{error}</span></div>;
    if (!report) return <div className="loading-state"><span className="loader" /> Building analysis report…</div>;

    const { validation, telemetry, coverage } = report;
    const download = () => {
        const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
        const link = document.createElement("a");
        link.href = url;
        link.download = `${runId}-analysis.json`;
        link.click();
        URL.revokeObjectURL(url);
    };
    const severities = Object.entries(report.alerts_by_severity).map(([name, count]) => `${count} ${name}`).join(" · ");

    return <div className="report">
        <section className="panel-card report-header">
            <div><span className="eyebrow">{report.kind === "text" ? "SIMULATED TEXT SCENARIO" : report.ground_truth ? "REAL VIDEO · VERIFIED AGAINST GROUND TRUTH" : "REAL VIDEO · SIMULATED TELEMETRY"}</span><h2>{report.title}</h2>{report.purpose && <p>{report.purpose}</p>}</div>
            <div className="report-actions">
                {validation && <span className={validation.passed ? "validation-badge pass" : "validation-badge fail"}>{validation.passed ? <CheckCircle2 size={15} /> : <AlertTriangle size={15} />}{validation.checks.length ? `${validation.checks.filter((check) => check.met).length}/${validation.checks.length} expected alerts` : "No alerts expected"} · {validation.unexpected.length ? `${validation.unexpected.length} unexpected` : "none unexpected"}</span>}
                <button className="seg-button" onClick={download}><ArrowDownToLine size={14} /> Download JSON</button>
            </div>
        </section>

        <section className="panel-card summary-card"><Bot size={18} /><div><span className="eyebrow">ONE-SENTENCE SUMMARY · COMPOSED FROM STORED RECORDS</span><p>{report.summary}</p></div></section>

        <section className="metric-grid" aria-label="Report totals">
            <Metric icon={FileVideo2} label="FRAMES INDEXED" value={coverage.indexed_frames.toLocaleString()} detail={`${coverage.analyzed_frames.toLocaleString()} analyzed · ${coverage.frames_with_objects} with objects`} accent="blue" />
            <Metric icon={Clock3} label="TIME SPAN" value={`${coverage.start}–${coverage.end}`} detail={report.kind === "text" ? "Scenario clock" : "Video time"} accent="mint" />
            <Metric icon={Crosshair} label="OBJECTS REMEMBERED" value={report.entity_total} detail={`${report.log_total} logged events`} accent="mint" />
            <Metric icon={ShieldAlert} label="ALERTS" value={report.alerts.length} detail={severities || "None raised"} accent={report.alerts.length ? "coral" : "mint"} />
        </section>

        {report.ground_truth && <GroundTruthCheck check={report.ground_truth} />}

        <section className="panel-card">
            <div className="section-heading compact"><div><span className="eyebrow">ALERTS, REASONS AND RECOMMENDATIONS</span><h2>What needs attention</h2></div></div>
            {report.alerts.length ? <div className="report-alerts">{report.alerts.map((alert, index) => <article key={`${alert.frame_number}-${index}`} className={`report-alert ${alert.severity}`}>
                <div className="report-alert-head"><span className={`severity-badge ${alert.severity}`}>{alert.severity}</span><strong>{alert.type.replaceAll("_", " ")}</strong><span className="subtle">{alert.time} · frame {alert.frame_number}{alert.zone ? ` · ${alert.zone}` : ""}{alert.battery_percent != null ? ` · battery ${Math.round(alert.battery_percent)}%` : ""}</span></div>
                <p>{alert.message}</p>
                <p className="recommendation-line"><b>Recommended action:</b> {alert.recommendation}</p>
                <div className="answer-evidence"><span className="subtle">Evidence frames</span>{alert.evidence.map((item) => <button key={item.frame_number} onClick={() => onOpen(item.timestamp_ms)}>{item.time} · frame {item.frame_number}</button>)}</div>
            </article>)}</div> : <div className="quiet-empty"><ShieldCheck size={18} /><span>No rule fired in this run. That is not proof that nothing happened outside the observed frames.</span></div>}
        </section>

        <section className="report-grid">
            <div className="panel-card">
                <div className="section-heading compact"><div><span className="eyebrow">CONTEXT AND MEMORY</span><h2>Objects remembered across the run</h2></div><span className="table-total">{report.entity_total} total{report.entity_total > report.entities.length ? ` · first ${report.entities.length} shown` : ""}</span></div>
                <div className="report-table-wrap"><table className="report-table"><thead><tr><th>Object</th><th>First – last seen</th><th>Visits</th><th>Zones</th><th>Activities</th></tr></thead><tbody>{report.entities.map((entity) => <tr key={entity.entity_id}><td><button className="link-button" onClick={() => onOpen(entity.first_seen_ms)}>{entity.label}</button><small>{entity.object_type} · {entity.observations} observation{entity.observations === 1 ? "" : "s"}</small></td><td>{entity.first_seen} – {entity.last_seen}</td><td>{entity.visits ?? "—"}</td><td>{entity.zones.join(", ") || "—"}</td><td>{entity.activities.join(", ") || "—"}</td></tr>)}</tbody></table></div>
            </div>
            <div className="report-stack">
                <div className="panel-card">
                    <div className="section-heading compact"><div><span className="eyebrow">WHERE ACTIVITY HAPPENED</span><h2>Zones</h2></div><MapPin size={17} className="filter-icon" /></div>
                    {report.zones.length ? <table className="report-table compact-table"><thead><tr><th>Zone</th><th>Sightings</th><th>Objects</th><th>Alerts</th></tr></thead><tbody>{report.zones.map((zone) => <tr key={zone.zone}><td>{zone.zone}</td><td>{zone.observations}</td><td>{zone.entities}</td><td className={zone.alerts ? "hot-cell" : ""}>{zone.alerts}</td></tr>)}</tbody></table> : <p className="entity-note">No zones configured for this run.</p>}
                </div>
                {telemetry && <div className="panel-card">
                    <div className="section-heading compact"><div><span className="eyebrow">DRONE TELEMETRY · {telemetry.source.toUpperCase()}</span><h2>Flight and battery</h2></div><Gauge size={17} className="filter-icon" /></div>
                    <div className="telemetry-row"><span>Battery</span><strong>{Math.round(telemetry.battery_start)}% → min {Math.round(telemetry.battery_min)}% → {Math.round(telemetry.battery_end)}%</strong></div>
                    <div className="coverage-track"><span className={telemetry.battery_min <= 20 ? "battery-low" : ""} style={{ width: `${telemetry.battery_min}%` }} /></div>
                    <div className="telemetry-row"><span>Max altitude</span><strong>{telemetry.altitude_max} m</strong></div>
                    <div className="telemetry-row"><span>Samples</span><strong>{telemetry.samples}</strong></div>
                    {telemetry.route.length > 0 && <><div className="entity-section-title">{report.ground_truth ? "SCENE" : "PATROL ROUTE"}</div><p className="route-line">{telemetry.route.join(" → ")}</p></>}
                    {telemetry.camera_motion && <><div className="entity-section-title">CAMERA MOTION · ESTIMATED FROM VIDEO</div><div className="telemetry-row"><span>Samples</span><strong>{Object.entries(telemetry.camera_motion).map(([name, count]) => `${name} ${count}`).join(" · ")}</strong></div><p className="route-line">{telemetry.camera_motion_changes.join(" → ")}</p></>}
                </div>}
            </div>
        </section>

        <section className="report-grid">
            {report.rules && <div className="panel-card">
                <div className="section-heading compact"><div><span className="eyebrow">RULES APPLIED</span><h2>How alerts are decided</h2></div></div>
                <ul className="report-list">{report.rules.map((rule) => <li key={rule.type}><span className={`severity-badge ${rule.severity}`}>{rule.severity}</span><b>{rule.type.replaceAll("_", " ")}</b> — {rule.condition}</li>)}</ul>
            </div>}
            <div className="panel-card">
                {validation && <><div className="section-heading compact"><div><span className="eyebrow">SCENARIO TEST</span><h2>Expected versus observed</h2></div></div>
                    <ul className="report-list">{validation.checks.map((check, index) => <li key={index}>{check.met ? <CheckCircle2 size={15} className="ok-icon" /> : <AlertTriangle size={15} className="bad-icon" />}{check.type.replaceAll("_", " ")}{check.zone ? ` at ${check.zone}` : ""}</li>)}{validation.checks.length === 0 && <li><CheckCircle2 size={15} className="ok-icon" />No alerts expected</li>}{validation.unexpected.map((message) => <li key={message}><AlertTriangle size={15} className="bad-icon" />Unexpected: {message}</li>)}</ul></>}
                <div className="section-heading compact"><div><span className="eyebrow">LIMITATIONS</span><h2>What this run cannot show</h2></div></div>
                <ul className="report-list plain">{report.limitations.map((item) => <li key={item}>{item}</li>)}</ul>
            </div>
        </section>
    </div>;
}

export default App;
