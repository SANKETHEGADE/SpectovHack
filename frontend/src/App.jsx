import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Background,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  useEdgesState,
  useNodesState,
} from '@xyflow/react';
import {
  AlertTriangle,
  BarChart3,
  Clock,
  Database,
  History,
  Play,
  RotateCcw,
  Search,
  Send,
  X,
} from 'lucide-react';
import MemoryNode from './components/MemoryNode';
import {
  fetchContextPack,
  fetchDecisions,
  fetchEvaluation,
  fetchGraph,
  fetchModelInfo,
  postMemory,
  resetMesh,
  retrieveMemories,
  seedDemo,
} from './api';

const nodeTypes = { memoryNode: MemoryNode };

const EDGE_STYLE_MAP = {
  REPLACE: { stroke: '#38bdf8', strokeWidth: 2 },
  MODIFY: { stroke: '#a78bfa', strokeWidth: 2 },
  COEXIST: { stroke: '#14b8a6', strokeWidth: 2, strokeDasharray: '6 4' },
  REJECT: { stroke: '#ef4444', strokeWidth: 2, strokeDasharray: '3 4' },
  DEPENDS_ON: { stroke: '#f59e0b', strokeWidth: 2, strokeDasharray: '5 3' },
};

const QUICK_PROMPTS = [
  'Server A uses Python 3.10 in production on 2026-01-15, reported by devops',
  'Server A migrated to Python 3.12 in production on 2026-09-01, reported by devops',
  'Server A uses Python 3.13 in staging on 2026-04-01, reported by devops',
  'Auth Service uses FastAPI 0.115 in production on 2026-02-01; depends on Server A',
  'Rumor says Server A uses Python 2.7 in production on 2026-04-10',
];

const LAYER_ORDER = [
  'L1_cloud',
  'L2_network',
  'L3_compute',
  'L4_runtime',
  'L5_storage',
  'L6_cache',
  'L7_messaging',
  'L8_security',
  'L9_gateway',
  'L10_service',
  'L11_embedding',
  'L12_agent',
  'L13_rag',
  'L14_telemetry',
  'L15_org',
  'L16_policy',
];
const LAYER_LABELS = {
  all: 'All (16)',
  L1_cloud: 'L1 Cloud',
  L2_network: 'L2 Net',
  L3_compute: 'L3 K8s',
  L4_runtime: 'L4 Runtime',
  L5_storage: 'L5 DB',
  L6_cache: 'L6 Cache',
  L7_messaging: 'L7 Bus',
  L8_security: 'L8 Vault',
  L9_gateway: 'L9 Auth',
  L10_service: 'L10 Svc',
  L11_embedding: 'L11 Emb',
  L12_agent: 'L12 Agent',
  L13_rag: 'L13 RAG',
  L14_telemetry: 'L14 Ops',
  L15_org: 'L15 Org',
  L16_policy: 'L16 Gov',
};

function layoutGraph(apiGraph) {
  const rawNodes = apiGraph?.nodes || [];
  const rawEdges = apiGraph?.edges || [];

  // Group into 16 architectural layers vertically, and subjects/timeline horizontally
  const flowNodes = [];
  let cursorY = 70;

  LAYER_ORDER.forEach((layerId) => {
    const layerNodes = rawNodes.filter((n) => (n.layer || 'L10_service') === layerId);
    if (layerNodes.length === 0) return;

    const subjectOrder = [];
    const bySubject = new Map();
    for (const m of layerNodes) {
      if (!bySubject.has(m.subject)) {
        bySubject.set(m.subject, []);
        subjectOrder.push(m.subject);
      }
      bySubject.get(m.subject).push(m);
    }

    subjectOrder.forEach((subject, rowIdx) => {
      const items = bySubject
        .get(subject)
        .slice()
        .sort((a, b) => (a.valid_from + a.id).localeCompare(b.valid_from + b.id));

      items.forEach((mem, colIdx) => {
        flowNodes.push({
          id: mem.id,
          type: 'memoryNode',
          position: { x: 40 + colIdx * 285, y: cursorY + rowIdx * 130 },
          data: mem,
        });
      });
    });

    cursorY += subjectOrder.length * 130 + 32;
  });

  const flowEdges = rawEdges.map((e) => {
    const style = EDGE_STYLE_MAP[e.type] || { stroke: '#64748b', strokeWidth: 1.5 };
    return {
      id: e.id,
      source: e.source,
      target: e.target,
      label: e.type,
      animated: e.type === 'DEPENDS_ON',
      style,
      labelStyle: { fill: '#e2e8f0', fontSize: 10, fontWeight: 700 },
      labelBgStyle: { fill: '#0f172a', fillOpacity: 0.9 },
      labelBgPadding: [5, 3],
      labelBgBorderRadius: 4,
      markerEnd: {
        type: MarkerType.ArrowClosed,
        color: style.stroke,
      },
    };
  });

  return { flowNodes, flowEdges };
}

export default function App() {
  const [nodes, setNodes, onNodesChange] = useNodesState([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState([]);
  const [summary, setSummary] = useState({
    total: 0,
    current: 0,
    historical: 0,
    rejected: 0,
    stale_risk: 0,
    edges: 0,
    timeline_dates: [],
  });
  const [decisions, setDecisions] = useState([]);
  const [selectedDate, setSelectedDate] = useState(null);
  const [selectedLayer, setSelectedLayer] = useState('all');
  const [selectedMemory, setSelectedMemory] = useState(null);

  const [activeTab, setActiveTab] = useState('add');
  const [inputText, setInputText] = useState('');
  const [ctxOverride, setCtxOverride] = useState('');
  const [srcOverride, setSrcOverride] = useState('');
  const [dateOverride, setDateOverride] = useState('');
  const [useLlm, setUseLlm] = useState(false);

  const [retrieveQuery, setRetrieveQuery] = useState('Server A python version');
  const [retrieveContext, setRetrieveContext] = useState('production');
  const [retrieveResults, setRetrieveResults] = useState([]);
  const [contextPack, setContextPack] = useState(null);
  const [evalReport, setEvalReport] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const loadState = useCallback(
    async (asOfDate, layerFilter) => {
      try {
        setError('');
        const [g, d] = await Promise.all([fetchGraph(asOfDate, layerFilter), fetchDecisions()]);
        const { flowNodes, flowEdges } = layoutGraph(g);
        setNodes(flowNodes);
        setEdges(flowEdges);
        setSummary(g.summary || {});
        setDecisions(d.decisions || []);
        setSelectedMemory((prev) => {
          if (!prev) return null;
          return (g.nodes || []).find((n) => n.id === prev.id) || null;
        });
      } catch (err) {
        setError(err.message || 'Failed to connect to MemoryMesh backend');
      }
    },
    [setEdges, setNodes]
  );

  useEffect(() => {
    loadState(selectedDate, selectedLayer);
  }, [loadState, selectedDate, selectedLayer]);

  const timelineDates = useMemo(() => summary.timeline_dates || [], [summary]);
  const sliderIndex = selectedDate
    ? Math.max(0, timelineDates.indexOf(selectedDate))
    : Math.max(0, timelineDates.length - 1);

  const handleSeed = async () => {
    setBusy(true);
    setError('');
    try {
      setSelectedDate(null);
      setSelectedLayer('all');
      await seedDemo();
      await loadState(null, 'all');
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    setBusy(true);
    setError('');
    try {
      setSelectedDate(null);
      setSelectedLayer('all');
      setSelectedMemory(null);
      setRetrieveResults([]);
      setContextPack(null);
      await resetMesh();
      await loadState(null, 'all');
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleAddMemory = async (e) => {
    e.preventDefault();
    if (!inputText.trim()) return;
    setBusy(true);
    setError('');
    try {
      await postMemory({
        text: inputText.trim(),
        context: ctxOverride.trim() || undefined,
        source: srcOverride.trim() || undefined,
        date: dateOverride.trim() || undefined,
        use_llm: useLlm,
      });
      setInputText('');
      setSelectedDate(null);
      await loadState(null, selectedLayer);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleRetrieve = async (e) => {
    e.preventDefault();
    if (!retrieveQuery.trim()) return;
    setBusy(true);
    setError('');
    try {
      const [res, pack] = await Promise.all([
        retrieveMemories({
          query: retrieveQuery.trim(),
          context: retrieveContext,
          date: selectedDate || undefined,
        }),
        fetchContextPack({
          query: retrieveQuery.trim(),
          context: retrieveContext,
          date: selectedDate || undefined,
        }),
      ]);
      setRetrieveResults(res.results || []);
      setContextPack(pack);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleRunEval = useCallback(async () => {
    setBusy(true);
    setError('');
    try {
      const [report, info] = await Promise.all([fetchEvaluation(), fetchModelInfo()]);
      setEvalReport(report);
      setModelInfo(info);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-logo">MM</div>
          <div>
            <h1>MemoryMesh</h1>
            <span>Conflict-Aware Temporal AI Memory Graph</span>
          </div>
        </div>

        <div className="stats-row">
          <span className="stat-pill"><span className="dot green" /> Current: {summary.current || 0}</span>
          <span className="stat-pill"><span className="dot grey" /> Historical: {summary.historical || 0}</span>
          <span className="stat-pill"><span className="dot amber" /> Stale Risk: {summary.stale_risk || 0}</span>
          <span className="stat-pill"><span className="dot red" /> Rejected: {summary.rejected || 0}</span>
          <span className="stat-pill"><Database size={12} /> Edges: {summary.edges || 0}</span>
        </div>

        <div className="toolbar-actions">
          <button className="btn btn-primary" onClick={handleSeed} disabled={busy}>
            <Play size={14} /> Load Demo Scenarios
          </button>
          <button className="btn btn-danger" onClick={handleReset} disabled={busy}>
            <RotateCcw size={14} /> Reset
          </button>
        </div>
      </header>

      <div className="timeline-bar">
        <div className="timeline-label">
          <Clock size={15} color="#38bdf8" />
          <span>Time Travel: {selectedDate || 'Live (All Dates)'}</span>
        </div>

        <div className="timeline-slider-wrap">
          <button
            type="button"
            className={`date-chip ${selectedDate === null ? 'active' : ''}`}
            onClick={() => setSelectedDate(null)}
          >
            Live
          </button>
          {timelineDates.length > 0 && (
            <input
              type="range"
              className="timeline-slider"
              min={0}
              max={timelineDates.length - 1}
              value={sliderIndex}
              onChange={(e) => setSelectedDate(timelineDates[Number(e.target.value)])}
            />
          )}
          <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
            {timelineDates.map((d) => (
              <button
                key={d}
                type="button"
                className={`date-chip ${selectedDate === d ? 'active' : ''}`}
                onClick={() => setSelectedDate(d)}
              >
                {d}
              </button>
            ))}
          </div>
        </div>
      </div>

      <main className="main-grid">
        <section className="graph-pane">
          <div className="legend-overlay">
            <span className="legend-item"><span className="dot green" /> Current</span>
            <span className="legend-item"><span className="dot grey" /> Historical</span>
            <span className="legend-item"><span className="dot amber" /> Stale Risk</span>
            <span className="legend-item"><span className="dot red" /> Rejected</span>
            <span style={{ borderLeft: '1px solid #33476b', paddingLeft: 8, display: 'inline-flex', gap: 4 }}>
              {Object.entries(LAYER_LABELS).map(([lid, lbl]) => (
                <button
                  key={lid}
                  type="button"
                  className={`date-chip ${selectedLayer === lid ? 'active' : ''}`}
                  style={{ padding: '2px 7px', fontSize: 10 }}
                  onClick={() => setSelectedLayer(lid)}
                >
                  {lbl}
                </button>
              ))}
            </span>
          </div>

          {nodes.length === 0 && (
            <div className="empty-graph">
              <div className="empty-card">
                <h3 style={{ marginTop: 0 }}>No Memories Yet</h3>
                <p style={{ color: '#94a3b8', fontSize: 13 }}>
                  Click <strong>Load Demo Scenarios</strong> to explore Replace, Coexist, Reject, Modify, and
                  Dependency Cascade — or type a plain-English fact in the chat panel.
                </p>
                <button className="btn btn-primary" onClick={handleSeed} disabled={busy}>
                  <Play size={14} /> Load Demo Scenarios
                </button>
              </div>
            </div>
          )}

          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onNodeClick={(_, node) => setSelectedMemory(node.data)}
            fitView
            fitViewOptions={{ padding: 0.2 }}
          >
            <Background color="#1e293b" gap={20} />
            <Controls />
            <MiniMap
              nodeColor={(n) => {
                const d = n.data || {};
                if (d.status === 'rejected') return '#ef4444';
                if (d.status === 'historical') return '#64748b';
                if (d.stale_risk) return '#f59e0b';
                return '#10b981';
              }}
              style={{ background: '#0f172a', border: '1px solid #23314d' }}
            />
          </ReactFlow>

          {selectedMemory && (
            <div className="inspector-drawer">
              <div className="card-header" style={{ marginBottom: 8 }}>
                <strong>
                  <History size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                  {selectedMemory.id} · {selectedMemory.subject}.{selectedMemory.attribute}
                </strong>
                <button
                  className="btn"
                  style={{ padding: '4px 7px' }}
                  onClick={() => setSelectedMemory(null)}
                >
                  <X size={13} />
                </button>
              </div>

              <div className="meta-row" style={{ marginBottom: 10 }}>
                <span>Value: <strong style={{ color: '#f8fafc' }}>{selectedMemory.value}</strong></span>
                <span>Context: <strong>{selectedMemory.context}</strong></span>
                <span>Confidence: <strong>{Math.round((selectedMemory.confidence || 0) * 100)}%</strong></span>
                <span>Valid: {selectedMemory.valid_from} → {selectedMemory.valid_to || 'present'}</span>
              </div>

              {selectedMemory.depends_on?.length > 0 && (
                <div style={{ fontSize: 12, marginBottom: 10, color: '#fbbf24' }}>
                  Depends on: {selectedMemory.depends_on.join(', ')}
                </div>
              )}

              <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6, color: '#cbd5e1' }}>
                Provenance History
              </div>
              {(selectedMemory.provenance || []).map((p, idx) => (
                <div className="prov-item" key={idx}>
                  <div style={{ fontWeight: 600 }}>
                    {p.event} <span style={{ color: '#94a3b8' }}>({p.date} · {p.source})</span>
                  </div>
                  <div style={{ color: '#cbd5e1' }}>{p.note}</div>
                </div>
              ))}
            </div>
          )}
        </section>

        <aside className="sidebar">
          <div className="sidebar-tabs">
            <button
              className={`tab-btn ${activeTab === 'add' ? 'active' : ''}`}
              onClick={() => setActiveTab('add')}
            >
              Decisions ({decisions.length})
            </button>
            <button
              className={`tab-btn ${activeTab === 'retrieve' ? 'active' : ''}`}
              onClick={() => setActiveTab('retrieve')}
            >
              Retrieve
            </button>
            <button
              className={`tab-btn ${activeTab === 'benchmark' ? 'active' : ''}`}
              onClick={() => {
                setActiveTab('benchmark');
                if (!evalReport) handleRunEval();
              }}
            >
              Benchmark (30)
            </button>
          </div>

          <div className="sidebar-body">
            {error && <div className="error-banner">{error}</div>}

            {activeTab === 'add' ? (
              <>
                <form className="chat-form" onSubmit={handleAddMemory}>
                  <textarea
                    className="textarea"
                    rows={3}
                    placeholder="Add a memory in plain English (e.g., 'Server A migrated to Python 3.12 in production on 2026-09-01, reported by devops')"
                    value={inputText}
                    onChange={(e) => setInputText(e.target.value)}
                  />
                  <div className="mini-grid">
                    <input
                      className="input"
                      placeholder="Context override (optional)"
                      value={ctxOverride}
                      onChange={(e) => setCtxOverride(e.target.value)}
                    />
                    <input
                      className="input"
                      placeholder="Source override (optional)"
                      value={srcOverride}
                      onChange={(e) => setSrcOverride(e.target.value)}
                    />
                  </div>
                  <div className="mini-grid" style={{ alignItems: 'center' }}>
                    <input
                      className="input"
                      placeholder="Date YYYY-MM-DD (optional)"
                      value={dateOverride}
                      onChange={(e) => setDateOverride(e.target.value)}
                    />
                    <label style={{ fontSize: 11, color: '#cbd5e1', display: 'flex', gap: 6, alignItems: 'center' }}>
                      <input
                        type="checkbox"
                        checked={useLlm}
                        onChange={(e) => setUseLlm(e.target.checked)}
                      />
                      Optional Gemini Escalation (Off = Self-Trained ML)
                    </label>
                  </div>
                  <button className="btn btn-primary" type="submit" disabled={busy || !inputText.trim()}>
                    <Send size={14} /> Ingest Memory
                  </button>
                </form>

                <div className="quick-chips">
                  {QUICK_PROMPTS.map((q) => (
                    <button
                      key={q}
                      type="button"
                      className="chip"
                      onClick={() => setInputText(q)}
                    >
                      {q.slice(0, 42)}…
                    </button>
                  ))}
                </div>

                {decisions.map((dec) => (
                  <div className="decision-card" key={dec.id}>
                    <div className="card-header">
                      <span className={`action-badge badge-${dec.action}`}>{dec.action}</span>
                      <span style={{ fontSize: 11, color: '#94a3b8' }}>
                        {dec.memory_id} · {dec.decided_by} ({dec.extractor})
                      </span>
                    </div>
                    <div style={{ fontSize: 12, fontWeight: 600, color: '#f8fafc' }}>
                      {dec.input_text}
                    </div>
                    <div style={{ fontSize: 12, color: '#cbd5e1' }}>{dec.reason}</div>
                    <div className="meta-row">
                      <span>Confidence: <strong>{Math.round((dec.confidence || 0) * 100)}%</strong></span>
                      <span>Source: <strong>{dec.source}</strong></span>
                      {dec.stale_risk_ids?.length > 0 && (
                        <span className="stale-tag">
                          <AlertTriangle size={11} /> Stale risk: {dec.stale_risk_ids.join(', ')}
                        </span>
                      )}
                    </div>
                  </div>
                ))}
              </>
            ) : activeTab === 'retrieve' ? (
              <>
                <form className="chat-form" onSubmit={handleRetrieve}>
                  <input
                    className="input"
                    placeholder="Ask or query memories..."
                    value={retrieveQuery}
                    onChange={(e) => setRetrieveQuery(e.target.value)}
                  />
                  <div className="mini-grid">
                    <select
                      className="select"
                      value={retrieveContext}
                      onChange={(e) => setRetrieveContext(e.target.value)}
                    >
                      <option value="all">Context: Any</option>
                      <option value="production">production</option>
                      <option value="staging">staging</option>
                      <option value="global">global</option>
                    </select>
                    <button className="btn btn-primary" type="submit" disabled={busy}>
                      <Search size={14} /> Rank Retrieve
                    </button>
                  </div>
                  <div style={{ fontSize: 11, color: '#94a3b8' }}>
                    Active time filter: <strong>{selectedDate || 'Current (Live)'}</strong>
                  </div>
                </form>

                {contextPack && (
                  <div className="decision-card">
                    <div className="card-header">
                      <strong style={{ color: '#7dd3fc' }}>Agent Grounded Prompt Context</strong>
                      <span style={{ fontSize: 11, color: '#94a3b8' }}>
                        {contextPack.excluded_conflicts?.length || 0} stale/rejected excluded
                      </span>
                    </div>
                    <pre
                      style={{
                        margin: 0,
                        whiteSpace: 'pre-wrap',
                        fontSize: 11,
                        lineHeight: 1.45,
                        color: '#cbd5e1',
                        background: '#090f1d',
                        padding: 10,
                        borderRadius: 8,
                        border: '1px solid var(--border)',
                      }}
                    >
                      {contextPack.prompt_block}
                    </pre>
                  </div>
                )}

                {retrieveResults.map((hit, idx) => {
                  const m = hit.memory;
                  return (
                    <div className="decision-card" key={`${m.id}-${idx}`}>
                      <div className="card-header">
                        <strong>
                          #{idx + 1} · {m.subject}.{m.attribute} = {m.value}
                        </strong>
                        <span className="date-chip active">score {hit.score.toFixed(3)}</span>
                      </div>
                      <div className="meta-row">
                        <span>Context: <strong>{m.context}</strong></span>
                        <span>Conf: <strong>{Math.round(m.confidence * 100)}%</strong></span>
                        <span>From: {m.valid_from}</span>
                        {m.stale_risk && (
                          <span className="stale-tag">
                            <AlertTriangle size={11} /> Stale Risk
                          </span>
                        )}
                      </div>
                      <div className="meta-row">
                        <span>rel={hit.breakdown.relevance}</span>
                        <span>ctx={hit.breakdown.context_match}</span>
                        <span>rec={hit.breakdown.recency}</span>
                      </div>
                    </div>
                  );
                })}
              </>
            ) : (
              <>
                {modelInfo && (
                  <div className="decision-card">
                    <div className="card-header">
                      <strong style={{ color: '#c4b5fd' }}>PyTorch Multi-Layer Deep Neural Stack</strong>
                      <span className="action-badge badge-MODIFY">
                        {(modelInfo.total_neural_parameters || 0).toLocaleString()} params · {modelInfo.total_neural_layers || 0} layers
                      </span>
                    </div>
                    <div style={{ fontSize: 12, color: '#cbd5e1' }}>
                      {modelInfo.architecture}
                    </div>
                    {modelInfo.torch_nl_model && (
                      <div className="meta-row">
                        <span>MemoryNLNet ({modelInfo.torch_nl_model.num_layers} layers, {(modelInfo.torch_nl_model.trainable_parameters || 0).toLocaleString()} params):</span>
                        <span>Attr Acc: <strong>{Math.round((modelInfo.torch_nl_model.attribute_test_accuracy || 0) * 100)}%</strong></span>
                        <span>Ctx Acc: <strong>{Math.round((modelInfo.torch_nl_model.context_test_accuracy || 0) * 100)}%</strong></span>
                        <span>Intent Acc: <strong>{Math.round((modelInfo.torch_nl_model.intent_test_accuracy || 0) * 100)}%</strong></span>
                      </div>
                    )}
                    {modelInfo.torch_conflict_model && (
                      <div className="meta-row">
                        <span>MemoryConflictNet ({modelInfo.torch_conflict_model.num_layers} layers, {(modelInfo.torch_conflict_model.trainable_parameters || 0).toLocaleString()} params):</span>
                        <span>Test Acc: <strong>{Math.round((modelInfo.torch_conflict_model.test_accuracy || 0) * 100)}%</strong></span>
                        <span>Macro F1: <strong>{modelInfo.torch_conflict_model.test_macro_f1}</strong></span>
                      </div>
                    )}
                    {modelInfo.local_ml_model?.model_comparison && (
                      <table className="eval-table" style={{ marginTop: 6 }}>
                        <thead>
                          <tr>
                            <th>Model Benchmark</th>
                            <th>Train Acc</th>
                            <th>Test Acc</th>
                            <th>Macro F1</th>
                          </tr>
                        </thead>
                        <tbody>
                          {modelInfo.local_ml_model.model_comparison.map((row) => (
                            <tr key={row.model}>
                              <td>{row.model}</td>
                              <td>{(row.train_accuracy * 100).toFixed(1)}%</td>
                              <td style={{ color: '#34d399', fontWeight: 700 }}>{(row.test_accuracy * 100).toFixed(1)}%</td>
                              <td>{row.test_macro_f1}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>
                )}

                <div className="decision-card">
                  <div className="card-header">
                    <strong>
                      <BarChart3 size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                      30-Case Conflict Evaluation
                    </strong>
                    <button className="btn btn-primary" style={{ padding: '5px 10px', fontSize: 12 }} onClick={handleRunEval} disabled={busy}>
                      Re-run
                    </button>
                  </div>

                  {evalReport ? (
                    <>
                      <div style={{ marginTop: 6 }}>
                        <div className="meta-row" style={{ justifyContent: 'space-between', marginBottom: 4 }}>
                          <span>Naive Store & Retrieve Baseline</span>
                          <strong>{evalReport.naive_pass}/{evalReport.total_cases} ({evalReport.naive_accuracy}%)</strong>
                        </div>
                        <div className="bar-track">
                          <div className="bar-fill-naive" style={{ width: `${evalReport.naive_accuracy}%` }} />
                        </div>
                      </div>

                      <div style={{ marginTop: 6 }}>
                        <div className="meta-row" style={{ justifyContent: 'space-between', marginBottom: 4 }}>
                          <span style={{ color: '#34d399', fontWeight: 600 }}>MemoryMesh (Ours)</span>
                          <strong style={{ color: '#34d399' }}>{evalReport.mesh_pass}/{evalReport.total_cases} ({evalReport.mesh_accuracy}%)</strong>
                        </div>
                        <div className="bar-track">
                          <div className="bar-fill-mesh" style={{ width: `${evalReport.mesh_accuracy}%` }} />
                        </div>
                      </div>
                    </>
                  ) : (
                    <div style={{ fontSize: 12, color: '#94a3b8' }}>Loading benchmark results…</div>
                  )}
                </div>

                {evalReport && (
                  <div className="decision-card">
                    <table className="eval-table">
                      <thead>
                        <tr>
                          <th>Category</th>
                          <th>Naive</th>
                          <th>MemoryMesh</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(evalReport.categories || {}).map(([cat, st]) => (
                          <tr key={cat}>
                            <td>{cat}</td>
                            <td style={{ color: '#fbbf24' }}>{st.naive_pass}/{st.total}</td>
                            <td style={{ color: '#34d399', fontWeight: 700 }}>{st.mesh_pass}/{st.total}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {evalReport?.details?.map((item) => (
                  <div className="decision-card" key={item.id}>
                    <div className="card-header">
                      <strong>{item.id} · {item.description}</strong>
                      <span className={`action-badge ${item.mesh_pass ? 'badge-ADD' : 'badge-REJECT'}`}>
                        {item.mesh_pass ? 'PASS' : 'FAIL'}
                      </span>
                    </div>
                    <div className="meta-row">
                      <span>Expected: <strong style={{ color: '#f8fafc' }}>{item.expected}</strong></span>
                      <span>Naive: <strong style={{ color: item.naive_pass ? '#34d399' : '#fca5a5' }}>{item.naive_val}</strong></span>
                      <span>Mesh: <strong style={{ color: '#34d399' }}>{item.mesh_val}</strong></span>
                    </div>
                  </div>
                ))}
              </>
            )}
          </div>
        </aside>
      </main>
    </div>
  );
}
