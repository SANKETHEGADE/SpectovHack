import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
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
  Check,
  Clock,
  Copy,
  Cpu,
  Database,
  History,
  Layers,
  Pause,
  Play,
  RotateCcw,
  Search,
  Send,
  X,
} from 'lucide-react';
import LayerHeaderNode from './components/LayerHeaderNode';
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

const nodeTypes = { memoryNode: MemoryNode, layerHeader: LayerHeaderNode };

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

const REPLAY_CHECKPOINTS = ['2026-01-15', '2026-04-01', '2026-06-15', '2026-09-01'];

function matchesStatusFilter(mem, statusFilter) {
  if (statusFilter === 'all') return true;
  if (statusFilter === 'stale_risk') return mem.status === 'current' && Boolean(mem.stale_risk);
  if (statusFilter === 'current') return mem.status === 'current' && !mem.stale_risk;
  return mem.status === statusFilter;
}

function layoutGraph(apiGraph, { statusFilter = 'all', searchText = '', selectedNodeId = null } = {}) {
  const q = searchText.trim().toLowerCase();
  const rawNodes = (apiGraph?.nodes || []).filter((n) => {
    if (!matchesStatusFilter(n, statusFilter)) return false;
    if (!q) return true;
    return `${n.id} ${n.subject} ${n.attribute} ${n.value} ${n.context} ${n.source || ''} ${n.layer || ''}`
      .toLowerCase()
      .includes(q);
  });

  const visibleIds = new Set(rawNodes.map((n) => n.id));
  const rawEdges = (apiGraph?.edges || []).filter((e) => visibleIds.has(e.source) && visibleIds.has(e.target));

  // Track 1-hop lineage neighborhood so focusing a node dims unrelated nodes
  const connectedIds = new Set();
  if (selectedNodeId && visibleIds.has(selectedNodeId)) {
    connectedIds.add(selectedNodeId);
    for (const e of rawEdges) {
      if (e.source === selectedNodeId || e.target === selectedNodeId) {
        connectedIds.add(e.source);
        connectedIds.add(e.target);
      }
    }
  }
  const hasFocus = Boolean(selectedNodeId && connectedIds.size > 0);

  // Arrange 16 architectural layers into a legible 4-column x 4-row matrix
  const activeLayers = LAYER_ORDER.filter((lid) => rawNodes.some((n) => (n.layer || 'L10_service') === lid));
  const flowNodes = [];
  const colCursors = [24, 24, 24, 24];
  const colWidth = 600;

  activeLayers.forEach((layerId, idx) => {
    const colIdx = activeLayers.length <= 4 ? 0 : Math.floor(idx / 4);
    const baseX = 24 + colIdx * colWidth;
    const layerNodes = rawNodes.filter((n) => (n.layer || 'L10_service') === layerId);

    // Non-interactive layer header banner
    flowNodes.push({
      id: `hdr-${layerId}`,
      type: 'layerHeader',
      position: { x: baseX, y: colCursors[colIdx] },
      data: {
        layerId,
        label: LAYER_LABELS[layerId] || layerId,
        count: layerNodes.length,
      },
      draggable: false,
      selectable: false,
    });
    colCursors[colIdx] += 40;

    const subjectOrder = [];
    const bySubject = new Map();
    for (const m of layerNodes) {
      if (!bySubject.has(m.subject)) {
        bySubject.set(m.subject, []);
        subjectOrder.push(m.subject);
      }
      bySubject.get(m.subject).push(m);
    }

    subjectOrder.forEach((subject) => {
      const items = bySubject
        .get(subject)
        .slice()
        .sort((a, b) => (a.valid_from + a.id).localeCompare(b.valid_from + b.id));

      items.forEach((mem, itemIdx) => {
        const subCol = itemIdx % 2;
        const subRow = Math.floor(itemIdx / 2);
        flowNodes.push({
          id: mem.id,
          type: 'memoryNode',
          position: {
            x: baseX + subCol * 272,
            y: colCursors[colIdx] + subRow * 128,
          },
          data: {
            ...mem,
            _selected: mem.id === selectedNodeId,
            _dimmed: hasFocus && !connectedIds.has(mem.id),
          },
        });
      });
      const rowsUsed = Math.max(1, Math.ceil(items.length / 2));
      colCursors[colIdx] += rowsUsed * 128;
    });

    colCursors[colIdx] += 26;
  });

  const flowEdges = rawEdges.map((e) => {
    const baseStyle = EDGE_STYLE_MAP[e.type] || { stroke: '#64748b', strokeWidth: 1.5 };
    const isConnected = !hasFocus || e.source === selectedNodeId || e.target === selectedNodeId;
    return {
      id: e.id,
      source: e.source,
      target: e.target,
      type: 'smoothstep',
      label: e.type,
      animated: (e.type === 'DEPENDS_ON' || (hasFocus && isConnected)) && isConnected,
      style: {
        ...baseStyle,
        opacity: isConnected ? 1 : 0.14,
        strokeWidth: hasFocus && isConnected ? 2.6 : baseStyle.strokeWidth,
      },
      labelStyle: {
        fill: '#e2e8f0',
        fontSize: 9.5,
        fontWeight: 700,
        fontFamily: "'JetBrains Mono', monospace",
        opacity: isConnected ? 1 : 0.2,
      },
      labelBgStyle: { fill: '#080e1d', fillOpacity: isConnected ? 0.92 : 0.25 },
      labelBgPadding: [6, 3],
      labelBgBorderRadius: 4,
      markerEnd: {
        type: MarkerType.ArrowClosed,
        color: baseStyle.stroke,
      },
    };
  });

  return { flowNodes, flowEdges };
}

export default function App() {
  const [rawGraph, setRawGraph] = useState({ nodes: [], edges: [], summary: {} });
  const [nodes, setNodes, onNodesChange] = useNodesState([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState([]);
  const [decisions, setDecisions] = useState([]);

  const [selectedDate, setSelectedDate] = useState(null);
  const [selectedLayer, setSelectedLayer] = useState('all');
  const [statusFilter, setStatusFilter] = useState('all');
  const [graphSearch, setGraphSearch] = useState('');
  const [selectedMemory, setSelectedMemory] = useState(null);
  const [replaying, setReplaying] = useState(false);
  const replayTimerRef = useRef(null);

  const [activeTab, setActiveTab] = useState('add');
  const [decisionFilter, setDecisionFilter] = useState('ALL');
  const [inputText, setInputText] = useState('');
  const [ctxOverride, setCtxOverride] = useState('');
  const [srcOverride, setSrcOverride] = useState('');
  const [dateOverride, setDateOverride] = useState('');
  const [useLlm, setUseLlm] = useState(false);

  const [retrieveQuery, setRetrieveQuery] = useState('Server A python version');
  const [retrieveContext, setRetrieveContext] = useState('production');
  const [retrieveResults, setRetrieveResults] = useState([]);
  const [contextPack, setContextPack] = useState(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const [evalReport, setEvalReport] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const summary = rawGraph.summary || {};

  const healthyCount = Math.max(0, (summary.current || 0) - (summary.stale_risk || 0));
  const staleCount = summary.stale_risk || 0;
  const histCount = summary.historical || 0;
  const rejCount = summary.rejected || 0;
  const healthTotal = Math.max(1, healthyCount + staleCount + histCount + rejCount);

  const loadState = useCallback(async (asOfDate, layerFilter) => {
    try {
      setError('');
      const [g, d] = await Promise.all([fetchGraph(asOfDate, layerFilter), fetchDecisions()]);
      setRawGraph(g);
      setDecisions(d.decisions || []);
      setSelectedMemory((prev) => {
        if (!prev) return null;
        return (g.nodes || []).find((n) => n.id === prev.id) || null;
      });
    } catch (err) {
      setError(err.message || 'Failed to connect to MemoryMesh backend');
    }
  }, []);

  useEffect(() => {
    loadState(selectedDate, selectedLayer);
  }, [loadState, selectedDate, selectedLayer]);

  useEffect(() => {
    fetchModelInfo()
      .then((info) => setModelInfo(info))
      .catch(() => {});
  }, []);

  useEffect(() => {
    const { flowNodes, flowEdges } = layoutGraph(rawGraph, {
      statusFilter,
      searchText: graphSearch,
      selectedNodeId: selectedMemory?.id || null,
    });
    setNodes(flowNodes);
    setEdges(flowEdges);
  }, [rawGraph, statusFilter, graphSearch, selectedMemory, setNodes, setEdges]);

  useEffect(() => {
    return () => {
      if (replayTimerRef.current) clearInterval(replayTimerRef.current);
    };
  }, []);

  const timelineDates = useMemo(() => summary.timeline_dates || [], [summary]);
  const sliderIndex = selectedDate
    ? Math.max(0, timelineDates.indexOf(selectedDate))
    : Math.max(0, timelineDates.length - 1);

  const filteredDecisions = useMemo(() => {
    if (decisionFilter === 'ALL') return decisions;
    return decisions.filter((d) => d.action === decisionFilter);
  }, [decisions, decisionFilter]);

  const stopReplay = useCallback(() => {
    if (replayTimerRef.current) {
      clearInterval(replayTimerRef.current);
      replayTimerRef.current = null;
    }
    setReplaying(false);
  }, []);

  const toggleReplay = () => {
    if (replaying) {
      stopReplay();
      return;
    }
    const checkpoints = REPLAY_CHECKPOINTS.filter((d) => timelineDates.includes(d));
    const steps = checkpoints.length > 0 ? [...checkpoints, null] : [...timelineDates.slice(0, 5), null];
    if (steps.length <= 1) return;

    let idx = 0;
    setReplaying(true);
    setSelectedDate(steps[0]);
    replayTimerRef.current = setInterval(() => {
      idx += 1;
      if (idx >= steps.length) {
        stopReplay();
        return;
      }
      setSelectedDate(steps[idx]);
    }, 1300);
  };

  const handleSeed = async () => {
    stopReplay();
    setBusy(true);
    setError('');
    try {
      setSelectedDate(null);
      setSelectedLayer('all');
      setStatusFilter('all');
      await seedDemo();
      await loadState(null, 'all');
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    stopReplay();
    setBusy(true);
    setError('');
    try {
      setSelectedDate(null);
      setSelectedLayer('all');
      setStatusFilter('all');
      setGraphSearch('');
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
    setCopiedPrompt(false);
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

  const handleCopyPrompt = async () => {
    if (!contextPack?.prompt_block) return;
    try {
      await navigator.clipboard.writeText(contextPack.prompt_block);
      setCopiedPrompt(true);
      setTimeout(() => setCopiedPrompt(false), 1800);
    } catch {
      setCopiedPrompt(false);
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

  const focusNodeById = (nodeId) => {
    const target = (rawGraph.nodes || []).find((n) => n.id === nodeId);
    if (target) setSelectedMemory(target);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-logo">MM</div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <h1>MemoryMesh</h1>
              <span className="brand-badge">
                {modelInfo?.total_neural_parameters
                  ? `${(modelInfo.total_neural_parameters / 1e6).toFixed(2)}M PyTorch · ${modelInfo.total_neural_layers}L Stack`
                  : '7.53M PyTorch · 16 Layers'}
              </span>
            </div>
            <span>Conflict-Aware 16-Layer Temporal AI Memory Graph</span>
          </div>
        </div>

        <div className="stats-cluster">
          <div className="stats-row">
            <span className="stat-pill"><span className="dot green" /> Current: <strong className="mono">{summary.current || 0}</strong></span>
            <span className="stat-pill"><span className="dot grey" /> Historical: <strong className="mono">{histCount}</strong></span>
            <span className="stat-pill"><span className="dot amber" /> Stale Risk: <strong className="mono">{staleCount}</strong></span>
            <span className="stat-pill"><span className="dot red" /> Rejected: <strong className="mono">{rejCount}</strong></span>
            <span className="stat-pill"><Database size={12} /> Edges: <strong className="mono">{summary.edges || 0}</strong></span>
          </div>
          <div className="health-strip" title={`Healthy ${healthyCount} · Stale Risk ${staleCount} · Historical ${histCount} · Rejected ${rejCount}`}>
            <div className="health-seg-green" style={{ width: `${(healthyCount / healthTotal) * 100}%` }} />
            <div className="health-seg-amber" style={{ width: `${(staleCount / healthTotal) * 100}%` }} />
            <div className="health-seg-grey" style={{ width: `${(histCount / healthTotal) * 100}%` }} />
            <div className="health-seg-red" style={{ width: `${(rejCount / healthTotal) * 100}%` }} />
          </div>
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
          <Clock size={14} color="#38bdf8" />
          <span>Time Travel</span>
          <span className="timeline-date-readout">{selectedDate || 'LIVE · ALL DATES'}</span>
        </div>

        <div className="timeline-slider-wrap">
          <button
            type="button"
            className={`date-chip ${replaying ? 'active' : ''}`}
            onClick={toggleReplay}
            disabled={timelineDates.length < 2}
          >
            {replaying ? <><Pause size={11} style={{ verticalAlign: 'middle' }} /> Stop</> : <><Play size={11} style={{ verticalAlign: 'middle' }} /> Replay</>}
          </button>
          <button
            type="button"
            className={`date-chip ${selectedDate === null ? 'active' : ''}`}
            onClick={() => {
              stopReplay();
              setSelectedDate(null);
            }}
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
              onChange={(e) => {
                stopReplay();
                setSelectedDate(timelineDates[Number(e.target.value)]);
              }}
            />
          )}
          <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
            {timelineDates.filter((d, i, arr) => arr.length <= 8 || REPLAY_CHECKPOINTS.includes(d) || i === arr.length - 1).map((d) => (
              <button
                key={d}
                type="button"
                className={`date-chip mono ${selectedDate === d ? 'active' : ''}`}
                onClick={() => {
                  stopReplay();
                  setSelectedDate(d);
                }}
              >
                {d}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="filter-bar">
        <div className="filter-group">
          <Layers size={13} color="#7dd3fc" />
          <select
            className="select"
            style={{ width: 'auto', padding: '4px 10px', fontSize: 12 }}
            value={selectedLayer}
            onChange={(e) => setSelectedLayer(e.target.value)}
          >
            {Object.entries(LAYER_LABELS).map(([lid, lbl]) => (
              <option key={lid} value={lid}>
                {lbl}
              </option>
            ))}
          </select>

          {['all', 'current', 'stale_risk', 'historical', 'rejected'].map((st) => (
            <button
              key={st}
              type="button"
              className={`date-chip ${statusFilter === st ? 'active' : ''}`}
              style={{ padding: '3px 9px', fontSize: 11 }}
              onClick={() => setStatusFilter(st)}
            >
              {st === 'all' ? 'All Status' : st.replace('_', ' ')}
            </button>
          ))}
        </div>

        <div className="filter-group">
          <input
            className="input"
            style={{ width: 220, padding: '4px 9px', fontSize: 12 }}
            placeholder="Filter nodes by subject/value/layer..."
            value={graphSearch}
            onChange={(e) => setGraphSearch(e.target.value)}
          />
          {selectedMemory && (
            <button
              type="button"
              className="date-chip active mono"
              onClick={() => setSelectedMemory(null)}
            >
              Clear focus ({selectedMemory.id})
            </button>
          )}
        </div>
      </div>

      <main className="main-grid">
        <section className="graph-pane">
          <div className="legend-overlay">
            <span className="legend-item"><span className="dot green" /> Current</span>
            <span className="legend-item"><span className="dot amber" /> Stale Risk</span>
            <span className="legend-item"><span className="dot grey" /> Historical</span>
            <span className="legend-item"><span className="dot red" /> Rejected</span>
            <span style={{ opacity: 0.25 }}>|</span>
            <span className="legend-item"><span className="edge-swatch" style={{ background: '#38bdf8' }} /> Replace</span>
            <span className="legend-item"><span className="edge-swatch" style={{ background: '#a78bfa' }} /> Modify</span>
            <span className="legend-item"><span className="edge-swatch" style={{ borderTop: '2px dashed #14b8a6', height: 0 }} /> Coexist</span>
            <span className="legend-item"><span className="edge-swatch" style={{ borderTop: '2px dotted #ef4444', height: 0 }} /> Reject</span>
            <span className="legend-item"><span className="edge-swatch" style={{ borderTop: '2px dashed #f59e0b', height: 0 }} /> Depends</span>
          </div>

          {nodes.length === 0 && (
            <div className="empty-graph">
              <div className="empty-card">
                <h3 style={{ marginTop: 0 }}>No Matching Memories</h3>
                <p style={{ color: '#94a3b8', fontSize: 13 }}>
                  Click <strong>Load Demo Scenarios</strong> to explore 45 scenarios across 16 architectural layers —
                  or clear your active filters / type a plain-English fact in the sidebar.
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
            onNodeClick={(_, node) => {
              if (node.type === 'memoryNode') setSelectedMemory(node.data);
            }}
            onPaneClick={() => setSelectedMemory(null)}
            fitView
            fitViewOptions={{ padding: 0.14 }}
          >
            <Background color="#1e293b" gap={22} size={1.2} />
            <Controls />
            <MiniMap
              nodeColor={(n) => {
                if (n.type === 'layerHeader') return '#1e293b';
                const d = n.data || {};
                if (d.status === 'rejected') return '#ef4444';
                if (d.status === 'historical') return '#64748b';
                if (d.stale_risk) return '#f59e0b';
                return '#10b981';
              }}
              maskColor="rgba(5, 8, 22, 0.72)"
              style={{ background: '#0b1222', border: '1px solid rgba(148,163,184,0.18)', borderRadius: 10 }}
            />
          </ReactFlow>

          {selectedMemory && (
            <div className="inspector-drawer">
              <div className="card-header" style={{ marginBottom: 8 }}>
                <strong style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <History size={14} color="#38bdf8" />
                  <span className="mono">{selectedMemory.id}</span>
                  <span>· {selectedMemory.subject}.{selectedMemory.attribute}</span>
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
                <span>Layer: <strong>{LAYER_LABELS[selectedMemory.layer] || selectedMemory.layer}</strong></span>
                <span>Context: <strong>{selectedMemory.context}</strong></span>
                <span>Confidence: <strong className="mono">{Math.round((selectedMemory.confidence || 0) * 100)}%</strong></span>
                <span>Valid: <span className="mono">{selectedMemory.valid_from} → {selectedMemory.valid_to || 'present'}</span></span>
              </div>

              {selectedMemory.depends_on?.length > 0 && (
                <div style={{ fontSize: 12, marginBottom: 10, color: '#fbbf24', display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                  <span>Depends on:</span>
                  {selectedMemory.depends_on.map((depId) => (
                    <button
                      key={depId}
                      type="button"
                      className="date-chip mono"
                      style={{ padding: '2px 7px', fontSize: 10 }}
                      onClick={() => focusNodeById(depId)}
                    >
                      {depId}
                    </button>
                  ))}
                </div>
              )}

              <div style={{ fontSize: 11, fontWeight: 700, marginBottom: 6, color: '#94a3b8', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                Provenance Audit Trail ({(selectedMemory.provenance || []).length})
              </div>
              {(selectedMemory.provenance || []).map((p, idx) => (
                <div className="prov-item" key={idx}>
                  <div style={{ fontWeight: 600 }}>
                    {p.event} <span className="mono" style={{ color: '#94a3b8', fontSize: 10 }}>({p.date} · {p.source})</span>
                  </div>
                  <div style={{ color: '#cbd5e1', marginTop: 2 }}>{p.note}</div>
                </div>
              ))}
            </div>
          )}
        </section>

        <aside className="sidebar">
          <div className="sidebar-tabs-wrap">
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
                Benchmark (50)
              </button>
            </div>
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
                      Optional Gemini Escalation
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

                <div className="filter-group">
                  {['ALL', 'REPLACE', 'MODIFY', 'COEXIST', 'REJECT', 'REINFORCE', 'ADD'].map((act) => (
                    <button
                      key={act}
                      type="button"
                      className={`date-chip ${decisionFilter === act ? 'active' : ''}`}
                      style={{ padding: '2px 7px', fontSize: 10 }}
                      onClick={() => setDecisionFilter(act)}
                    >
                      {act}
                    </button>
                  ))}
                </div>

                {filteredDecisions.map((dec) => (
                  <div className="decision-card" key={dec.id}>
                    <div className="card-header">
                      <span className={`action-badge badge-${dec.action}`}>{dec.action}</span>
                      <span className="mono" style={{ fontSize: 10.5, color: '#94a3b8', display: 'inline-flex', gap: 6, alignItems: 'center' }}>
                        {(dec.decided_by === 'pytorch_net' || dec.extractor === 'pytorch_nl_net') && (
                          <span className="decider-pill">
                            <Cpu size={10} style={{ verticalAlign: 'middle', marginRight: 3 }} />
                            PyTorch
                          </span>
                        )}
                        {dec.memory_id} · {dec.decided_by}
                      </span>
                    </div>
                    <div style={{ fontSize: 12, fontWeight: 600, color: '#f8fafc' }}>
                      {dec.input_text}
                    </div>
                    <div style={{ fontSize: 12, color: '#cbd5e1' }}>{dec.reason}</div>
                    <div className="meta-row">
                      <span>Confidence: <strong className="mono">{Math.round((dec.confidence || 0) * 100)}%</strong></span>
                      <span>Source: <strong>{dec.source}</strong></span>
                      <span>Parser: <strong className="mono">{dec.extractor}</strong></span>
                      {dec.stale_risk_ids?.length > 0 && (
                        <span className="stale-tag">
                          <AlertTriangle size={11} /> Stale risk: {dec.stale_risk_ids.length} downstream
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
                      <option value="work">work</option>
                      <option value="eu_prod">eu_prod</option>
                      <option value="global">global</option>
                    </select>
                    <button className="btn btn-primary" type="submit" disabled={busy}>
                      <Search size={14} /> Rank Retrieve
                    </button>
                  </div>
                  <div style={{ fontSize: 11, color: '#94a3b8' }}>
                    Active time filter: <strong className="mono">{selectedDate || 'Current (Live)'}</strong>
                  </div>
                </form>

                {contextPack && (
                  <div className="decision-card">
                    <div className="card-header">
                      <strong style={{ color: '#7dd3fc' }}>Agent Grounded Prompt Context</strong>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <span style={{ fontSize: 10.5, color: '#94a3b8' }}>
                          {contextPack.excluded_conflicts?.length || 0} excluded
                        </span>
                        <button
                          type="button"
                          className="date-chip"
                          style={{ padding: '2px 8px', fontSize: 10.5, display: 'inline-flex', alignItems: 'center', gap: 4 }}
                          onClick={handleCopyPrompt}
                        >
                          {copiedPrompt ? <><Check size={11} color="#34d399" /> Copied</> : <><Copy size={11} /> Copy Prompt</>}
                        </button>
                      </div>
                    </div>
                    <pre
                      className="mono"
                      style={{
                        margin: 0,
                        whiteSpace: 'pre-wrap',
                        fontSize: 10.5,
                        lineHeight: 1.5,
                        color: '#cbd5e1',
                        background: '#050914',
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
                    <div
                      className="decision-card"
                      key={`${m.id}-${idx}`}
                      style={{ cursor: 'pointer' }}
                      onClick={() => focusNodeById(m.id)}
                    >
                      <div className="card-header">
                        <strong>
                          #{idx + 1} · {m.subject}.{m.attribute} = {m.value}
                        </strong>
                        <span className="date-chip active mono">score {hit.score.toFixed(3)}</span>
                      </div>
                      <div className="meta-row">
                        <span>Context: <strong>{m.context}</strong></span>
                        <span>Conf: <strong className="mono">{Math.round(m.confidence * 100)}%</strong></span>
                        <span>From: <span className="mono">{m.valid_from}</span></span>
                        {m.stale_risk && (
                          <span className="stale-tag">
                            <AlertTriangle size={11} /> Stale Risk
                          </span>
                        )}
                      </div>
                      <div className="meta-row mono" style={{ fontSize: 10.5 }}>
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
                      <span className="action-badge badge-MODIFY mono">
                        {(modelInfo.total_neural_parameters || 0).toLocaleString()} params · {modelInfo.total_neural_layers || 0}L
                      </span>
                    </div>
                    <div style={{ fontSize: 12, color: '#cbd5e1' }}>
                      {modelInfo.architecture}
                    </div>
                    {modelInfo.torch_nl_model && (
                      <div className="meta-row">
                        <span>MemoryNLNet ({modelInfo.torch_nl_model.num_layers} layers, {(modelInfo.torch_nl_model.trainable_parameters || 0).toLocaleString()} params):</span>
                        <span>Attr: <strong className="mono">{Math.round((modelInfo.torch_nl_model.attribute_test_accuracy || 0) * 100)}%</strong></span>
                        <span>Ctx: <strong className="mono">{Math.round((modelInfo.torch_nl_model.context_test_accuracy || 0) * 100)}%</strong></span>
                        <span>Intent: <strong className="mono">{Math.round((modelInfo.torch_nl_model.intent_test_accuracy || 0) * 100)}%</strong></span>
                      </div>
                    )}
                    {modelInfo.torch_conflict_model && (
                      <div className="meta-row">
                        <span>MemoryConflictNet ({modelInfo.torch_conflict_model.num_layers} layers, {(modelInfo.torch_conflict_model.trainable_parameters || 0).toLocaleString()} params):</span>
                        <span>Test Acc: <strong className="mono">{Math.round((modelInfo.torch_conflict_model.test_accuracy || 0) * 100)}%</strong></span>
                        <span>Macro F1: <strong className="mono">{modelInfo.torch_conflict_model.test_macro_f1}</strong></span>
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
                              <td className="mono">{(row.train_accuracy * 100).toFixed(1)}%</td>
                              <td className="mono" style={{ color: '#34d399', fontWeight: 700 }}>{(row.test_accuracy * 100).toFixed(1)}%</td>
                              <td className="mono">{row.test_macro_f1}</td>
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
                      50-Case Conflicting-Fact Evaluation
                    </strong>
                    <button className="btn btn-primary" style={{ padding: '5px 10px', fontSize: 12 }} onClick={handleRunEval} disabled={busy}>
                      Re-run
                    </button>
                  </div>

                  {evalReport ? (
                    <>
                      <div style={{ marginTop: 6 }}>
                        <div className="meta-row" style={{ justifyContent: 'space-between', marginBottom: 4 }}>
                          <span>Naive Keyword Baseline</span>
                          <strong className="mono">{evalReport.naive_pass}/{evalReport.total_cases} ({evalReport.naive_accuracy}%)</strong>
                        </div>
                        <div className="bar-track">
                          <div className="bar-fill-naive" style={{ width: `${evalReport.naive_accuracy}%` }} />
                        </div>
                      </div>

                      <div style={{ marginTop: 6 }}>
                        <div className="meta-row" style={{ justifyContent: 'space-between', marginBottom: 4 }}>
                          <span style={{ color: '#7dd3fc' }}>TF-IDF Cosine RAG Baseline</span>
                          <strong className="mono" style={{ color: '#7dd3fc' }}>{evalReport.tfidf_rag_pass}/{evalReport.total_cases} ({evalReport.tfidf_rag_accuracy}%)</strong>
                        </div>
                        <div className="bar-track">
                          <div className="bar-fill-tfidf" style={{ width: `${evalReport.tfidf_rag_accuracy}%` }} />
                        </div>
                      </div>

                      <div style={{ marginTop: 6 }}>
                        <div className="meta-row" style={{ justifyContent: 'space-between', marginBottom: 4 }}>
                          <span style={{ color: '#34d399', fontWeight: 600 }}>MemoryMesh (Ours)</span>
                          <strong className="mono" style={{ color: '#34d399' }}>{evalReport.mesh_pass}/{evalReport.total_cases} ({evalReport.mesh_accuracy}%)</strong>
                        </div>
                        <div className="bar-track">
                          <div className="bar-fill-mesh" style={{ width: `${evalReport.mesh_accuracy}%` }} />
                        </div>
                      </div>

                      {evalReport.ood_ml_evaluation && (
                        <div className="meta-row" style={{ marginTop: 8 }}>
                          <span>Unseen OOD PyTorch Conflict Set: <strong className="mono">{evalReport.ood_ml_evaluation.correct}/{evalReport.ood_ml_evaluation.total_pairs} ({evalReport.ood_ml_evaluation.accuracy}%, F1={evalReport.ood_ml_evaluation.macro_f1})</strong></span>
                        </div>
                      )}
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
                          <th>TF-IDF</th>
                          <th>Mesh</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(evalReport.categories || {}).map(([cat, st]) => (
                          <tr key={cat}>
                            <td>{cat}</td>
                            <td className="mono" style={{ color: '#fbbf24' }}>{st.naive_pass}/{st.total}</td>
                            <td className="mono" style={{ color: '#7dd3fc' }}>{st.tfidf_pass}/{st.total}</td>
                            <td className="mono" style={{ color: '#34d399', fontWeight: 700 }}>{st.mesh_pass}/{st.total}</td>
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
                      <span>TF-IDF: <strong style={{ color: item.tfidf_pass ? '#34d399' : '#fca5a5' }}>{item.tfidf_val}</strong></span>
                      <span>Mesh: <strong style={{ color: item.mesh_pass ? '#34d399' : '#fca5a5' }}>{item.mesh_val}</strong></span>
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
