import React from 'react';
import { Handle, Position } from '@xyflow/react';
import { AlertTriangle, CheckCircle2, History, ShieldX } from 'lucide-react';

const LAYER_SHORT = {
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

const CONF_BAR_COLOR = {
  current: '#10b981',
  stale_risk: '#f59e0b',
  historical: '#64748b',
  rejected: '#f43f5e',
};

export default function MemoryNode({ data }) {
  const visualState =
    data.status === 'current' && data.stale_risk
      ? 'stale_risk'
      : data.status;

  const labelMap = {
    current: 'Current',
    stale_risk: 'Stale Risk',
    historical: 'Historical',
    rejected: 'Rejected',
  };

  const iconMap = {
    current: <CheckCircle2 size={10} />,
    stale_risk: <AlertTriangle size={10} />,
    historical: <History size={10} />,
    rejected: <ShieldX size={10} />,
  };

  const confPct = Math.round((data.confidence || 0) * 100);
  const classes = [
    'mem-node',
    `status-${visualState}`,
    data._dimmed ? 'is-dimmed' : '',
    data._selected ? 'is-selected' : '',
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <div className={classes}>
      <Handle type="target" position={Position.Left} style={{ background: '#475569', width: 7, height: 7 }} />
      <div className="mem-node-top">
        <span className="mem-node-id">
          {data.id}{data.layer ? ` · ${LAYER_SHORT[data.layer] || data.layer}` : ''}
        </span>
        <span className={`mem-status-pill pill-${visualState}`}>
          {iconMap[visualState]}
          {labelMap[visualState] || data.status}
        </span>
      </div>
      <div className="mem-subject">{data.subject}</div>
      <div className="mem-kv">
        <strong>{data.attribute}:</strong> {data.value}
      </div>
      <div className="mem-conf-track" title={`Confidence ${confPct}%`}>
        <div
          className="mem-conf-fill"
          style={{
            width: `${confPct}%`,
            background: CONF_BAR_COLOR[visualState] || '#38bdf8',
          }}
        />
      </div>
      <div className="mem-footer">
        <span>{data.context}</span>
        <span>{data.source} · {confPct}%</span>
        <span>{data.valid_from}</span>
      </div>
      <Handle type="source" position={Position.Right} style={{ background: '#475569', width: 7, height: 7 }} />
    </div>
  );
}
