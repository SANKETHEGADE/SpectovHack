import React from 'react';
import { Handle, Position } from '@xyflow/react';

const LAYER_SHORT = {
  L1_cloud: 'L1 Cloud',
  L2_network: 'L2 Network',
  L3_compute: 'L3 Compute',
  L4_runtime: 'L4 Runtime',
  L5_storage: 'L5 Storage',
  L6_cache: 'L6 Cache',
  L7_messaging: 'L7 Messaging',
  L8_security: 'L8 Security',
  L9_gateway: 'L9 Gateway',
  L10_service: 'L10 Services',
  L11_embedding: 'L11 Embeddings',
  L12_agent: 'L12 AI Agents',
  L13_rag: 'L13 RAG',
  L14_telemetry: 'L14 Telemetry',
  L15_org: 'L15 Org',
  L16_policy: 'L16 Policy',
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

  return (
    <div className={`mem-node status-${visualState}`}>
      <Handle type="target" position={Position.Left} style={{ background: '#475569' }} />
      <div className="mem-node-top">
        <span className="mem-node-id">
          {data.id}{data.layer ? ` · ${LAYER_SHORT[data.layer] || data.layer}` : ''}
        </span>
        <span className={`mem-status-pill pill-${visualState}`}>
          {labelMap[visualState] || data.status}
        </span>
      </div>
      <div className="mem-subject">{data.subject}</div>
      <div className="mem-kv">
        <strong>{data.attribute}:</strong> {data.value}
      </div>
      <div className="mem-footer">
        <span>ctx: {data.context}</span>
        <span>conf: {Math.round((data.confidence || 0) * 100)}%</span>
        <span>{data.valid_from}</span>
      </div>
      <Handle type="source" position={Position.Right} style={{ background: '#475569' }} />
    </div>
  );
}
