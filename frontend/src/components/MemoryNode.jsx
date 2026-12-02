import React from 'react';
import { Handle, Position } from '@xyflow/react';

const LAYER_SHORT = {
  L1_infra: 'L1 Infra',
  L2_data: 'L2 Data',
  L3_service: 'L3 Service',
  L4_policy: 'L4 Policy',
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
