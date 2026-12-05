import React from 'react';

const LAYER_ACCENTS = {
  L1_cloud: '#38bdf8',
  L2_network: '#0ea5e9',
  L3_compute: '#22d3ee',
  L4_runtime: '#2dd4bf',
  L5_storage: '#818cf8',
  L6_cache: '#6366f1',
  L7_messaging: '#a78bfa',
  L8_security: '#f43f5e',
  L9_gateway: '#10b981',
  L10_service: '#34d399',
  L11_embedding: '#c084fc',
  L12_agent: '#e879f9',
  L13_rag: '#7dd3fc',
  L14_telemetry: '#14b8a6',
  L15_org: '#fbbf24',
  L16_policy: '#f59e0b',
};

export default function LayerHeaderNode({ data }) {
  const accent = LAYER_ACCENTS[data.layerId] || '#38bdf8';
  return (
    <div className="layer-header-node">
      <span className="layer-accent-dot" style={{ background: accent, boxShadow: `0 0 8px ${accent}` }} />
      <span>{data.label}</span>
      <span className="mono" style={{ color: '#94a3b8', fontWeight: 500 }}>
        ({data.count})
      </span>
    </div>
  );
}
