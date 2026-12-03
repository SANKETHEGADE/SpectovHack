import React from 'react';

export default function LayerHeaderNode({ data }) {
  return (
    <div className="layer-header-node">
      {data.label} <span style={{ color: '#94a3b8', fontWeight: 500 }}>({data.count})</span>
    </div>
  );
}
