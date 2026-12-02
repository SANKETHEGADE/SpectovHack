const API_BASE = import.meta.env.VITE_API_BASE || '/api';

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore non-JSON error
    }
    throw new Error(detail);
  }
  return res.json();
}

export function fetchGraph(asOf) {
  const qs = asOf ? `?as_of=${encodeURIComponent(asOf)}` : '';
  return request(`/graph${qs}`);
}

export function fetchDecisions() {
  return request('/decisions?order=desc');
}

export function postMemory(payload) {
  return request('/memory', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function retrieveMemories({ query, context, date }) {
  const params = new URLSearchParams({ query });
  if (context && context !== 'all') params.set('context', context);
  if (date) params.set('date', date);
  return request(`/retrieve?${params.toString()}`);
}

export function seedDemo() {
  return request('/seed', { method: 'POST' });
}

export function resetMesh() {
  return request('/reset', { method: 'POST' });
}

export function fetchEvaluation() {
  return request('/evaluate');
}

export function fetchModelInfo() {
  return request('/model-info');
}

export function fetchContextPack({ query, context, date }) {
  const params = new URLSearchParams({ query });
  if (context && context !== 'all') params.set('context', context);
  if (date) params.set('date', date);
  return request(`/context-pack?${params.toString()}`);
}
