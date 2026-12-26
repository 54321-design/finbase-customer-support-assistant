const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const errData = await res.json();
      message = errData.detail || message;
    } catch {
      // keep default message
    }
    throw new Error(message);
  }
  return res.json();
}

export function fetchHealth() {
  return request('/api/health');
}

export function fetchDocuments() {
  return request('/api/documents');
}

export function fetchEvaluation() {
  return request('/api/evaluation');
}

export function sendChatQuestion({ question, conversationId, categoryFilter }) {
  const payload = {
    question,
    conversation_id: conversationId,
  };
  if (categoryFilter) {
    payload.category_filter = categoryFilter;
  }
  return request('/api/chat', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function resetConversation(conversationId) {
  return request(`/api/chat/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
  });
}
