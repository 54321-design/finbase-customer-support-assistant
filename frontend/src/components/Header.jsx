import React from 'react';
import { ShieldCheck, RotateCcw, Menu, Sparkles, Cpu } from 'lucide-react';

export default function Header({
  health,
  conversationId,
  activeView,
  onReset,
  onToggleSidebar,
  selectedCategoryLabel,
  onClearCategory,
}) {
  const modeLabel =
    health?.llm_mode === 'gemini'
      ? 'Gemini Grounded AI'
      : health?.llm_mode === 'openai_compatible'
      ? 'OpenAI-Compatible AI'
      : 'Extractive Grounded Mode';

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button className="icon-btn mobile-only" onClick={onToggleSidebar} aria-label="Toggle menu">
          <Menu size={20} />
        </button>
        <div>
          <h1 className="topbar-title">
            {activeView === 'chat' ? 'FinBase Support Assistant' : 'RAG Evaluation Dashboard'}
          </h1>
          <div className="topbar-subtitle">
            <span className={`status-dot ${health ? 'online' : 'offline'}`} />
            <span>{health ? 'Knowledge Base Online' : 'Connecting...'}</span>
            {health && (
              <>
                <span className="sep">•</span>
                <span>{health.documents_indexed} PDFs</span>
                <span className="sep">•</span>
                <span>{health.indexed_chunks} indexed chunks</span>
              </>
            )}
          </div>
        </div>
      </div>

      <div className="topbar-right">
        {activeView === 'chat' && selectedCategoryLabel && (
          <button className="filter-pill" onClick={onClearCategory} title="Click to search all documents">
            Scope: {selectedCategoryLabel} ✕
          </button>
        )}

        {health && (
          <div className={`mode-badge ${health.llm_mode === 'extractive_fallback' ? 'fallback' : 'llm'}`}>
            {health.llm_mode === 'extractive_fallback' ? <Cpu size={14} /> : <Sparkles size={14} />}
            <span>{modeLabel}</span>
          </div>
        )}

        {activeView === 'chat' && (
          <button className="btn-secondary" onClick={onReset} title={`Session: ${conversationId}`}>
            <RotateCcw size={15} />
            <span>New Chat</span>
          </button>
        )}

        <div className="verified-chip" title="Every answer is grounded in official FinBase PDFs">
          <ShieldCheck size={15} />
          <span className="hide-sm">Zero-Hallucination Mode</span>
        </div>
      </div>
    </header>
  );
}
