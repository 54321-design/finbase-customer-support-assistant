import React from 'react';
import {
  MessageSquare,
  BarChart3,
  FileText,
  Landmark,
  Shield,
  CreditCard,
  Smartphone,
  Wallet,
  Banknote,
  X,
} from 'lucide-react';

const CATEGORY_ICON = {
  fixed_deposits_wealth: Landmark,
  payments_upi: Smartphone,
  credit_cards: CreditCard,
  savings_banking: Wallet,
  personal_loans: Banknote,
  kyc_security: Shield,
};

export default function Sidebar({
  documents,
  activeView,
  onSelectView,
  selectedCategory,
  onSelectCategory,
  health,
  isOpen,
  onClose,
}) {
  return (
    <>
      {isOpen && <div className="sidebar-backdrop" onClick={onClose} />}
      <aside className={`sidebar ${isOpen ? 'open' : ''}`}>
        <div className="brand">
          <div className="brand-logo">FB</div>
          <div>
            <div className="brand-name">FinBase AI</div>
            <div className="brand-tag">RAG Customer Support</div>
          </div>
          <button className="icon-btn mobile-only ml-auto" onClick={onClose} aria-label="Close sidebar">
            <X size={18} />
          </button>
        </div>

        <nav className="nav-section">
          <div className="nav-label">Workspace</div>
          <button
            className={`nav-item ${activeView === 'chat' ? 'active' : ''}`}
            onClick={() => {
              onSelectView('chat');
              onClose();
            }}
          >
            <MessageSquare size={17} />
            <span>Support Chat</span>
          </button>
          <button
            className={`nav-item ${activeView === 'eval' ? 'active' : ''}`}
            onClick={() => {
              onSelectView('eval');
              onClose();
            }}
          >
            <BarChart3 size={17} />
            <span>Evaluation Dashboard</span>
          </button>
        </nav>

        <div className="nav-section kb-list">
          <div className="nav-label-row">
            <span className="nav-label">Knowledge Base (6 PDFs)</span>
            {selectedCategory && (
              <button className="link-reset" onClick={() => onSelectCategory(null)}>
                All
              </button>
            )}
          </div>
          <p className="kb-hint">Click a policy to scope retrieval, or leave unselected for cross-doc search.</p>

          {documents.map((doc) => {
            const Icon = CATEGORY_ICON[doc.category] || FileText;
            const active = selectedCategory === doc.category;
            return (
              <button
                key={doc.filename}
                className={`kb-card ${active ? 'active' : ''}`}
                onClick={() => {
                  onSelectCategory(active ? null : doc.category);
                  onSelectView('chat');
                  onClose();
                }}
              >
                <div className="kb-card-top">
                  <Icon size={15} className="kb-icon" />
                  <span className="kb-short">{doc.short_name}</span>
                </div>
                <div className="kb-meta">
                  <span>{doc.filename}</span>
                  <span>{doc.indexed_chunks} chunks</span>
                </div>
                <div className="kb-code">{doc.document_code}</div>
              </button>
            );
          })}
        </div>

        <div className="sidebar-footer">
          <div className="tech-pill-row">
            <span className="tech-pill">PyMuPDF</span>
            <span className="tech-pill">ChromaDB</span>
            <span className="tech-pill">BM25 RRF</span>
            <span className="tech-pill">MiniLM-L6</span>
          </div>
          {health && (
            <div className="footer-note">
              Hybrid Search: <strong>{health.hybrid_search ? 'ON' : 'OFF'}</strong> · Dedup:{' '}
              <strong>{health.deduplication ? 'ON' : 'OFF'}</strong>
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
