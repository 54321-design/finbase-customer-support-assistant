import React, { useState } from 'react';
import {
  MessageSquare,
  BarChart3,
  FileText,
  ChevronDown,
  ChevronRight,
  X,
} from 'lucide-react';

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
  const [showDocs, setShowDocs] = useState(false);

  return (
    <>
      {isOpen && <div className="sidebar-backdrop" onClick={onClose} />}
      <aside className={`sidebar ${isOpen ? 'open' : ''}`}>
        <div className="brand">
          <div className="brand-logo">FB</div>
          <div>
            <div className="brand-name">FinBase AI</div>
            <div className="brand-tag">Customer Support</div>
          </div>
          <button className="icon-btn mobile-only ml-auto" onClick={onClose} aria-label="Close sidebar">
            <X size={18} />
          </button>
        </div>

        <nav className="nav-section">
          <div className="nav-label">Menu</div>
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
            <span>Evaluation</span>
          </button>
        </nav>

        <div className="nav-section kb-compact">
          <button
            className="kb-toggle"
            onClick={() => setShowDocs((prev) => !prev)}
            aria-expanded={showDocs}
          >
            <FileText size={15} />
            <span>Policy Docs ({documents.length || 6})</span>
            {showDocs ? (
              <ChevronDown size={14} className="ml-auto" />
            ) : (
              <ChevronRight size={14} className="ml-auto" />
            )}
          </button>

          {showDocs && (
            <div className="kb-dropdown">
              {selectedCategory && (
                <button className="kb-clear-btn" onClick={() => onSelectCategory(null)}>
                  Search all policies
                </button>
              )}
              {documents.map((doc) => {
                const active = selectedCategory === doc.category;
                return (
                  <button
                    key={doc.filename}
                    className={`kb-mini-item ${active ? 'active' : ''}`}
                    onClick={() => {
                      onSelectCategory(active ? null : doc.category);
                      onSelectView('chat');
                      onClose();
                    }}
                    title={`${doc.filename} · ${doc.document_code} · ${doc.indexed_chunks} chunks`}
                  >
                    <span className="kb-mini-name">{doc.short_name}</span>
                    <span className="kb-mini-count">{doc.indexed_chunks}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="sidebar-footer">
          {health && (
            <div className="footer-note">
              <span className="status-dot online" /> {health.indexed_chunks} chunks indexed
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
