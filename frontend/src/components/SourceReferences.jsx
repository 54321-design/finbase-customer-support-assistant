import React, { useState } from 'react';
import { FileText, ChevronDown, ChevronUp, Hash } from 'lucide-react';

export default function SourceReferences({ sources }) {
  const [expandedIdx, setExpandedIdx] = useState(null);

  if (!sources || sources.length === 0) return null;

  return (
    <div className="sources-wrap">
      <div className="sources-heading">
        Verified Sources ({sources.length}) · Built from actual retrieved metadata
      </div>
      <div className="sources-grid">
        {sources.map((src, idx) => {
          const isOpen = expandedIdx === idx;
          const pct = Math.round((src.relevance_score || 0) * 100);
          return (
            <div key={`${src.document}-${src.page}-${idx}`} className="source-card">
              <button
                className="source-card-header"
                onClick={() => setExpandedIdx(isOpen ? null : idx)}
              >
                <div className="source-title-row">
                  <FileText size={14} className="source-icon" />
                  <span className="source-doc">{src.document}</span>
                  <span className="source-page">p.{src.page}</span>
                  {src.clause_id && (
                    <span className="source-clause">
                      <Hash size={10} />
                      {src.clause_id}
                    </span>
                  )}
                  <span className="source-chevron">
                    {isOpen ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                  </span>
                </div>
                <div className="source-section">{src.section}</div>
                <div className="source-meta-row">
                  <span className="method-tag">{src.retrieval_method.replace('_', ' ')}</span>
                  <span className="doc-code-tag">{src.document_code}</span>
                  <div className="rel-bar-wrap" title={`Relevance score: ${pct}%`}>
                    <div className="rel-bar">
                      <div className="rel-fill" style={{ width: `${Math.min(100, pct)}%` }} />
                    </div>
                    <span className="rel-pct">{pct}%</span>
                  </div>
                </div>
              </button>

              {isOpen && (
                <div className="source-snippet">
                  <div className="snippet-label">
                    Retrieved Passage · Effective {src.effective_date}
                  </div>
                  <pre className="snippet-text">{src.snippet}</pre>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
