import React, { useState } from 'react';
import { User, Bot, ShieldCheck, ShieldAlert, AlertTriangle, ChevronDown, ChevronUp, Clock } from 'lucide-react';
import SourceReferences from './SourceReferences.jsx';

function renderInlineBold(text) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, i) => {
    if (part.startsWith('**') && part.endsWith('**')) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    return <React.Fragment key={i}>{part}</React.Fragment>;
  });
}

function FormattedAnswer({ text }) {
  const lines = (text || '').split('\n');
  const blocks = [];
  let bullets = [];

  const flushBullets = (key) => {
    if (bullets.length > 0) {
      blocks.push(
        <ul key={`ul-${key}`} className="msg-list">
          {bullets.map((b, idx) => (
            <li key={idx}>{renderInlineBold(b)}</li>
          ))}
        </ul>
      );
      bullets = [];
    }
  };

  lines.forEach((line, idx) => {
    const trimmed = line.trim();
    if (!trimmed) {
      flushBullets(idx);
      return;
    }
    if (trimmed.startsWith('- ') || trimmed.startsWith('• ') || trimmed.startsWith('* ')) {
      bullets.push(trimmed.slice(2));
    } else {
      flushBullets(idx);
      blocks.push(
        <p key={`p-${idx}`} className="msg-para">
          {renderInlineBold(trimmed)}
        </p>
      );
    }
  });
  flushBullets('end');

  return <div>{blocks}</div>;
}

export default function ChatMessage({ message }) {
  const [showDebug, setShowDebug] = useState(false);

  if (message.role === 'user') {
    return (
      <div className="msg-row user">
        <div className="msg-bubble user">
          <p className="msg-para">{message.text}</p>
        </div>
        <div className="avatar user">
          <User size={16} />
        </div>
      </div>
    );
  }

  const { data } = message;
  const isAbstained = data?.abstained;
  const confLabel = data?.confidence || 'none';
  const confScore = Math.round((data?.confidence_score || 0) * 100);

  return (
    <div className="msg-row assistant">
      <div className="avatar assistant">
        <Bot size={17} />
      </div>
      <div className="msg-content">
        <div className={`msg-bubble assistant ${isAbstained ? 'abstained' : ''}`}>
          <div className="msg-status-bar">
            {isAbstained ? (
              <span className="badge badge-warn">
                <ShieldAlert size={13} /> Safely Abstained — Not in Knowledge Base
              </span>
            ) : (
              <span className={`badge badge-conf-${confLabel}`}>
                <ShieldCheck size={13} /> Grounded · {confLabel} confidence ({confScore}%)
              </span>
            )}
            {data?.debug?.latency_ms != null && (
              <span className="latency-tag">
                <Clock size={12} /> {data.debug.latency_ms} ms
                {data.debug.cache_hit ? ' (cached)' : ''}
              </span>
            )}
          </div>

          <FormattedAnswer text={data?.answer || message.text} />

          {data?.numerical_warnings?.length > 0 && (
            <div className="num-warning">
              <AlertTriangle size={14} />
              <span>Numerical verification flag: {data.numerical_warnings.join(' ')}</span>
            </div>
          )}

          {data?.debug && (
            <div className="debug-wrap">
              <button className="debug-toggle" onClick={() => setShowDebug(!showDebug)}>
                <span>RAG Pipeline Trace</span>
                {showDebug ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
              </button>
              {showDebug && (
                <div className="debug-panel">
                  <div>
                    <strong>Standalone Query:</strong> {data.debug.standalone_query}
                  </div>
                  <div>
                    <strong>Routed Categories:</strong>{' '}
                    {data.debug.detected_categories?.length
                      ? data.debug.detected_categories.join(', ')
                      : 'All (unrestricted)'}
                  </div>
                  <div>
                    <strong>Best Dense Similarity:</strong> {data.debug.best_dense_similarity} |{' '}
                    <strong>Candidates:</strong> {data.debug.chunks_retrieved} →{' '}
                    <strong>Passed Threshold:</strong> {data.debug.chunks_after_threshold} |{' '}
                    <strong>Mode:</strong> {data.generation_mode}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <SourceReferences sources={data?.sources} />
      </div>
    </div>
  );
}
