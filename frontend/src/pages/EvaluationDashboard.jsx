import React, { useEffect, useState } from 'react';
import { CheckCircle2, AlertTriangle, XCircle, Layers, ShieldCheck, BarChart3, RefreshCw } from 'lucide-react';
import { fetchEvaluation } from '../services/api.js';

function pct(val) {
  return `${((val || 0) * 100).toFixed(1)}%`;
}

export default function EvaluationDashboard() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState('All');

  const load = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchEvaluation();
      setData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  if (loading) {
    return (
      <div className="eval-wrap">
        <div className="eval-empty">Loading measured evaluation metrics...</div>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="eval-wrap">
        <div className="eval-empty">
          <BarChart3 size={32} />
          <h3>Evaluation Report Not Loaded</h3>
          <p>{error || 'Run python -m app.evaluation.evaluate inside backend/ to generate real metrics.'}</p>
          <button className="btn-secondary" onClick={load}>
            <RefreshCw size={14} /> Retry
          </button>
        </div>
      </div>
    );
  }

  const e2e = data.end_to_end || {};
  const dedup = data.deduplication_stats || {};
  const ablation = data.ablation_experiments || [];
  const rows = data.results_table || [];

  const filterOptions = ['All', 'Pass', 'Partial', 'Fail', 'unanswerable', 'cross_document', 'comparison'];
  const filteredRows = rows.filter((r) => {
    if (filter === 'All') return true;
    if (['Pass', 'Partial', 'Fail'].includes(filter)) return r.status === filter;
    return r.type === filter;
  });

  return (
    <div className="eval-wrap">
      <div className="eval-header">
        <div>
          <h2>Measured RAG Performance & Ablation Analysis</h2>
          <p>
            Evaluated on <strong>{e2e.total_questions}</strong> curated FinBase questions across 8
            question types · Model: <code>{data.embedding_model}</code> · Chunk Size:{' '}
            <code>{data.chunk_size}</code> (overlap <code>{data.chunk_overlap}</code>) · Mode:{' '}
            <code>{e2e.generation_mode}</code>
          </p>
        </div>
        <button className="btn-secondary" onClick={load}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card highlight">
          <div className="kpi-label">End-to-End Pass Rate</div>
          <div className="kpi-value">{pct(e2e.end_to_end_pass_rate)}</div>
          <div className="kpi-sub">{e2e.total_questions} test cases</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Citation Accuracy</div>
          <div className="kpi-value">{pct(e2e.citation_accuracy)}</div>
          <div className="kpi-sub">Correct PDF retrieved</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Groundedness Rate</div>
          <div className="kpi-value">{pct(e2e.groundedness_rate)}</div>
          <div className="kpi-sub">Hallucination rate: {pct(e2e.hallucination_rate)}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Abstention Accuracy</div>
          <div className="kpi-value">{pct(e2e.abstention_accuracy)}</div>
          <div className="kpi-sub">{e2e.unanswerable_questions} out-of-domain queries</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Duplicate Noise Reduced</div>
          <div className="kpi-value">{dedup.reduction_percent}%</div>
          <div className="kpi-sub">
            {dedup.raw_chunks_without_dedup} → {dedup.deduplicated_chunks} chunks
          </div>
        </div>
      </div>

      <section className="eval-card">
        <div className="eval-card-head">
          <Layers size={18} />
          <h3>Ablation Study: Deduplication, Hybrid Search (BM25 + Dense RRF) & Top-K</h3>
        </div>
        <div className="table-scroll">
          <table className="eval-table">
            <thead>
              <tr>
                <th>Configuration</th>
                <th>Chunks</th>
                <th>Precision@K</th>
                <th>Recall@K</th>
                <th>MRR</th>
                <th>Diversity</th>
                <th>Avg Latency</th>
              </tr>
            </thead>
            <tbody>
              {ablation.map((row) => {
                const isBest = row.config_name.includes('K=4') && row.config_name.includes('Proposed');
                return (
                  <tr key={row.config_name} className={isBest ? 'best-row' : ''}>
                    <td className="cfg-name">
                      {row.config_name}
                      {isBest && <span className="prod-tag">Production</span>}
                    </td>
                    <td>{row.indexed_chunks}</td>
                    <td>
                      <div className="metric-bar-cell">
                        <span>{row.precision_at_k.toFixed(3)}</span>
                        <div className="mini-bar">
                          <div style={{ width: `${row.precision_at_k * 100}%` }} />
                        </div>
                      </div>
                    </td>
                    <td>
                      <div className="metric-bar-cell">
                        <span>{row.recall_at_k.toFixed(3)}</span>
                        <div className="mini-bar">
                          <div style={{ width: `${row.recall_at_k * 100}%` }} />
                        </div>
                      </div>
                    </td>
                    <td>{row.mrr.toFixed(3)}</td>
                    <td>
                      <span className={`div-pill ${row.chunk_diversity >= 0.8 ? 'good' : 'low'}`}>
                        {row.chunk_diversity.toFixed(3)}
                      </span>
                    </td>
                    <td>{row.avg_latency_ms} ms</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="eval-insight">
          <strong>Key Finding:</strong> The raw FinBase PDFs contain ~100 repeated FAQ entries and
          14–17 repeated operational boilerplate sections per document. Near-duplicate deduplication
          cuts noise by <strong>{dedup.reduction_percent}%</strong> while dramatically improving{' '}
          <strong>Chunk Diversity</strong> (preventing top-K slots from filling with identical FAQ
          copies).
        </p>
      </section>

      <section className="eval-card">
        <div className="eval-card-head">
          <ShieldCheck size={18} />
          <h3>Question-by-Question Audit ({filteredRows.length}/{rows.length})</h3>
        </div>
        <div className="filter-row">
          {filterOptions.map((opt) => (
            <button
              key={opt}
              className={`pill-btn ${filter === opt ? 'active' : ''}`}
              onClick={() => setFilter(opt)}
            >
              {opt.replace('_', ' ')}
            </button>
          ))}
        </div>
        <div className="table-scroll">
          <table className="eval-table audit">
            <thead>
              <tr>
                <th>ID</th>
                <th>Type</th>
                <th>Question</th>
                <th>Expected</th>
                <th>Sources</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {filteredRows.map((row) => (
                <tr key={row.id}>
                  <td>
                    <code>{row.id}</code>
                  </td>
                  <td>
                    <span className="type-badge">{row.type.replace('_', ' ')}</span>
                  </td>
                  <td className="q-cell">{row.question}</td>
                  <td className="exp-cell">{row.expected}</td>
                  <td>
                    <div className="src-tags">
                      {(row.actual_sources || []).length > 0 ? (
                        row.actual_sources.map((s) => (
                          <span key={s} className="src-mini">
                            {s}
                          </span>
                        ))
                      ) : (
                        <span className="src-mini abstain">Abstained</span>
                      )}
                    </div>
                  </td>
                  <td>
                    <span className={`status-badge ${row.status.toLowerCase()}`}>
                      {row.status === 'Pass' && <CheckCircle2 size={13} />}
                      {row.status === 'Partial' && <AlertTriangle size={13} />}
                      {row.status === 'Fail' && <XCircle size={13} />}
                      {row.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
