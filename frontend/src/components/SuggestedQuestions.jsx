import React from 'react';
import {
  Landmark,
  Smartphone,
  CreditCard,
  Wallet,
  Banknote,
  Shield,
  ArrowUpRight,
  AlertTriangle,
} from 'lucide-react';

const CATEGORY_PROMPTS = [
  {
    icon: Landmark,
    title: 'Fixed Deposits',
    desc: 'Rates, senior bonus & TDS',
    query: 'What is the minimum fixed deposit amount?',
    accent: 'emerald',
  },
  {
    icon: Smartphone,
    title: 'UPI & Refunds',
    desc: 'Auto-reversal & PIN reset limits',
    query: 'What happens when a UPI payment fails after the amount is debited?',
    accent: 'blue',
  },
  {
    icon: CreditCard,
    title: 'Credit Cards',
    desc: 'Neo, Luxe & Metal fees',
    query: 'Compare the foreign currency markup fee across FinBase Neo, Luxe, and Metal credit cards.',
    accent: 'violet',
  },
  {
    icon: Wallet,
    title: 'Savings Accounts',
    desc: 'Zero balance & ATM slabs',
    query: 'What are the savings account interest rate slabs?',
    accent: 'teal',
  },
  {
    icon: Banknote,
    title: 'Personal Loans',
    desc: 'Foreclosure & CIBIL rules',
    query: 'What is the foreclosure charge if I close my personal loan within 18 months?',
    accent: 'amber',
  },
  {
    icon: Shield,
    title: 'KYC & Security',
    desc: 'Video KYC & fraud liability',
    query: 'What documents and requirements are needed for Video KYC verification?',
    accent: 'rose',
  },
];

const EXTRA_TESTS = [
  {
    label: 'Cross-Document Query',
    query: 'What is the UPI daily limit after PIN reset and what is the minimum FD deposit amount?',
    safe: false,
  },
  {
    label: 'Unsupported Query (Abstention)',
    query: 'Does FinBase provide a home loan with a 30-year tenure?',
    safe: true,
  },
  {
    label: 'Follow-Up Starter (FD Rate)',
    query: 'What is the interest rate for a 1-year fixed deposit?',
    safe: false,
  },
];

export default function SuggestedQuestions({ onPick }) {
  return (
    <div className="welcome-wrap">
      <div className="hero-badge">FinBase Official Policy Assistant · Effective Oct 1, 2026</div>
      <h2 className="hero-title">How can we help you today?</h2>
      <p className="hero-desc">
        Ask anything about FinBase financial products. Every answer is retrieved from the six
        official policy PDFs using Hybrid Search (Dense Vector + BM25 RRF) and backed by verifiable
        citations.
      </p>

      <div className="category-grid">
        {CATEGORY_PROMPTS.map((item) => {
          const Icon = item.icon;
          return (
            <button key={item.title} className="cat-card" onClick={() => onPick(item.query)}>
              <div className={`cat-icon ${item.accent}`}>
                <Icon size={18} />
              </div>
              <div className="cat-body">
                <div className="cat-title">
                  <span>{item.title}</span>
                  <ArrowUpRight size={14} className="cat-arrow" />
                </div>
                <div className="cat-desc">{item.desc}</div>
              </div>
            </button>
          );
        })}
      </div>

      <div className="quick-tests">
        <div className="quick-tests-label">Try Recommended Demo & Safeguard Queries</div>
        <div className="quick-chips">
          {EXTRA_TESTS.map((t) => (
            <button
              key={t.label}
              className={`quick-chip ${t.safe ? 'warn' : ''}`}
              onClick={() => onPick(t.query)}
            >
              {t.safe && <AlertTriangle size={13} />}
              <span>{t.label}</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
