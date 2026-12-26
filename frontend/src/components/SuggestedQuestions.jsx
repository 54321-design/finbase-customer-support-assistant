import React from 'react';
import {
  Landmark,
  Smartphone,
  CreditCard,
  Wallet,
  Banknote,
  Shield,
  ArrowUpRight,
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

export default function SuggestedQuestions({ onPick }) {
  return (
    <div className="welcome-wrap">
      <div className="hero-badge">FinBase Official Policy Assistant · Effective Oct 1, 2026</div>
      <h2 className="hero-title">How can we help you today?</h2>
      <p className="hero-desc">
        Ask any question about FinBase products and policies. Every answer is grounded strictly in
        our official documents with verifiable source citations.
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
    </div>
  );
}
