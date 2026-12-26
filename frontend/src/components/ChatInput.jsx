import React, { useState } from 'react';
import { Send } from 'lucide-react';

export default function ChatInput({ onSend, disabled, hasMessages }) {
  const [value, setValue] = useState('');
  const [validationError, setValidationError] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();
    const trimmed = value.trim();
    if (!trimmed) {
      setValidationError('Please enter a financial question before sending.');
      return;
    }
    setValidationError('');
    onSend(trimmed);
    setValue('');
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      handleSubmit(e);
    }
  };

  return (
    <div className="chat-input-bar">
      {validationError && <div className="validation-msg">{validationError}</div>}
      <form className="input-form" onSubmit={handleSubmit}>
        <input
          type="text"
          className="chat-textbox"
          placeholder={
            hasMessages
              ? 'Ask a follow-up (e.g., "What about senior citizens?") or a new policy question...'
              : 'Ask about Fixed Deposits, UPI, Credit Cards, Savings, Personal Loans, or KYC...'
          }
          value={value}
          onChange={(e) => {
            setValue(e.target.value);
            if (validationError) setValidationError('');
          }}
          onKeyDown={handleKeyDown}
          disabled={disabled}
          maxLength={1000}
        />
        <button type="submit" className="send-btn" disabled={disabled} aria-label="Send question">
          <Send size={17} />
          <span>Send</span>
        </button>
      </form>
      <div className="input-disclaimer">
        Answers are grounded strictly in FinBase policy PDFs. Press <kbd>Enter</kbd> to send.
      </div>
    </div>
  );
}
