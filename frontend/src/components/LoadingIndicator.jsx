import React from 'react';
import { Bot } from 'lucide-react';

export default function LoadingIndicator() {
  return (
    <div className="msg-row assistant">
      <div className="avatar assistant">
        <Bot size={17} />
      </div>
      <div className="loading-bubble">
        <div className="typing-dots">
          <span />
          <span />
          <span />
        </div>
        <span className="loading-text">Searching FinBase policy documents & verifying citations...</span>
      </div>
    </div>
  );
}
