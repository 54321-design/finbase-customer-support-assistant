import React, { useEffect, useRef } from 'react';
import ChatMessage from './ChatMessage.jsx';
import LoadingIndicator from './LoadingIndicator.jsx';
import SuggestedQuestions from './SuggestedQuestions.jsx';

export default function ChatWindow({ messages, loading, onPickSuggestion }) {
  const endRef = useRef(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  return (
    <div className="chat-window">
      {messages.length === 0 ? (
        <SuggestedQuestions onPick={onPickSuggestion} />
      ) : (
        <div className="messages-container">
          {messages.map((msg) => (
            <ChatMessage key={msg.id} message={msg} />
          ))}
          {loading && <LoadingIndicator />}
          <div ref={endRef} />
        </div>
      )}
    </div>
  );
}
