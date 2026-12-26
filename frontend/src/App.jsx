import React, { useEffect, useMemo, useState } from 'react';
import Sidebar from './components/Sidebar.jsx';
import Header from './components/Header.jsx';
import ChatWindow from './components/ChatWindow.jsx';
import ChatInput from './components/ChatInput.jsx';
import ErrorMessage from './components/ErrorMessage.jsx';
import EvaluationDashboard from './pages/EvaluationDashboard.jsx';
import {
  fetchHealth,
  fetchDocuments,
  sendChatQuestion,
  resetConversation,
} from './services/api.js';

function createSessionId() {
  return `fb_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

export default function App() {
  const [activeView, setActiveView] = useState('chat');
  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [selectedCategory, setSelectedCategory] = useState(null);
  const [conversationId, setConversationId] = useState(createSessionId);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(false);

  useEffect(() => {
    let active = true;
    const init = async () => {
      try {
        const [h, docs] = await Promise.all([fetchHealth(), fetchDocuments()]);
        if (!active) return;
        setHealth(h);
        setDocuments(docs);
      } catch (err) {
        if (!active) return;
        setError('Unable to reach the FinBase API backend. Make sure FastAPI is running on port 8000.');
      }
    };
    init();
    return () => {
      active = false;
    };
  }, []);

  const selectedCategoryLabel = useMemo(() => {
    if (!selectedCategory) return null;
    return documents.find((d) => d.category === selectedCategory)?.short_name || selectedCategory;
  }, [selectedCategory, documents]);

  const handleSend = async (question) => {
    setError('');
    setActiveView('chat');

    const userMsg = {
      id: `u_${Date.now()}`,
      role: 'user',
      text: question,
    };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const data = await sendChatQuestion({
        question,
        conversationId,
        categoryFilter: selectedCategory,
      });
      setMessages((prev) => [
        ...prev,
        {
          id: `a_${Date.now()}`,
          role: 'assistant',
          text: data.answer,
          data,
        },
      ]);
    } catch (err) {
      setError(err.message || 'Failed to get a response from the assistant.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = async () => {
    setError('');
    try {
      await resetConversation(conversationId);
    } catch {
      // Ignore network errors when clearing old session
    }
    setConversationId(createSessionId());
    setMessages([]);
    setSelectedCategory(null);
  };

  return (
    <div className="app-shell">
      <Sidebar
        documents={documents}
        activeView={activeView}
        onSelectView={setActiveView}
        selectedCategory={selectedCategory}
        onSelectCategory={setSelectedCategory}
        health={health}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="main-panel">
        <Header
          health={health}
          conversationId={conversationId}
          activeView={activeView}
          onReset={handleReset}
          onToggleSidebar={() => setSidebarOpen(true)}
          selectedCategoryLabel={selectedCategoryLabel}
          onClearCategory={() => setSelectedCategory(null)}
        />

        <ErrorMessage message={error} onDismiss={() => setError('')} />

        {activeView === 'chat' ? (
          <>
            <ChatWindow
              messages={messages}
              loading={loading}
              onPickSuggestion={handleSend}
            />
            <ChatInput
              onSend={handleSend}
              disabled={loading}
              hasMessages={messages.length > 0}
            />
          </>
        ) : (
          <EvaluationDashboard />
        )}
      </main>
    </div>
  );
}
