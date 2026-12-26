import React from 'react';
import { AlertCircle, X } from 'lucide-react';

export default function ErrorMessage({ message, onDismiss }) {
  if (!message) return null;
  return (
    <div className="error-banner" role="alert">
      <AlertCircle size={17} />
      <span>{message}</span>
      {onDismiss && (
        <button className="icon-btn ml-auto" onClick={onDismiss} aria-label="Dismiss error">
          <X size={15} />
        </button>
      )}
    </div>
  );
}
