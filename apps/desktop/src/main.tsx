import React from 'react';
import ReactDOM from 'react-dom/client';

// Self-hosted offline fonts — strictly weights 400 and 700 ONLY (zero Inter / JetBrains Mono / CDN)
import '@fontsource/ibm-plex-sans/400.css';
import '@fontsource/ibm-plex-sans/700.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/700.css';

import './styles/tokens.css';
import './styles/app.css';
import { App } from './App';

const rootEl = document.getElementById('root');
if (rootEl) {
  ReactDOM.createRoot(rootEl).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>,
  );
}
