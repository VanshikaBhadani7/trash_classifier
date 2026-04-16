import React from 'react'
import ReactDOM from 'react-dom/client'
import './style.css'
import { App } from './ui/App'

// Create the React app root and render the main App component.
ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)

