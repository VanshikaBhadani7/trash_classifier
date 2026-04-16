import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Use a plain ESM config file to avoid the Windows TS-config bundling path.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
  },
})
