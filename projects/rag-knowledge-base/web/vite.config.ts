import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// The UI always calls /api. In development Vite forwards it to the FastAPI server;
// in the Docker image nginx does the same, so the browser never needs CORS.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': {
        target: process.env.RAGKB_API_URL ?? 'http://localhost:8000',
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
  test: { environment: 'node' },
})
