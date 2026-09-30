import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// dev 时把后端的全部路径前缀代理到 FastAPI（127.0.0.1:8000），
// 生产构建产物 web/dist 直接由 FastAPI 挂载（service/app.py），同源无跨域。
// ⚠️ /run /resume 是 SSE：Vite 代理默认透传流不缓冲，无需额外配置。
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/run': 'http://127.0.0.1:8000',
      '/resume': 'http://127.0.0.1:8000',
      '/threads': 'http://127.0.0.1:8000',
      '/health': 'http://127.0.0.1:8000',
      '/static': 'http://127.0.0.1:8000',
    },
  },
})
