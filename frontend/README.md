# Web UI

React + Vite + Tailwind interface for the planner, served by the FastAPI app at `/` once built.

```bash
npm ci
npm run build   # writes frontend/dist, picked up by the API server
npm run dev     # http://localhost:5173 with hot reload; proxies /v1 and /health to port 8000
npm test        # unit tests
```
