import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

interface MinimalReq {
  method?: string;
}

interface MinimalRes {
  statusCode: number;
  setHeader(name: string, value: string): void;
  end(body?: string): void;
}

function exitProjectPlugin(): Plugin {
  return {
    name: 'exit-project-plugin',
    configureServer(server) {
      let exiting = false;
      server.middlewares.use('/__exit', (rawReq, rawRes, next) => {
        const req = rawReq as unknown as MinimalReq;
        const res = rawRes as unknown as MinimalRes;
        if (req.method === 'OPTIONS') {
          res.statusCode = 204;
          res.end();
          return;
        }
        if (req.method !== 'POST') {
          next();
          return;
        }
        res.statusCode = 200;
        res.setHeader('Content-Type', 'application/json');
        res.setHeader('Cache-Control', 'no-store');
        res.end(JSON.stringify({ ok: true, exiting: true }));

        if (!exiting) {
          exiting = true;
          const runtime = globalThis as unknown as {
            process?: { exit?: (code?: number) => void };
            setTimeout: (fn: () => void, ms: number) => unknown;
          };
          runtime.setTimeout(() => {
            server.close().finally(() => {
              runtime.process?.exit?.(0);
            });
          }, 250);
        }
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), exitProjectPlugin()],
  server: {
    port: 5173,
    host: true,
  },
});
