import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

interface MinimalReq {
  method?: string;
  url?: string;
  on(event: 'data', cb: (chunk: Uint8Array) => void): void;
  on(event: 'end', cb: () => void): void;
  on(event: 'error', cb: (err: unknown) => void): void;
}

interface MinimalRes {
  statusCode: number;
  setHeader(name: string, value: string): void;
  end(body?: string): void;
}

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WORKSPACE_RECORDINGS_ROOT = path.resolve(__dirname, '..', 'recordings');

function sanitizeSegment(raw: string | null, fallback: string): string {
  const cleaned = (raw ?? '').replace(/[^a-zA-Z0-9._-]/g, '');
  if (!cleaned || cleaned === '.' || cleaned === '..' || cleaned.includes('..')) {
    return fallback;
  }
  return cleaned;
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

function localRecordingPlugin(): Plugin {
  return {
    name: 'local-recording-plugin',
    configureServer(server) {
      server.middlewares.use('/__recordings/save', (rawReq, rawRes, next) => {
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

        const parsed = new URL(req.url ?? '/', 'http://localhost');
        const session = sanitizeSegment(parsed.searchParams.get('session'), 'browser_session');
        const file = sanitizeSegment(parsed.searchParams.get('file'), 'raw_cam.webm');
        const sessionDir = path.resolve(WORKSPACE_RECORDINGS_ROOT, session);
        const targetPath = path.resolve(sessionDir, file);
        if (!targetPath.startsWith(WORKSPACE_RECORDINGS_ROOT + path.sep)) {
          res.statusCode = 400;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ ok: false, error: 'Invalid path' }));
          return;
        }

        const chunks: Uint8Array[] = [];
        req.on('data', (chunk: Uint8Array) => {
          chunks.push(chunk);
        });
        req.on('end', () => {
          try {
            let totalLen = 0;
            for (const c of chunks) totalLen += c.length;
            const out = new Uint8Array(totalLen);
            let off = 0;
            for (const c of chunks) {
              out.set(c, off);
              off += c.length;
            }
            fs.mkdirSync(sessionDir, { recursive: true });
            fs.writeFileSync(targetPath, out);
            res.statusCode = 200;
            res.setHeader('Content-Type', 'application/json');
            res.setHeader('Cache-Control', 'no-store');
            res.end(JSON.stringify({ ok: true, dir: `recordings/${session}`, file, bytes: totalLen }));
          } catch (err) {
            res.statusCode = 500;
            res.setHeader('Content-Type', 'application/json');
            res.end(
              JSON.stringify({
                ok: false,
                error: err instanceof Error ? err.message : 'Write failed',
              })
            );
          }
        });
        req.on('error', () => {
          res.statusCode = 500;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ ok: false, error: 'Stream error' }));
        });
      });
    },
  };
}

const runtimeEnv = (
  globalThis as unknown as { process?: { env?: Record<string, string | undefined> } }
).process?.env;
const autoRecord =
  runtimeEnv?.RECORD === '1' ||
  runtimeEnv?.RECORD === 'true' ||
  runtimeEnv?.VITE_AUTO_RECORD === '1';

export default defineConfig({
  plugins: [react(), tailwindcss(), exitProjectPlugin(), localRecordingPlugin()],
  define: {
    __APP_AUTO_RECORD__: JSON.stringify(autoRecord),
  },
  server: {
    port: 5173,
    host: true,
  },
});
