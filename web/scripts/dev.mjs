import { spawn } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const rawArgs = process.argv.slice(2);
let enableRecord =
  process.env.RECORD === '1' ||
  process.env.RECORD === 'true' ||
  process.env.VITE_AUTO_RECORD === '1' ||
  process.env.npm_config_record === 'true';

const forwardArgs = [];
for (const arg of rawArgs) {
  if (arg === '--record' || arg === '-record' || arg === 'record') {
    enableRecord = true;
    continue;
  }
  forwardArgs.push(arg);
}

const here = dirname(fileURLToPath(import.meta.url));
const webRoot = resolve(here, '..');
const viteBin = resolve(webRoot, 'node_modules', '.bin', 'vite');

const env = { ...process.env };
if (enableRecord) {
  env.RECORD = '1';
  console.log('[PaperSynthesia] Auto-record enabled at launch -> saving sessions to ../recordings/');
}

const child = spawn(viteBin, forwardArgs, {
  cwd: webRoot,
  env,
  stdio: 'inherit',
  shell: process.platform === 'win32',
});

for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => {
    if (!child.killed) {
      child.kill(sig);
    }
  });
}

child.on('exit', (code, signal) => {
  if (signal) {
    process.kill(process.pid, signal);
    return;
  }
  process.exit(code ?? 0);
});
