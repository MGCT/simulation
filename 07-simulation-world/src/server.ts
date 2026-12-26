import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { pathToFileURL } from 'node:url';
import { LlmPolicy, PolicyError } from './llm-policy';

export const MAX_BODY_BYTES = 2 * 1024 * 1024;
const BODY_TIMEOUT_MS = 30_000;

export function allowedOrigin(origin: string): boolean {
  try {
    const url = new URL(origin);
    const port = Number(url.port);
    return origin === url.origin && url.protocol === 'http:' && ['localhost', '127.0.0.1'].includes(url.hostname)
      && ((port >= 5173 && port <= 5199) || (port >= 4173 && port <= 4199));
  } catch { return false; }
}

async function readBody(request: IncomingMessage): Promise<unknown> {
  if (!/^application\/json(?:\s*;|$)/i.test(request.headers['content-type'] ?? '')) {
    throw new PolicyError(415, 'Content-Type must be application/json.');
  }
  if (request.headers['content-encoding'] && request.headers['content-encoding'] !== 'identity') {
    throw new PolicyError(415, 'Compressed request bodies are not supported.');
  }
  if (Number(request.headers['content-length']) > MAX_BODY_BYTES) throw new PolicyError(413, 'Request body is too large.');
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let size = 0;
    const timer = setTimeout(() => finish(new PolicyError(408, 'Request body timed out.')), BODY_TIMEOUT_MS);
    const cleanup = () => {
      clearTimeout(timer);
      request.off('data', onData); request.off('end', onEnd); request.off('error', onError); request.off('aborted', onAborted);
    };
    const finish = (error?: PolicyError, value?: unknown) => {
      cleanup();
      if (error) { request.resume(); reject(error); } else resolve(value);
    };
    const onData = (chunk: Buffer) => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) finish(new PolicyError(413, 'Request body is too large.'));
      else chunks.push(chunk);
    };
    const onEnd = () => {
      try {
        const value: unknown = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        finish(undefined, value);
      } catch { finish(new PolicyError(400, 'Invalid JSON body.')); }
    };
    const onError = () => finish(new PolicyError(400, 'Could not read request body.'));
    const onAborted = () => finish(new PolicyError(400, 'Request was aborted.'));
    request.on('data', onData); request.on('end', onEnd); request.on('error', onError); request.on('aborted', onAborted);
  });
}

const MAX_DISCARD_BYTES = 4 * MAX_BODY_BYTES;
const DISCARD_TIMEOUT_MS = 5_000;

/**
 * Reads and drops whatever is left of a request body before an error response.
 * Error responses close the connection, and closing a socket with unread input
 * makes the OS send a TCP reset, which can reach the client before the response
 * (seen as ECONNRESET instead of e.g. 413). Nothing is buffered, and draining
 * stops after a byte and time budget, so oversized bodies still cannot tie up
 * the server; past the budget the response is sent anyway on a best-effort basis.
 */
function discardBody(request: IncomingMessage): Promise<void> {
  if (request.complete || request.destroyed || Number(request.headers['content-length']) > MAX_DISCARD_BYTES) return Promise.resolve();
  return new Promise(resolve => {
    let size = 0;
    const done = () => {
      clearTimeout(timer);
      request.off('data', onData); request.off('end', done); request.off('close', done); request.off('error', done);
      resolve();
    };
    const onData = (chunk: Buffer) => { size += chunk.length; if (size > MAX_DISCARD_BYTES) done(); };
    const timer = setTimeout(done, DISCARD_TIMEOUT_MS);
    request.on('data', onData); request.on('end', done); request.on('close', done); request.on('error', done);
    request.resume();
  });
}

function send(response: ServerResponse, status: number, value: unknown) {
  response.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff', ...(status >= 400 ? { Connection: 'close' } : {}) });
  response.end(JSON.stringify(value));
}

/**
 * Optional hybrid policy: the model chooses move/talk/work/rest; the engine
 * validates proposals and determines outcomes and speech. Model text is intent
 * only and is never committed as actual speech or an observed fact.
 * GET /api/status reports session configuration and cumulative usage.
 * POST /api/step accepts { world } and returns { world, usage } after one tick.
 * Factory does not listen or contact a provider; callers can inject a mock policy/fetch.
 */
export function createSimulationServer(policy = new LlmPolicy()) {
  let tickInProgress = false;
  const server = createServer(async (request, response) => {
    let ownsTick = false;
    try {
      // Host validation also prevents DNS rebinding when Origin is absent (e.g. CLI).
      if (!/^(?:localhost|127\.0\.0\.1)(?::\d+)?$/.test(request.headers.host ?? '')) {
        throw new PolicyError(403, 'Local Host header required.');
      }
      const origin = request.headers.origin;
      if (origin && !allowedOrigin(origin)) throw new PolicyError(403, 'Origin is not allowed.');
      if (!origin && request.headers['sec-fetch-site'] === 'cross-site') throw new PolicyError(403, 'Cross-site requests are not allowed.');
      if (origin) { response.setHeader('Access-Control-Allow-Origin', origin); response.setHeader('Vary', 'Origin'); }
      if (request.method === 'OPTIONS' && ['/api/status', '/api/step'].includes(request.url ?? '')) {
        response.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
        response.setHeader('Access-Control-Allow-Headers', 'Content-Type');
        response.writeHead(204); response.end(); return;
      }
      if (request.method === 'GET' && request.url === '/api/status') { send(response, 200, policy.status()); return; }
      if (request.method !== 'POST' || request.url !== '/api/step') { send(response, 404, { error: 'Not found.' }); return; }
      if (tickInProgress) throw new PolicyError(409, 'A simulation tick is already in progress.');
      tickInProgress = true; ownsTick = true;
      const body = await readBody(request);
      if (!body || typeof body !== 'object' || Array.isArray(body) || Object.keys(body).length !== 1 || !('world' in body)) {
        throw new PolicyError(400, 'Expected a JSON object containing only world.');
      }
      send(response, 200, await policy.step(body.world));
    } catch (error) {
      const safe = error instanceof PolicyError ? error : new PolicyError(500, 'The request could not be completed.');
      if (ownsTick) { tickInProgress = false; ownsTick = false; }
      if (!response.destroyed && !response.headersSent) {
        await discardBody(request);
        if (!response.destroyed) send(response, safe.status, { error: safe.message });
      }
    } finally { if (ownsTick) tickInProgress = false; }
  });
  server.requestTimeout = BODY_TIMEOUT_MS;
  server.headersTimeout = 10_000;
  server.keepAliveTimeout = 5_000;
  return server;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const server = createSimulationServer();
  server.on('error', () => { console.error('Simulation server could not listen on 127.0.0.1:4174.'); process.exitCode = 1; });
  server.listen(4174, '127.0.0.1', () => { console.log('Optional LLM simulation server: http://127.0.0.1:4174'); });
}
