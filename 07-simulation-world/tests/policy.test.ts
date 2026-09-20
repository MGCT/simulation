import assert from 'node:assert/strict';
import { once } from 'node:events';
import { request as httpRequest } from 'node:http';
import type { AddressInfo } from 'node:net';
import test from 'node:test';
import { createWorld, retrieveMemories, stepWorldWithActions, type PolicyAction } from '../src/engine';
import { buildObservation, LlmPolicy, MAX_OUTPUT_TOKENS, parsePolicyAction, PolicyError, readPolicyConfig, REQUEST_TIMEOUT_MS } from '../src/llm-policy';
import { allowedOrigin, createSimulationServer, MAX_BODY_BYTES } from '../src/server';

const env = { SIM_LLM_MODEL: 'mock-model', SIM_LLM_API_KEY: 'test-secret-never-public' };
const errorStatus = (status: number) => (error: unknown) => error instanceof PolicyError && error.status === status;
const completion = (action: unknown, extra: Record<string, unknown> = {}) => Response.json({
  choices: [{ finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify(action) } }],
  usage: { prompt_tokens: 40, completion_tokens: 12 }, ...extra,
});
const observationFrom = (init?: RequestInit) => JSON.parse(JSON.parse(String(init?.body)).messages[1].content) as ReturnType<typeof buildObservation>;
const restFetch: typeof fetch = async (_url, init) => completion({ agentId: observationFrom(init).self.id, kind: 'rest' });

test('configuration is optional, validates URLs and budgets, and keeps secrets out of status', async () => {
  const offline = new LlmPolicy({}, async () => { throw new Error('must not fetch'); });
  assert.deepEqual(offline.status(), { configured: false, model: null, maxCalls: 120, calls: 0, inputTokens: 0, outputTokens: 0 });
  await assert.rejects(offline.step(createWorld()), errorStatus(503));
  assert.equal(readPolicyConfig(env).endpoint, 'https://api.together.xyz/v1/chat/completions');
  assert.equal(readPolicyConfig({ ...env, SIM_LLM_BASE_URL: 'http://localhost:1234/v1/' }).endpoint, 'http://localhost:1234/v1/chat/completions');
  assert.equal(new LlmPolicy({ SIM_LLM_MODEL: 'mock', TOGETHER_API_KEY: 'fallback' }).status().configured, true);
  for (const url of ['not a URL', 'file:///tmp/key', 'http://remote.example/v1', 'https://user:secret@example.com', 'https://example.com?key=secret', 'https://example.com/#secret']) {
    const policy = new LlmPolicy({ ...env, SIM_LLM_BASE_URL: url }, restFetch);
    assert.equal(policy.status().configured, false);
    await assert.rejects(policy.step(createWorld()), errorStatus(503));
  }
  for (const max of ['-1', '1.5', 'NaN', 'Infinity', '100001', '']) assert.throws(() => readPolicyConfig({ ...env, SIM_LLM_MAX_CALLS: max }), PolicyError);
  assert.equal(JSON.stringify(new LlmPolicy(env).status()).includes(env.SIM_LLM_API_KEY), false);
});

test('observations expose own memory and local public data, never neighbours private state', () => {
  const world = createWorld();
  const [ada, ben, cara] = world.agents;
  ben.location = ada.location;
  ben.memories = [{ ...ada.memories[0], id: 'm:ben:e:0:2', text: 'BEN_PRIVATE_MEMORY' }];
  ben.goal = 'BEN_PRIVATE_GOAL'; ben.bio = 'BEN_PRIVATE_BIO'; ben.plan = ['BEN_PRIVATE_PLAN'];
  ben.activity = 'BEN_PRIVATE_REFLECTION';
  cara.name = 'REMOTE_PRIVATE_NAME';
  world.events.push({ id: 'e:0:2', turn: 0, kind: 'reflect', text: 'BEN_PRIVATE_REFLECTION_EVENT', agentIds: ['ben'], location: ada.location });
  world.events.push({ id: 'e:0:3', turn: 0, kind: 'talk', text: 'REMOTE_PRIVATE_EVENT', agentIds: ['cara'], location: cara.location });
  world.events.push({ id: 'e:0:4', turn: 0, kind: 'work', text: 'LOCAL_PUBLIC_EVENT', agentIds: ['ada', 'ben'], location: ada.location });
  world.closedLocations = ['garden'];
  const observation = buildObservation(ada, world);
  const serialized = JSON.stringify(observation);
  assert.equal(serialized.includes('PRIVATE'), false);
  assert.equal(serialized.includes(ada.memories[0].text), true);
  assert.equal(serialized.includes('LOCAL_PUBLIC_EVENT'), true);
  assert.deepEqual(observation.nearbyAgents.map(agent => agent.id), ['ben']);
  assert.equal(observation.legalActions.some(action => action.targetLocation === 'garden'), false);
  assert.deepEqual(observation.legalActions.filter(action => action.kind === 'talk').map(action => action.targetAgentId), ['ben']);
  world.config.memoryDepth = 0;
  assert.deepEqual(buildObservation(ada, world).memories, []);
  world.closedLocations.push(ada.location);
  assert.equal(buildObservation(ada, world).legalActions.some(action => ['talk', 'work'].includes(action.kind)), false);
});

test('arriving after a conversation never exposes its history to the model', async () => {
  let world = createWorld();
  world.agents[0].location = 'homes';
  world.agents[1].location = 'cafe';
  world.agents[2].location = 'cafe';
  world = stepWorldWithActions(world, world.agents.map((agent): PolicyAction => ({
    agentId: agent.id,
    ...(agent.id === 'ben' ? { kind: 'talk', targetAgentId: 'cara' }
      : agent.id === 'cara' ? { kind: 'talk', targetAgentId: 'ben' } : { kind: 'rest' }),
  })));
  const privateConversation = world.events.find(event => event.turn === 1 && event.kind === 'talk')!;
  assert.ok(privateConversation);
  world = stepWorldWithActions(world, world.agents.map((agent): PolicyAction => ({
    agentId: agent.id,
    ...(agent.id === 'ada' ? { kind: 'move', targetLocation: 'cafe' } : { kind: 'rest' }),
  })));
  assert.equal(world.agents[0].location, privateConversation.location);
  assert.ok(buildObservation(world.agents[1], world).localEvents.some(event => event.text === privateConversation.text),
    'a participant retains access to their recent conversation');
  let checkedArrival = false;
  const policy = new LlmPolicy(env, async (_url, init) => {
    const observation = observationFrom(init);
    if (observation.self.id === 'ada') {
      checkedArrival = true;
      assert.equal(JSON.stringify(observation).includes(privateConversation.text), false);
      assert.ok(observation.nearbyAgents.some(agent => agent.id === 'ben'), 'current presence remains public');
      assert.ok(observation.localEvents.some(event => event.kind === 'move'), 'own arrival is visible');
      assert.ok(observation.localEvents.every(event => event.agentIds.includes('ada')));
    }
    return completion({ agentId: observation.self.id, kind: 'rest' });
  });
  await policy.step(world);
  assert.equal(checkedArrival, true);
});

test('policy honors engine retrieval count and ranking without an extra 20-memory cap', () => {
  const world = createWorld();
  const agent = world.agents[0];
  agent.memories = Array.from({ length: 40 }, (_, index) => ({
    ...agent.memories[0], id: `m:ada:e:0:${index + 1}`, text: `Own memory ${index}`,
    importance: (index % 10) / 10,
  }));
  for (const depth of [0, 12, 24, 40]) {
    world.config.memoryDepth = depth;
    const expected = retrieveMemories(agent, { ...world, turn: world.turn + 1 }, 'dinner cafe closed square neighbour');
    const actual = buildObservation(agent, world).memories;
    assert.equal(actual.length, depth);
    assert.deepEqual(actual.map(memory => [memory.id, memory.score]), expected.map(({ memory, score }) => [memory.id, score]));
  }
});

test('work/rest decision evidence exactly matches memories supplied at the next turn', async () => {
  let world = createWorld();
  for (let turn = 0; turn < 3; turn++) {
    world = stepWorldWithActions(world, world.agents.map(agent => ({ agentId: agent.id, kind: 'rest' })));
  }
  for (const depth of [0, 2, 8]) {
    world.config.memoryDepth = depth;
    const snapshot = JSON.stringify(world);
    const observations = new Map<string, ReturnType<typeof buildObservation>>();
    const policy = new LlmPolicy(env, async (_url, init) => {
      const observation = observationFrom(init);
      observations.set(observation.self.id, observation);
      return completion({ agentId: observation.self.id, kind: observation.self.id === 'ada' ? 'work' : 'rest' });
    });
    const result = await policy.step(world);
    assert.equal(JSON.stringify(world), snapshot, 'retrieval must not advance the input snapshot');
    for (const agent of result.world.agents) {
      const observation = observations.get(agent.id)!;
      assert.equal(observation.snapshotTurn, world.turn);
      assert.equal(observation.turn, world.turn + 1);
      assert.equal(agent.lastDecision!.turn, observation.turn);
      assert.equal(agent.lastDecision!.action, agent.id === 'ada' ? 'work' : 'rest');
      assert.deepEqual(agent.lastDecision!.memoryIds, observation.memories.map(memory => memory.id));
      assert.deepEqual(agent.lastDecision!.scores, observation.memories.map(memory => ({ id: memory.id, score: memory.score })));
    }
  }
});

test('strict action parser rejects malformed, extra, cross-agent and illegal fields', () => {
  const world = createWorld();
  const legal = buildObservation(world.agents[0], world).legalActions;
  assert.deepEqual(parsePolicyAction('{"agentId":"ada","kind":"rest","text":" pause "}', legal), { agentId: 'ada', kind: 'rest', text: 'pause' });
  assert.deepEqual(parsePolicyAction('{"agentId":"ada","kind":"move","targetLocation":"square"}', legal), { agentId: 'ada', kind: 'move', targetLocation: 'square' });
  for (const content of ['not JSON', '```json\n{}\n```', 'null', '[]', '{}',
    '{"agentId":"ben","kind":"rest"}', '{"agentId":"ada","kind":"invite"}',
    '{"agentId":"ada","kind":"rest","extra":true}', '{"agentId":"ada","kind":"rest","targetAgentId":null}',
    '{"agentId":"ada","kind":"move","targetLocation":"cafe"}', '{"agentId":"ada","kind":"talk","targetAgentId":"ben"}',
    JSON.stringify({ agentId: 'ada', kind: 'rest', text: 'x'.repeat(501) })]) {
    assert.throws(() => parsePolicyAction(content, legal), PolicyError, content);
  }
});

test('mock provider actions drive the engine, with bounded requests and cumulative usage', async () => {
  const original = createWorld();
  const before = JSON.stringify(original);
  let calls = 0;
  const policy = new LlmPolicy(env, async (url, init) => {
    calls++;
    assert.equal(url, 'https://api.together.xyz/v1/chat/completions');
    assert.equal(init?.redirect, 'error'); assert.ok(init?.signal);
    const request = JSON.parse(String(init?.body));
    assert.equal(request.max_tokens, MAX_OUTPUT_TOKENS);
    assert.equal(request.stream, false);
    assert.deepEqual(request.response_format, { type: 'json_object' });
    const observation = observationFrom(init);
    assert.equal('agents' in observation, false);
    const action = observation.self.id === 'ada'
      ? { agentId: 'ada', kind: 'move', targetLocation: 'square' }
      : { agentId: observation.self.id, kind: 'rest' };
    return completion({ ...action, text: 'MODEL_INTENT_IS_NOT_ACTUAL_SPEECH' });
  });
  const result = await policy.step(original);
  assert.equal(result.world.turn, 1); assert.equal(result.world.agents[0].location, 'square');
  assert.equal(JSON.stringify(result.world).includes('MODEL_INTENT_IS_NOT_ACTUAL_SPEECH'), false);
  assert.equal(JSON.stringify(original), before);
  assert.deepEqual(result.usage, { calls: 6, inputTokens: 240, outputTokens: 72 });
  assert.equal(calls, 6);
  assert.deepEqual((await policy.step(original)).world, result.world);
  assert.equal(calls, 6, 'identical snapshot retry uses cached paid decisions');
});

test('whole-tick budget checks and corrupt worlds make no provider calls', async () => {
  let calls = 0;
  const policy = new LlmPolicy({ ...env, SIM_LLM_MAX_CALLS: '5' }, async () => { calls++; return completion({}); });
  await assert.rejects(policy.step(createWorld()), errorStatus(429));
  assert.equal(calls, 0);
  for (const value of [null, {}, { ...createWorld(), rng: 'bad' }]) await assert.rejects(policy.step(value), errorStatus(400));
  assert.equal(calls, 0);
  const exact = new LlmPolicy({ ...env, SIM_LLM_MAX_CALLS: '6' }, restFetch);
  const result = await exact.step(createWorld());
  await assert.rejects(exact.step(result.world), errorStatus(429));
  assert.equal(exact.status().calls, 6);
});

test('two-call concurrency, busy rejection and failed-tick decision caching', async () => {
  const world = createWorld();
  const before = JSON.stringify(world);
  const releases: (() => void)[] = [];
  const attempted: string[] = [];
  let active = 0; let peak = 0; let failBen = true;
  const policy = new LlmPolicy({ ...env, SIM_LLM_MAX_CALLS: '7' }, async (_url, init) => {
    const id = observationFrom(init).self.id;
    attempted.push(id); active++; peak = Math.max(active, peak);
    await new Promise<void>(resolve => { releases.push(resolve); });
    active--;
    if (id === 'ben' && failBen) { failBen = false; return new Response('secret upstream body', { status: 429 }); }
    return completion({ agentId: id, kind: 'rest' });
  });
  const first = policy.step(world);
  const rejected = assert.rejects(first, errorStatus(502));
  assert.equal(attempted.length, 2);
  await assert.rejects(policy.step(world), errorStatus(409));
  // Fail first, then let the other in-flight decision finish successfully.
  releases[1](); await new Promise(resolve => setImmediate(resolve)); releases[0]();
  await rejected;
  assert.equal(JSON.stringify(world), before); assert.equal(policy.status().calls, 2);
  const retry = policy.step(world);
  let released = 2;
  while (attempted.length < 7 || active > 0) {
    while (released < releases.length) releases[released++]();
    await new Promise(resolve => setImmediate(resolve));
  }
  assert.equal((await retry).world.turn, 1);
  assert.equal(attempted.filter(id => id === 'ada').length, 1);
  assert.equal(attempted.filter(id => id === 'ben').length, 2);
  assert.equal(peak, 2); assert.equal(policy.status().calls, 7);
});

test('provider failures are sanitized, counted, never retried, and never commit', async () => {
  const mocks: (typeof fetch)[] = [
    async () => { throw new Error(env.SIM_LLM_API_KEY); },
    async () => new Response(env.SIM_LLM_API_KEY, { status: 401 }),
    async () => new Response('{bad'),
    async () => new Response('x'.repeat(65 * 1024)),
    async () => completion({}, { usage: { prompt_tokens: -1, completion_tokens: 2 } }),
    async () => completion({}, { choices: [{ finish_reason: 'length', message: { content: '{}' } }] }),
    async () => completion({ agentId: 'ada', kind: 'fly' }),
  ];
  for (const mock of mocks) {
    const world = createWorld(); const before = JSON.stringify(world);
    const policy = new LlmPolicy(env, mock);
    await assert.rejects(policy.step(world), error => {
      assert.ok(error instanceof PolicyError); assert.equal(error.status, 502);
      assert.equal(error.message.includes(env.SIM_LLM_API_KEY), false); return true;
    });
    assert.equal(JSON.stringify(world), before);
    assert.equal(policy.status().calls, 2);
  }
});

test('30-second timeout aborts calls and releases the tick lock', async context => {
  context.mock.timers.enable({ apis: ['setTimeout'] });
  const signals: AbortSignal[] = [];
  const policy = new LlmPolicy(env, async (_url, init) => {
    signals.push(init!.signal!);
    return new Promise<Response>(() => {});
  });
  const tick = policy.step(createWorld());
  const rejected = assert.rejects(tick, errorStatus(504));
  context.mock.timers.tick(REQUEST_TIMEOUT_MS);
  await rejected;
  assert.equal(signals.length, 2); assert.equal(signals.every(signal => signal.aborted), true);
  assert.equal(policy.status().calls, 2);
  await assert.rejects(policy.step({}), errorStatus(400), 'timeout released the tick lock');
  context.mock.timers.reset();
});

test('HTTP status, validation, origin restrictions, body cap and single tick guard', async () => {
  for (const origin of ['http://localhost:5173', 'http://127.0.0.1:5174', 'http://localhost:4173']) assert.equal(allowedOrigin(origin), true);
  for (const origin of ['null', 'https://evil.example', 'http://localhost.evil:5173', 'http://localhost:3000', 'http://localhost:5173/path', 'http://user@localhost:5173']) assert.equal(allowedOrigin(origin), false);
  const releases: (() => void)[] = [];
  const policy = new LlmPolicy(env, async (_url, init) => {
    await new Promise<void>(resolve => { releases.push(resolve); });
    return completion({ agentId: observationFrom(init).self.id, kind: 'rest' });
  });
  const server = createSimulationServer(policy);
  server.listen(0, '127.0.0.1'); await once(server, 'listening');
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  const post = (body: string, headers: Record<string, string> = {}) => fetch(`${base}/api/step`, { method: 'POST', headers: { 'Content-Type': 'application/json', ...headers }, body });
  try {
    const status = await fetch(`${base}/api/status`);
    assert.deepEqual(await status.json(), policy.status());
    assert.equal(status.headers.get('access-control-allow-origin'), null);
    assert.equal((await post('{}', { Origin: 'https://evil.example' })).status, 403);
    const badHostStatus = await new Promise<number | undefined>((resolve, reject) => {
      const request = httpRequest(`${base}/api/status`, { headers: { Host: 'evil.example' } }, response => {
        response.resume(); resolve(response.statusCode);
      });
      request.on('error', reject); request.end();
    });
    assert.equal(badHostStatus, 403);
    const preflight = await fetch(`${base}/api/step`, { method: 'OPTIONS', headers: { Origin: 'http://localhost:5173' } });
    assert.equal(preflight.status, 204); assert.equal(preflight.headers.get('access-control-allow-origin'), 'http://localhost:5173');
    assert.equal((await post('oops')).status, 400);
    assert.equal((await post('{}')).status, 400);
    assert.equal((await post('{"world":{}}')).status, 400);
    assert.equal((await post('{}', { 'Content-Type': 'text/plain' })).status, 415);
    assert.equal((await post('x'.repeat(MAX_BODY_BYTES + 1))).status, 413);
    assert.equal(policy.status().calls, 0);
    const body = JSON.stringify({ world: createWorld() });
    const pending = post(body);
    while (releases.length < 2) await new Promise(resolve => setImmediate(resolve));
    assert.equal((await post(body)).status, 409);
    let released = 0;
    while (released < 6) {
      while (released < releases.length) releases[released++]();
      await new Promise(resolve => setImmediate(resolve));
    }
    const response = await pending;
    assert.equal(response.status, 200);
    const result = await response.json();
    assert.equal(result.world.turn, 1); assert.equal(result.usage.calls, 6);
  } finally { server.closeAllConnections(); await new Promise<void>(resolve => server.close(() => resolve())); }
});
