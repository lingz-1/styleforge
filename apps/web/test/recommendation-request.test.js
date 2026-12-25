import assert from 'node:assert/strict'
import test from 'node:test'

import {
  formatElapsedDuration,
  requestedResultCount,
  waitForPersistedTask,
} from '../src/services/recommendation-request.js'

test('defaults an unspecified recommendation request to three results', () => {
  assert.equal(requestedResultCount('我明天去看中国古画展，怎么穿'), 3)
})

test('preserves an explicitly requested result count', () => {
  assert.equal(requestedResultCount('只要一套通勤搭配'), 1)
  assert.equal(requestedResultCount('给我两套方案'), 2)
  assert.equal(requestedResultCount('给我 3 套不同搭配'), 3)
  assert.equal(requestedResultCount('给我几套选择'), 3)
})

test('formats completed request duration for the chat result', () => {
  assert.equal(formatElapsedDuration(240), '< 1 秒')
  assert.equal(formatElapsedDuration(12_345), '12.3 秒')
  assert.equal(formatElapsedDuration(68_900), '1 分 8 秒')
  assert.equal(formatElapsedDuration(undefined), '')
})

test('recovers terminal snapshots before the response envelope is available', async () => {
  const snapshot = { run_id: 'r', status: 'needs_clarification', result: { message: '哪一套？' } }
  const output = await waitForPersistedTask({
    getTaskRequest: async () => ({ data: snapshot }),
    userId: 'owner', idempotencyKey: 'original', timeoutMs: 100, intervalMs: 0,
  })
  assert.equal(output.payload.status, 'needs_clarification')
  assert.equal(output.payload.recovered_from_task_run, true)
  assert.equal(output.payload.result.message, '哪一套？')
})

test('rejects a response for a different idempotency key', async () => {
  const output = await waitForPersistedTask({
    getTaskRequest: async () => ({ data: { idempotency_key: 'other', response: {} } }),
    userId: 'owner', idempotencyKey: 'original',
  })
  assert.equal(output.status, 'failed')
})

test('recovers a timed-out task by idempotency key', async () => {
  let calls = 0
  const recovered = await waitForPersistedTask({
    getTaskRequest: async (_userId, key) => {
      assert.equal(key, 'request-1')
      calls += 1
      return {
        data: calls === 1
          ? { status: 'running' }
          : { status: 'completed', response: { run_id: 'run-1', status: 'completed' } },
      }
    },
    userId: 'u',
    idempotencyKey: 'request-1',
    intervalMs: 0,
    timeoutMs: 1000,
    sleepFn: async () => {},
  })
  assert.deepEqual(recovered, {
    status: 'completed',
    payload: { run_id: 'run-1', status: 'completed' },
  })
  assert.equal(calls, 2)
})
