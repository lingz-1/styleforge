import test from 'node:test'
import assert from 'node:assert/strict'
import { readTaskStream } from '../src/services/task-stream.js'

function stream(text) {
  return new ReadableStream({
    start(controller) {
      for (const byte of new TextEncoder().encode(text)) controller.enqueue(Uint8Array.of(byte))
      controller.close()
    },
  })
}

test('UTF-8, heartbeat and completed payload survive arbitrary chunk boundaries', async () => {
  const updates = []
  const response = await readTaskStream(stream(
    'id: 1\nevent: stage\ndata: "审校"\n\n: keep-alive\n\n' +
    'id: 2\nevent: delta\ndata: "鞋👟"\n\nid: 3\nevent: result\ndata: {"run_id":"r"}\n\n'
  ), (kind, data) => updates.push([kind, data]))
  assert.deepEqual(updates, [['stage', '审校'], ['delta', '鞋👟']])
  assert.equal(response.data.run_id, 'r')
})

test('truncated stream and missing event must not yield a completed task', async () => {
  await assert.rejects(readTaskStream(stream('id: 1\nevent: result\n'), () => {}))
  await assert.rejects(readTaskStream(stream('id: 2\nevent: result\ndata: {}\n\n'), () => {}))
})

test('explicit task failures are terminal', async () => {
  const result = await readTaskStream(stream('id: 1\nevent: error\ndata: {"status":409}\n\n'), () => {})
  assert.equal(result.error.status, 409)
})
