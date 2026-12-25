// POST event stream. Each server event contains a single JSON data line.
export async function readTaskStream(body, onProgress) {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let pending = ''
  let lastId = 0
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) throw new Error('任务流提前结束')
      pending += decoder.decode(value, { stream: true })
      const frames = pending.split(/\r?\n\r?\n/)
      pending = frames.pop()
      for (const frame of frames) {
        if (!frame || frame.startsWith(':')) continue
        const id = Number(/^id: (\d+)/m.exec(frame)?.[1])
        const kind = /^event: (\w+)/m.exec(frame)?.[1]
        if (id !== ++lastId) throw new Error('任务事件序号不连续')
        const data = JSON.parse(/^data: (.+)$/m.exec(frame)?.[1])
        if (kind === 'result') return { data }
        if (kind === 'error') return { error: data }
        if (kind === 'stage' || kind === 'delta') onProgress(kind, data)
      }
    }
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}
