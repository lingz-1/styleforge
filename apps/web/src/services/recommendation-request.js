const COUNT_PATTERNS = [
  { count: 3, pattern: /(?:三|3)\s*(?:套|身|组|个(?:方案|搭配))/i },
  { count: 2, pattern: /(?:两|二|2)\s*(?:套|身|组|个(?:方案|搭配))/i },
  { count: 1, pattern: /(?:一|1)\s*(?:套|身|组|个(?:方案|搭配))/i },
]

const sleep = (duration) => new Promise((resolve) => setTimeout(resolve, duration))

export function requestedResultCount(request) {
  const text = String(request || '').trim()
  for (const { count, pattern } of COUNT_PATTERNS) {
    if (pattern.test(text)) return count
  }
  if (/(?:几|多)\s*(?:套|身|组|个(?:方案|搭配))/.test(text)) return 3
  return 3
}

export function formatElapsedDuration(durationMs) {
  const milliseconds = Number(durationMs)
  if (!Number.isFinite(milliseconds) || milliseconds < 0) return ''
  if (milliseconds < 1000) return '< 1 秒'
  const seconds = milliseconds / 1000
  if (seconds < 60) return `${seconds.toFixed(1)} 秒`
  const minutes = Math.floor(seconds / 60)
  const remaining = Math.floor(seconds % 60)
  return `${minutes} 分 ${remaining} 秒`
}

export function isRequestTimeout(error) {
  return ['ECONNABORTED', 'ETIMEDOUT'].includes(error?.code)
    || /timeout|超时/i.test(String(error?.message || ''))
}

export async function waitForPersistedAssistant({
  getSession,
  userId,
  sessionId,
  previousAssistantCount,
  isCurrent = () => true,
  intervalMs = 2000,
  timeoutMs = 180000,
  sleepFn = sleep,
}) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline && isCurrent()) {
    try {
      const response = await getSession(userId, sessionId)
      const assistants = (response.data.messages || [])
        .filter((message) => message.role === 'assistant')
      if (assistants.length > previousAssistantCount) {
        return assistants[assistants.length - 1]
      }
    } catch {
      // Keep polling across a transient session-read failure.
    }
    await sleepFn(intervalMs)
  }
  return null
}

export async function waitForPersistedTask({
  getTaskRequest,
  userId,
  idempotencyKey,
  isCurrent = () => true,
  intervalMs = 2000,
  timeoutMs = 180000,
  sleepFn = sleep,
}) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline && isCurrent()) {
    try {
      const response = await getTaskRequest(userId, idempotencyKey)
      const task = response.data || {}
      if (!isCurrent()) return null
      if ((task.user_id && task.user_id !== userId) ||
          (task.idempotency_key && task.idempotency_key !== idempotencyKey)) {
        return { status: 'failed', error: '恢复结果与当前请求不匹配' }
      }
      if (task.response) return { status: 'completed', payload: task.response }
      // The workflow commits before the HTTP wrapper stores its full response.
      // Recover the same terminal snapshot as POST replay, without resubmitting.
      if (task.run_id && task.result &&
          ['completed', 'infeasible', 'needs_clarification'].includes(task.status)) {
        return {
          status: 'completed',
          payload: {
            run_id: task.run_id, user_id: userId, request: task.request,
            task_type: task.task_type, status: task.status, result: task.result,
            context_pack: task.context_pack, diagnostics: task.diagnostics,
            image_endpoint_template: '/items/{item_id}/image',
            recovered_from_task_run: true,
          },
        }
      }
      if (task.status === 'failed') {
        return { status: 'failed', error: task.error_message || '任务执行失败' }
      }
    } catch (error) {
      if (error?.status && error.status !== 404 && !error.retryable) throw error
    }
    await sleepFn(intervalMs)
  }
  return null
}
