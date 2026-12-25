<template>
  <section class="recovery" aria-label="任务恢复">
    <div class="head">
      <h2>任务恢复</h2>
      <span v-if="queue">待重试 {{ queue.waiting }} · 死信 {{ queue.dead }}</span>
      <el-button size="small" :loading="loading" @click="load">刷新任务</el-button>
    </div>
    <el-alert v-if="error" :title="error" type="error" :closable="false" />
    <el-alert v-if="queue?.alert" role="alert" type="warning" :closable="false"
      :title="queue.dead ? '有任务进入死信队列，请修复原因后重新入队。' : '近 5 分钟有至少 3 项未恢复故障，请检查模型和服务状态。'" />
    <p v-if="queue && !queue.items.length">当前没有待处理的故障。</p>
    <p v-if="queue?.items.length">重试使用原始请求和已保存的步骤，不重用设备定位。仅列出最近 100 项。</p>
    <article v-for="job in queue?.items || []" :key="job.job_id">
      <div class="body">
        <strong>{{ job.request }}</strong>
        <p>{{ job.state === 'dead' ? '死信' : '待重试' }} · {{ reasons[job.fault] || job.fault }}
          · 已执行 {{ job.attempts }} 次 · 已完成 {{ job.completed_steps }} 步 · {{ new Date(job.updated_at).toLocaleString() }}</p>
      </div>
      <div>
        <el-button v-if="job.state === 'waiting'" :disabled="!!busy || !!job.wait_seconds"
           :loading="busy === job.job_id" @click="act(job, 'retry')">
           {{ job.wait_seconds ? '等待重试' : '重试' }}
        </el-button>
        <el-button v-else :disabled="!!busy" @click="act(job, 'requeue')">重新入队</el-button>
        <el-button :disabled="!!busy" @click="act(job, 'dismiss')">移除</el-button>
      </div>
    </article>
    <el-alert v-if="message" :title="message" type="info" @close="message = ''" />
  </section>
</template>

<script setup>
import { ref, onMounted, onBeforeUnmount } from 'vue'
import { ElMessageBox } from 'element-plus'
import { getRecoveryQueue, updateRecoveryJob } from '../services/api'
import { getUserId } from '../services/user'

const queue = ref(null)
const loading = ref(false)
const busy = ref('')
const message = ref('')
const error = ref('')
const reasons = {
  interrupted: '执行中断', timeout: '请求超时', access_denied: '权限或密钥异常',
  rate_limit: '服务限流', network: '网络异常', unavailable: '服务不可用',
  upstream: '上游故障', budget: '预算用尽', circuit_open: '服务熔断', partial: '部分任务失败',
  validation: '参数校验失败', internal: '内部错误', invalid_response: '模型响应异常',
}
let timer
let revision = 0
async function load() {
  const id = ++revision
  loading.value = true
  try {
    const { data } = await getRecoveryQueue(getUserId())
    if (id === revision) { queue.value = data; error.value = '' }
  } catch {
    if (id === revision) error.value = '暂时无法读取恢复队列，请检查服务和身份。'
  } finally { if (id === revision) loading.value = false }
}
async function act(job, action) {
  if (action !== 'requeue') {
    const prompt = action === 'retry' ? '重试可能再次请求模型或外部工具，确认继续？' : '移除后将无法从队列恢复，确认移除？'
    try { await ElMessageBox.confirm(prompt, '任务恢复') } catch { return }
  }
  busy.value = job.job_id
  try {
    const { data } = await updateRecoveryJob(getUserId(), job.job_id, action)
    message.value = data.result?.summary || (action === 'requeue' ? '已重新入队，点击重试执行。' : '操作完成')
  } catch (e) {
    message.value = e.response?.status === 409 ? '任务状态已变化，请刷新后重试。' : '操作未完成，请查看最新任务状态。'
  } finally { busy.value = ''; await load() }
}
onMounted(() => { load(); timer = window.setInterval(load, 15000) })
onBeforeUnmount(() => window.clearInterval(timer))
</script>

<style scoped>
.recovery { background: var(--el-bg-color); padding: 20px; border-radius: 16px; margin: 16px 0; }
.head, article { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
h2, .body { flex: 1; margin: 0; min-width: 160px; font-size: 17px; overflow-wrap: anywhere; }
p, span { color: var(--el-text-color-secondary); font-size: 13px; }
article { border-top: 1px solid var(--el-border-color-lighter); padding-top: 14px; }
.el-alert { margin-top: 12px; }
</style>
