<template>
  <el-card class="models">
    <template #header><strong>模型 API</strong></template>
    <p v-if="!config">{{ feedback || '正在读取配置…' }}</p>
    <template v-else>
      <el-radio-group v-model="kind" :disabled="busy" @change="fill">
        <el-radio-button value="vision">视觉模型</el-radio-button>
        <el-radio-button value="text">文本模型</el-radio-button>
        <el-radio-button value="vision_backup">备用视觉</el-radio-button>
        <el-radio-button value="text_backup">备用文本</el-radio-button>
      </el-radio-group>
      <p v-if="kind.endsWith('_backup')">保存即授权在主模型临时故障时，将同一请求发送给该备用服务。仅选择可信服务，恢复默认可关闭备用。</p>
      <p>{{ kind.startsWith('vision') ? '识别衣物图片、提取属性' : '处理语义路由和穿搭对话' }} · {{ config[kind].custom ? '已自定义' : '项目默认' }}</p>
      <el-form label-position="top" :disabled="busy" @submit.prevent>
        <el-form-item label="服务地址（OpenAI 兼容）">
          <el-select v-model="form.base_url" @change="switchEndpoint">
            <el-option v-for="url in config.endpoints" :key="url" :value="url" :label="url" />
          </el-select>
        </el-form-item>
        <el-form-item label="模型名称">
          <el-input v-model.trim="form.model" placeholder="填写服务商提供的模型 ID" maxlength="128" />
        </el-form-item>
        <el-form-item label="API Key">
          <el-input v-model="form.api_key" type="password" autocomplete="new-password"
                    :disabled="form.clear_key" :placeholder="keyHint" />
          <el-checkbox v-if="kind.startsWith('vision') && form.base_url !== openAI" v-model="form.clear_key"
                       @change="form.api_key = ''">不使用密钥</el-checkbox>
        </el-form-item>
        <p>测试将发送{{ kind.startsWith('vision') ? '一张纯色测试图' : '一条简短测试消息' }}，可能产生费用。保存后本机服务的后续请求将使用该模型。</p>
        <el-button :disabled="!ready" :loading="action === 'test'" @click="run('test')">测试连接</el-button>
        <el-button type="primary" :disabled="!ready" :loading="action === 'save'" @click="run('save')">保存并启用</el-button>
        <el-button :disabled="!config[kind].custom" @click="run('reset')">恢复默认</el-button>
      </el-form>
      <el-alert v-if="feedback" :type="failed ? 'error' : 'success'" :title="feedback" :closable="false" />
    </template>
  </el-card>
</template>

<script setup>
import { ref, reactive, computed, onMounted, watch } from 'vue'
import { modelSettings } from '../services/api'
const openAI = 'https://api.openai.com/v1'
const config = ref(null)
const kind = ref('vision')
const action = ref('')
const busy = computed(() => !!action.value)
const feedback = ref('')
const failed = ref(false)
const form = reactive({ base_url: '', model: '', api_key: '', clear_key: false })
const ready = computed(() => !!(form.base_url && form.model))
const keyHint = computed(() => {
  const current = config.value[kind.value]
  if (current.base_url === form.base_url && current.has_key) return '已配置，留空保留原密钥'
  if (form.base_url === openAI && config.value.openai_key) return '留空使用服务端 OPENAI_API_KEY'
  return '输入当前服务的密钥'
})
watch(form, () => { feedback.value = '' }, { flush: 'sync' })
function fill() {
  const { base_url, model } = config.value[kind.value]
  Object.assign(form, { base_url, model, api_key: '', clear_key: false })
  feedback.value = ''
}
function switchEndpoint(url) {
  form.api_key = ''
  form.clear_key = false
  form.model = url === config.value[kind.value].base_url ? config.value[kind.value].model
    : url === openAI ? 'gpt-4o-mini' : ''
}
async function run(task) {
  action.value = task
  feedback.value = ''
  failed.value = false
  try {
    const { data } = await modelSettings(task, { kind: kind.value, ...form })
    if (task === 'test') feedback.value = '连接和模型响应验证通过，配置尚未更改'
    else {
      config.value = data
      fill()
      if (task !== 'load') feedback.value = task === 'save' ? '配置已启用' : '已恢复项目默认配置'
    }
  } catch (e) {
    failed.value = true
    const detail = e.response?.data?.detail
    feedback.value = typeof detail === 'string' ? detail : '操作失败，请检查模型配置和本机服务'
  } finally { action.value = '' }
}
onMounted(() => run('load'))
</script>

<style scoped>
.models { max-width: 560px; margin-top: 18px; }
p { color: var(--el-text-color-secondary); font-size: 13px; line-height: 1.6; }
.el-alert { margin-top: 14px; }
</style>
