<template>
  <BaseImage :src="source" :preview-src-list="previewSrcList && source ? [source] : []">
    <template v-for="(_, name) in $slots" #[name]="props">
      <slot :name="name" v-bind="props || {}" />
    </template>
  </BaseImage>
</template>

<script setup>
import { ref, watch } from 'vue'
import { ElImage as BaseImage } from 'element-plus'
import { apiFetch, getToken } from '../services/auth.js'

const props = defineProps({ src: String, previewSrcList: Array })
const source = ref('')
watch(() => props.src, async (path, _, cleanup) => {
  if (!path?.startsWith('/api/') || !getToken()) {
    source.value = path || ''
    return
  }
  let active = true
  let url
  source.value = ''
  cleanup(() => {
    active = false
    if (url) URL.revokeObjectURL(url)
  })
  try {
    const response = await apiFetch(path)
    if (!response.ok) return
    const blob = await response.blob()
    if (active) {
      url = URL.createObjectURL(blob)
      source.value = url
    }
  } catch {
    // Never fall back to an unauthenticated request.
  }
}, { immediate: true })
</script>
