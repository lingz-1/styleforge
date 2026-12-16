<script setup>
import { ref, computed, watch } from 'vue'
import TaskResultView from '../src/components/TaskResultView.vue'
import { gapSummary } from '../src/components/customerText.js'

const {pack,photos,seed} = window.reviewData
const {role,version,rows} = pack
if (pack.closets) for (const r of rows) r.items = pack.closets[r.closet]
const key = 'sf-'+role+version
const labels = {strict_pass:'满足要求',quality_weak_but_completed:'完成但一般',hard_failure:'硬性失败',cannot_determine:'无法判断'}
const saved = ref('本机自动保存')
let existing = {}, cursor
try {
  existing = JSON.parse(localStorage.getItem(key) || '{}')
  cursor = localStorage.getItem(key+'.cursor')
} catch { saved.value = '本机存储异常，请导出备份' }
const answers = ref({...seed,...existing})
const index = ref(Math.max(0,rows.findIndex(r=>cursor ? r.id===cursor : !(answers.value[r.id]?.label || answers.value[r.id]?.note))))
const row = computed(()=>rows[index.value])
const replayTitle = computed(() => {
  if (pack.calibration) return rows.length === 36 ? '盲评 · 主评' : '盲评 · 独立复评'
  if (role === 'public582_regression78') {
    if (row.value.id.startsWith('X')) return '场景专项 · 模拟活动与天气'
    if (row.value.id.startsWith('E')) return '活动专项 · 网页摘要与模拟天气'
  }
  if (role === 'public582_special') return '情境专项 · 模拟活动及天气 · 基准日 2026年12月15日'
  if (!pack.closets) return '对话回放'
  return '开发集回放 · ' + (row.value.items.length === 582 ? '公共衣橱' : '小衣橱边界测试')
})
const answer = computed(()=>answers.value[row.value.id] || {})
function complete(r) {
  const a = answers.value[r.id]
  if (!a?.label) return false
  if (!pack.calibration) return true
  return (a.label==='strict_pass' || !!a.note?.trim()) &&
    r.checks.every(c=>['pass','fail','insufficient_evidence'].includes(a.checks?.[c.id])) &&
    r.dims.every(d=>Number.isInteger(a.dims?.[d.id]) && a.dims[d.id]>=1 && a.dims[d.id]<=10)
}
const count = computed(()=>rows.filter(complete).length)
function update(change) {
  answers.value[row.value.id] = {checks:{},dims:{},label:'',note:'',...answer.value,...change}
}
watch(answers,()=>{
  try {
    localStorage.setItem(key,JSON.stringify(answers.value))
    saved.value = '本机已保存'
  } catch { saved.value = '保存失败，请导出备份' }
},{deep:true,flush:'sync'})
watch(index,()=>{
  window.scrollTo(0,0)
  try { localStorage.setItem(key+'.cursor',row.value.id) } catch {}
},{immediate:true})
function download() {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([JSON.stringify({role,version,answers:answers.value},null,2)],{type:'application/json'}))
  a.download = role+'_draft.json'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),2000)
}
async function restore(event) {
  const file = event.target.files[0]
  if (!file) return
  event.target.value = ''
  try {
    const d = JSON.parse(await file.text())
    if (d.role!==role || d.version!==version || !Object.entries(d.answers).length ||
        !Object.entries(d.answers).every(([id,a])=>rows.some(r=>r.id===id) && typeof a.note==='string' && (!a.label || Object.hasOwn(labels,a.label)))) throw Error()
    if (confirm('用文件中的记录覆盖对应编号的评价？其余编号会保留。')) answers.value={...answers.value,...d.answers}
  } catch { alert('无法导入，请检查文件内容与评估版本。') }
}
const gallery = ref(null)
const detail = ref(null)
const candidate = computed(()=>row.value.turns[0].business_result.candidate_item)
const item = id=>row.value.items.find(i=>i.item_id===id) || (candidate.value?.item_id===id ? candidate.value : null)
const name = id=>item(id)?.visual_inference?.description || item(id)?.name || '单品信息缺失'
const sources = new Map()
function photo(id) {
  const title = name(id).slice(0,12).replace(/[<>&]/g,'')
  const src = photos[id] || 'data:image/svg+xml,'+encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="250" height="160"><rect width="100%" height="100%" fill="#f5f3ed"/><g fill="#556658" font-size="15" text-anchor="middle"><text x="125" y="74">${title}</text><text x="125" y="101" font-size="13">暂无实拍</text></g></svg>`)
  sources.set(src,id)
  return src
}
function inspect(e) {
  const src = e.target.closest('.el-image')?.querySelector('img')?.getAttribute('src')
  if (src && sources.has(src)) open(sources.get(src))
}
function open(id) {
  detail.value = id
  gallery.value.showModal()
}
</script>

<template>
  <nav>
    <b>StyleForge</b><span>{{ replayTitle }}</span>
    <button @click="$refs.file.click()">导入</button>
    <input ref="file" hidden type="file" accept=".json" @change="restore">
    <button class="primary" @click="download">导出评价</button>
  </nav>
  <main>
    <div class="thread" :key="row.id" @click="inspect">
      <div class="line"><h2>穿搭助手</h2><button @click="open(null)">查看衣橱 · {{ row.items.length }} 件</button></div>
      <div v-for="(m,i) in row.history" :key="i" :class="['bubble',m.role]">{{ m.content }}</div>
      <div v-if="row.selected?.length">
        <small>{{ row.task==='outfit_modify'?'调整前的搭配':'已选单品' }}</small>
        <div class="strip"><button v-for="id in row.selected" :key="id" @click="open(id)"><img :src="photo(id)" :alt="name(id)"></button></div>
      </div>
      <button v-if="candidate?.name" class="purchase" @click="open(candidate.item_id)">待购商品 · {{ candidate.name }}</button>
      <template v-for="t in row.turns" :key="t.turn">
        <div class="bubble user">{{ t.user_request }}</div>
        <div class="bubble assistant">{{ row.task==='wardrobe_gap' && t.assistant_status==='completed' ? gapSummary(t.business_result) : t.business_result.message || t.business_result.summary || t.business_result.clarification_question || (t.assistant_status==='completed' ? '已完成' : '本轮未完成') }}</div>
        <TaskResultView v-if="t.assistant_status==='completed'" :image-resolver="photo"
          :payload="{task_type:row.task,status:t.assistant_status,result:t.business_result,request:t.user_request}" @select-item="open"/>
      </template>
      <small>已到对话末尾 · 本页回放原始回复，无法发送新消息</small>
    </div>
    <aside :key="row.id">
      <div class="line"><strong>{{ row.id }} · 整体评价</strong><small>已评 {{ count }} / {{ rows.length }}</small></div>
      <progress :value="count" :max="rows.length"/>
      <section v-if="pack.calibration" class="criteria">
        <small>结合左侧对话和衣橱，只判断可核实的信息。无法确认时选“证据不足”。进度只计填完整的条目。</small>
        <details v-if="row.context?.length"><summary>参考资料</summary>
          <p v-for="text in row.context" :key="text">{{ text }}</p>
        </details>
        <strong>逐项检查</strong>
        <label v-for="c in row.checks" :key="c.id">{{ c.text }}
          <select :value="answer.checks?.[c.id] || ''" @change="update({checks:{...answer.checks,[c.id]:$event.target.value}})">
            <option value="">请选择</option><option value="pass">符合</option><option value="fail">不符合</option><option value="insufficient_evidence">证据不足</option>
          </select>
        </label>
        <strong>质量评分</strong>
        <small>1–3 明显不适用，4–5 有较大缺口，6–7 基本可用，8–9 表现好，10 非常出色。</small>
        <label v-for="d in row.dims" :key="d.id">{{ d.text }}
          <select :value="answer.dims?.[d.id] || ''" @change="update({dims:{...answer.dims,[d.id]:Number($event.target.value)}})">
            <option value="">请选择</option><option v-for="n in 10" :key="n" :value="n">{{ n }} 分</option>
          </select>
        </label>
        <strong>总体判断</strong>
      </section>
      <div class="choices">
        <button v-for="(text,k) in labels" :key="k" :aria-pressed="answer.label===k" @click="update({label:answer.label===k?'':k})">{{ text }}</button>
      </div>
      <textarea :value="answer.note" :placeholder="pack.calibration ? '未满足要求或无法判断时，写一句原因' : '写下你的感受或问题（选填）'" aria-label="评价备注" @input="update({note:$event.target.value})"/>
      <small>{{ saved }}</small>
      <div class="choices">
        <button :disabled="!index" @click="index--">上一条</button>
        <button v-if="index<rows.length-1" class="primary" @click="index++">下一条 →</button>
        <button v-else class="primary" @click="download">导出评价</button>
      </div>
      <div class="numbers"><button v-for="(r,i) in rows" :key="r.id" :title="r.id" :class="{rated:complete(r),noted:answers[r.id]?.note,active:i===index}" @click="index=i">{{ i+1 }}</button></div>
      <small>浅绿为已评，圆点表示有备注</small>
    </aside>
  </main>
  <dialog ref="gallery">
    <div class="line"><strong>{{ detail?'单品详情':'本次衣橱' }}</strong><button @click="gallery.close()">关闭 ×</button></div>
    <template v-if="detail">
      <img class="large" :src="photo(detail)" :alt="name(detail)">
      <h3>{{ name(detail) }}</h3>
      <p v-if="detail===candidate?.item_id">待购商品，尚未加入衣橱</p>
      <template v-else><p>{{ item(detail)?.name }}</p><p>{{ item(detail)?.description }}</p></template>
      <button @click="detail=null">查看全部单品</button>
    </template>
    <div v-else class="gallery"><button v-for="i in row.items" :key="i.item_id" @click="detail=i.item_id"><img loading="lazy" :src="photo(i.item_id)">{{ name(i.item_id) }}</button></div>
  </dialog>
</template>

<style>
@import './review.css';
.criteria { display:grid; gap:10px; margin:12px 0; line-height:1.5 }
.criteria label { display:grid; grid-template-columns:1fr auto; align-items:center; gap:8px; font-size:13px }
.criteria select { padding:6px; border:1px solid #cfd8d3; border-radius:8px; background:#fff; color:#243b32 }
.criteria summary { color:#25624b; cursor:pointer }
.criteria p { font-size:13px }
</style>
