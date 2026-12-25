<template>
  <section v-if="payload" class="result-block">
    <section v-if="payload.task_type !== 'wardrobe_gap'" class="result-head block">
      <div>
        <span class="task-chip">{{ taskLabel }}</span>
        <h2>{{ resultTitle }}</h2>
        <p>运行 {{ payload.run_id }} · {{ statusLabel }}</p>
      </div>
      <div class="metric"><strong>{{ displayLlmCalls }}</strong><span>次模型调用</span></div>
    </section>

    <section v-if="wardrobeRetrieval.calls" class="retrieval-status block">
      <div>
        <strong>衣橱检索</strong>
        <span>{{ wardrobeRetrieval.calls }} 次 · {{ retrievalModeLabel }} · {{ wardrobeRetrieval.total_duration_ms || 0 }} ms</span>
      </div>
      <span v-if="wardrobeRetrieval.degraded_calls" class="retrieval-degraded">
        {{ wardrobeRetrieval.degraded_calls }} 次检索发生降级
      </span>
      <span v-else-if="wardrobeRetrieval.semantic_used" class="retrieval-ready">语义检索正常</span>
      <span v-else class="retrieval-keyword">本次使用关键词检索</span>
    </section>

    <el-alert
      v-if="needsClarification"
      :title="result.clarification_question || '需要补充信息后才能继续。'"
      type="warning"
      show-icon
      :closable="false"
      class="block"
    />

    <template v-if="payload.task_type === 'wardrobe_lookup'">
      <section v-for="group in lookupGroups" :key="group.title" class="block">
        <h3>{{ group.title }} · {{ group.items.length }} 件</h3>
        <div class="image-grid">
          <button v-for="item in group.items" :key="item.item_id" type="button"
                  class="image-cell clickable" @click="emit('select-item', item.item_id)">
            <el-image :src="itemImage(item.item_id)" fit="cover" />
            {{ item.name || item.item_id }}
            <div v-for="(detail, index) in item.conditions" :key="index">
              {{ detail.condition }} · {{ detail.status === 'conflict' ? '证据冲突，待确认' : conditionLabels[detail.state] }}
              <small v-if="detail.status === 'conflict'">
                {{ detail.evidence.map(e => e.values.join('、')).join(' / ') }}
              </small>
              <span v-if="detail.state === 'different' && detail.values">（{{ detail.values.join('、') }}）</span>
            </div>
          </button>
        </div>
      </section>
    </template>
    <section v-if="needsClarification && result.anchor_candidates?.length" class="block">
      <p>选择一件单品，再发送补充说明</p>
      <div class="image-grid">
        <button v-for="item in result.anchor_candidates" :key="item.item_id" type="button"
                class="image-cell clickable" @click="emit('select-item', item.item_id)">
          <el-image :src="itemImage(item.item_id)" fit="cover" />
          {{ item.color }} {{ item.name || item.item_id }}
        </button>
      </div>
    </section>

    <section v-if="isRecommend && weatherFacts" class="weather-facts block">
      <div class="weather-main">
        <span class="weather-label">天气上下文 · {{ weatherSourceLabel }}</span>
        <strong v-if="weatherFacts.status === 'available'">
          {{ weatherLocation }} · {{ weatherWindow }}
          <span v-if="weatherFacts.default_applied" class="weather-badge">近 3 天默认窗口</span>
        </strong>
        <strong v-else>天气暂不可用，Agent 工作流已继续按衣橱事实处理</strong>
        <div class="temp-unit-switch" role="group" aria-label="温度单位切换">
          <button type="button" :class="{ active: tempUnit === 'celsius' }" @click="setTempUnit('celsius')">°C</button>
          <button type="button" :class="{ active: tempUnit === 'fahrenheit' }" @click="setTempUnit('fahrenheit')">°F</button>
        </div>
      </div>
      <div class="weather-body">
        <template v-if="weatherFacts.status === 'available'">
          <div v-if="weatherDays.length" class="weather-days">
            <div v-for="day in weatherDays" :key="day.date" class="weather-day">
              <strong>{{ day.date.slice(5) }}</strong>
              <span class="weather-icon" :title="day.condition">{{ weatherIcon(day.weather_code) }} {{ day.condition }}</span>
              <span>{{ formatTemp(day.temperature_min_c) }}–{{ formatTemp(day.temperature_max_c) }}</span>
              <span>体感 {{ formatTemp(day.feels_like_c) }} · 降水 {{ day.precipitation_probability_percent }}% · 风 {{ day.wind_speed_kmh }} km/h</span>
              <div v-if="day.key_periods && day.key_periods.length" class="weather-periods">
                <span v-for="period in day.key_periods" :key="period.label" class="weather-period">
                  {{ period.label }}：体感 {{ formatTemp(period.feels_like_c) }} · 降水 {{ period.precipitation_probability_percent }}% · 风 {{ period.wind_speed_kmh }} km/h<template v-if="period.uv_index_max != null"> · UV{{ Math.round(period.uv_index_max) }}</template>
                </span>
              </div>
              <span class="weather-hint">💡 {{ weatherHint(day) }}</span>
            </div>
          </div>
          <dl v-else>
            <div><dt>温度</dt><dd>{{ formatTemp(weatherFacts.temperature_min_c) }}–{{ formatTemp(weatherFacts.temperature_max_c) }}</dd></div>
            <div><dt>体感</dt><dd>{{ formatTemp(weatherFacts.feels_like_c) }}</dd></div>
            <div><dt>降水概率</dt><dd>{{ weatherFacts.precipitation_probability_percent }}%</dd></div>
            <div><dt>风速</dt><dd>{{ weatherFacts.wind_speed_kmh }} km/h</dd></div>
          </dl>
          <small v-if="weatherLocationNote" class="weather-note">{{ weatherLocationNote }}</small>
        </template>
        <small v-else>{{ weatherFacts.error_message }}</small>
      </div>
    </section>

    <section v-if="isRecommend && planningNotes.length" class="block planning-block">
      <div class="section-heading"><h3>搭配规划</h3><span>Agent 决策依据</span></div>
      <article class="planning-card">
        <div v-for="note in planningNotes" :key="note.type + note.text" class="plan-tool" :class="'plan-fact ' + note.type">
          <strong>{{ note.label }}</strong>
          <span>{{ note.text }}</span>
        </div>
      </article>
    </section>

    <el-alert
      v-if="isRecommend && recommendSatisfaction && recommendSatisfaction.status !== 'fully_satisfied'"
      :title="recommendSatisfaction.title"
      :description="recommendSatisfaction.description"
      :type="recommendSatisfaction.status === 'not_satisfied' ? 'error' : 'warning'"
      show-icon
      :closable="false"
      class="block"
    />

    <section v-if="isRecommend" class="block">
      <div class="section-heading"><h3>衣橱搭配方案</h3><span>{{ recommendOutfits.length }} 套</span></div>
      <div class="outfit-grid">
        <article v-for="(outfit, index) in recommendOutfits" :key="outfit.outfit_id" class="outfit-card">
          <header><span>LOOK {{ String(index + 1).padStart(2, '0') }}</span><strong>{{ outfitScore(outfit) }}</strong></header>
          <p v-if="outfit.delivery_tier === 'degraded_usable' || outfit.acceptance_status === 'DEGRADED_ACCEPTED'" class="degraded-note">
            替代方案 · {{ outfitText(outfit.degraded_reason) || '当前衣橱暂时没有更合适的方案' }}
          </p>
          <div class="image-grid">
            <div
              v-for="itemId in outfit.item_ids"
              :key="itemId"
              class="image-cell clickable"
              title="点击定位这件单品（只是辅助，不直接换掉）"
              @click="emit('select-item', itemId)"
            >
              <el-image :src="itemImage(itemId)" fit="cover">
                <template #error><div class="image-empty">无图</div></template>
              </el-image>
              <span v-if="outfitItemUsage(outfit, itemId)" class="color-conflict-badge" :title="outfitItemUsage(outfit, itemId)">颜色待核对</span>
            </div>
          </div>
          <p v-for="reason in outfitNotes(outfit, outfit.reasons || [])" :key="reason">{{ reason }}</p>
          <div class="outfit-actions">
            <el-button size="small" type="success" plain :loading="savingOutfit" @click="saveAsOutfit(outfit)">添加至穿搭集</el-button>
            <el-button size="small" plain @click="emit('modify-here', outfit)">在此基础上修改</el-button>
            <el-button size="small" plain :loading="sending" @click="report('feedback_submitted', outfit, 'positive')">👍 好评</el-button>
            <el-button size="small" plain :loading="sending" @click="report('feedback_submitted', outfit, 'negative')">👎 差评</el-button>
          </div>
          <template v-if="envByOutfit[outfit.outfit_id]">
            <div
              v-for="adjustment in envByOutfit[outfit.outfit_id].environment_adjustments || []"
              :key="adjustment.action"
              class="env-adjustment"
            >
              <strong>环境调整</strong>
              <span>{{ adjustment.impact }} → {{ adjustment.action }}</span>
            </div>
            <div
              v-if="(envByOutfit[outfit.outfit_id].carry_recommendations || []).length"
              class="carry-recommendations"
            >
              <strong>随身</strong>
              <span
                v-for="item in envByOutfit[outfit.outfit_id].carry_recommendations"
                :key="item.name"
                class="carry-chip"
              >{{ item.name }}</span>
            </div>
          </template>
        </article>
      </div>
    </section>

    <section v-else-if="payload.task_type === 'outfit_modify'" class="block">
      <div class="section-heading"><h3>{{ result.message || '局部修改方案' }}</h3><span v-if="SLOT_LABELS[result.target_slot]">仅修改 {{ slotLabel(result.target_slot) }}</span></div>
      <p class="muted">锁定：{{ (result.locked_item_ids || []).join('、') || '无' }}</p>
      <div class="outfit-grid">
        <article v-for="(outfit, index) in result.alternatives || []" :key="outfit.outfit_id" class="outfit-card">
          <header><span>替换方案 {{ index + 1 }}</span><strong>{{ outfitScore(outfit) }}</strong></header>
          <p v-if="outfit.delivery_tier === 'degraded_usable' || outfit.acceptance_status === 'DEGRADED_ACCEPTED'" class="degraded-note">
            替代方案 · {{ outfitText(outfit.degraded_reason) || '当前衣橱暂时没有更合适的方案' }}
          </p>
          <div class="image-grid">
            <div
              v-for="itemId in outfitIds(outfit)"
              :key="itemId"
              class="image-cell clickable"
              title="点击定位这件单品（只是辅助，不直接换掉）"
              @click="emit('select-item', itemId)"
            >
              <el-image :src="itemImage(itemId)" fit="cover" />
              <span v-if="outfitItemUsage(outfit, itemId)" class="color-conflict-badge" :title="outfitItemUsage(outfit, itemId)">颜色待核对</span>
            </div>
          </div>
          <p v-for="note in outfitNotes(outfit, [outfit.reasoning || outfit.reason])" :key="note">{{ note }}</p>
          <div class="outfit-actions">
            <el-button size="small" type="success" plain :loading="savingOutfit" @click="saveAsOutfit(outfit)">添加至穿搭集</el-button>
            <el-button size="small" plain @click="emit('modify-here', outfit)">在此基础上修改</el-button>
            <el-button size="small" plain :loading="sending" @click="report('feedback_submitted', outfit, 'positive')">👍 好评</el-button>
            <el-button size="small" plain :loading="sending" @click="report('feedback_submitted', outfit, 'negative')">👎 差评</el-button>
          </div>
        </article>
      </div>
    </section>

    <section v-else-if="payload.task_type === 'style_advice'" class="knowledge-layout block">
      <article class="narrative">
        <div class="section-heading"><h3>{{ result.title }}</h3></div>
        <p class="summary">{{ result.summary }}</p>
        <div v-for="(principle, index) in result.principles || []" :key="index" class="principle">
          <strong>{{ principle.title || principle.section || `原则 ${index + 1}` }}</strong>
          <p>{{ principle.content || principle.description }}</p>
        </div>
      </article>
      <article>
        <div class="section-heading"><h3>衣橱内可落实</h3><span>{{ (result.wardrobe_matches || []).length }} 件</span></div>
        <ItemGrid :items="result.wardrobe_matches || []" />
        <div v-if="result.sample_outfits?.length" class="section-heading"><h3>完整搭配示例</h3></div>
        <article v-for="(outfit, index) in result.sample_outfits || []" :key="outfit.outfit_id" class="outfit-card">
          <header><span>组合 {{ index + 1 }}</span><strong>{{ outfitScore(outfit) }}</strong></header>
          <div class="image-grid"><div v-for="itemId in outfitIds(outfit)" :key="itemId" class="image-cell clickable" @click="emit('select-item', itemId)"><el-image :src="itemImage(itemId)" fit="cover" /><span v-if="outfitItemUsage(outfit, itemId)" class="color-conflict-badge" :title="outfitItemUsage(outfit, itemId)">颜色待核对</span></div></div>
          <p>{{ outfitText(outfit.reasoning) }}</p>
          <el-button size="small" plain @click="emit('modify-here', outfit)">在此基础上修改</el-button>
        </article>
      </article>
    </section>

    <section v-else-if="payload.task_type === 'item_advice'" class="block">
      <div class="section-heading"><h3>{{ result.title }}</h3><span>{{ result.anchor_source === 'wardrobe' ? '衣橱锚点' : '候选单品' }}</span></div>
      <p class="summary">{{ result.summary }}</p>
      <div v-if="result.anchor_item" class="anchor"><el-image :src="itemImage(result.anchor_item.item_id)" fit="cover" /><div><small>搭配锚点</small><strong>{{ result.anchor_item.name }}</strong><span>{{ result.anchor_item.color }} · {{ result.anchor_item.item_type }}</span></div></div>
      <div v-for="(items, slot) in result.compatible_items_by_slot || {}" :key="slot" class="slot-group">
        <div class="section-heading"><h3>{{ slotLabel(slot) }}</h3><span>{{ items.length }} 件可选</span></div>
        <ItemGrid :items="items" />
      </div>
      <div v-if="result.sample_outfits?.length" class="outfit-grid">
        <article v-for="(outfit, index) in result.sample_outfits" :key="outfit.outfit_id" class="outfit-card">
          <header><span>示例搭配 {{ index + 1 }}</span><strong>{{ outfitScore(outfit) }}</strong></header>
          <p v-if="outfit.review_status === 'rejected' && outfit.review_feedback" class="degraded-note">{{ outfit.review_feedback }}</p>
          <div class="image-grid"><div v-for="itemId in outfitIds(outfit)" :key="itemId" class="image-cell"><el-image :src="itemImage(itemId)" fit="cover" /><span v-if="outfitItemUsage(outfit, itemId)" class="color-conflict-badge" :title="outfitItemUsage(outfit, itemId)">颜色待核对</span></div></div>
          <p>{{ outfitText(outfit.reasoning) }}</p>
          <p v-if="outfit.review_evidence" class="muted">审校依据：{{ outfit.review_evidence }}</p>
        </article>
      </div>
    </section>

    <section v-else-if="payload.task_type === 'wardrobe_compatibility'" class="block">
      <div class="scoreboard">
        <div><strong>{{ fmtScore(result.compatibility_score) }}</strong><span>兼容分</span></div>
        <div><strong>{{ result.complete_outfit_count || 0 }}</strong><span>完整搭配</span></div>
        <div><strong>{{ fmtScore(result.redundancy_score) }}</strong><span>重复度</span></div>
        <div><strong>{{ recommendationLabel(result.recommendation) }}</strong><span>Agent 结论</span></div>
      </div>
      <p class="summary">{{ purchaseText(result) }}</p>
      <article v-if="result.similar_wardrobe_items?.length" class="principle">
        <strong>已有相似商品对照（不等于同一 SKU 或功能重复）</strong>
        <ItemGrid :items="result.similar_wardrobe_items" />
        <template v-for="item in result.similar_wardrobe_items" :key="item.item_id">
          <p v-if="item.comparison_evidence?.color_comparison">
            {{ item.name }}：候选输入颜色 {{ item.comparison_evidence.color_comparison.candidate_color || '未知' }}；
            衣柜颜色 {{ item.comparison_evidence.color_comparison.wardrobe_color || '未知' }}
            （{{ item.comparison_evidence.color_comparison.wardrobe_source === 'visual_inference' ? '图像推断' : '商品资料' }}）。
            <span v-if="item.comparison_evidence.color_comparison.status !== 'same'">来源不同且颜色不一致，需确认实物，不能据此认定同款。</span>
          </p>
        </template>
      </article>
      <article v-for="scenario in result.scenario_assessments || []" :key="scenario.source_text" class="principle">
        <strong>{{ scenario.source_text }} · {{ scenarioFitLabel(scenario.fit) }}</strong>
        <p>{{ scenario.reasoning }}</p>
        <p v-if="scenario.conditions?.length">条件：{{ scenario.conditions.join('；') }}</p>
        <ItemGrid v-if="scenario.alternative_item_ids?.length" :items="lookupItems(scenario.alternative_item_ids)" />
      </article>
      <div v-for="(items, slot) in result.compatible_items_by_slot || {}" :key="slot" class="slot-group">
        <div class="section-heading"><h3>{{ slotLabel(slot) }}</h3><span>{{ items.length }} 件兼容</span></div>
        <ItemGrid :items="items" />
      </div>
    </section>

    <section v-else-if="payload.task_type === 'wardrobe_gap' && !needsClarification" class="block">
      <div v-if="result.gaps?.length" class="gap-grid">
        <article v-for="(gap, index) in result.gaps || []" :key="gap.id || index" class="gap-card">
          <h4>{{ gap.label }}</h4><p>{{ gap.suggestion }}</p>
        </article>
      </div>
      <article v-if="tips.length" class="principle">
        <strong>可以先这样试</strong>
        <p v-for="tip in tips.slice(0,2)" :key="tip">{{ tip }}</p>
        <details v-if="tips.length > 2">
          <summary style="cursor:pointer;margin-top:14px">更多建议</summary>
          <p v-for="tip in tips.slice(2)" :key="tip">{{ tip }}</p>
        </details>
      </article>
    </section>

    <section v-if="isRecommend && agentOutcome" class="block agent-context-block">
      <div class="section-heading"><h3>Agent 上下文</h3><span>模型实际看到的分层上下文</span></div>
      <article class="agent-context-card">
        <template v-if="groundingRows.length">
          <div class="context-section">
            <strong class="context-label">环境定位</strong>
            <div class="grounding-grid">
              <div v-for="row in groundingRows" :key="row.label"><span>{{ row.label }}</span><strong>{{ row.text }}</strong></div>
            </div>
          </div>
        </template>
        <template v-if="preferenceGroups.length">
          <div class="context-section">
            <strong class="context-label">分层偏好<small> 来自长期记忆 Top-K（共 {{ totalPrefCount }} 条）</small></strong>
            <div v-for="group in preferenceGroups" :key="group.label" class="pref-group">
              <span class="pref-layer">{{ group.label }}</span>
              <ul>
                <li v-for="item in group.items" :key="item.key">{{ item.text }}</li>
              </ul>
            </div>
          </div>
        </template>
        <template v-if="threadNotes.length">
          <div class="context-section">
            <strong class="context-label">对话上下文</strong>
            <ul class="thread-notes"><li v-for="note in threadNotes" :key="note">{{ note }}</li></ul>
          </div>
        </template>
        <template v-if="groundingKinds.length">
          <div class="context-section">
            <strong class="context-label">查证记录</strong>
            <div class="grounding-kinds"><span v-for="kind in groundingKinds" :key="kind" class="grounding-kind">{{ kind }}</span></div>
          </div>
        </template>
      </article>
    </section>

    <el-collapse v-if="hasTechnical" class="block technical">
      <el-collapse-item title="Agent 输出与轨迹（原始调试）" name="trace">
        <pre>{{ JSON.stringify({ agentic_outcome: technicalOutcome, agent_outputs: payload.agent_outputs, trace: payload.trace }, null, 2) }}</pre>
      </el-collapse-item>
    </el-collapse>
  </section>
</template>

<script setup>
import { computed, defineComponent, h, ref } from 'vue'
import { gapTips, outfitNotes, outfitText, purchaseText } from './customerText.js'
import ElImage from './ApiImage.vue'
import { ElMessage } from 'element-plus'
import { imageUrl, recordBehaviorEvent, saveOutfit } from '../services/api'
import { useTempUnit, weatherHint, weatherIcon } from '../utils/weather'

const props = defineProps({
  payload: { type: Object, default: null },
  userId: { type: String, default: '' },
  imageResolver: { type: Function, default: null },
})

// Stage 1 grounding events:
//   select-item  点击某件单品（仅消歧辅助，不产生操作）
//   modify-here  在某一套的基础上修改（InteractionContext.active_outfit_id）
const emit = defineEmits(['select-item', 'modify-here'])

const sending = ref(false)
const savingOutfit = ref(false)

// SaveOutfit 命令：把当前这套持久化为 saved_outfit，同时由后端落
// outfit_selected 行为事件（偏好记忆管道）。保存不是会话状态。
async function saveAsOutfit(outfit) {
  if (!props.userId) {
    ElMessage.warning('请先在右上角设置用户 ID')
    return
  }
  const itemIds = outfitIds(outfit)
  if (!itemIds.length) {
    ElMessage.warning('这套搭配没有可保存的单品')
    return
  }
  const outfitId = String(outfit.outfit_id || '').trim()
  if (!outfitId) {
    ElMessage.warning('方案标识缺失，请重新生成后再保存')
    return
  }
  savingOutfit.value = true
  try {
    await saveOutfit({
      user_id: props.userId,
      outfit_id: outfitId,
      item_ids: itemIds,
      source_run_id: props.payload?.run_id || '',
    })
    ElMessage.success('已添加至穿搭集')
  } catch (e) {
    ElMessage.error(e.response?.data?.detail || e.message || '保存失败')
  } finally {
    savingOutfit.value = false
  }
}

// Report a thumbs feedback to the preference-memory pipeline.
async function report(eventType, outfit, arg = null) {
  if (!props.userId) {
    ElMessage.warning('请先在右上角设置用户 ID')
    return
  }
  if (!outfit) return
  sending.value = true
  const features = eventType === 'feedback_submitted' && arg
    ? { feedback: arg === 'negative' ? 'negative' : 'positive' }
    : {}
  try {
    await recordBehaviorEvent(props.userId, {
      event_type: eventType,
      context: {
        request: props.payload?.request || '',
        outfit_id: outfit.outfit_id || '',
        item_ids: outfitIds(outfit),
      },
      features,
    })
    ElMessage.success({ feedback_submitted: '已收到反馈' }[eventType] || '已上报')
  } catch (e) {
    ElMessage.error(e.response?.data?.detail || e.message || '上报失败')
  } finally {
    sending.value = false
  }
}

const TASK_LABELS = { wardrobe_lookup: '衣橱查找', outfit_recommend: '穿搭推荐', outfit_modify: '局部修改', style_advice: '风格知识', item_advice: '单品搭配', wardrobe_compatibility: '衣橱兼容性', wardrobe_gap: '衣橱缺口' }
const SLOT_LABELS = { top: '上衣', bottom: '下装', footwear: '鞋履', outerwear: '外套', one_piece: '连衣裙', bag: '包袋', accessory: '配饰' }

const result = computed(() => props.payload?.result || {})
const conditionLabels = { matched: '符合', different: '不同', unknown: '待确认' }
const lookupGroups = computed(() => [
  { title: '精确匹配', items: result.value.exact_items || [] },
  { title: '相似推荐', items: result.value.similar_items ?? result.value.items ?? [] },
].filter(group => group.items.length))
const tips = computed(() => gapTips(result.value))
const lookupItems = (ids) => {
  const cards = [...Object.values(result.value.compatible_items_by_slot || {}).flat(), ...(result.value.similar_wardrobe_items || [])]
  const byId = new Map(cards.map((card) => [card.item_id, card]))
  return ids.map((item_id) => byId.get(item_id) || { item_id })
}
const wardrobeRetrieval = computed(() => (
  props.payload?.diagnostics?.wardrobe_retrieval || {}
))
const retrievalModeLabel = computed(() => {
  const labels = { hybrid: '语义+关键词', semantic: '语义', keyword: '关键词' }
  return (wardrobeRetrieval.value.modes || []).map((mode) => labels[mode] || mode).join('、') || '未记录'
})
const isRecommend = computed(() => props.payload?.task_type === 'outfit_recommend')
const recommendation = computed(() => (isRecommend.value ? result.value : {}))
// New responses use the versioned structured contract. The flat fallback keeps
// previously persisted deterministic sessions renderable during migration.
const recommendOutfits = computed(() => (
  recommendation.value.structured_result?.recommendations
  || recommendation.value.recommendations
  || []
))
const recommendSatisfaction = computed(() => {
  const structured = recommendation.value.structured_result
  if (!structured?.satisfaction_status || structured.satisfaction_status === 'unknown') return null
  const status = structured.satisfaction_status
  const available = Number(structured.available_outfit_count || 0)
  const usable = Number(structured.usable_outfit_count || structured.returned_outfit_count || 0)
  const target = Number(structured.target_outfit_count || 0)
  const unmet = (structured.unmet_constraints || []).map(outfitText).filter(Boolean)
  const coverageReason = String(structured.coverage_limit_reason || '').trim()
  const title = status === 'not_satisfied'
    ? '当前衣橱没有完全满足要求的方案'
    : status === 'partially_satisfied'
      ? `找到 ${usable} 套可参考的搭配，目标是 ${target} 套`
      : `已返回 ${usable} 套方案，其中 ${available} 套符合全部要求`
  const detail = coverageReason || (unmet.length
    ? `主要缺口：${unmet.slice(0, 3).join('；')}`
    : '参考分用于比较搭配，具体取舍请看每套方案的说明。')
  return { status, title, description: detail }
})
const weatherFacts = computed(() => recommendation.value.environment_context?.weather || null)
const weatherLocation = computed(() => weatherFacts.value?.resolved_location?.display_name
  || [weatherFacts.value?.resolved_location?.name, weatherFacts.value?.resolved_location?.admin1, weatherFacts.value?.resolved_location?.country].filter(Boolean).join('，')
  || weatherFacts.value?.requested_location
  || '未命名地点')
const resolvedLocationContext = computed(() => recommendation.value.resolved_location_context || null)
const resolvedTimeContext = computed(() => recommendation.value.resolved_time_context || null)
const weatherDays = computed(() => weatherFacts.value?.days || [])
const weatherWindow = computed(() => {
  const start = weatherFacts.value?.start_date
  const end = weatherFacts.value?.end_date
  if (start && end) return start === end ? start : `${start} ~ ${end}`
  return weatherFacts.value?.forecast_date || ''
})
const weatherSourceLabel = computed(() => {
  const source = resolvedLocationContext.value?.source || weatherFacts.value?.source
  const labels = { device: '设备定位', profile: '默认城市', global: '全局默认城市', named: '显式地点', resolved: '已解析地点' }
  const bucket = resolvedLocationContext.value?.accuracy_bucket
  const bucketLabel = { high: '高精度', medium: '中精度', low: '低精度' }[bucket]
  return [labels[source] || source, bucketLabel].filter(Boolean).join(' · ')
})
const weatherLocationNote = computed(() => {
  const time = resolvedTimeContext.value
  if (!time) return ''
  if (time.status === 'unsupported') return `日期表达式「${time.expression}」暂不支持，已继续按衣橱事实推荐`
  if (time.default_applied) return '未指定日期，自动查询近 3 天窗口'
  if (time.status === 'resolved') {
    if (time.granularity === 'hourly' && time.period_label) {
      const day = (time.start_date || '').slice(5).replace('-', '/')
      return `按「${time.expression || time.start_date}」查询（${day} ${time.period_label} · 小时级）`
    }
    return `按「${time.expression || time.start_date}」查询`
  }
  return ''
})
// Agentic recommend: the single harness outcome (task goal + the Research
// evidence the Stylist grounded on) shown above the outfit cards. Renders
// nothing when the request went through the legacy graph (no agentic_outcome).
const planningNotes = computed(() => {
  const raw = props.payload?.agentic_outcome
  const outcome = Array.isArray(raw) ? raw[0] : raw
  if (!outcome) return []
  const evidence = outcome.research_evidence
  const outcomeState = outcome.task_state
  const notes = []
  const goal = outcomeState?.goal || outcome.plan?.objective || ''
  if (goal) notes.push({ label: '目标', type: 'goal', text: goal })
  for (const ctx of evidence?.dress_context || []) notes.push({ label: '着装语境', type: 'dress', text: ctx })
  for (const req of evidence?.practical_requirements || []) notes.push({ label: '实用要求', type: 'requirement', text: req })
  for (const theme of evidence?.theme_elements || []) notes.push({ label: '主题元素', type: 'theme', text: theme })
  for (const src of evidence?.sources || []) {
    notes.push({ label: '联网来源', type: 'source', text: `「${src.title}」${src.snippet ? ' · ' + src.snippet : ''}` })
  }
  for (const unc of evidence?.uncertainties || []) notes.push({ label: '未确定', type: 'uncertainty', text: unc })
  return notes
})

// --- New "Agent 上下文" panel ----------------------------------------------
// Renders the layered context the model actually saw (environment grounding +
// layered Top-K preferences + thread view) instead of the old full legacy
// context_pack dump, which polluted the page with ~19 noisy preference rows.
const agentOutcome = computed(() => {
  const raw = props.payload?.agentic_outcome
  return (Array.isArray(raw) ? raw[0] : raw) || null
})

const DECISION_LABELS = { ready: '上下文已足够', search_first: '先搜索再确认', need_user: '需向你确认' }
const groundingRows = computed(() => {
  const g = agentOutcome.value?.grounding_context
  if (!g) return []
  const rows = []
  if (g.current_date) rows.push({ label: '当前日期', text: g.current_date })
  if (g.current_city) rows.push({ label: '当前城市', text: g.location_source ? `${g.current_city}（来源：${g.location_source}）` : g.current_city })
  if (g.destination_city) rows.push({ label: '目标城市', text: g.destination_city })
  if (g.date_expression) rows.push({ label: '时间表达', text: g.date_expression })
  if (g.approximate_time) rows.push({ label: '时间定位', text: g.approximate_time })
  if (g.decision) rows.push({ label: '定位决策', text: DECISION_LABELS[g.decision] || g.decision })
  if (g.missing && g.missing.length) rows.push({ label: '未定位', text: g.missing.join('、') })
  return rows
})

const preferenceGroups = computed(() => {
  const list = agentOutcome.value?.preference_context || []
  const groups = []
  let current = null
  for (const item of list) {
    const label = item.layer_label || item.layer || '偏好'
    if (!current || current.label !== label) { current = { label, items: [] }; groups.push(current) }
    current.items.push({
      key: item.value || item.attribute || item.content || item.dimension || item.key || '',
      text: prefText(item),
    })
  }
  return groups
})
const totalPrefCount = computed(() => (agentOutcome.value?.preference_context || []).length)

function prefText(item) {
  const value = item.value || item.content || item.attribute || item.dimension || ''
  const confidence = item.confidence != null ? `置信度 ${Number(item.confidence).toFixed(2)}` : ''
  return [value, confidence].filter(Boolean).join(' · ')
}

const threadNotes = computed(() => {
  const t = agentOutcome.value?.thread_context
  if (!t) return []
  const notes = []
  const prefs = t.thread_preferences
  const list = Array.isArray(prefs) ? prefs : (prefs?.preferences || [])
  for (const p of list) {
    const value = p.value || p.content || p.attribute
    if (value) notes.push(`会话偏好：${value}`)
  }
  const tg = t.thread_grounding || {}
  if (tg.activity) notes.push(`上轮确认活动：${tg.activity}`)
  if (tg.destination_city) notes.push(`上轮确认城市：${tg.destination_city}`)
  if (tg.date_expression) notes.push(`上轮确认时间：${tg.date_expression}`)
  return notes
})

const KIND_LABELS = { event_location: '活动地点', event_date: '活动日期', weather: '天气', local_time: '当地时间' }
const groundingKinds = computed(() => {
  const o = agentOutcome.value
  if (!o) return []
  const attempted = o.grounding_attempted_kinds || []
  const resolved = o.grounding_resolved_kinds || []
  return attempted.map((k) => `${KIND_LABELS[k] || k}${resolved.includes(k) ? ' ✓' : '（查过未确认）'}`)
})

// Technical dump: exclude the noisy raw_preferences / context_pack so the raw
// debug view shows the trajectory, not the ~12 K-char legacy preference blob.
const technicalOutcome = computed(() => {
  const outcome = { ...(agentOutcome.value || {}) }
  delete outcome.raw_preferences
  delete outcome.context_pack
  return outcome
})
const envByOutfit = computed(() => {
  const map = {}
  for (const proposal of recommendation.value.proposals || []) {
    map[proposal.outfit_id] = proposal
  }
  return map
})
const taskLabel = computed(() => TASK_LABELS[props.payload?.task_type] || props.payload?.task_type)
const displayLlmCalls = computed(() => (
  props.payload?.llm_usage?.known_logical_calls
  ?? props.payload?.llm_call_count
  ?? 0
))
const statusLabel = computed(() => {
  const partial = recommendation.value.structured_result?.satisfaction_status === 'partially_satisfied'
  const degraded = recommendation.value.structured_result?.delivery_status === 'degraded_usable'
    || result.value.delivery_status === 'degraded_usable'
  if (props.payload?.status === 'completed' && partial) return '已完成 · 部分交付'
  if (props.payload?.status === 'completed' && degraded) return '已完成 · 含近似方案'
  return ({ completed: '已完成', infeasible: '无可行方案', needs_clarification: '待补充' }[props.payload?.status] || props.payload?.status)
})
const resultTitle = computed(() => result.value.title || result.value.message || result.value.summary || taskLabel.value)
const needsClarification = computed(() => result.value.status === 'needs_clarification' || !!result.value.clarification_question)
const hasTechnical = computed(() => !!(props.payload?.context_pack || props.payload?.agent_outputs || props.payload?.trace))

const { tempUnit, setTempUnit, formatTemp } = useTempUnit()

const ItemGrid = defineComponent({
  props: { items: { type: Array, default: () => [] } },
  setup(props) {
    return () => h('div', { class: 'item-grid' }, props.items.map((item) => h('article', { class: 'item-tile', key: item.item_id }, [
      h(ElImage, { src: itemImage(item.item_id), fit: 'cover' }),
      h('strong', item.name || item.item_id),
      h('span', [item.color, item.slot || item.item_type].filter(Boolean).join(' · ')),
      item.color_conflict ? h('small', {
        class: 'item-usage item-conflict',
        style: 'display:block;color:#8a4b24;line-height:1.35;font-weight:600',
      }, item.usage || '颜色待核对，请以实物为准') : null,
    ])))
  },
})

const itemImage = (itemId) => props.imageResolver?.(itemId) ?? imageUrl(`/items/${itemId}/image`)
const outfitIds = (outfit) => outfit.item_ids || outfit.wardrobe_item_ids || (outfit.items || []).map((item) => item.item_id)
const outfitItemUsage = (outfit, itemId) => outfit.item_usage?.[itemId]
  || ((outfit.color_conflict_item_ids || []).includes(itemId) ? '颜色待核对，请以实物为准' : '')
const fmtScore = (value) => (typeof value === 'number' ? value.toFixed(1) : '—')
const outfitScore = (outfit) => Number.isFinite(outfit.score) && !['neutral_fallback', 'unscored'].includes(outfit.score_source)
  ? `参考分 ${fmtScore(outfit.score)} / 100` : '暂无评分'
const slotLabel = (slot) => SLOT_LABELS[slot] || slot
const recommendationLabel = (value) => ({ recommended: '建议', consider: '可考虑', not_recommended: '不建议', unknown: '待判断' }[value] || value || '—')
const scenarioFitLabel = (value) => ({ supported: '适配', conditional: '有条件适配', unsupported: '不适配', unknown: '证据不足' }[value] || '证据不足')
</script>

<style scoped>
.result-block { --ink: #18201d; --moss: #52675b; --copper: #a86138; color: var(--ink); }
.block { margin-top: 24px; }
.result-head { display: flex; justify-content: space-between; align-items: end; border-bottom: 2px solid var(--ink); padding-bottom: 14px; }
.result-head h2 { margin: 9px 0 4px; font-family: Georgia, 'Noto Serif SC', serif; font-size: 28px; font-weight: 500; }
.result-head p { margin: 0; color: #7c8580; font-size: 12px; }
.task-chip { color: var(--copper); font-size: 12px; font-weight: 700; letter-spacing: .12em; }
.metric { text-align: right; }.metric strong { display: block; font-size: 32px; }.metric span { color: #7c8580; font-size: 12px; }
.retrieval-status { display: flex; justify-content: space-between; align-items: center; gap: 16px; padding: 10px 13px; border: 1px solid #d5dbd6; background: #faf9f4; font-size: 12px; }.retrieval-status div { display: flex; gap: 9px; align-items: baseline; }.retrieval-status strong { color: var(--moss); }.retrieval-status div span, .retrieval-keyword { color: #717b76; }.retrieval-ready { color: #53705f; }.retrieval-degraded { color: #9a552d; }
.section-heading { display: flex; justify-content: space-between; align-items: baseline; border-bottom: 1px solid #d7ddd8; margin-bottom: 14px; }
.section-heading h3 { margin: 0 0 8px; font-family: Georgia, 'Noto Serif SC', serif; font-size: 23px; font-weight: 500; }.section-heading span { color: #78827c; font-size: 12px; }
.weather-facts { display: flex; justify-content: space-between; gap: 24px; padding: 16px 18px; border-left: 3px solid var(--copper); background: #f3f1ea; }
.weather-facts > div strong, .weather-label { display: block; }.weather-label { margin-bottom: 5px; color: var(--copper); font-size: 11px; letter-spacing: .08em; }
.weather-main { min-width: 220px; }.weather-body { display: flex; flex-direction: column; gap: 8px; align-items: flex-end; }
.weather-facts dl { display: flex; gap: 22px; margin: 0; }.weather-facts dl div { min-width: 70px; }.weather-facts dt { color: #7c8580; font-size: 11px; }.weather-facts dd { margin: 4px 0 0; font-weight: 700; }.weather-facts small { color: #7c8580; }
.weather-badge { display: inline-block; margin-left: 8px; padding: 2px 8px; border: 1px solid var(--copper); border-radius: 999px; color: var(--copper); font-size: 11px; vertical-align: middle; }
.weather-days { display: flex; gap: 10px; }.weather-day { min-width: 160px; max-width: 230px; padding: 8px 10px; border: 1px solid #dcd9ce; background: #fff; }.weather-day strong, .weather-day span { display: block; }.weather-day strong { color: var(--moss); font-size: 12px; }.weather-day span { margin-top: 3px; color: #5e6863; font-size: 12px; }
.weather-icon { font-size: 15px; }
.weather-periods { display: flex; flex-direction: column; gap: 2px; margin-top: 5px; padding-top: 5px; border-top: 1px dashed #dcd9ce; }.weather-period { color: var(--copper) !important; font-size: 11px !important; }
.weather-hint { margin-top: 6px !important; padding-top: 5px; border-top: 1px dashed #dcd9ce; color: #4b5751 !important; font-size: 12px !important; line-height: 1.5; }
.temp-unit-switch { display: inline-flex; margin-top: 6px; border: 1px solid #c9cec8; border-radius: 999px; overflow: hidden; }.temp-unit-switch button { border: 0; background: #fff; color: #7c8580; font-size: 11px; line-height: 1; padding: 5px 9px; cursor: pointer; }.temp-unit-switch button + button { border-left: 1px solid #c9cec8; }.temp-unit-switch button.active { background: var(--moss); color: #fff; }
.weather-note { display: block; max-width: 460px; text-align: right; }
.env-adjustment { margin-top: 8px; padding: 7px 9px; border-left: 2px solid var(--copper); background: #f4f2eb; font-size: 12px; line-height: 1.5; }.env-adjustment strong { display: block; color: var(--copper); font-size: 10px; letter-spacing: .08em; }.env-adjustment span { color: #5e6863; }
.planning-block { display: grid; grid-template-columns: 1fr; gap: 12px; }.planning-card { padding: 13px 15px; border: 1px solid #d5dbd6; background: #faf9f4; }.planning-card header span { color: var(--copper); font-size: 11px; font-weight: 700; letter-spacing: .1em; }.plan-tool { margin-top: 7px; padding-top: 7px; border-top: 1px dashed #dcd9ce; font-size: 12px; line-height: 1.6; color: #5e6863; }.plan-tool strong { display: block; color: var(--moss); font-size: 10px; letter-spacing: .08em; }.plan-tool span { display: block; white-space: pre-wrap; }.plan-tool.search-fact span, .plan-tool.weather-fact span { color: #4b5751; }.plan-tool.plan-fact.uncertainty span, .plan-tool.plan-fact.goal strong { color: var(--copper); }
@media (max-width: 900px) { .planning-block { grid-template-columns: 1fr; } }
.carry-recommendations { margin-top: 8px; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }.carry-recommendations strong { color: var(--moss); font-size: 12px; }.carry-chip { padding: 3px 8px; border: 1px solid #cbd2cc; border-radius: 999px; font-size: 12px; color: #4b5751; }
.outfit-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }.outfit-card { padding: 14px; border: 1px solid #d5dbd6; background: #fff; }
.outfit-card header { display: flex; justify-content: space-between; margin-bottom: 10px; color: #69736e; font-size: 12px; letter-spacing: .08em; }.outfit-card header strong { color: var(--copper); font-size: 16px; }
.outfit-card .degraded-note { padding: 7px 9px; border-left: 2px solid #b66a31; background: #fff5e8; color: #8a4b20; font-size: 12px; }.outfit-card .score-note { color: #7c8580; font-size: 11px; }
.image-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; }.image-cell { min-width: 0; position: relative; }.image-grid :deep(.el-image) { width: 100%; height: 150px; background: #ecefea; }.image-empty { height: 150px; display: grid; place-items: center; color: #9ba39f; }.image-cell.clickable { cursor: pointer; }.image-cell.clickable:hover :deep(.el-image) { outline: 2px solid var(--copper); outline-offset: -2px; }.outfit-actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; padding-top: 10px; border-top: 1px solid #e3e7e2; }
.color-conflict-badge { position: absolute; left: 5px; bottom: 5px; padding: 2px 6px; border-radius: 4px; background: rgba(126, 63, 26, .92); color: #fff; font-size: 11px; line-height: 1.4; pointer-events: none; }
.item-usage { display: block; color: #8a4b24; line-height: 1.35; }.item-usage.item-conflict { font-weight: 600; }
.outfit-card p { color: #5e6863; font-size: 13px; line-height: 1.6; }.knowledge-layout { display: grid; grid-template-columns: .9fr 1.1fr; gap: 28px; }.summary { font-size: 16px; line-height: 1.8; color: #4f5a54; }
.principle { padding: 13px 0; border-top: 1px solid #e0e4e0; }.principle p { margin-bottom: 0; color: #68726d; }.item-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }.item-tile { min-width: 0; }.item-tile :deep(.el-image) { width: 100%; height: 130px; background: #edf0ec; }.item-tile strong, .item-tile span { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }.item-tile strong { margin-top: 7px; font-size: 13px; }.item-tile span { color: #818984; font-size: 11px; }
.anchor { display: flex; gap: 14px; width: fit-content; min-width: 300px; margin: 16px 0 28px; padding: 10px; border: 1px solid #d6dbd6; }.anchor :deep(.el-image) { width: 96px; height: 110px; }.anchor div { display: flex; flex-direction: column; justify-content: center; }.anchor small { color: var(--copper); }.anchor strong { margin: 6px 0; }.anchor span, .muted { color: #7c8580; font-size: 12px; }.slot-group { margin-top: 26px; }
.scoreboard { display: grid; grid-template-columns: repeat(4, 1fr); border: 1px solid #d5dbd6; }.scoreboard div { padding: 18px; border-right: 1px solid #d5dbd6; }.scoreboard div:last-child { border: 0; }.scoreboard strong, .scoreboard span { display: block; }.scoreboard strong { font-family: Georgia, serif; font-size: 28px; }.scoreboard span { margin-top: 4px; color: #7c8580; font-size: 12px; }
.gap-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }.gap-card { padding: 16px; border-top: 3px solid var(--copper); background: #f4f2eb; }.gap-card > span { text-transform: uppercase; color: var(--copper); font-size: 10px; letter-spacing: .12em; }.gap-card h4 { margin: 9px 0; }.gap-card p { color: #626d67; line-height: 1.6; }.covered { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 20px; }.covered strong { width: 100%; }.covered span { padding: 5px 9px; border: 1px solid #cbd2cc; border-radius: 999px; font-size: 12px; }.technical pre { max-height: 440px; overflow: auto; white-space: pre-wrap; word-break: break-all; font-size: 12px; }
.agent-context-card { padding: 14px 16px; border: 1px solid #d5dbd6; background: #faf9f4; }
.context-section { padding: 10px 0; border-top: 1px dashed #dcd9ce; }.context-section:first-child { border-top: 0; padding-top: 0; }
.context-label { display: block; margin-bottom: 8px; color: var(--moss); font-size: 11px; letter-spacing: .08em; }.context-label small { color: #89928d; font-weight: 400; letter-spacing: 0; }
.grounding-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px 16px; }.grounding-grid div span { display: block; color: #89928d; font-size: 11px; }.grounding-grid div strong { display: block; margin-top: 2px; color: #4b5751; font-size: 13px; font-weight: 600; }
.pref-group { margin-bottom: 8px; }.pref-group:last-child { margin-bottom: 0; }
.pref-layer { display: inline-block; padding: 2px 8px; border: 1px solid #cbd2cc; border-radius: 999px; font-size: 11px; color: var(--moss); }
.pref-group ul, .thread-notes { margin: 6px 0 0; padding-left: 16px; }.pref-group li, .thread-notes li { color: #5e6863; font-size: 12px; line-height: 1.7; }
.grounding-kinds { display: flex; gap: 8px; flex-wrap: wrap; }.grounding-kind { padding: 3px 9px; border: 1px solid #cbd2cc; border-radius: 999px; font-size: 12px; color: #4b5751; }
@media (max-width: 900px) { .outfit-grid, .gap-grid { grid-template-columns: 1fr; }.weather-facts { flex-direction: column; }.weather-facts dl, .weather-days { flex-wrap: wrap; }.weather-body { align-items: flex-start; }.weather-note { text-align: left; }.knowledge-layout { grid-template-columns: 1fr; }.item-grid { grid-template-columns: repeat(2, 1fr); }.scoreboard { grid-template-columns: repeat(2, 1fr); } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { scroll-behavior: auto !important; transition: none !important; } }
</style>
