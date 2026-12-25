<template>
  <section class="weather-card" aria-label="今日天气">
    <template v-if="loading">
      <div class="weather-main">
        <span class="weather-label">今日天气</span>
        <strong>正在获取天气…</strong>
      </div>
      <div class="weather-body"><span class="weather-msg">加载中</span></div>
    </template>

    <template v-else-if="error">
      <div class="weather-main">
        <span class="weather-label">今日天气</span>
        <strong>天气暂不可用</strong>
      </div>
      <div class="weather-body">
        <span class="weather-msg">{{ error }}</span>
        <button type="button" class="refresh" @click="load">重试</button>
      </div>
    </template>

    <template v-else-if="facts">
      <div class="weather-main">
        <span class="weather-label">今日天气 · {{ sourceLabel }}</span>
        <strong>{{ locationLabel }} · {{ dateLabel }}</strong>
        <div class="temp-unit-switch" role="group" aria-label="温度单位切换">
          <button type="button" :class="{ active: tempUnit === 'celsius' }" @click="setTempUnit('celsius')">°C</button>
          <button type="button" :class="{ active: tempUnit === 'fahrenheit' }" @click="setTempUnit('fahrenheit')">°F</button>
        </div>
      </div>
      <div class="weather-body">
        <template v-if="day">
          <span class="weather-now">
            <span class="weather-icon" :title="day.condition">{{ weatherIcon(day.weather_code) }}</span>
            <strong>{{ day.condition || '天气' }}</strong>
            <strong class="temp-range">{{ formatTemp(day.temperature_min_c) }}–{{ formatTemp(day.temperature_max_c) }}</strong>
          </span>
          <span class="weather-detail">
            体感 {{ formatTemp(day.feels_like_c) }}
            <template v-if="day.precipitation_probability_percent != null"> · 降水 {{ day.precipitation_probability_percent }}%</template>
            <template v-if="day.wind_speed_kmh != null"> · 风 {{ day.wind_speed_kmh }} km/h</template>
            <template v-if="day.uv_index_max != null"> · UV{{ Math.round(day.uv_index_max) }}</template>
          </span>
          <span class="weather-hint">💡 {{ weatherHint(day) }}</span>
        </template>
        <span v-else class="weather-msg">{{ facts.error_message || '暂无天气数据' }}</span>
        <button type="button" class="refresh" title="刷新天气" @click="load">↻</button>
      </div>
    </template>
    <el-button class="city-switch" size="small" @click="openPicker">切换城市</el-button>
    <el-dialog v-model="visible" title="切换城市" width="min(420px, 92vw)" append-to-body @close="cancel">
      <div class="city-picker">
        <p>确认后，天气和穿搭推荐将使用所选城市。仅在此浏览器记住当前用户的选择。</p>
        <form @submit.prevent="lookup(false)">
          <el-input v-model="query" placeholder="输入城市，如杭州" aria-label="城市名称" maxlength="80" :disabled="busy" @input="candidate = null; notice = ''" />
          <el-button native-type="submit" :disabled="busy || !query.trim()">查询</el-button>
        </form>
        <el-button :disabled="busy" @click="lookup(true)">使用当前定位</el-button>
        <small>点击后请求浏览器定位权限，向地理编码和天气服务发送约 1 公里精度的位置，仅用于本次查询。也可以手动输入城市。</small>
        <div role="status">
          <span v-if="busy">正在识别城市…</span>
          <strong v-else-if="candidate">确认使用 {{ label(candidate.resolved_location) }}？</strong>
          <span v-else>{{ notice }}</span>
        </div>
      </div>
      <template #footer>
        <el-button v-if="city" text @click="save(null)">恢复默认城市</el-button>
        <el-button @click="visible = false">取消</el-button>
        <el-button type="primary" :disabled="!candidate || busy" @click="save(candidate)">确认使用</el-button>
      </template>
    </el-dialog>
  </section>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import { getWeatherNow } from '../services/api'
import { useTempUnit, weatherHint, weatherIcon } from '../utils/weather'

const { tempUnit, setTempUnit, formatTemp } = useTempUnit()

const loading = ref(false)
const error = ref('')
const facts = ref(null)

const day = computed(() => (facts.value?.days && facts.value.days[0]) || null)
const dateLabel = computed(() => (day.value?.date || '').slice(5).replace('-', '/'))
const locationLabel = computed(() =>
  facts.value?.resolved_location?.display_name
    || [facts.value?.resolved_location?.name, facts.value?.resolved_location?.admin1, facts.value?.resolved_location?.country].filter(Boolean).join('，')
    || facts.value?.requested_location
    || '当前城市')
const props = defineProps({ userId: { type: String, required: true } })
const emit = defineEmits(['location'])
const key = 'sf_city:' + props.userId
const city = ref('')
try { city.value = localStorage.getItem(key) || '' } catch {}
const sourceLabel = computed(() => city.value ? '已选城市' : '默认城市')
const visible = ref(false)
const busy = ref(false)
const query = ref('')
const notice = ref('')
const candidate = ref(null)
const label = loc => [loc.name, loc.admin1, loc.country].filter(Boolean).join('，')
let attempt = 0
let refresh = 0

function cancel() {
  attempt++
  busy.value = false
  candidate.value = null
  notice.value = ''
}
function openPicker() {
  cancel()
  query.value = city.value
  visible.value = true
}
async function lookup(device) {
  if (busy.value) return
  const id = ++attempt
  busy.value = true
  candidate.value = null
  notice.value = ''
  try {
    let location = query.value.trim()
    if (device) {
      if (!navigator.geolocation) throw new Error('浏览器不支持定位，请手动输入城市。')
      const { coords } = await new Promise((resolve, reject) =>
        navigator.geolocation.getCurrentPosition(resolve, reject, { timeout: 10000, maximumAge: 0 }))
      if (id !== attempt) return
      const { data } = await getWeatherNow({
        latitude: Number(coords.latitude.toFixed(2)), longitude: Number(coords.longitude.toFixed(2)),
      })
      if (id !== attempt) return
      location = data.resolved_location?.name
      if (!location || /当前位置|设备定位|当前定位/.test(location)) throw new Error('未识别到城市，请手动输入。')
      query.value = location
    }
    if (!location) return
    const { data } = await getWeatherNow({ location })
    if (id !== attempt) return
    if (data.status !== 'available' || !data.resolved_location?.name) throw new Error('未查到城市天气，请检查城市名或稍后重试。')
    candidate.value = data
  } catch (err) {
    if (id !== attempt) return
    notice.value = err.code === 1 ? '未获得定位权限，请手动输入城市或在浏览器中允许定位。'
      : err.code === 3 ? '定位超时，请重试或手动输入城市。'
      : err.constructor === Error ? err.message : '查询失败，请重试或手动输入城市。'
  } finally {
    if (id === attempt) busy.value = false
  }
}
function apply(data) {
  facts.value = data
  error.value = data.status === 'unavailable' ? data.error_message || '天气暂不可用' : ''
  const loc = data.resolved_location
  // Only use the named city's center, never the original device coordinates.
  emit('location', city.value && loc ? {
    latitude: loc.latitude, longitude: loc.longitude, accuracy_m: 10000,
    captured_at: new Date().toISOString(), consent_granted: true,
  } : null)
}
function save(data) {
  const value = data ? query.value.trim() : ''
  try {
    if (value) localStorage.setItem(key, value)
    else localStorage.removeItem(key)
  } catch {
    notice.value = '浏览器无法保存城市，请检查存储权限。'
    candidate.value = null
    return
  }
  city.value = value
  visible.value = false
  refresh++
  loading.value = false
  if (data) apply(data)
  else {
    emit('location', null)
    load()
  }
}
async function load() {
  const id = ++refresh
  loading.value = true
  error.value = ''
  try {
    const { data } = await getWeatherNow(city.value ? { location: city.value } : {})
    if (id === refresh) apply(data)
  } catch {
    if (id === refresh) error.value = '天气服务暂不可用'
  } finally {
    if (id === refresh) loading.value = false
  }
}
emit('location', null)
onMounted(load)
</script>

<style scoped>
.city-switch { align-self: flex-start; }
.city-picker { display: grid; gap: 14px; line-height: 1.6; }
.city-picker p { margin: 0; }
.city-picker form { display: flex; gap: 8px; }
.city-picker small { color: #5e6863; }
.city-picker strong { color: var(--moss, #315449); }
.weather-card {
  flex-wrap: wrap;
  display: flex;
  justify-content: space-between;
  gap: 24px;
  margin-top: 20px;
  padding: 16px 18px;
  border-left: 3px solid var(--copper, #a86138);
  background: #f3f1ea;
}
.weather-card > div strong, .weather-label { display: block; }
.weather-label { margin-bottom: 5px; color: var(--copper, #a86138); font-size: 11px; letter-spacing: .08em; }
.weather-main { min-width: 220px; }
.weather-body { display: flex; flex-direction: column; gap: 8px; align-items: flex-end; }
.weather-msg { color: #7c8580; font-size: 12px; }
.weather-now { display: flex; align-items: center; gap: 8px; }
.weather-icon { font-size: 22px; }
.temp-range { font-size: 18px; }
.weather-detail { color: #5e6863; font-size: 12px; }
.weather-hint { padding-top: 4px; border-top: 1px dashed #dcd9ce; color: #4b5751; font-size: 12px; line-height: 1.5; }
.refresh { border: 1px solid #c9cec8; background: #fff; color: #4b5751; border-radius: 999px; padding: 4px 10px; font-size: 12px; cursor: pointer; }
.refresh:hover, .refresh:focus-visible { border-color: var(--copper, #a86138); color: var(--copper, #a86138); outline: none; }
.temp-unit-switch { display: inline-flex; margin-top: 6px; border: 1px solid #c9cec8; border-radius: 999px; overflow: hidden; }
.temp-unit-switch button { border: 0; background: #fff; color: #7c8580; font-size: 11px; line-height: 1; padding: 5px 9px; cursor: pointer; }
.temp-unit-switch button + button { border-left: 1px solid #c9cec8; }
.temp-unit-switch button.active { background: var(--moss, #52675b); color: #fff; }
@media (max-width: 900px) {
  .weather-card { flex-direction: column; }
  .weather-body { align-items: flex-start; }
}
</style>
