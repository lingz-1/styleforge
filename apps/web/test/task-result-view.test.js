import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { compileTemplate, parse } from '@vue/compiler-sfc'

import { gapSummary, outfitNotes, outfitText } from '../src/components/customerText.js'

test('shows each limitation once and keeps distinct advice', () => {
  const outfit = {delivery_tier:'degraded_usable', degraded_reason:'鞋底防滑性未知；裙摆偏长。'}
  assert.deepEqual(outfitNotes(outfit, ['穿着限制：裙摆偏长', '鞋底防滑性未知。', '先试穿', '先试穿。',
    '与方案 2 实际复用：包。', '需求证据未确认：尺码']), ['先试穿', '还需确认：尺码'])
  assert.deepEqual(outfitNotes({}, ['裙摆偏长。']), ['裙摆偏长。'])
})

test('keeps styling advice and removes audit lines', () => {
  assert.equal(outfitText('建议配短靴。\n本套实际使用的衣柜单品：黑色\n与方案 2 实际复用：包。'), '建议配短靴。')
  assert.match(gapSummary({structural_status:'covered',gap_count:0}), /暂时/)
  assert.match(gapSummary({gaps:[{label:'雨衣'}]}), /雨衣/)
})

test('compiles customer advice without internal coverage headings', () => {
  const filename = new URL('../src/components/TaskResultView.vue', import.meta.url)
  const { descriptor, errors } = parse(readFileSync(filename, 'utf8'))
  assert.deepEqual(errors, [])
  const compiled = compileTemplate({ source: descriptor.template.content, filename: filename.pathname, id: 'result-view' })
  assert.deepEqual(compiled.errors, [])
  assert.ok(compiled.code.includes('tips.slice'))
  assert.doesNotMatch(descriptor.template.content, /结构性缺口|结构已覆盖元素|仍需确认的信息/)
  assert.ok(descriptor.template.content.includes('完整搭配示例'))
  assert.ok(compiled.code.includes('result.sample_outfits'))
  assert.ok(compiled.code.includes('result.scenario_assessments'))
  assert.ok(compiled.code.includes('scenarioFitLabel'))
  assert.ok(compiled.code.includes('outfit.review_status'))
  assert.ok(compiled.code.includes('outfit.review_feedback'))
  assert.ok(compiled.code.includes('outfit.review_evidence'))
  assert.ok(compiled.code.includes('outfitItemUsage'))
  assert.ok(compiled.code.includes('颜色待核对'))
  assert.ok(!descriptor.template.content.includes('outfit.outfit_id || index'))
  assert.ok(compiled.code.includes('result.similar_wardrobe_items'))
  assert.ok(compiled.code.includes('item.comparison_evidence.color_comparison'))
  assert.ok(compiled.code.includes('outfitScore'))
  assert.ok(descriptor.scriptSetup.content.includes('参考分'))
  assert.ok(descriptor.scriptSetup.content.includes('暂无评分'))
  assert.ok(!descriptor.template.content.includes('未达到严格质量线'))
  assert.ok(descriptor.scriptSetup.content.includes('structured.usable_outfit_count'))
})
