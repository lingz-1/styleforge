import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { compileTemplate, parse } from '@vue/compiler-sfc'

test('compiles gap assessment, unknown requirements and actionable suggestions bindings', () => {
  const filename = new URL('../src/components/TaskResultView.vue', import.meta.url)
  const { descriptor, errors } = parse(readFileSync(filename, 'utf8'))
  assert.deepEqual(errors, [])
  const compiled = compileTemplate({ source: descriptor.template.content, filename: filename.pathname, id: 'result-view' })
  assert.deepEqual(compiled.errors, [])
  for (const field of ['scenario_assessment', 'unknown_requirements', 'actionable_suggestions']) {
    assert.ok(compiled.code.includes(`result.${field}`))
  }
  assert.ok(descriptor.template.content.includes('结构性缺口'))
  assert.ok(descriptor.template.content.includes('不代表场景或功能已验证'))
  assert.ok(descriptor.template.content.includes('完整搭配示例'))
  assert.ok(compiled.code.includes('result.sample_outfits'))
  assert.ok(compiled.code.includes('result.scenario_assessments'))
  assert.ok(compiled.code.includes('scenarioFitLabel'))
  assert.ok(compiled.code.includes('outfit.review_status'))
  assert.ok(compiled.code.includes('outfit.review_feedback'))
  assert.ok(compiled.code.includes('outfit.review_evidence'))
  assert.ok(compiled.code.includes('result.similar_wardrobe_items'))
  assert.ok(compiled.code.includes('item.comparison_evidence.color_comparison'))
  assert.ok(descriptor.template.content.includes('非独立评测分'))
  assert.ok(descriptor.template.content.includes('可用近似方案（未达到严格质量线）'))
  assert.ok(descriptor.scriptSetup.content.includes('structured.usable_outfit_count'))
})
