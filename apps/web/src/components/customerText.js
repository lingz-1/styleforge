export function outfitText(value) {
  return String(value ?? '').split(/\r?\n/)
    .filter(line => !/^\s*(?:本套实际使用的衣[柜橱]单品|与方案\s*\d+\s*实际复用)\s*[:：]/.test(line))
    .map(line => line.replace(/^\s*(?:需求证据未确认|证据未确认)[:：]/, '还需确认：')
      .replace(/^(?:审校重试达到上限|当前搭配未通过完整审核，适用性仍需确认)$/, '这套仅供参考，出门前建议先试穿。'))
    .join('\n').trim()
}

export function outfitNotes(outfit, reasons) {
  const key = text => text.replace(/^(?:穿着限制|还需确认|需求证据未确认|证据未确认)[:：]/, '')
    .replace(/[。；\s]+$/, '').trim()
  const seen = new Set()
  if (outfit.delivery_tier === 'degraded_usable' || outfit.acceptance_status === 'DEGRADED_ACCEPTED') {
    const detail = outfitText(outfit.degraded_reason)
    for (const part of [detail, ...detail.split('；')]) seen.add(key(part))
  }
  return reasons.map(outfitText).filter(text => {
    const normalized = key(text)
    if (!normalized || seen.has(normalized)) return false
    seen.add(normalized)
    return true
  })
}

export function gapSummary(result) {
  if (result.summary && !/结构|槽位|全库|元数据|验证场景/.test(result.summary)
      && /买|添置|优先补|先补|考虑补|不用急着|再考虑/.test(result.summary)) return result.summary
  if (result.gaps?.length) {
    const names = result.gaps.map(g => g.label).filter(Boolean).slice(0, 3)
    return names.length ? '可以优先看看' + names.join('、') + '。' : '这几件可以优先考虑。'
  }
  if (result.structural_status === 'covered' && result.gap_count === 0) {
    const scene = result.scenario_gaps?.find(g => g.evidence_status === 'unverified')?.scenario
    return scene ? `基本款已经有了。够不够${scene}穿，还得看具体安排。` : '基本款已经有了，暂时没看出哪件一定要买。'
  }
  return result.summary || result.message || result.scenario_assessment || '还需要一点信息才能判断。'
}

export function gapTips(result) {
  const tips = result.actionable_suggestions?.length ? result.actionable_suggestions :
    (result.scenario_gaps || []).map(g => g.action)
  return [...new Set(tips.filter(Boolean).map(t => t
    .replace(/^从全库分层样例中可尝试组合[：:]/, '试试这套搭配：')
    .replace(/全库中/g, '衣橱里').replace(/可轮换基础/g, '').replace(/优先复用/g, '尽量穿').replace(/跨场合复用/g, '在不同场合穿')
    .replace(/从已覆盖的/g, '从现有的').replace(/是否真的存在搭配缺口/g, '还需要买什么')
  ))]
}
export function purchaseText(result) {
  const text = result.recommendation_text || ''
  const end = '本次依据为衣橱元数据检索。'
  const start = text.indexOf((result.candidate_item?.name || '') + '在当前衣橱中找到')
  const stop = text.indexOf(end, start)
  const advice = start >= 0 && stop > start ? text.slice(0,start) + text.slice(stop + end.length) : text
  return advice.replace(/^总体判断：/, '').replace('场景判断：', '')
}
