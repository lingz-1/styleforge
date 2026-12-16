"""Measure clothing changes rather than treating shoe and bag swaps as new outfits."""
from build import read, out
from evals.benchmark_v1.pilot.judge_evidence import PROFILE

labels = [('eventfix', '调整前'), ('slate', '调整后')]
totals = {scope: [0, 0] for scope, _ in labels}
lines = ['# 活动穿搭多样性复测', '',
         '同一批 6 条开发用例，覆盖 5 个活动。每版各取一次执行，使用相同的衣橱、活动资料、天气快照和盲评设置。', '',
         '主体组合用上衣与下装的 ID，或连体单品的 ID 区分。仅替换鞋包、配饰或外套不新增主体组合。颜色按视觉主色统计。', '',
         '调整后使用第二版完整运行。第一版调试时 E002 出现槽位校验错误，E006 没有交付方案，原始记录保存在 80de5fdbd4140b90-fashionclip-v1 目录。第二版修正整套配色偏好解析及 Black Tie 排序后，重新运行全部六条。', '',
         '| 用例 | 版本 | 交付套数 | 不同主体组合 | 首轮粉色 / 全部 | 主体重复套数 | Mean@3 |',
         '|---|---|---:|---:|---:|---:|---:|']
base = read(out/'eventfix.json')
details = []
for case in base['cases']:
    key = case['case_id']
    for scope, label in labels:
        m = read(out/(scope+'.json'))
        assert m['cases']==base['cases'] and m['artifacts_sha256']==base['artifacts_sha256']
        d = out/(m['sha256'][:16]+'-fashionclip-v1')
        if not (d/(key+'.json')).exists():
            continue
        x = read(d/(key+'.json'))
        gfile = d/f'{scope}_shared_{PROFILE}_grades.json'
        g = next((r for r in read(gfile)['grades'] if r['case_id']==key),{}) if gfile.exists() else {}
        signature = (x['preflight']['vision_cache_sha256'], x['preflight']['artifacts_content_sha256'],
                     g.get('blind_judge',{}).get('prompt_version'))
        if scope=='eventfix':
            previous = signature
        elif g:
            assert signature == previous
        row = x['results'][0]
        p = row['turns'][-1]['assistant_payload']
        ctx = (p.get('agentic_outcome') or {}).get('batch_generation_contexts') or []
        cards = set(ctx[0]['prompt_card_ids']) if ctx else set()
        pink = sum(row['visual_evidence'][i]['primary_color']=='pink' for i in cards)
        if ctx and scope=='slate':
            assert len(cards)<=32
            assert all(set(core)<=cards for core in ctx[0].get('core_blueprints',[]))
        outfits = p['result'].get('recommendations') or []
        groups = {tuple(sorted(uid for slot,uid in t['slot_items'].items() if slot in ('one_piece','top','bottom'))) for t in outfits}
        assert () not in groups
        totals[scope][0] += len(outfits)
        totals[scope][1] += len(groups)
        mean = g.get('task_quality',{}).get('mean_at_3')
        lines.append(f'|{key}|{label}|{len(outfits)}|{len(groups)}|{pink}/{len(cards)}|{len(outfits)-len(groups)}|{mean}|')
        details.extend(['',f"### {key} · {label}",'',case['conversation']['initial_user_message'],''])
        details.extend(f"- {t['reasons'][0]}" for t in outfits)
        if not outfits:
            details.append(p['result'].get('message',p['status']))
for scope, label in labels:
    count, unique = totals[scope]
    lines.extend(['',f'{label}共交付 {count} 套，按请求分别去重后合计 {unique} 个主体组合，重复 {count-unique} 套。'])
print('\n'.join(lines))
if (d/f'slate_shared_{PROFILE}_grades.json').exists():
    (d/'comparison.md').write_text('\n'.join(lines+details)+'\n',encoding='utf8')
