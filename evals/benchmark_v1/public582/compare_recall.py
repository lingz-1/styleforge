"""Compare actual prompt cards and delivered garments across the two frozen cases."""
from build import read, out
from evals.benchmark_v1.pilot.judge_evidence import PROFILE

a = read(out/'special_artifacts.json')
items = {i['item_id']:i for i in a['closet_snapshots'][0]['items']}
assert len(items)==582
lines = ['# 衣橱召回复测', '', '同一衣橱、视觉缓存、活动与天气快照。每版各执行一次。可见单品取自实际生成提示，件数按单品 ID 去重。质量分为盲评参考。']
for case, types in [('SPECIAL-X004',{'outwear'}),('SPECIAL-X005',{'dress','skirt'})]:
    baseline = None
    runs = [('special','原记录'),('recall','召回调整后')]
    if case=='SPECIAL-X004':
        runs.append(('cold','审核与补位调整后'))
    for scope, title in runs:
        m = read(out/(scope+'.json'))
        d = out/(m['sha256'][:16]+'-fashionclip-v1')
        g = next(v for v in read(d/f'{scope}_shared_{PROFILE}_grades.json')['grades'] if v['case_id']==case)
        report = read(d/(case+'.json'))
        x = report['results'][0]
        c = next(v for v in m['cases'] if v['case_id']==case)
        same = (c, report['preflight']['artifacts_content_sha256'],report['preflight']['vision_cache_sha256'],g['blind_judge']['prompt_version'])
        if baseline is None:
            baseline = same
            lines += ['',f"## {case}",'',c['conversation']['initial_user_message']]
        assert same==baseline and x['visual_items_seeded']==x['image_vectors_seeded']==582
        p = x['turns'][-1]['assistant_payload']
        r = p['result']['recommendations']
        q = g['task_quality']
        lines += ['', f'### {title}', '', f"交付 {len(r)} 套，业务成功（响应口径） {g.get('business_response_success', g.get('business_task_success'))}，Mean@3 为 {q['mean_at_3']}，各维度分数 {g['blind_judge']['dimension_scores']}。",'']
        for b in p['agentic_outcome']['batch_generation_contexts']:
            cards = list(dict.fromkeys(b['prompt_card_ids']))
            visible = [items[i]['name'] for i in cards if items[i]['item_type'] in types]
            lines += [f"- 第 {b['round']} 轮共 {len(cards)} 件，目标品类 {len(visible)} 件，"+'、'.join(visible)]
        for n,rec in enumerate(r,1):
            lines += [f"- 方案 {n}　"+'、'.join(items[i]['name'] for i in rec['item_ids'])]
path = d/'comparison.md'
path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(path)
