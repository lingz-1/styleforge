"""Summarize completed executions without converting incomplete judgements to failures."""
from collections import Counter
from statistics import mean
from build import read, write, out, sys
from evals.benchmark_v1.pilot import grade_report, run_blind_judge
from evals.benchmark_v1.pilot.merge_execution_reports import merge_reports
from evals.benchmark_v1.pilot.judge_evidence import PROFILE

scope = sys.argv[1] if len(sys.argv)>1 else 'development'
manifest_path = out/('manifest.json' if scope=='smoke' else scope+'.json')
artifacts_path = out/(scope+'_artifacts.json' if scope in ('special','feedback','recheck','events','recall','cold','eventfix','slate','weather') else 'artifacts.json')
manifest = read(manifest_path)
folder = out/(manifest['sha256'][:16]+'-fashionclip-v1')
lanes = read(out/'lanes.json')
if scope in ('special','feedback','recheck','events','recall','cold','eventfix','slate','weather'):
    lanes = {c['case_id']:'shared' for c in manifest['cases']}
names = dict(outfit_recommend='搭配推荐',outfit_modify='搭配修改',style_advice='风格建议',
             item_advice='单品造型',wardrobe_compatibility='购前评估',wardrobe_gap='衣橱缺口')
lines = ['# StyleForge 公共衣柜开发评测','',
         '本报告仅用于开发验证。业务任务成功要求有实际响应且结果合理；非交付说明还须通过盲评任务质量门槛，明确的技术错误说明只计为有响应。严格成功保留硬断言，质量分另记。','',
         '单品卡片统计只覆盖有批量生成记录的轮次。主裁判输入统计取各条最终有效响应的用量记录，未计入候选独立打分、重试及生成调用。','']

def summarize(lane):
    cases = [c for c in manifest['cases'] if lanes[c['case_id']]==lane and (scope!='smoke' or
             c['case_id'][7:] in ('R009','M002','S001','I003','C002','G004'))]
    if not cases:
        return
    runs,judges = [],[]
    for c in cases:
        k = c['case_id']
        path = folder/(k+'.json')
        jp = folder/(k+'.'+PROFILE+'.judge.json')
        if not path.exists() or not jp.exists():
            continue
        x,j = read(path),read(jp)
        if not j['completed_case_count']:
            continue
        assert j['source_report_sha256']==x['sha256'] and x['selected_case_ids']==[k]
        runs.append(x)
        judges.extend(j['results'])
    lines.extend(['## '+('582 件公共衣柜' if lane=='shared' else '小衣柜边界测试'),'',
                  f'已取得盲评 {len(judges)}/{len(cases)} 条。',''])
    if not runs:
        return
    x = merge_reports(runs)
    y = run_blind_judge._report(x,manifest,judges,PROFILE)
    z = grade_report.grade_report(x,y,manifest_path=manifest_path,artifacts_path=artifacts_path)
    rows = z['grades']
    assert len(rows)==len(judges)
    def rate(vals):
        valid = [v for v in vals if type(v) is bool]
        return f'{sum(valid)}/{len(valid)}' if valid else '—'
    lines.extend(['| 任务 | 业务任务成功 | 严格成功 | 质量维度达标 | 至少一套达标 | 三套均达标 | Mean@3 |',
                  '|---|---|---|---|---|---|---|'])
    for task,label in [*names.items(),(None,'合计')]:
        group = [g for g in rows if not task or g['task_type']==task]
        if not group:
            continue
        qual = [g['task_quality'] for g in group]
        triples = [q for q in qual if q.get('three_outfit_metrics_applicable') and q.get('mean_at_3') is not None]
        cells = [label,rate(g.get('business_task_success', g.get('business_response_success')) for g in group),
                 rate(g.get('strict_task_success') for g in group),
                 rate(q.get('task_dimension_pass') for q in qual if q.get('blind_dimension_scores')),
                 rate(q.get('candidate_success_at_3') for q in triples),rate(q.get('slate_success_at_3') for q in triples),
                 str(round(mean(q['mean_at_3'] for q in triples),2)) if triples else '—']
        lines.append('| '+' | '.join(cells)+' |')
    diagnostics = [t['assistant_payload'].get('diagnostics') or {} for r in x['results'] for t in r['turns']]
    contexts = [a for d in diagnostics for a in d.get('batch_generation_contexts',[])]
    modes = Counter(v['mode'] for d in diagnostics for v in (d.get('wardrobe_retrieval') or {}).get('details',[]))
    tokens = sum(j['judge']['diagnostics']['prompt_tokens'] for j in judges)
    lines.extend(['','质量维度达标要求各项产品质量评分均至少 6 分。三套指标限适用且有分数的用例。分母排除未定项。',
                  f'主裁判记录输入共 {tokens:,} Token。检索模式统计为 {dict(modes)}。',''])
    if contexts:
        lines.append(f"共 {len(contexts)} 轮批量生成，完整进入提示词的单品卡片为 {sum(c.get('prompt_card_count',0) for c in contexts)}/{sum(c['visible_count'] for c in contexts)} 张。")
    lines.extend(['','| 编号 | 交付方式 | 硬性检查未通过项 | 低于 6 分的维度 |','|---|---|---|---|'])
    for g in rows:
        low = ', '.join(f'{n} {v}' for n,v in g['blind_judge']['dimension_scores'].items() if v<6)
        fail = ', '.join(i['code'] for i in g['assertions'] if i['status']=='fail')
        lines.append(f"| {g['case_id']} | {g['success_mode'] or g['terminal_status']} | {fail or '—'} | {low or '—'} |")
    lines.append('')
    notes = [(j['case_id'],dim) for j in judges for dim in j['judge']['quality_dimensions']
             if dim['score']<6]
    if notes:
        lines.extend(['### 低分项的裁判意见',''])
        for key,dim in notes:
            reason = dim.get('reason') or dim.get('evidence') or '未提供原因'
            lines.append(f"- **{key} · {dim['name']} {dim['score']}/10**　{reason}")
        lines.append('')
    write(folder.name+'/'+lane+'_summary.json',dict(aggregate=z['aggregate'],modes=dict(modes),tokens=tokens,
          outcomes=dict(Counter(g['success_mode'] for g in rows))))

for lane in (['shared','boundary'] if scope=='development' else ['shared']):
    summarize(lane)
(folder/'report.md').write_text('\n'.join(lines),encoding='utf8')
print('\n'.join(lines[:21]))
