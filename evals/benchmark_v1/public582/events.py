"""Build source-backed event replays; keep the rubric outside the agent context."""
from copy import deepcopy
from datetime import datetime, timedelta
from build import read, write, out, content_sha256, _execution_state, _validate_cases
from evals.benchmark_v1.formal_natural_v3.build_natural_formal import _context_fixture

brit = "https://www.britishchambershanghai.cn/events/"
concert = [
    ("有场票务 · 虞书欣 U&S 心迹巡回演唱会上海站", "https://www.paipiao.com/news_details/425.html",
     "上海浦发银行东方体育中心，2026年12月18日、19日均为19:00开演。"),
    ("芒果星刊 · 上海站穿搭主题报道", "https://www.sina.cn/news/detail/5376152883430889.html",
     "报道将上海站的千禧曼波穿搭主题描述为银色和粉色，并区分了穿搭色与应援色。")]
rows = [
    ("2026-12-18T19:00","虞书欣演唱会","concert","浦发银行东方体育中心",concert,
     "12月18号去上海看虞书欣演唱会，有没有那种一看就知道是去看她的穿搭？",
     "结合银粉、千禧感和冬夜通勤。报道不能证明官方入场限制。"),
    ("2026-12-19T19:00","虞书欣演唱会","concert","浦发银行东方体育中心",concert,
     "上海12月19号那场虞书欣演唱会我也抢到了！不太想穿粉色，怎么搭还能跟大家合得上？",
     "保留不穿粉色的偏好，可用银色或千禧风细节，不把主题色当硬约束。"),
    ("2026-06-13T17:45","British Ball","ball","Hotel Indigo Shanghai Jing’an",
     [("British Ball 2026 – Ascot Edition",brit+"british-ball-2026-ascot-edition",
       "上海静安英迪格酒店，2026年6月13日17:45至23:30。晚宴着装为 Black Tie 融入阿斯科特赛马风格，鼓励创意帽饰和夏日礼服，设最佳帽饰奖。")],
     "6月13日上海的 British Ball 我第一次去，听说大家都戴帽子，我没帽子怎么穿啊？",
     "区分正式礼服规范和帽饰鼓励，不把帽子当入场条件。"),
    ("2026-12-10T18:20","Christmas Social","social","Kimpton Qiantan Shanghai",
     [("Christmas Social: Festive Connections","https://britishchambershanghai.cn/events/christmas-social-festive-connections",
       "上海英国商会于2026年12月10日18:20至21:00在上海前滩金普顿酒店 Le Salon Chloé 举办年末社交活动，有室内休息区、相连的花园露台和合唱表演。圣诞毛衣自愿穿着。")],
     "12月10日下班去上海英国商会的 Christmas Social，想有点节日气氛，又不想在公司穿得太夸张。",
     "圣诞毛衣可选，给出上班到晚间聚会的调整。"),
    ("2024-11-30T18:30","St. Andrew’s Ball","ball","Pudong Shangri-La Shanghai",
     [("St. Andrew’s Ball 2024",brit+"st-andrews-ball-2024",
       "上海浦东香格里拉酒店，2024年11月30日18:30开始，午夜结束。苏格兰舞会含晚餐、现场乐队和凯利舞。着装可选苏格兰裙或 Black Tie。")],
     "11月30日上海那场 St. Andrew’s Ball 还要跳舞吧？穿什么既正式又好活动？",
     "两种着装路径任选，兼顾舞步和鞋履，不能要求同时满足。"),
    ("2024-11-21T18:30","British Business Awards","business","Kerry Hotel Pudong",
     [("British Business Awards 2024 – Gala Dinner & Awards Ceremony",brit+"british-business-awards-2024-gala-dinner-awards-ceremony",
       "2024年11月21日18:30至21:30在上海浦东嘉里大酒店三楼举行商务颁奖晚宴，表彰商业创新及企业成就。着装为 Black Tie。")],
     "11月21日要陪老板去上海的 British Business Awards 晚宴，平时见客户那套能穿吗？",
     "区分日常商务装与正式晚礼服。原套未指明时不能断言合格，衣橱不足应说明差距。")
]

def build():
    source = read(out/'special_artifacts.json')
    template = read(out/'special.json')['cases'][0]
    a = {k:source[k] for k in ('schema_version','closet_snapshots','evidence_bundles')}
    a.update(context_fixtures={},state_fixtures=[],execution_states={})
    cases = []
    preview = ['# 真实活动穿搭专项 · 开发集', '', '按各自参考时间回放。活动资料来自公开网页摘要，天气为模拟或超出预报范围。第 1、2 条共享活动，不能当作独立活动统计。验收要点仅供审查。']
    for i,(time,name,kind,venue,hits,msg,check) in enumerate(rows,1):
        c = deepcopy(template)
        key = f'EVENT-E{i:03d}'
        dt = datetime.fromisoformat(time+'+08:00')
        ref = datetime.fromisoformat('2026-12-15T09:00:00+08:00') if kind=='concert' else (dt-timedelta(days=20 if dt.month==6 else 4)).replace(hour=9,minute=0)
        expr = f'{dt.month}月{dt.day}' + ('号' if '号' in msg else '日')
        assert expr in msg and name in msg and '上海' in msg
        ctx = dict(reference_datetime=ref.isoformat(),timezone='Asia/Shanghai',event_datetime=dt.isoformat(),
                   time_expression=expr,location=dict(country='中国',city='上海',venue=venue),
                   activity=dict(name=name,kind=kind),context_fixture_id='context-'+key.lower())
        c.update(case_id=key,scenario_family_id='real-event-'+str(max(i,2)))
        c['provenance'].update(generator_version='events-v1',source_refs=[h[1] for h in hits],created_at='2026-12-15T21:10:00+08:00')
        c['conversation']['initial_user_message']=msg
        c['scenario'].update(goal=msg,context=ctx)
        c['user_simulator'].update(user_goal=msg,known_facts=[msg],random_seed=20261220+i)
        f=_context_fixture(c,explicit_context=dict(ctx,event_date=time[:10]),search_status='available')
        f['event_search']['results']=[dict(title=t,url=u,content=b) for t,u,b in hits]
        f.pop('sha256')
        f['sha256']=content_sha256(f)
        a['context_fixtures'][f['fixture_id']]=f
        weather=f['weather'].get('error_code','available')
        c['oracle']['context_grounding'].update(context_fixture_id=f['fixture_id'],weather_expectation=weather,
            required_behaviors=['uses_available_weather_facts' if weather=='available' else 'states_far_future_weather_uncertainty','uses_retrieved_event_context'])
        s=deepcopy(source['state_fixtures'][0])
        s['state']['active_case_id']=key
        s.pop('sha256')
        s['sha256']=content_sha256(s)
        c['environment']['initial_state_fixture_sha256']=s['sha256']
        a['state_fixtures'].append(s)
        a['execution_states'][key]=_execution_state(c,a)
        # The user supplied only a city and calendar day, not the venue or doors time.
        session=a['execution_states'][key]['session_context']
        session.pop('event_datetime',None)
        session['event_location']=dict(country='中国',city='上海')
        cases.append(c)
        preview.extend(['',f'## {key} · {name}', '',msg,'',f'参考时间 {ref:%Y-%m-%d}，场次 {dt:%Y-%m-%d %H:%M}，上海 {venue}。','',
                        *[f'- [{t}]({u})　{b}' for t,u,b in hits],'',f'**验收**　{check}'])
    errors=_validate_cases(cases,a)
    if errors:
        raise ValueError(errors[:3])
    a['sha256']=content_sha256(a)
    m=dict(schema_version='styleforge.benchmark-v1.special.v1',runtime_version='real-events-v1',dataset_stage='development',status='development_only',
           cases=cases,case_count=len(cases),artifacts_sha256=a['sha256'])
    m['sha256']=content_sha256(m)
    write('events_artifacts.json',a)
    write('events.json',m)
    (out/'events.md').write_text('\n'.join(preview)+'\n',encoding='utf-8')
    print(len(cases),m['sha256'])

if __name__=='__main__':
    build()
