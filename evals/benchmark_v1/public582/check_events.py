"""Check routing and evidence retrieval without making model calls."""
from datetime import date
from build import read, out
from styleforge.agentic.context.grounding import GroundingResolver
from styleforge.agentic.agents.research.graph import _event_tools
from evals.benchmark_v1.pilot.api_runtime import FrozenBenchmarkWebSearchProvider

m=read(out/'events.json')
a=read(out/'events_artifacts.json')
assert len(m['cases'])==6 and len(a['closet_snapshots'][0]['items'])==582
for c in m['cases']:
    ctx=c['scenario']['context']
    msg=c['conversation']['initial_user_message']
    ref=date.fromisoformat(ctx['reference_datetime'][:10])
    g=GroundingResolver(today_provider=lambda:ref).resolve(msg)
    assert (g.destination_city,g.explicit_date)==('上海',ctx['event_datetime'][:10]), (msg,g)
    calls=_event_tools(dict(request=msg,grounding_context=g.model_dump(mode='json')), {'get_weather','search_web'})
    assert {r['name'] for r in calls}=={'get_weather','search_web'}, (msg,calls)
    query=next(r['arguments']['query'] for r in calls if r['name']=='search_web')
    f=a['context_fixtures'][ctx['context_fixture_id']]
    web=FrozenBenchmarkWebSearchProvider(f)
    hits=web.search(query).results
    assert hits and all(h.url.startswith('https://') and h.content for h in hits),query
    assert not web.search('其他活动 上海').results
    state=a['execution_states'][c['case_id']]
    assert ctx['location']['venue'] not in str(state) and ctx['event_datetime'] not in str(state)
    assert c['user_simulator']['known_facts']==[msg]
    assert all(h.content not in str(state) for h in hits)
    print(c['case_id'],query,len(hits))
