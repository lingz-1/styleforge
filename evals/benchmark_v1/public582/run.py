from concurrent.futures import ProcessPoolExecutor
import json
from uuid import uuid4
from build import out, read, write, pilot, vision, sys, content_sha256
from evals.benchmark_v1.pilot import run_blind_judge as judge, grade_report
from evals.benchmark_v1.pilot.merge_execution_reports import merge_reports
from evals.benchmark_v1.pilot.judge_evidence import PROFILE
from evals.benchmark_v1.formal_natural_v3.reviewed_development import reviewed_development

kw = dict(manifest_path=out/'manifest.json',artifacts_path=out/'artifacts.json')
m = read(kw['manifest_path'])
source = m
scope = sys.argv[1] if len(sys.argv)>1 else 'smoke'
if scope=='development':
    m = reviewed_development(m)
    kw['manifest_path'] = out/'development.json'
    if __name__=='__main__':
        write('development.json',m)
lanes = read(out/'lanes.json')
if scope in ('special','feedback','recheck','events','recall','cold','eventfix','slate','weather'):
    kw.update(manifest_path=out/(scope+'.json'),artifacts_path=out/(scope+'_artifacts.json'))
    m = read(kw['manifest_path'])
    lanes = {c['case_id']:'shared' for c in m['cases']}
d = out/(m['sha256'][:16]+'-fashionclip-v1')
d.mkdir(exist_ok=True)

def reuse_smoke(k, path, jp):
    origin = out/(source['sha256'][:16]+'-fashionclip-v1')
    report = origin/(k+'.json')
    if scope != 'development' or path.exists() or not report.exists():
        return
    def case(manifest):
        return next(c for c in manifest['cases'] if c['case_id'] == k)
    if case(source) != case(m):
        return
    old = read(report)
    if old['status'] != 'observational_pilot_not_formal_evidence' or old['completed_case_count']!=1:
        return
    assert old['manifest_sha256']==source['sha256'] and old['selected_case_ids']==[k]
    assert old['preflight']['artifacts_content_sha256']==content_sha256(read(kw['artifacts_path']))
    assert old['preflight']['vision_cache_sha256']==read(out/'audit.json')['vision_sha256']
    # Preserve the frozen report and identify its unchanged observation in the development subset.
    derived = pilot._report(m,dict(old['preflight'],smoke_source_sha256=old['sha256']),old['results'])
    write(d.name+'/'+path.name,derived)
    if (origin/jp.name).exists():
        cached = read(origin/jp.name)
        assert cached['source_report_sha256']==old['sha256']
        write(d.name+'/'+jp.name,judge._report(derived,m,cached['results'],PROFILE))

def work(k):
    path = d/(k+'.json')
    jp = d/(k+'.'+PROFILE+'.judge.json')
    reuse_smoke(k,path,jp)
    x = read(path) if path.exists() else None
    if x and x['results'][0]['execution_status']=='error':
        if not any(code in json.dumps(x['results'][0]) for code in ('402 -','429 -','APIConnectionError')):
            raise RuntimeError('Review non-transport failure: '+k)
        archive = d/'transport_errors'/uuid4().hex
        archive.mkdir(parents=True)
        path.rename(archive/path.name)
        if jp.exists():
            jp.rename(archive/jp.name)
        x = None
    if not x:
        x = pilot.execute([k],output=path,vision_cache=vision,**kw)
    row = x['results'][0]
    print(k,row['execution_status'],row.get('visual_items_seeded'),row.get('route_pass'),row.get('error_type'),flush=True)
    if row['execution_status']=='completed' and lanes[k]=='shared':
        assert row['visual_items_seeded']==582
        assert row['image_vectors_seeded']==582
    if row['execution_status']=='error':
        raise RuntimeError('Execution unavailable: '+k)
    prior = read(jp)['results'] if jp.exists() else []
    if prior and prior[0]['status']=='error':
        write(d.name+'/judge_error_'+uuid4().hex+'.json',read(jp))
    y = judge.execute(x,existing_results=prior,output=jp,evidence_profile=PROFILE,**kw)
    if any(r['status']=='error' for r in y['results']):
        raise RuntimeError('Judge unavailable: '+k)
    return x,y

if __name__=='__main__':
    ids = [c['case_id'] for c in m['cases'] if c['split']=='development' and
           (scope!='smoke' or c['case_id'][7:] in ('R009','M002','S001','I003','C002','G004'))]
    assert scope in ('development','smoke','special','feedback','recheck','events','recall','cold','eventfix','slate','weather')
    if scope=='special' and '--check' in sys.argv:
        ids = ['SPECIAL-X001','SPECIAL-X010','SPECIAL-X022']
    assert content_sha256(pilot.load_visual_attribute_cache(vision))==read(out/'audit.json')['vision_sha256']
    with ProcessPoolExecutor(max_workers=1 if scope=='feedback' else 3) as pool:
        pairs = []
        incomplete = []
        for start in range(0,len(ids),3):
            batch = [pool.submit(work,k) for k in ids[start:start+3]]
            for key, future in zip(ids[start:start+3], batch):
                try:
                    pairs.append(future.result())
                except RuntimeError as error:
                    if scope not in ('events','eventfix','slate','weather') or str(error) != 'Execution unavailable: '+key:
                        raise
                    failure = read(d/(key+'.json'))['results'][0]['turns'][-1]['assistant_payload']
                    if failure.get('http_status') != 422:
                        raise
                    incomplete.append(key)
        if incomplete:
            raise RuntimeError('Validation failures; no aggregate written: '+', '.join(incomplete))
    for lane in set(lanes[k] for k in ids):
        selected = [pair for k,pair in zip(ids,pairs) if lanes[k]==lane]
        x = merge_reports([a for a,b in selected])
        y = judge._report(x,m,[v for a,b in selected for v in b['results']],PROFILE)
        z = grade_report.grade_report(x,y,**kw)
        prefix = 'special_check' if scope=='special' and '--check' in sys.argv else scope
        for name,obj in [('execution',x),('judge',y),('grades',z)]:
            write(d.name+'/'+prefix+'_'+lane+'_'+PROFILE+'_'+name+'.json',obj)
        print(lane,z['judge_status'],z['aggregate']['terminal_counts'])
