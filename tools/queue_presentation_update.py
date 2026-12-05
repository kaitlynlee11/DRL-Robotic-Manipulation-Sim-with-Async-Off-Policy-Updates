"""Prepare a presentation update and execute it after the door study completes."""
from pathlib import Path
import argparse,csv,hashlib,json,os,subprocess,time,traceback,zipfile,re
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/'tmp/presentation-update'
OUT=ROOT/'docs/presentation'
STATUS=BUILD/'job-status.json'
STUDY=ROOT/'results/naf-door-001-30-seeds'
RUNTIME=Path('C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies')
def read(p):return json.loads(p.read_text())
def state(**kw):
    d=read(STATUS) if STATUS.exists() else {};d.update(kw);p=STATUS.with_suffix('.tmp');p.write_text(json.dumps(d,indent=2));p.replace(STATUS)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare():
    BUILD.mkdir(exist_ok=True,parents=True)
    for name in ('asynchronous-ddpg-research.pptx','speaker-script.md'):(BUILD/('original-'+name)).write_bytes((OUT/name).read_bytes())
    notes=[]
    with zipfile.ZipFile(OUT/'asynchronous-ddpg-research.pptx') as z:
        for i in range(1,21):
            node=ET.fromstring(z.read(f'ppt/notesSlides/notesSlide{i}.xml'))
            t='\n'.join(''.join(n.text or '' for n in paragraph.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/main}t')) for paragraph in node.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/main}p'))
            notes.append(re.sub(r'^Slide \d+ \|[^\n]*\n\n','',t).strip())
    (BUILD/'source-notes.json').write_text(json.dumps(notes,indent=2))
    state(phase='waiting_for_door_results',started_epoch=time.time(),source_hashes={n:digest(OUT/n) for n in ('asynchronous-ddpg-research.pptx','speaker-script.md')})
def data():
    with (STUDY/'comparison-run-results.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==540 and all(r['status']=='completed' for r in rows),'Incomplete study: review failures before presentation claims'
    groups={};metrics={};methods=('NAF 0.01','DDPG HER 0.2','DDPG uniform')
    for task in ('reach3d','door'):
        groups[task]={};metrics[task]={}
        for w in (1,2,4):
            g=[r for r in rows if r['task']==task and int(r['workers'])==w];assert len(g)==90
            histories={}
            for method in methods:
                selected=sorted([r for r in g if r['method']==method],key=lambda r:int(r['seed']))
                assert len(selected)==30
                histories[method]=[list(csv.DictReader((Path(r['source'])/'evaluation.csv').open())) for r in selected]
                metrics[task][f'{w}:{method}']={k:float(np.mean([float(r[k]) for r in selected])) for k in ('fresh_success','fresh_reward','training_seconds')}
            low=max(float(h[0]['wall_seconds']) for v in histories.values() for h in v)
            high=min(float(h[-1]['wall_seconds']) for v in histories.values() for h in v)
            x=np.linspace(low,high,7)
            groups[task][w]=dict(steps=list(range(0,20001,2000)),seconds=x.tolist(),series={m:dict(
                interactions=np.mean([[float(r['success_rate']) for r in h] for h in v],axis=0).tolist(),
                time=np.mean([np.interp(x,[float(r['wall_seconds']) for r in h],[float(r['success_rate']) for r in h]) for h in v],axis=0).tolist()) for m,v in histories.items()})
    insights=[]
    for task in ('reach3d','door'):
        for method in methods:
            a={int(r['seed']):float(r['training_seconds']) for r in rows if r['task']==task and r['method']==method and int(r['workers'])==1}
            b={int(r['seed']):float(r['training_seconds']) for r in rows if r['task']==task and r['method']==method and int(r['workers'])==4}
            delta=np.array([b[s]-a[s] for s in range(30)])
            ci=np.quantile(np.random.default_rng(20261205).choice(delta,(10000,30)).mean(1),[.025,.975])
            insights.append(f"{task}, {method}: four minus one worker training time {delta.mean():+.2f} s, paired 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}].")
    payload=dict(groups=groups,metrics=metrics,insights=insights,methods=methods)
    (BUILD/'comparison-data.json').write_text(json.dumps(payload,indent=2))
def run():
    try:
        while True:
            s=read(STUDY/'job-status.json')
            if s['phase'] in ('completed','completed_with_numerical_failures'):break
            if s['phase']=='failed':raise RuntimeError('Door study failed; slide update needs completed audited results')
            state(phase='waiting_for_door_results',door_completed=s['completed'],door_planned=s['planned_runs']);time.sleep(5)
        for n,h in read(STATUS)['source_hashes'].items():assert digest(OUT/n)==h,f'{n} changed after queueing; refusing to overwrite edits'
        data();state(phase='building_and_validating')
        env=dict(os.environ,RUNTIME_NODE_MODULES=str(RUNTIME/'node/node_modules'))
        subprocess.run([str(RUNTIME/'node/bin/node.exe'),str(ROOT/'tools/update_research_presentation.mjs')],cwd=ROOT,env=env,check=True)
        with zipfile.ZipFile(OUT/'asynchronous-ddpg-research.pptx') as z:
            assert len([n for n in z.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml')])==25
            from PIL import Image
            import io
            gifs=[n for n in z.namelist() if n.endswith('.gif')]
            assert len(gifs)==2 and all(Image.open(io.BytesIO(z.read(n))).n_frames>1 for n in gifs)
        readme=OUT/'README.md'
        text=readme.read_text(encoding='utf-8').replace('20 editable PowerPoint slides','25 editable PowerPoint slides')
        if 'animations play' not in text:text+='\nThe robot-task animations play in Slide Show mode; edit or static preview may show the first frame. Their provenance is recorded in assets/animation-provenance.json. Five added slides compare NAF 0.01, HER 0.2 and uniform DDPG on both tasks.\n'
        readme.write_text(text,encoding='utf-8')
        (OUT/'update-status.md').write_text('# Presentation update complete\n\nThe deck and timed speaker script now include the completed 30-seed two-task comparison, five new result slides, and two embedded successful uniform-DDPG animations. The presentation has 25 slides and a planned 20-minute delivery.\n',encoding='utf-8')
        state(phase='completed',finished_epoch=time.time())
    except BaseException:state(phase='failed',error=traceback.format_exc());raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','run'));a=p.parse_args();{'prepare':prepare,'run':run}[a.command]()
