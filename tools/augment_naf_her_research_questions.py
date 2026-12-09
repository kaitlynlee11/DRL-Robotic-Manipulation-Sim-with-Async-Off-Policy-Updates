"""Add sample-efficiency and stability analyses without changing training."""
import csv,json,sys
from pathlib import Path
import numpy as np
from ddpg.naf_lr_study import interval

QUESTIONS=[
 'Does increasing the number of asynchronous workers improve the sample efficiency of off-policy deep reinforcement learning?',
 'How does the number of workers affect learning stability and final policy performance?',
 'Does changing the replay type to hindsight replay help the same goal-conditioned policy?']

def metrics(history):
    h=sorted(history,key=lambda r:float(r['step']));values=np.array([float(r['success_rate']) for r in h])
    first=None
    for i in range(1,len(h)):
        if values[i-1]>=.9 and values[i]>=.9:first=i;break
    return dict(criterion_reached=first is not None,
        capped_interactions=float(h[first]['step']) if first is not None else 20000.,
        max_drawdown_pp=float(100*np.max(np.maximum.accumulate(values)-values)),
        final_drop_pp=float(100*(max(values)-values[-1])),
        tail_sd_pp=float(100*np.std(values[-5:],ddof=0)),
        collapse_after_criterion=bool(np.any(values[first+1:]<.5)) if first is not None else None)

def augment(root,preview=False):
    root=Path(root);name='presentation-data-preview.json' if preview else 'presentation-data.json';p=root/name;data=json.loads(p.read_text())
    with (root/('preview-run-results.csv' if preview else 'comparison-run-results.csv')).open() as f:rows=list(csv.DictReader(f))
    with (root/('preview-history.csv' if preview else 'evaluation-history.csv')).open() as f:histories=list(csv.DictReader(f))
    grouped={}
    for r in histories:grouped.setdefault((r['task'],r['method'],int(r['workers']),int(r['seed'])),[]).append(r)
    results={}
    for r in rows:
        if r['status']!='completed':continue
        key=r['task'],r['method'],int(r['workers']),int(r['seed'])
        results[key]=dict(**metrics(grouped[key]),fresh_success=float(r['fresh_success']))
    summaries=[]
    for task in ('reach3d','door'):
        for w in (1,2,4):
            for method in data['methods']:
                group=[v for (t,m,workers,seed),v in results.items() if t==task and m==method and workers==w]
                g=dict(task=task,method=method,workers=w,completed=len(group),criterion_reached=sum(v['criterion_reached'] for v in group),collapses=sum(v['collapse_after_criterion'] is True for v in group))
                for field in ('capped_interactions','max_drawdown_pp','final_drop_pp','tail_sd_pp'):
                    vals=[r[field] for r in group];g[field]=dict(mean=float(np.mean(vals)) if vals else None,sd=float(np.std(vals,ddof=1)) if len(vals)>1 else None)
                summaries.append(g)
    comparisons=[]
    for task in ('reach3d','door'):
        for method in data['methods']:
            for workers in (2,4):
                for metric in ('capped_interactions','max_drawdown_pp','tail_sd_pp'):
                    seeds=[s for s in range(30) if (task,method,workers,s) in results and (task,method,1,s) in results]
                    if seeds:comparisons.append(dict(task=task,policy=method,contrast=f'{workers} vs 1',metric=metric,pairs=len(seeds),**interval([results[task,method,workers,s][metric]-results[task,method,1,s][metric] for s in seeds])))
        for her,uniform in [('NAF HER 0.2','NAF uniform'),('DDPG HER 0.2','DDPG uniform')]:
            for workers in (1,2,4):
                for metric in ('fresh_success','capped_interactions','max_drawdown_pp','tail_sd_pp'):
                    seeds=[s for s in range(30) if (task,her,workers,s) in results and (task,uniform,workers,s) in results]
                    if seeds:comparisons.append(dict(task=task,policy=her+' minus uniform',contrast=f'{workers} workers',metric=metric,pairs=len(seeds),**interval([results[task,her,workers,s][metric]-results[task,uniform,workers,s][metric] for s in seeds])))
    data.update(research_questions=QUESTIONS,stability=summaries,question_contrasts=comparisons)
    p.write_text(json.dumps(data,indent=2))
    if preview:return
    write_rows=[]
    for key,value in results.items():write_rows.append(dict(task=key[0],policy=key[1],workers=key[2],seed=key[3],**value))
    with (root/'sample-efficiency-and-stability.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(write_rows[0]));writer.writeheader();writer.writerows(write_rows)
    lines=['## Analysis organized by the research questions','']
    for i,q in enumerate(QUESTIONS,1):lines.extend([f'{i}. {q}',''])
    lines+=['These analyses use the completed matched policy runs. Worker comparisons pair seeds within a training type. Replay comparisons pair HER and uniform within the same algorithm, architecture, goal-conditioned inputs and task. They compare policy training procedures, not identical learned parameter values.','',
        '**Sample efficiency:** first checkpoint completing two consecutive monitoring evaluations at >=90% success. The budget-capped interaction count is min(first observed attainment, 20,000), averaged over completed seeds. An unreached completed run contributes the cap to this restricted measure, rather than an invented successful crossing. Reached counts must be read alongside it. Numerical failures remain excluded and are reported in the main completion table.','',
        '**Stability:** maximum drawdown is the largest earlier monitoring-success peak minus a later checkpoint. Tail SD is each run\'s population SD over its last five monitoring checkpoints. Collapse counts a checkpoint below 50% after sustained >=90% attainment, with criterion-reaching runs as its denominator. These descriptive metrics were selected before completing the new study, after prior baseline inspection. Twenty monitoring starts give 5-percentage-point resolution; 2,000-interaction spacing can miss transient changes. Seed SD in final fresh success measures between-run variability, rather than within-run stability.','',
        '| Task | Workers | Policy | Completed | Reached sustained 90% | Capped mean interactions | Max drawdown mean (pp) | Tail SD mean (pp) | Collapses / criterion reached |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x:'unavailable' if x is None else f'{x:.2f}'
    for g in summaries:lines.append(f"| {g['task']} | {g['workers']} | {g['method']} | {g['completed']}/30 | {g['criterion_reached']} | {fmt(g['capped_interactions']['mean'])} | {fmt(g['max_drawdown_pp']['mean'])} | {fmt(g['tail_sd_pp']['mean'])} | {g['collapses']}/{g['criterion_reached']} |")
    lines+=['','### Paired sample-efficiency, stability and replay comparisons','',
        'Mean differences and 95% seed-bootstrap intervals over complete pairs, unadjusted for multiple comparisons. Lower capped interactions, drawdown and tail SD favor the first setting; higher fresh success favors it. Differences in seed count or failure exclusion can affect interpretation.','',
        '| Task | Policy / contrast | Metric | Pairs | Difference [95% CI] |','|---|---|---|---:|---:|']
    for c in comparisons:lines.append(f"| {c['task']} | {c['policy']}, {c['contrast']} | {c['metric']} | {c['pairs']} | {c['mean']:+.2f} [{c['low']:+.2f}, {c['high']:+.2f}] |")
    lines+=['',f'[Per-seed sample-efficiency and stability metrics](../results/{root.name}/sample-efficiency-and-stability.csv).','']
    lines+=['### Learning-rate follow-up completion counts','',
        'Each arm attempts the same reaching seeds 0-9. Only the fixed 0.01 HER arm is new; the uniform-rate and decay arms are historical controls. Means and sample SD exclude numerical failures.','',
        '| Setting | Workers | Completed /10 | Fresh success mean +/- SD (%) |','|---|---:|---:|---:|']
    for r in data['learning_rates']:lines.append(f"| {r['setting']} | {r['workers']} | {r['n']}/10 | {fmt(r['mean'])} +/- {fmt(r['sd'])} |")
    if (root/'setup-overlap.json').exists():
        lines+=['',f'Timing provenance: report/slide-layout validation overlapped the beginning of the new batch. Historical controls were collected in other batches. See [setup overlap](../results/{root.name}/setup-overlap.json); elapsed-time differences can include system-load effects.','']
    report=root.parents[1]/'docs/naf-her-vs-ddpg-both-tasks-30-seed-comparison.md'
    text=report.read_text(encoding='utf-8').split('<!-- research-question-analysis -->')[0].rstrip()
    report.write_text(text+'\n\n<!-- research-question-analysis -->\n'+'\n'.join(lines),encoding='utf-8')

if __name__=='__main__':augment(sys.argv[1],'--preview' in sys.argv)
