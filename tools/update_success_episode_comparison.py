"""Extend first-100% checkpoint episode tables from existing audited run paths."""
from pathlib import Path
import csv,json,statistics

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/episodes-to-100-percent-success.md'
DATA=DOC.with_suffix('.json')
INDEX=ROOT/'results/naf-door-001-30-seeds/comparison-run-results.csv'
METHODS=('NAF 0.01','DDPG HER 0.2','DDPG uniform')

def main():
    with INDEX.open() as file:policies=list(csv.DictReader(file))
    records=[]
    for policy in policies:
        assert policy['status']=='completed'
        path=Path(policy['source'])
        config=json.loads((path/'config.json').read_text())
        assert config['experiment']['eval_episodes']==20
        with (path/'evaluation.csv').open() as file:history=list(csv.DictReader(file))
        with (path/'episodes.csv').open() as file:episodes=list(csv.DictReader(file))
        assert [int(float(h['step'])) for h in history]==list(range(0,20001,2000))
        first=next((h for h in history if float(h['success_rate'])==1),None)
        checkpoint=first or history[-1]
        step=int(float(checkpoint['step']))
        count=int(float(checkpoint['completed_episodes']))
        assert count==sum(int(e['step'])<=step for e in episodes),(path,step)
        records.append(dict(task=policy['task'],method=policy['method'],workers=int(policy['workers']),
            seed=int(policy['seed']),reached=first is not None,
            first_100_step=step if first else None,episodes_to_first_100=count if first else None,
            observed_step=step,observed_completed_episodes=count,source=str(path)))
    groups=[]
    for task in ('door','reach3d'):
        for size in (10,30):
            for workers in (1,2,4):
                for method in METHODS:
                    group=[r for r in records if r['task']==task and r['workers']==workers and r['method']==method and r['seed']<size]
                    assert len(group)==size and sorted(r['seed'] for r in group)==list(range(size))
                    values=[r['episodes_to_first_100'] for r in group if r['reached']]
                    groups.append(dict(task=task,workers=workers,method=method,seeds=size,reached=len(values),
                        mean=statistics.mean(values) if values else None,
                        sd=statistics.stdev(values) if len(values)>1 else None))
    prior=json.loads(DATA.read_text())
    # Verify reused door baselines match the published tables before extending.
    for size in (10,30):
        for old in prior['groups'][str(size)]:
            method={'Uniform':'DDPG uniform','HER 0.2':'DDPG HER 0.2'}.get(old['replay'])
            if method:
                new=next(g for g in groups if g['task']=='door' and g['seeds']==size and g['workers']==old['workers'] and g['method']==method)
                assert new['reached']==old['reached'] and abs(new['mean']-old['mean'])<1e-10 and abs(new['sd']-old['sd'])<1e-10
    text=DOC.read_text(encoding='utf-8')
    text=text.replace('# Door pushing: episodes until the first 100% evaluation checkpoint',
                      '# Door pushing and reaching: episodes until the first 100% evaluation checkpoint')
    text=text.replace('The success criterion is the corrected door task: at least 45 degrees open for five consecutive steps. All arms use matched 16-input goal-conditioned observations and the same hyperparameters and 20,000-interaction budget.',
        'Door pushing requires at least 45 degrees open for five consecutive steps, using the corrected progress_v2 reward and matched 16-input goal-conditioned observations. '
        'Reaching requires staying within 0.025 m of the target for five steps, using matched 15-input observations. Every run has 20,000 aggregate real interactions and 19,000 learner updates. '
        'NAF uses uniform replay and one Adam optimizer at 0.01; DDPG uses actor/critic Adam rates 0.001/0.001. Architectures differ between algorithms, so these are tuned-method comparisons.')
    text=text.replace('## Same ten seeds across all fractions (0-9)','## Door pushing: same ten seeds across methods and fractions (0-9)')
    text=text.replace('## Available thirty-seed comparison (0-29)','## Door pushing: thirty-seed comparison (0-29)')
    text=text.replace('Uniform and HER 0.2 have a completed matched 30-seed comparison.',
        'NAF 0.01, uniform DDPG and DDPG HER 0.2 have completed matched 30-seed comparisons.')
    text=text.replace('| Workers | Replay |','| Workers | Policy training |')
    # Insert NAF into both original door tables, retaining all HER-fraction rows.
    sections=text.split('## Interpretation',1)
    body=sections[0]
    if '\n## Reaching: thirty-seed comparison (0-29)' in body:
        body=body.split('\n## Reaching: thirty-seed comparison (0-29)',1)[0]+'\n'
    for size in (10,30):
        heading='## Door pushing: same ten' if size==10 else '## Door pushing: thirty'
        begin=body.index(heading)
        end=body.find('\n## ',begin+1)
        if end<0:end=len(body)
        block=body[begin:end]
        for workers in (1,2,4):
            g=next(g for g in groups if g['task']=='door' and g['seeds']==size and g['workers']==workers and g['method']=='NAF 0.01')
            row=format_row(g)
            anchor=f'| {workers} | Uniform |'
            if f'| {workers} | NAF 0.01 |' not in block:block=block.replace(anchor,row+'\n'+anchor,1)
        body=body[:begin]+block+body[end:]
    reaching=['## Reaching: thirty-seed comparison (0-29)','',
        'Matched seeds 0-29 compare NAF 0.01, DDPG HER candidate fraction 0.2 and uniform DDPG. '
        'Means +/- sample SD include only seeds that reached a 20/20 monitoring checkpoint. '
        'Unreached seeds remain censored at the interaction budget and are shown in the last column. '
        'The NAF rate was selected using reaching seeds 0-9; the 30-seed aggregate reuses those seeds.','',
        '| Workers | Policy training | Mean episodes +/- SD | Seeds reaching 100% |',
        '|---:|---|---:|---:|']
    reaching += [format_row(g) for g in groups if g['task']=='reach3d' and g['seeds']==30]
    text=body+'\n'.join(reaching)+'\n\n## Interpretation'+sections[1]
    if '- NAF door:' not in text:
        text=text.replace('## Sources\n','## Sources\n\n'
            '- NAF door: `results/naf-door-001-30-seeds/naf/w{workers}-seed{seed}/evaluation.csv`.\n'
            '- Reaching and matched policy source paths: [combined run index](../results/naf-door-001-30-seeds/comparison-run-results.csv). Each path supplies `evaluation.csv` and `episodes.csv`.\n')
    record_note=' The `matched_policy_comparison` section contains the added NAF and reaching summaries and per-seed records; unreached crossings use null values.'
    if record_note not in text:
        text=text.replace('The 0-9 records appear in both subsets deliberately; do not pool subsets.',
            'The 0-9 records appear in both subsets deliberately; do not pool subsets.'+record_note)
    while record_note+record_note in text:text=text.replace(record_note+record_note,record_note)
    prior['matched_policy_comparison']=dict(source_index=str(INDEX.relative_to(ROOT)),groups=groups,runs=records)
    DATA.write_text(json.dumps(prior,indent=2)+'\n',encoding='utf-8')
    DOC.write_text(text,encoding='utf-8')
    for g in groups:
        if g['seeds']==30:print(g)

def format_row(g):
    mean='Not reached' if g['mean'] is None else f"{g['mean']:.2f} +/- {g['sd']:.2f}" if g['sd'] is not None else f"{g['mean']:.2f} (SD unavailable)"
    return f"| {g['workers']} | {g['method']} | {mean} | {g['reached']}/{g['seeds']} |"

if __name__=='__main__':main()
