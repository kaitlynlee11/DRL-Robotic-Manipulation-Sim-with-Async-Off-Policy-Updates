"""Aggregate recorded interval metrics and transplant native chart slides."""
from pathlib import Path
from zipfile import ZipFile
import csv,json,sys,math,statistics as st,collections,posixpath,re
import xml.etree.ElementTree as E
b=Path(sys.argv[1]);P='http://schemas.openxmlformats.org/presentationml/2006/main';A='http://schemas.openxmlformats.org/drawingml/2006/main';R='http://schemas.openxmlformats.org/officeDocument/2006/relationships';PR='http://schemas.openxmlformats.org/package/2006/relationships';CT='http://schemas.openxmlformats.org/package/2006/content-types'
for prefix,uri in [('p',P),('a',A),('r',R)]:E.register_namespace(prefix,uri)
def xml(r):
 if r.tag.startswith('{'+PR+'}'):E.register_namespace('',PR)
 if r.tag.startswith('{'+CT+'}'):E.register_namespace('',CT)
 return E.tostring(r,encoding='utf-8',xml_declaration=True)
if sys.argv[2]=='data':
 groups=collections.defaultdict(list)
 with Path('results/naf-her-p02-both-tasks-30-seeds/evaluation-history.csv').open() as f:
  for row in csv.DictReader(f):
   task,method,w,step=row['task'],row['method'],int(row['workers']),int(float(row['step']))
   alg='NAF' if method.startswith('NAF') else 'DDPG';replay='her' if 'HER' in method else 'uniform'
   for metric,col in [('success','success_rate'),('reward','training_mean_return')]:
    value=float(row[col]);
    if math.isfinite(value):groups[task,alg,replay,w,metric,step].append((int(row['seed']),value))
 output=[]
 for task in ('reach3d','door'):
  for alg in ('NAF','DDPG'):
   for replay in ('uniform','her'):
    for w in (1,2,4):
     for metric in ('success','reward'):
      steps=range(0 if metric=='success' else 2000,20001,2000);x=[];y=[]
      for step in steps:
       vals=groups[task,alg,replay,w,metric,step]
       assert len(vals)==30 and len({s for s,v in vals})==30,(task,alg,replay,w,metric,step,len(vals))
       x.append(step/1000);y.append(st.mean(v for s,v in vals))
      output.append(dict(task=task,algorithm=alg,replay=replay,workers=w,metric=metric,x=x,y=y))
 (b/'data.json').write_text(json.dumps(output));print('Aggregated 30 seeds for every checkpoint and curve.');sys.exit()
with ZipFile(b/'source.pptx') as old,ZipFile(sys.argv[3]) as new:
 parts={n:old.read(n) for n in old.namelist()};pres=E.fromstring(parts['ppt/presentation.xml']);prels=E.fromstring(parts['ppt/_rels/presentation.xml.rels']);ids=pres.find('{'+P+'}sldIdLst');relmap={r.get('Id'):r.get('Target') for r in prels}
 ordered=[posixpath.normpath(posixpath.join('ppt',relmap[x.get('{'+R+'}id')])) for x in ids]
 texts=[' '.join(t.text or '' for t in E.fromstring(parts[n]).findall('.//{'+A+'}t')) for n in ordered]
 replace=[next(n for n,t in zip(ordered,texts) if t.startswith(title)) for title in ('Reaching: success per interaction','Door pushing: success per interaction')]
 anchor=next(i for i,t in enumerate(texts) if t.startswith('Episodes until first'))
 slide_num=max(int(re.search(r'slide(\d+)\.xml$',n)[1]) for n in parts if re.match(r'ppt/slides/slide\d+\.xml$',n))+1
 roots=replace+[f'ppt/slides/slide{slide_num+i}.xml' for i in range(2)]
 mapping={f'ppt/slides/slide{i+1}.xml':n for i,n in enumerate(roots)}
 blank=next((n for n in parts if re.match(r'ppt/slideLayouts/slideLayout\d+\.xml$',n) and E.fromstring(parts[n]).get('type')=='blank'),'ppt/slideLayouts/slideLayout1.xml')
 copied=set();generated_ct=E.fromstring(new.read('[Content_Types].xml'));source_ct=E.fromstring(parts['[Content_Types].xml']);source_types={e.get('PartName') for e in source_ct};overrides={e.get('PartName').lstrip('/'):e.get('ContentType') for e in generated_ct if e.get('PartName')}
 def transfer(name):
  if name.startswith('ppt/slideLayouts/'):return blank
  if name.startswith('ppt/notesMasters/'):return 'ppt/notesMasters/notesMaster1.xml'
  dest=mapping.setdefault(name,'ppt/interaction-curves/'+name.removeprefix('ppt/'))
  if name in copied:return dest
  copied.add(name);parts[dest]=new.read(name)
  if name in overrides and '/'+dest not in source_types:
   E.SubElement(source_ct,'{'+CT+'}Override',{'PartName':'/'+dest,'ContentType':overrides[name]});source_types.add('/'+dest)
  rp=posixpath.join(posixpath.dirname(name),'_rels',posixpath.basename(name)+'.rels')
  dest_rp=posixpath.join(posixpath.dirname(dest),'_rels',posixpath.basename(dest)+'.rels')
  if rp in new.namelist():
   relationships=E.fromstring(new.read(rp))
   for rel in relationships:
    if rel.get('TargetMode')=='External':continue
    target=rel.get('Target');resolved=target.lstrip('/') if target.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(name),target))
    rel.set('Target',posixpath.relpath(transfer(resolved),posixpath.dirname(dest)))
   parts[dest_rp]=xml(relationships)
  return dest
 for name in list(mapping):transfer(name)
 # Carry default content types needed by the native chart workbooks.
 extensions={e.get('Extension') for e in source_ct if e.get('Extension')}
 for e in generated_ct:
  if e.get('Extension') and e.get('Extension') not in extensions:source_ct.append(e);extensions.add(e.get('Extension'))
 nextid=max(int(x.get('id')) for x in ids)+1;rid=max(int(x.get('Id')[3:]) for x in prels if x.get('Id','').startswith('rId'))+1
 for i,dest in enumerate(roots[2:]):
  r=f'rId{rid+i}';E.SubElement(prels,'{'+PR+'}Relationship',{'Id':r,'Type':R+'/slide','Target':posixpath.relpath(dest,'ppt')});ids.insert(anchor+i,E.Element('{'+P+'}sldId',{'id':str(nextid+i),'{'+R+'}id':r}))
 parts['ppt/presentation.xml']=xml(pres);parts['ppt/_rels/presentation.xml.rels']=xml(prels);parts['[Content_Types].xml']=xml(source_ct)
 with ZipFile(b/'candidate.pptx','w') as out:
  for name,content in parts.items():out.writestr(name,content)
 (b/'changed-charts.json').write_text('[]')
 (b/'merge-details.json').write_text(json.dumps(dict(replaced=replace,added=roots[2:],inserted_at=anchor+1)))
 print('Replaced success slides and inserted reward slides at',anchor+1,anchor+2)
