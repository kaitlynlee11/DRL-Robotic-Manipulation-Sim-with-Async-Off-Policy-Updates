from pathlib import Path
from zipfile import ZipFile
import sys,json,statistics as st,xml.etree.ElementTree as E,posixpath,re
b=Path(sys.argv[1]);root=Path.cwd()
if sys.argv[2]=='data':
 m=json.loads((root/'results/naf-her-p02-both-tasks-30-seeds/manifest.json').read_text());rows=[]
 for task in ('reach3d','door'):
  for w in (1,2,4):
   row=['Reaching' if task=='reach3d' else 'Door pushing',str(w)]
   for method in ('DDPG uniform','DDPG HER 0.2','NAF 0.01','NAF HER 0.2'):
    paths=[root/'results/naf-her-p02-both-tasks-30-seeds'/task/f'w{w}-seed{s}' for s in range(30)] if method=='NAF HER 0.2' else [Path(x['source']) for x in m['baselines'] if x['task']==task and int(x['workers'])==w and x['method']==method]
    assert len(paths)==30
    v=[json.loads((p/'summary.json').read_text())['average_training_episodic_reward'] for p in paths]
    row.append(f'{st.mean(v):.2f} ± {st.stdev(v):.2f}')
   rows.append(row)
 (b/'data.json').write_text(json.dumps(rows));sys.exit()
P='http://schemas.openxmlformats.org/presentationml/2006/main';A='http://schemas.openxmlformats.org/drawingml/2006/main';R='http://schemas.openxmlformats.org/officeDocument/2006/relationships';PR='http://schemas.openxmlformats.org/package/2006/relationships';CT='http://schemas.openxmlformats.org/package/2006/content-types'
for prefix,uri in [('p',P),('a',A),('r',R)]:E.register_namespace(prefix,uri)
def xml(r):
 if r.tag.startswith('{'+PR+'}'):E.register_namespace('',PR)
 if r.tag.startswith('{'+CT+'}'):E.register_namespace('',CT)
 return E.tostring(r,encoding='utf-8',xml_declaration=True)
with ZipFile(b/'source.pptx') as old,ZipFile(b/'new-slide.pptx') as new:
 parts={n:old.read(n) for n in old.namelist()};pres=E.fromstring(parts['ppt/presentation.xml']);rels=E.fromstring(parts['ppt/_rels/presentation.xml.rels']);ids=pres.find('{'+P+'}sldIdLst');targets={r.get('Id'):r.get('Target') for r in rels}
 anchor=None
 for i,item in enumerate(ids):
  name=posixpath.normpath(posixpath.join('ppt',targets[item.get('{'+R+'}id')]))
  if 'Episodes until first' in ''.join(E.fromstring(parts[name]).itertext()):anchor=i;break
 assert anchor is not None
 number=max(int(re.search(r'slide(\d+)\.xml$',n)[1]) for n in parts if re.match(r'ppt/slides/slide\d+\.xml$',n))+1
 note=max(int(re.search(r'notesSlide(\d+)\.xml$',n)[1]) for n in parts if re.match(r'ppt/notesSlides/notesSlide\d+\.xml$',n))+1
 rid='rId'+str(max(int(r.get('Id')[3:]) for r in rels if r.get('Id','').startswith('rId'))+1)
 ids.insert(anchor,E.Element('{'+P+'}sldId',{'id':str(max(int(e.get('id')) for e in ids)+1),'{'+R+'}id':rid}))
 E.SubElement(rels,'{'+PR+'}Relationship',{'Id':rid,'Type':R+'/slide','Target':f'slides/slide{number}.xml'})
 parts['ppt/presentation.xml']=xml(pres);parts['ppt/_rels/presentation.xml.rels']=xml(rels)
 slide=f'ppt/slides/slide{number}.xml';notes=f'ppt/notesSlides/notesSlide{note}.xml';parts[slide]=new.read('ppt/slides/slide1.xml');parts[notes]=new.read('ppt/notesSlides/notesSlide1.xml')
 # Reuse the source deck's blank slide layout and notes master.
 sr=E.Element('{'+PR+'}Relationships');E.SubElement(sr,'{'+PR+'}Relationship',{'Id':'rId1','Type':R+'/slideLayout','Target':'../slideLayouts/slideLayout1.xml'});E.SubElement(sr,'{'+PR+'}Relationship',{'Id':'rId2','Type':R+'/notesSlide','Target':f'../notesSlides/notesSlide{note}.xml'})
 parts[f'ppt/slides/_rels/slide{number}.xml.rels']=xml(sr)
 nr=E.fromstring(old.read('ppt/notesSlides/_rels/notesSlide1.xml.rels'))
 for r in nr:
  if r.get('Type','').endswith('/slide'):r.set('Target',f'../slides/slide{number}.xml')
 parts[f'ppt/notesSlides/_rels/notesSlide{note}.xml.rels']=xml(nr)
 ct=E.fromstring(parts['[Content_Types].xml'])
 for name,kind in [(slide,'slide'),(notes,'notesSlide')]:E.SubElement(ct,'{'+CT+'}Override',{'PartName':'/'+name,'ContentType':f'application/vnd.openxmlformats-officedocument.presentationml.{kind}+xml'})
 parts['[Content_Types].xml']=xml(ct)
 with ZipFile(b/'candidate.pptx','w') as out:
  for n,v in parts.items():out.writestr(n,v)
 print('Inserted reward slide at position',anchor+1)
