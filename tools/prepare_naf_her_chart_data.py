"""Preserve six historical charts and snapshot newly authored comparison data."""
from pathlib import Path
import json,sys,zipfile,subprocess,posixpath,xml.etree.ElementTree as E
source,candidate,output=sys.argv[1:]
ns='http://schemas.openxmlformats.org/drawingml/2006/chart'
with zipfile.ZipFile(source) as z:
    changed=[n for n in z.namelist() if '/charts/' in n and '/_rels/' not in n and n.endswith('.xml') and int(posixpath.basename(n)[5:-4])>=7]
skip=Path(output).with_suffix('.changed.json');skip.write_text(json.dumps(changed))
subprocess.run([sys.executable,str(Path(__file__).with_name('restore_presentation_chart_data.py')),source,candidate,output,str(skip)],check=True)
with zipfile.ZipFile(output) as z:parts={n:z.read(n) for n in z.namelist()}
for name in list(parts):
    if '/charts/' not in name or '/_rels/' in name or not name.endswith('.xml') or int(posixpath.basename(name)[5:-4])<7:continue
    chart=E.fromstring(parts[name])
    for parent in chart.iter():
        for child in list(parent):
            if child.tag==f'{{{ns}}}externalData':parent.remove(child)
            elif child.tag in (f'{{{ns}}}numRef',f'{{{ns}}}strRef'):
                kind='num' if child.tag.endswith('numRef') else 'str';cache=child.find(f'{{{ns}}}{kind}Cache');assert cache is not None
                child.tag=f'{{{ns}}}{kind}Lit';child[:]=list(cache)
    parts[name]=E.tostring(chart,encoding='utf-8',xml_declaration=True)
    parts.pop(posixpath.join(posixpath.dirname(name),'_rels',posixpath.basename(name)+'.rels'),None)
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
    for name,data in parts.items():z.writestr(name,data)
