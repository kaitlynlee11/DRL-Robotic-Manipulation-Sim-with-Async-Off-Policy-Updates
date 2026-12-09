"""Guarded original-filename replacement after the NAF/HER study finishes."""
from pathlib import Path
import hashlib,json,sys,time
root=Path(sys.argv[1]);status=root/'job-status.json'
delivery=json.loads((root/'presentation-ready.json').read_text())
source=Path(delivery['source']);revision=Path(delivery['updated'])
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def update(**fields):
    state=json.loads(status.read_text());state.update(fields);temp=status.with_suffix('.replacement.tmp');temp.write_text(json.dumps(state,indent=2));temp.replace(status)
while True:
    state=json.loads(status.read_text())
    if state['phase'].startswith('completed'):break
    if state['phase']=='failed':raise SystemExit(0)
    time.sleep(5)
if state.get('presentation')=='updated':raise SystemExit(0)
update(presentation='copy_ready_waiting_for_original_unlock')
while True:
    current=digest(source)
    if current==digest(revision):update(presentation='updated');break
    if current!=delivery['source_sha256']:
        update(presentation='copy_ready_preserved_intervening_edits',presentation_note='Original deck changed while open; completed updated copy is retained.');break
    staged=source.with_name('.'+source.name+'.staged');staged.write_bytes(revision.read_bytes())
    try:staged.replace(source);update(presentation='updated');break
    except PermissionError:time.sleep(5)
