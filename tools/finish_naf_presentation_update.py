"""Replace the original deck after PowerPoint releases it, preserving new edits."""
from pathlib import Path
import hashlib,json,time,traceback

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/'tmp/naf-background-slides'
OUT=ROOT/'docs/presentation'
STATUS=BUILD/'replacement-status.json'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(state):
    temp=STATUS.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2));temp.replace(STATUS)
def run():
    state=json.loads(STATUS.read_text())
    if state['phase']=='completed':return
    try:
        source=OUT/'asynchronous-ddpg-research.pptx'
        revision=Path(state['revision'])
        assert digest(revision)==state['revision_sha256'],'The reviewed revision changed'
        while True:
            current=digest(source)
            if current==state['revision_sha256']:break
            if current!=state['original_sha256']:
                state.update(phase='stopped_to_preserve_intervening_edits',message='Original deck changed while open. Completed revision remains available separately.')
                write(state);return
            staged=OUT/'.asynchronous-ddpg-research.pptx.staged'
            staged.write_bytes(revision.read_bytes())
            try:staged.replace(source);break
            except PermissionError:time.sleep(5)
        readme=OUT/'README.md'
        text=readme.read_text(encoding='utf-8').replace('[Updated slide deck](asynchronous-ddpg-research-naf.pptx)','[Slide deck](asynchronous-ddpg-research.pptx)')
        text=text.replace('\nPowerPoint currently locks the original deck. The completed revision is available above. Replacement of the original filename is queued until it is released, with a guard against overwriting intervening edits.\n','\n')
        readme.write_text(text,encoding='utf-8')
        status_doc=OUT/'update-status.md'
        text=status_doc.read_text(encoding='utf-8').split('\nPowerPoint currently holds the original deck open.')[0]
        status_doc.write_text(text+'\nThe original deck filename is also updated.\n',encoding='utf-8')
        state.update(phase='completed',finished_epoch=time.time());write(state)
    except BaseException:
        state.update(phase='failed',error=traceback.format_exc());write(state);raise
if __name__=='__main__':run()
