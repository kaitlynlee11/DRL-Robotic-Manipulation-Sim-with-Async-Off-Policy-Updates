import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';

const root=process.cwd(), build=path.join(root,'tmp/policy-lag-peak');
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies';
process.env.RUNTIME_NODE_MODULES=path.join(runtime,'node/node_modules');
const skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const require=createRequire(path.join(runtime,'node/node_modules/__runtime__.cjs'));
const {Presentation,PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
await fs.mkdir(build,{recursive:true});
const source=path.join(root,'docs/presentation/asynchronous-ddpg-research-presentation.pptx');
const sha=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');

if(process.argv.includes('--inspect')){
  const p=await PresentationFile.importPptx(await FileBlob.load(source));
  for(const n of [30,31,32]){
    const s=p.slides.items[n-1];
    await fs.writeFile(path.join(build,`before-${n}.png`),new Uint8Array(await(await p.export({slide:s,format:'png',scale:1})).arrayBuffer()));
    if(n===31)await fs.writeFile(path.join(build,'before-layout.json'),JSON.stringify(await p.export({slide:s,format:'layout'})));
  }
  console.log('Read-only source previews saved.');
  process.exit(0);
}

// The editable table is authored with Artifact Tool. Only its native objects
// are inserted into the original package so unrelated charts and videos retain
// their original bytes, relationships, layout and animation settings.
const sourceBytes=await fs.readFile(source);
await fs.writeFile(path.join(build,'source.pptx'),sourceBytes);
const manifest=JSON.parse(await fs.readFile(path.join(root,'results/naf-her-p02-both-tasks-30-seeds/manifest.json'),'utf8'));
const methods=['DDPG uniform','DDPG HER 0.2','NAF 0.01 uniform','NAF 0.01 HER 0.2'];
const records=[];
for(const task of ['reach3d','door'])for(const method of methods)for(const workers of [1,2,4]){
  const paths=method==='NAF 0.01 HER 0.2'
    ?manifest.runs.filter(s=>s.task===task&&s.workers===workers).map(s=>path.join(root,'results/naf-her-p02-both-tasks-30-seeds',task,`w${workers}-seed${s.seed}`))
    :manifest.baselines.filter(s=>s.task===task&&s.method===(method==='NAF 0.01 uniform'?'NAF 0.01':method)&&Number(s.workers)===workers).map(s=>s.source);
  if(paths.length!==30)throw Error(`Expected 30 seeds: ${task}, ${method}, ${workers}`);
  const runs=await Promise.all(paths.map(async source=>({source,summary:JSON.parse(await fs.readFile(path.join(source,'summary.json'),'utf8'))})));
  if(runs.some(r=>r.summary.status!=='completed'||!Number.isFinite(r.summary.mean_policy_lag)||!Number.isFinite(r.summary.max_policy_lag)))throw Error('Incomplete lag data');
  records.push({task,method,workers,seeds:30,mean:runs.reduce((v,r)=>v+r.summary.mean_policy_lag,0)/30,meanPeak:runs.reduce((v,r)=>v+r.summary.max_policy_lag,0)/30,sources:paths});
}
await fs.writeFile(path.join(build,'lag-data.json'),JSON.stringify({definition:'Learner updates at receipt minus collector snapshot version; run means include all 20,000 received transitions, including warmup.',records},null,2));
const p=Presentation.create({slideSize:{width:1280,height:720}}),s=p.slides.add();
const navy='#10253F',teal='#007F86',gray='#516172';
function txt(text,left,top,width,height,size,color=navy,bold=false){
  const sh=s.shapes.add({geometry:'textbox',position:{left,top,width,height},fill:'none',line:{fill:'none',width:0}});
  sh.text=text;sh.text.style={typeface:'Arial',fontSize:size,color,bold,insets:0,autoFit:'none'};
}
function styleTable(t,rows,columns,numericStart,bodySize=21){
  t.borders.assign({fill:'#DCE4EC',width:1});
  for(let r=0;r<rows;r++)for(let c=0;c<columns;c++){
    const cell=t.getCell(r,c);cell.fill=r===0?navy:rows===9?(r<5?'#EDF4F7':'#FFFFFF'):r%2?'#EDF4F7':'#FFFFFF';
    cell.text.style={typeface:'Arial',fontSize:bodySize,color:r===0?'#FFFFFF':navy,bold:r===0,alignment:c>=numericStart?'center':'left'};
  }
}
txt('Policy Lag',72,62,1136,70,44,'#000000',true);
txt('Mean lag',72,145,280,38,27,teal,true);
txt('Both tasks · all training paths',72,188,290,32,21,gray);
const means=[1,2,4].map(workers=>{
  const group=records.filter(r=>r.workers===workers);
  if(group.some(r=>Math.abs(r.mean-group[0].mean)>1e-8))throw Error('Mean lag differs across tasks or training paths; cannot collapse.');
  return [String(workers),group[0].mean.toFixed(1)];
});
const meanTable=s.tables.add({rows:4,columns:2,left:72,top:237,width:280,height:184,columnWidths:[130,150],values:[['Workers','Updates'],...means]});
styleTable(meanTable,4,2,0,23);
txt('4 vs 1 workers:\n26% higher mean lag',72,453,280,70,24,teal,true);
txt('Peak lag by algorithm and replay',386,145,822,38,27,teal,true);
txt('Mean of each seed’s maximum · 30 seeds per cell',386,188,822,32,21,gray);
const peaks=[['Task','Algorithm','Replay','1 worker','2 workers','4 workers'],...['reach3d','door'].flatMap(task=>methods.map((method,i)=>[i===0?(task==='reach3d'?'Reaching':'Door pushing'):'',method.startsWith('DDPG')?'DDPG':'NAF 0.01',method.includes('HER')?'HER 0.2':'Uniform',...[1,2,4].map(w=>records.find(r=>r.task===task&&r.method===method&&r.workers===w).meanPeak.toFixed(1))]))];
const peakTable=s.tables.add({rows:9,columns:6,left:386,top:237,width:822,height:315,columnWidths:[160,126,131,135,135,135],values:peaks});
styleTable(peakTable,9,6,3,21);
txt('All lag values are learner updates at receipt minus the collector policy version.',72,565,1136,30,21,gray);
txt('Increasing worker count increased mean lag but replay strategies affected peak lags more noticeably. Performance did not consistently deteriorate with increased lag.',72,600,1136,88,29.33,'#595959');
const tableDraft=path.join(build,'table-objects.pptx');await(await PresentationFile.exportPptx(p)).save(tableDraft);
execFileSync(path.join(root,'.venv/Scripts/python.exe'),[path.join(root,'tools/patch_policy_lag_slide.py'),build],{stdio:'inherit'});
const candidate=path.join(build,'candidate.pptx');
// PowerPoint saved several unchanged chart caches with binary floating-point
// tails. The repository helper refreshes only numerically equivalent caches
// from their preserved workbooks; it rejects any substantive value mismatch.
const corrected=path.join(build,'cache-normalized.pptx');
execFileSync(path.join(runtime,'python/python.exe'),[path.join(root,'tools/restore_presentation_chart_data.py'),path.join(build,'source.pptx'),candidate,corrected],{stdio:'inherit'});
await fs.copyFile(corrected,candidate);
const updated=await PresentationFile.importPptx(await FileBlob.load(candidate));
for(const n of [30,31,32])await fs.writeFile(path.join(build,`after-${n}.png`),new Uint8Array(await(await updated.export({slide:updated.slides.items[n-1],format:'png',scale:1})).arrayBuffer()));
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
await fs.mkdir(path.join(build,'validated'),{recursive:true});
const finalPath=path.join(build,'validated',`policy-lag-${Date.now()}.pptx`);
const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath,pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:43,requiredNativeTableOwnerSlides:[31],layoutArgs:['--expected-slide-size-emu','12192000,6858000','--require-native-table-slide','31'],verifyArtifactToolImport:true,receiptPath:path.join(build,path.basename(finalPath)+'.validation.json')});
await fs.writeFile(path.join(build,'ready.json'),JSON.stringify({source,sourceSha256:sha(sourceBytes),final:result.finalPath}));
console.log('Policy lag slide staged and validated.');
