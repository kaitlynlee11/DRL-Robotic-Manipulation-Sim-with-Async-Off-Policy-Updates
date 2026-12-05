import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=process.cwd(),build=path.join(root,'tmp/presentation-update'),out=path.join(root,'docs/presentation');
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const require=createRequire(path.join(runtime,'node/node_modules/__runtime__.cjs'));
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const preview=process.env.PRESENTATION_PREVIEW==='1';
const d=JSON.parse(await fs.readFile(path.join(build,preview?'comparison-data-preview.json':'comparison-data.json'),'utf8'));
const originalNotes=JSON.parse(await fs.readFile(path.join(build,'source-notes.json'),'utf8'));
const original=path.join(build,'original-asynchronous-ddpg-research.pptx');
const p=await PresentationFile.importPptx(await FileBlob.load(original));
const font='Arial',navy='#10253F',teal='#007F86';
function text(s,t,x,y,w,h,size=27,color=navy,bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:font,fontSize:size,color,bold,insets:0,autoFit:'none'};return a;}
const robot=p.slides.items[3];
for(const sh of robot.shapes.items)if(String(sh.text).startsWith('XYZ velocity control'))sh.text='Successful trained DDPG uniform replay · animations play in Slide Show · XYZ links are render-only';
for(const [i,img] of robot.images.items.entries()){
 const task=i===0?'reach3d':'door';const b=await fs.readFile(path.join(out,'assets',task+'-uniform-success.gif'));
 img.replace({blob:b,contentType:'image/gif',alt:`Successful trained uniform DDPG ${task}; animated GIF`,fit:'contain'});
}
originalNotes[3]+='\n\nAnimations: successful held-out episodes selected from trained goal-conditioned uniform DDPG, one worker/training seed 0. Reaching uses 19 steps; door uses 26. Animations play in slide-show mode; edit view may show the first frame. Colored gantry is a render-only schematic. Provenance: assets/animation-provenance.json.';
originalNotes[19]+='\nGu et al. (2016), Continuous Deep Q-Learning with Model-based Acceleration. https://arxiv.org/abs/1603.00748\nCurrent comparison: docs/naf-ddpg-both-tasks-30-seed-comparison.md';
const conclusion=p.slides.items[18];let conclusionLine=0;
const bestFor=task=>[1,2,4].flatMap(w=>d.methods.map(m=>({w,m,...d.metrics[task][`${w}:${m}`]}))).sort((a,b)=>b.fresh_success-a.fresh_success)[0];
const reachBest=bestFor('reach3d'),doorBest=bestFor('door');
const conclusionText=['Compare reliability, sample efficiency and wall time together',
 `Reaching: highest observed mean ${reachBest.fresh_success.toFixed(2)}% (${reachBest.m}, ${reachBest.w} workers)`,
 `Door: highest observed mean ${doorBest.fresh_success.toFixed(2)}% (${doorBest.m}, ${doorBest.w} workers)`,
 'Worker speedups require paired timing evidence; success ceilings do not establish equivalence'];
for(const sh of conclusion.shapes.items)if(!/^\d+ \/ 20$/.test(String(sh.text))&&String(sh.text)!=='Conclusions and next experiments')sh.text=conclusionText[conclusionLine++];
text(p.slides.items[19],'Gu et al. (2016) — Normalized advantage functions | arXiv:1603.00748',74,437,1110,36,23,navy);
const added=[];let cursor=p.slides.items[16];
for(const [task,axis,title] of [
 ['reach3d','interactions','Reaching: success per interaction'],['door','interactions','Door pushing: success per interaction'],
 ['reach3d','time','Reaching: success per wall-clock second'],['door','time','Door pushing: success per wall-clock second']]){
 const {slide:s}=p.slides.insert({after:cursor});cursor=s;s.background.fill='#FFFFFF';text(s,title,70,42,1140,86,43,navy,true);
 text(s,'30 seeds per method and worker count · noise-free monitoring success',72,133,1130,40,25,teal);
 for(const [i,w] of [1,2,4].entries()){
  const g=d.groups[task][w],x=axis==='interactions'?g.steps:g.seconds;
  const ch=s.charts.add('line',{position:{left:65+i*402,top:198,width:375,height:365},
   title:`${w} worker${w===1?'':'s'}`,titleTextStyle:{typeface:font,fontSize:26},
   categories:x.map(v=>axis==='interactions'?String(v/1000):String(Math.round(v))),
   series:d.methods.map((m,j)=>({name:['NAF 0.01','HER 0.2','Uniform'][j],values:g.series[m][axis].map(v=>Number(v.toFixed(8))),line:{fill:['#8551b6','#247ba0','#d37a24'][j],width:3}})),
   lineOptions:{smooth:false},hasLegend:true,legend:{position:'bottom',textStyle:{typeface:font,fontSize:17}},
   xAxis:{title:{text:axis==='interactions'?'Interactions (thousands)':'Wall seconds',textStyle:{typeface:font,fontSize:19}},textStyle:{typeface:font,fontSize:17}},
   yAxis:{min:0,max:1,numberFormatCode:'0%',textStyle:{typeface:font,fontSize:18},majorGridlines:{fill:'#DCE4EC',width:1}}});
  applyPresentationChartFont(ch,{fontFamily:font});
 }
 text(s,axis==='interactions'?'Equal 20,000-interaction budgets; the curves show monitoring means, not final fresh-test scores.':'Common observed time interval across methods/seeds in each panel; interpolation, no extrapolation.',72,609,1115,57,23,'#516172');
 const summary=d.methods.map(m=>{
  const points=[1,2,4].map(w=>{
   const g=d.groups[task][w],values=g.series[m][axis],x=axis==='interactions'?g.steps:g.seconds;
   const j=values.findIndex(v=>v>=0.9);
   return j<0?'not observed':`${axis==='interactions'?x[j].toFixed(0):x[j].toFixed(1)} ${axis==='interactions'?'interactions':'seconds'}`;
  });
  return `${m}: the mean monitoring curve first reaches 90 percent at ${points.join(', ')}, for one, two and four workers respectively.`;
 }).join(' ');
 added.push({id:s.id,title,seconds:60,notes:`Each panel holds worker count fixed and averages thirty training seeds. ${summary} These are first observed crossings of the displayed mean curve, not sustained attainment or the mean of individual seed thresholds. ${axis==='interactions'?'Read horizontal progress as sample efficiency: all methods receive the same total number of real interactions. Faster collection does not provide extra experience.':'Read horizontal progress as elapsed-time learning efficiency. Timings include collection, optimization, startup, monitoring and logging. The display uses a common observed interval, so some final checkpoints are outside this view.'} The line plots omit uncertainty bands for slide readability; the full report includes seed variation. Compare a method across panels to assess worker effects, and avoid treating a final success ceiling as proof of equivalent learning.\n\nSources: docs/naf-ddpg-both-tasks-30-seed-comparison.md; results/naf-door-001-30-seeds/evaluation-history.csv.`});
}
{
 const {slide:s}=p.slides.insert({after:cursor});s.background.fill='#FFFFFF';text(s,'Final success and worker efficiency',70,42,1140,86,43,navy,true);
 const values=[['Task / workers','NAF 0.01','DDPG HER 0.2','DDPG uniform']];
 for(const task of ['reach3d','door'])for(const w of [1,2,4])values.push([`${task==='door'?'Door':'Reach'} / ${w}`, ...d.methods.map(m=>{const a=d.metrics[task][`${w}:${m}`];return a.fresh_success.toFixed(2)+'% / '+a.training_seconds.toFixed(1)+'s';})]);
 const t=s.tables.add({rows:7,columns:4,left:74,top:150,width:1125,height:350,columnWidths:[315,270,270,270],values});
 t.borders.assign({fill:'#DCE4EC',width:1});for(let r=0;r<7;r++)for(let c=0;c<4;c++){const a=t.getCell(r,c);a.fill=r===0?navy:(r%2?'#F1F5F8':'#FFFFFF');a.text.style={typeface:font,fontSize:r===0?25:22,color:r===0?'#FFFFFF':navy,bold:r===0};}
 text(s,'Cells show mean fresh success / full-budget training seconds. Equal interaction budgets.',74,545,1100,70,29,teal,true);
 text(s,'Selected learning rates differ; one-machine timings and follow-up selection limit general conclusions.',74,630,1090,35,21,'#516172');
 const findings=[];for(const task of ['reach3d','door']){
  const entries=[1,2,4].flatMap(w=>d.methods.map(m=>({w,m,...d.metrics[task][`${w}:${m}`]})));
  const best=[...entries].sort((a,b)=>b.fresh_success-a.fresh_success)[0],fast=[...entries].sort((a,b)=>a.training_seconds-b.training_seconds)[0];
  findings.push(`${task}: highest observed mean fresh success was ${best.fresh_success.toFixed(2)} percent for ${best.m}, ${best.w} workers; shortest mean full-budget training time was ${fast.training_seconds.toFixed(2)} seconds for ${fast.m}, ${fast.w} workers.`);
 }
 added.push({id:s.id,title:'Final success and worker efficiency',seconds:60,notes:`The table reports final fresh success over thirty training seeds, with one hundred new test episodes per policy. ${findings.join(' ')} ${d.insights.join(' ')} A paired interval containing zero does not clearly distinguish a time advantage. A favorable observed mean is not a global algorithm ranking. The interaction curves determine sample-efficiency differences, while the time curves include implementation overhead. NAF has one optimizer at 0.01; DDPG uses actor and critic rates 0.001, and HER adds relabeling computation. NAF's learning rate was selected using the first ten reaching seeds, so the full report also separates the follow-up seeds.\n\nSources: docs/naf-ddpg-both-tasks-30-seed-comparison.md; results/naf-door-001-30-seeds/comparison-run-results.csv. Training-time intervals: 10,000 paired bootstrap resamples of seeds 0–29, four minus one worker, unadjusted for multiple comparisons.`});
}
// Preserve the original 20 slides; allocate 15 minutes to them and five to the additions.
const durations=[30,55,45,70,55,80,75,65,65,75,55,55,60,65,65,80,70,60,55,20];
const scaled=durations.map(x=>Math.round(x*.75));scaled[19]+=900-scaled.reduce((a,b)=>a+b,0);
let originalIndex=0,elapsed=0;const script=['# Speaker script: asynchronous robotic learning','', '25 slides · 20:00 planned delivery, including five new comparison slides. Q&A is separate. Rehearse the timing; original background slides are shortened.',''];
for(const [i,s] of p.slides.items.entries()){
 let a=added.find(a=>a.id===s.id),seconds,notes,title;
 if(a){({seconds,notes,title}=a);}else{seconds=scaled[originalIndex];notes=originalNotes[originalIndex];title=s.shapes.items.map(sh=>String(sh.text)).find(t=>!/^\d+ \/ 20$/.test(t))??`Slide ${i+1}`;originalIndex++;}
 if(i===23){
  const outcome=task=>{const best=bestFor(task);const fast=[1,2,4].flatMap(w=>d.methods.map(m=>({w,m,...d.metrics[task][`${w}:${m}`]}))).sort((a,b)=>a.training_seconds-b.training_seconds)[0];return `${task==='door'?'For door pushing':'For reaching'}, the highest observed final mean success is ${best.fresh_success.toFixed(2)} percent with ${best.m} and ${best.w} workers. The shortest full-budget training time is ${fast.training_seconds.toFixed(1)} seconds with ${fast.m} and ${fast.w} workers.`;};
  notes=`${outcome('reach3d')} ${outcome('door')} The curves compare sample efficiency and elapsed-time learning across one, two and four workers at equal interaction budgets. Final success and training speed can favor different configurations. These observed winners depend on selected learning rates and this machine. The paired timing intervals and seed variation in the report qualify any speedup claim.\n\nSources: docs/naf-ddpg-both-tasks-30-seed-comparison.md; results/naf-door-001-30-seeds/comparison-run-results.csv.\n\nDetailed timing evidence: ${d.insights.join(' ')}`;
 }
 const end=elapsed+seconds,label=`${Math.floor(elapsed/60)}:${String(elapsed%60).padStart(2,'0')}–${Math.floor(end/60)}:${String(end%60).padStart(2,'0')}`;
 const body=notes.split(/\n\nSources:/)[0];
 const sentences=body.split(/(?<=[.!?])\s+(?=[A-Z])/);let spoken='',words=0;
 for(const sentence of sentences){const n=sentence.split(/\s+/).length;if(words+n>seconds*2.15&&spoken)break;spoken+=(spoken?' ':'')+sentence;words+=n;}
 const sources=notes.includes('\n\nSources:')?'Sources:'+notes.split('\n\nSources:').slice(1).join('\n\nSources:'):'';
 s.speakerNotes.text=`Slide ${i+1} | ${label} | ${seconds} seconds\n\nTimed narration:\n${spoken}\n\nDetailed reference notes (not read verbatim):\n${notes}`;
 for(const sh of s.shapes.items)if(/^\d+ \/ 20$/.test(String(sh.text)))sh.text=`${String(i+1).padStart(2,'0')} / 25`;
 if(a)text(s,`${String(i+1).padStart(2,'0')} / 25`,1120,674,90,24,16,'#516172');
 script.push(`## Slide ${i+1} — ${title.replaceAll('\n',' ')}`,'',`**Delivery: ${label} (${seconds} seconds).**`,'',spoken,'',sources,'');elapsed=end;
}
if(elapsed!==1200)throw Error('Timing must total 20 minutes');
const previewId='preview-'+Date.now();const dir=path.join(build,preview?previewId:'final');await fs.mkdir(dir,{recursive:true});
const draft=path.join(dir,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(draft);
const restored=path.join(dir,'candidate-with-source-data.pptx');
execFileSync(path.join(runtime,'python/python.exe'),[path.join(root,'tools/restore_presentation_chart_data.py'),original,draft,restored],{stdio:'inherit'});
for(const i of [3,17,18,19,20,21]){const b=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(path.join(dir,`slide-${i+1}.png`),new Uint8Array(await b.arrayBuffer()));}
const result=await finalizePresentation({workspaceDir:root,candidatePath:restored,finalPath:path.join(dir,'validated.pptx'),
 pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 explicitTotalSlideCount:25,requiredNativeTableOwnerSlides:[7,10,16,22],requiredNativeChartOwnerSlides:[11,12,13,14,15,17,18,19,20,21],materializeLiteralChartWorkbooks:true,
 fontPolicy:{basis:'design',families:[font]},layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...[7,10,16,22].flatMap(n=>['--require-native-table-slide',String(n)])],verifyArtifactToolImport:true,receiptPath:path.join(build,preview?previewId+'-validation.json':'validation-final.json')});
if(preview){await fs.writeFile(path.join(dir,'speaker-script-preview.md'),script.join('\n'));console.log('Preview validated; source deck unchanged.');process.exit(0);}
// Keep GIF animation bytes and the entire slide count in the validated package.
await fs.copyFile(result.finalPath,path.join(out,'asynchronous-ddpg-research.pptx'));
await fs.writeFile(path.join(out,'speaker-script.md'),script.join('\n'));
console.log('Published 25-slide deck and timed script.');

