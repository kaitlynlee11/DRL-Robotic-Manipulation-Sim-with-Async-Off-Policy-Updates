import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync,spawn} from 'node:child_process';
const workspace=process.cwd(),study=path.resolve(process.argv[2]),preview=process.argv.includes('--preview');
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const require=createRequire(path.join(runtime,'node/node_modules/__runtime__.cjs'));
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
execFileSync(path.join(workspace,'.venv/Scripts/python.exe'),['-m','tools.augment_naf_her_research_questions',study,...(preview?['--preview']:[])],{cwd:workspace,stdio:'inherit'});
const data=JSON.parse(await fs.readFile(path.join(study,preview?'presentation-data-preview.json':'presentation-data.json'),'utf8'));
const out=path.join(workspace,'docs/presentation'),build=path.join(study,'presentation-build',(preview?'preview-':'final-')+Date.now());await fs.mkdir(build,{recursive:true});
const target=path.join(out,'asynchronous-ddpg-research-naf-learning-rate.pptx'),source=path.join(build,'source.pptx');await fs.copyFile(target,source);
const oldScript=await fs.readFile(path.join(out,'speaker-script.md'),'utf8');await fs.writeFile(path.join(build,'source-script.md'),oldScript);
const sha=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');
const sourceHash=sha(await fs.readFile(source)),scriptHash=sha(oldScript);
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const sourceSlides=[...p.slides.items];
const methods=data.methods,navy='#10253F',teal='#007F86',gray='#516172';
const find=title=>p.slides.items.find(s=>s.shapes.items.some(sh=>String(sh.text).includes(title)));
const titles=s=>s.shapes.items.map(sh=>String(sh.text));
const group=(task,m,w)=>data.groups.find(g=>g.task===task&&g.method===m&&g.workers===w);
const fmt=(v,n=2)=>v==null?'—':Number(v).toFixed(n);
const sourceNotes='Sources: docs/naf-her-vs-ddpg-both-tasks-30-seed-comparison.md; results/naf-her-p02-both-tasks-30-seeds/comparison-run-results.csv; results/naf-her-p02-both-tasks-30-seeds/evaluation-history.csv; results/naf-her-p02-both-tasks-30-seeds/presentation-data.json. Seed-level means and paired intervals use completed runs only; missing runs are reported. Historical controls were reused and may reflect different machine loads.';
const newNarration=new Map();
function note(slide,text){newNarration.set(slide.id,text);}
function setBody(slide,lines){let i=0;for(const sh of slide.shapes.items)if(sh.position.top>=160&&sh.position.top<650&&!/^\d+ \/ \d+$/.test(String(sh.text))){if(i<lines.length)sh.text=lines[i++];}}
const rq=find('Research questions');
if(rq){setBody(rq,data.research_questions);note(rq,'Our first question asks whether increasing the number of asynchronous workers improves sample efficiency in off-policy deep reinforcement learning. We compare interactions to a sustained success threshold at the same aggregate budget. The second asks how worker count affects learning stability and final policy performance. We measure within-run drops and late-training variation separately from final fresh success and seed variability. The third asks whether hindsight replay helps the same goal-conditioned policy architecture. We compare HER and uniform within NAF and within DDPG, retaining matched inputs and algorithm-specific optimizer settings.');}
const naf=find('Normalized Advantage Functions (NAF)');if(naf)note(naf,'NAF uses a quadratic advantage around its greedy action. All value, mean and curvature branches train together with one Bellman-regression optimizer. The target bootstraps from the target value branch, and there is no separate policy-gradient objective. We now compare this same optimizer and architecture with uniform replay and candidate fraction point two hindsight replay. HER changes the sampled goals, rewards, dwell states and terminal flags, while the real interaction and update budgets remain fixed.');
const learning=find('NAF learning-rate selection for reaching');
if(!learning)throw Error('Learning-rate selection slide missing');
if(learning.images.items.length<1)throw Error('Learning-rate figure missing');
await fs.writeFile(path.join(build,'before-learning.png'),new Uint8Array(await(await p.export({slide:learning,format:'png',scale:1})).arrayBuffer()));
const lrFigure=path.join(build,'learning-rate-follow-up.png');
execFileSync(path.join(workspace,'.venv/Scripts/python.exe'),[path.join(workspace,'tools/render_naf_her_learning_rate_figure.py'),path.join(study,preview?'presentation-data-preview.json':'presentation-data.json'),lrFigure],{stdio:'inherit',env:{...process.env,MPLCONFIGDIR:path.join(workspace,'tmp/matplotlib')}});
const lrImage=await fs.readFile(lrFigure);
learning.images.items[0].replace({blob:lrImage,contentType:'image/png',fit:'contain',alt:'Historical uniform NAF learning-rate sweep and new fixed .01 HER .2 follow-up; reaching seeds 0–9'});
learning.images.items[0].frame={left:74,top:185,width:1120,height:440};
let cohortCaption=false;
for(const sh of learning.shapes.items){
 const t=String(sh.text);
 if(sh.position.left>850&&sh.position.top>150&&sh.position.top<640){
  sh.text=cohortCaption?'':'Matched seeds 0–9; HER is a follow-up at NAF 0.01 only';
  if(!cohortCaption){sh.position={left:74,top:139,width:1120,height:34};sh.text.style={typeface:'Arial',fontSize:22,color:teal};cohortCaption=true;}
  continue;
 }
 if(t.includes('Fixed 0.01 has the highest'))sh.text='Uniform sweep selected 0.01. HER at 0.01 is a separate ten-seed follow-up.';
 if(t.includes('too slow')||t.includes('converge within'))sh.text='Only NAF 0.01 was tested with HER. Other HER learning rates remain untested.';
 if(t.includes('Linear decay was attempted'))sh.text='Historical decay results are retained; HER follow-up uses matching seeds 0–9.';
}
note(learning,'The original reaching sweep selected fixed NAF learning rate point zero one using ten seeds per collector count. The figure retains the three fixed uniform-replay rates and the subsequent uniform decay schedule. A fifth arm adds our new NAF point zero one with HER point two, using matching seeds zero through nine. That arm changes replay as well as identifying the chosen rate; it is not a sweep of HER learning rates. Read error bars as seed standard deviations. The full thirty-seed results appear next. The first ten seeds are reused, so neither the rate selection nor its aggregate follow-up is independent confirmation.');
const episode=find('Episodes until first 100%');if(!episode||episode.tables.items.length!==2)throw Error('Two episode tables missing');
for(const [index,task] of ['reach3d','door'].entries()){
 const t=episode.tables.items[index];t.insertRows({index:10,count:3});
 t.columnTracks=[85,150,210,105].map(value=>({mode:'fixed',value}));
 const values=[['Workers','Policy training','Episodes: mean ± SD','Reached'],...[1,2,4].flatMap(w=>methods.map(m=>{const g=group(task,m,w);return [String(w),m,fmt(g.first100.mean)+' ± '+fmt(g.first100.sd),g.first100.reached+'/30'];}))];
 for(let r=0;r<13;r++){t.rows[r].height=r===0?36:31;for(let c=0;c<4;c++){const cell=t.getCell(r,c);cell.value=values[r][c];cell.fill=r===0?navy:(Math.floor((r-1)/4)%2?'#FFFFFF':'#F1F5F8');cell.text.style={typeface:'Arial',fontSize:r===0?15:16,color:r===0?'#FFFFFF':navy,bold:r===0};}}
}
note(episode,'The tables now include all four policy training types at one, two and four collectors. Each entry reports mean and seed standard deviation in completed training episodes at the first twenty-out-of-twenty monitoring checkpoint. The reached column counts seeds crossing that checkpoint out of thirty planned policies. The mean excludes unreached and failed runs, so compare it with the reached count. Episode lengths differ with behavior, and a lower episode count does not necessarily mean fewer interactions or less time. This first-crossing statistic does not establish sustained success or perfect success on fresh starts.');
const chartSlides=[];
for(const [task,axis,title] of [['reach3d','step','Reaching: success per interaction'],['door','step','Door pushing: success per interaction'],['reach3d','wall_seconds','Reaching: success per wall-clock second'],['door','wall_seconds','Door pushing: success per wall-clock second']]){
 const slide=find(title);if(!slide)throw Error('Missing curve slide '+title);chartSlides.push(slide);
 const colors=['#0072B2','#E69F00','#009E73'];
 for(let j=0;j<4;j++){
  const method=methods[j],d=data.curves[task]?.[method]?.[axis];
  const x=d?.x??Array.from({length:11},(_,i)=>i*2000);
  const categories=x.map(v=>axis==='step'?String(v/1000):Number(v).toFixed(1));
  const position={left:70+(j%2)*590,top:185+Math.floor(j/2)*220,width:550,height:212};
  let chart=slide.charts.items[j];
  if(!chart)chart=slide.charts.add('line',{position,categories,series:[1,2,4].map((w,n)=>({name:`${w} collectors`,values:d?.series[w]?.map(v=>Number(v.toFixed(8)))??Array(11).fill(null),line:{fill:colors[n],width:2}}))});
  chart.position=position;chart.title=method+(d?'':' (no completed runs)');chart.titleTextStyle.fontSize=20;chart.titleTextStyle.typeface='Arial';chart.categories=categories;chart.hasLegend=true;
  for(let n=0;n<3;n++){const w=[1,2,4][n],series=chart.series.getItemAt(n);series.name=`${w} collectors`;series.categories=categories;series.values=d?.series[w]?.map(v=>Number(v.toFixed(8)))??Array(11).fill(null);series.line={fill:colors[n],width:2};series.smooth=false;}
  chart.xAxis={title:{text:axis==='step'?'Interactions (thousands)':'Wall seconds',textStyle:{typeface:'Arial',fontSize:15}},textStyle:{typeface:'Arial',fontSize:12}};
  chart.yAxis={min:0,max:1,numberFormatCode:'0%',textStyle:{typeface:'Arial',fontSize:13}};chart.legend={position:'bottom',textStyle:{typeface:'Arial',fontSize:13}};applyPresentationChartFont(chart,{fontFamily:'Arial'});
 }
 for(const sh of slide.shapes.items){
  if(sh.position.top===133)sh.text='30 planned seeds per group · compare collectors within each policy · mean success';
  if(sh.position.top===609){sh.position={left:74,top:643,width:1110,height:27};sh.text='Means use completed seeds; seed variability, failures and paired comparisons are in the report.';sh.text.style={typeface:'Arial',fontSize:18,color:gray};}
 }
 const descriptions=methods.map(m=>{const curve=data.curves[task]?.[m]?.[axis];return `${m}: first displayed mean-curve crossings of ninety percent for one, two and four collectors are `+[1,2,4].map(w=>{const j=curve?.series[w]?.findIndex(v=>v>=.9);return j==null||j<0?'not observed':fmt(curve.x[j],axis==='step'?0:1)+(axis==='step'?' interactions':' seconds');}).join(', ')+'.';}).join(' ');
 note(slide,`Each panel fixes one policy training type and compares one, two and four collectors on ${task==='door'?'door pushing':'reaching'}. The new NAF HER panel completes the four-way comparison. ${axis==='step'?'All completed policies receive the same aggregate twenty-thousand-interaction budget. Compare horizontal progress as sample efficiency.':'Each policy uses a common observed time interval across all completed seeds and collector counts. Interpolation connects recorded evaluations without extrapolation. Some final checkpoints lie outside this interval.'} Higher curves indicate better mean monitoring success at the displayed budget. Read seed variability and paired comparisons in the report before treating an ordering as a reliable worker advantage.\n\nDetailed curve evidence, not read verbatim: ${descriptions}`);
}
const finalSlide=find('Final success and worker efficiency');if(!finalSlide)throw Error('Final summary missing');
const {slide:stabilitySlide}=p.slides.insert({after:chartSlides[3]});stabilitySlide.setLayout(p.layouts.items.find(l=>l.name==='Blank'));stabilitySlide.background.fill='#FFFFFF';
function addText(slide,text,left,top,width,height,size=22,color=navy,bold=false){const sh=slide.shapes.add({geometry:'textbox',position:{left,top,width,height},fill:'none',line:{fill:'none',width:0}});sh.text=text;sh.text.style={typeface:'Arial',fontSize:size,color,bold,insets:0,autoFit:'none'};return sh;}
addText(stabilitySlide,'Collector effects on sample efficiency and stability',70,42,1140,96,40,navy,true);
for(const [j,task] of ['reach3d','door'].entries()){
 const left=70+j*590;addText(stabilitySlide,task==='door'?'Door pushing':'3D reaching',left,145,550,40,28,teal,true);
 const values=[['Workers','Policy','Steps (k)','Drop (pp)','Tail SD (pp)'],...[1,2,4].flatMap(w=>methods.map(m=>{const g=data.stability.find(g=>g.task===task&&g.method===m&&g.workers===w);return [String(w),m,fmt(g.capped_interactions.mean==null?null:g.capped_interactions.mean/1000,1),fmt(g.max_drawdown_pp.mean,1),fmt(g.tail_sd_pp.mean,1)];}))];
 const t=stabilitySlide.tables.add({rows:13,columns:5,left,top:196,width:550,height:410,columnWidths:[85,150,100,105,110],values});t.borders.assign({fill:'#DCE4EC',width:1});
 for(let r=0;r<13;r++)for(let c=0;c<5;c++){const cell=t.getCell(r,c);cell.fill=r===0?navy:Math.floor((r-1)/4)%2?'#FFFFFF':'#F1F5F8';cell.text.style={typeface:'Arial',fontSize:r===0?14:16,color:r===0?'#FFFFFF':navy,bold:r===0};}
}
addText(stabilitySlide,'Steps: capped mean until sustained ≥90%. Drop: mean maximum drawdown. Tail SD: last five checkpoints.',74,625,1130,48,20,gray);
note(stabilitySlide,'This slide addresses sample efficiency and learning stability separately. Steps show mean interactions, in thousands, until two successive monitoring evaluations reach at least ninety percent success, capped at the twenty-thousand-interaction budget for completed runs that never reach it. The report includes reached counts and numerical failures. Drop is mean maximum drawdown from an earlier monitoring peak to a later checkpoint. Tail standard deviation measures fluctuation over the final five monitoring checkpoints within each seed. Smaller values indicate less observed instability. These are descriptive finite-checkpoint measures. Use the paired seed intervals in the report to assess worker differences rather than ranking configurations from point estimates alone.');
const table=finalSlide.tables.items[0];table.insertColumns({index:4,count:1});table.columnTracks=[245,220,220,220,220].map(value=>({mode:'fixed',value}));
const finalValues=[['Task / workers',...methods],...['reach3d','door'].flatMap(t=>[1,2,4].map(w=>[`${t==='door'?'Door':'Reach'} / ${w}`,...methods.map(m=>{const g=group(t,m,w);return fmt(g.fresh_success.mean)+'% / '+fmt(g.training_seconds.mean,1)+'s';})]))];
for(let r=0;r<7;r++)for(let c=0;c<5;c++){const cell=table.getCell(r,c);cell.value=finalValues[r][c];cell.fill=r===0?navy:r%2?'#F1F5F8':'#FFFFFF';cell.text.style={typeface:'Arial',fontSize:r===0?19:20,color:r===0?'#FFFFFF':navy,bold:r===0};}
const actualFindings=[];for(const task of ['reach3d','door']){
 const success=data.contrasts.filter(c=>c.task===task&&c.metric==='fresh success (pp)'&&c.contrast.includes('vs'));
 const gains=success.filter(c=>c.low>0).map(c=>`${c.policy}, ${c.contrast}`);
 const speed=data.contrasts.filter(c=>c.task===task&&c.metric==='full-budget seconds'&&c.high<0).map(c=>`${c.policy}, ${c.contrast}`);
 actualFindings.push(`${task}: collector success gains with paired intervals above zero: ${gains.join('; ')||'none'}. Full-budget timing gains with intervals below zero: ${speed.join('; ')||'none'}.`);
 const sample=data.question_contrasts.filter(c=>c.task===task&&c.metric==='capped_interactions'&&c.contrast.includes('vs')&&c.high<0).map(c=>`${c.policy}, ${c.contrast}`);
 const stable=data.question_contrasts.filter(c=>c.task===task&&c.metric==='max_drawdown_pp'&&c.contrast.includes('vs')&&c.high<0).map(c=>`${c.policy}, ${c.contrast}`);
 actualFindings.push(`${task}: sample-efficiency gains with capped-interaction intervals below zero: ${sample.join('; ')||'none'}. Lower maximum drawdown with intervals below zero: ${stable.join('; ')||'none'}.`);
}
note(finalSlide,'The table separates fresh final success from full-budget training time for every policy and worker configuration. Compare collector counts within the same method. The report gives paired seed intervals for two versus one and four versus one, as well as the NAF replay comparison. '+actualFindings.join(' ')+' These are exploratory unadjusted intervals. A full-budget time difference does not establish a difference in time to sustained target success.');
const conclusion=find('Conclusions and next experiments');if(conclusion){setBody(conclusion,['Assess sample efficiency with equal budgets and paired worker contrasts','Separate within-run stability from final performance across seeds','Compare HER and uniform within each goal-conditioned architecture','Historical controls and selected learning rates limit generalization']);note(conclusion,'We answer the three research questions with separate evidence for interactions to sustained success, within-run stability, final fresh performance, and replay effects within each goal-conditioned architecture. '+actualFindings.join(' ')+' The replay comparison holds the NAF or DDPG architecture and optimizer fixed while changing replay. Interpret these selected settings and this machine as the scope of the evidence. The existing controls were collected at different times, and the learning-rate choice reused the first ten reaching seeds.');}
const cover=p.slides.items[0];for(const sh of cover.shapes.items)if(String(sh.text).includes('DDPG, parallel'))sh.text='DDPG and NAF, parallel collectors\nand hindsight replay';
const sections=oldScript.split(/^## Slide /m).slice(1).map(part=>{const [head,...lines]=part.split('\n');const text=lines.join('\n').trim(),m=text.match(/^\*\*Delivery: [^\n]*\((\d+) seconds\)\.\*\*/);if(!m)throw Error('Script lacks timing');return {title:head.replace(/^\d+\s*[—–-]\s*/,''),seconds:Number(m[1]),body:text.slice(m[0].length).trim()};});
if(sections.length!==sourceSlides.length)throw Error('Script and deck slide counts differ');
const script=['# Speaker script: asynchronous robotic learning','',`${p.slides.items.length} slides · updated four-policy study. Planned delivery follows the schedule below; detailed numerical evidence is not read verbatim.`,''];let elapsed=0;const tm=n=>`${Math.floor(n/60)}:${String(n%60).padStart(2,'0')}`;
for(const [i,slide] of p.slides.items.entries()){
 const oldIndex=sourceSlides.findIndex(s=>s.id===slide.id),section=oldIndex<0?{title:'Collector effects on sample efficiency and stability',seconds:90,body:''}:sections[oldIndex];
 const revised=newNarration.get(slide.id),spoken=revised?.split('\n\nDetailed curve evidence')[0],seconds=revised?Math.max(section.seconds,Math.ceil(spoken.split(/\s+/).length/2.2)):section.seconds;
 const header=`Slide ${i+1} | ${tm(elapsed)}–${tm(elapsed+seconds)} | ${seconds} seconds`;
 if(revised)slide.speakerNotes.text=header+'\n\nTimed narration:\n'+spoken+'\n\n'+sourceNotes+(revised.includes('Detailed curve evidence')?'\n\n'+revised.split('\n\n')[1]:'');
 else slide.speakerNotes.text=String(slide.speakerNotes.text).replace(/^Slide \d+ \|[^\n]+/,header);
 let footer=false;for(const sh of slide.shapes.items)if(/^\d+ \/ \d+$/.test(String(sh.text))){sh.text=`${String(i+1).padStart(2,'0')} / ${p.slides.items.length}`;footer=true;}
 if(!footer)addText(slide,`${String(i+1).padStart(2,'0')} / ${p.slides.items.length}`,1120,674,90,24,16,gray);
 script.push(`## Slide ${i+1} — ${section.title}`,'',`**Delivery: ${tm(elapsed)}–${tm(elapsed+seconds)} (${seconds} seconds).**`,'',revised?spoken+'\n\n'+sourceNotes:section.body,'');elapsed+=seconds;
}
script[2]+=` Total planned time: ${tm(elapsed)}. Q&A is separate.`;
for(const sh of cover.shapes.items)if(String(sh.text).includes('planned'))sh.text=`Research presentation · ${tm(elapsed)} planned`;
const draft=path.join(build,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(draft);
const prepared=path.join(build,'with-chart-data.pptx');execFileSync(path.join(runtime,'python/python.exe'),[path.join(workspace,'tools/prepare_naf_her_chart_data.py'),source,draft,prepared],{stdio:'inherit'});
const changed=[rq,learning,episode,...chartSlides,stabilitySlide,finalSlide,conclusion].filter(Boolean);
for(const slide of changed){const i=p.slides.items.findIndex(s=>s.id===slide.id)+1;const blob=await p.export({slide,format:'png',scale:1});await fs.writeFile(path.join(build,`slide-${i}.png`),new Uint8Array(await blob.arrayBuffer()));}
const tables=p.slides.items.flatMap((s,i)=>s.tables.items.length?[i+1]:[]),charts=p.slides.items.flatMap((s,i)=>s.charts.items.length?[i+1]:[]);
await fs.mkdir(path.join(build,'validated'),{recursive:true});const result=await finalizePresentation({workspaceDir:build,candidatePath:prepared,finalPath:path.join(build,'validated','naf-her-comparison.pptx'),pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:p.slides.items.length,requiredNativeTableOwnerSlides:tables,requiredNativeChartOwnerSlides:charts,materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:['Arial']},layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...tables.flatMap(n=>['--require-native-table-slide',String(n)])],verifyArtifactToolImport:true,receiptPath:path.join(build,'validation.json')});
await fs.writeFile(path.join(build,'speaker-script.md'),script.join('\n'));
if(preview){console.log('Private layout preview validated: '+build);process.exit(0);}
if(sha(await fs.readFile(target))!==sourceHash||sha(await fs.readFile(path.join(out,'speaker-script.md')))!==scriptHash)throw Error('Source deck/script changed while building; reviewed copy retained in '+build);
const updated=path.join(out,'asynchronous-ddpg-research-naf-her-30-seeds.pptx');await fs.copyFile(result.finalPath,updated);await fs.writeFile(path.join(out,'speaker-script.md'),script.join('\n'));
await fs.writeFile(path.join(study,'presentation-ready.json'),JSON.stringify({source:target,source_sha256:sourceHash,updated,script:path.join(out,'speaker-script.md'),planned_seconds:elapsed},null,2));
// The parent study publishes the source filename first. If PowerPoint blocks
// that operation, this guarded helper completes it after the file is released.
const replacement=spawn(path.join(runtime,'python/python.exe'),[path.join(workspace,'tools/finish_naf_her_presentation_update.py'),study],{cwd:workspace,detached:true,stdio:'ignore',windowsHide:true});replacement.unref();
await fs.writeFile(path.join(out,'update-status.md'),'# NAF HER study presentation ready\n\nThe completed four-policy results, collector comparisons, first-perfect-checkpoint tables and learning-rate follow-up are in [the updated deck](asynchronous-ddpg-research-naf-her-30-seeds.pptx) and speaker-script.md. Training status records whether the original filename could also be replaced.\n');
console.log('Published four-policy deck copy and matching script.');
