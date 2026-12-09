import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=process.cwd(),b=path.join(root,'tmp/interaction-curve-update');await fs.mkdir(b,{recursive:true});
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies',skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
process.env.RUNTIME_NODE_MODULES=path.join(runtime,'node/node_modules');const req=createRequire(path.join(process.env.RUNTIME_NODE_MODULES,'__runtime__.cjs'));
const {Presentation,PresentationFile,FileBlob}=await import(pathToFileURL(req.resolve('@oai/artifact-tool')).href);
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const target=path.join(root,'docs/presentation/asynchronous-ddpg-research-presentation.pptx');await fs.copyFile(target,path.join(b,'source.pptx'));
const old=await PresentationFile.importPptx(await FileBlob.load(target));
for(const n of [27,28,29,30,31])await fs.writeFile(path.join(b,`before-${n}.png`),new Uint8Array(await(await old.export({slide:old.slides.items[n-1],format:'png',scale:1})).arrayBuffer()));
execFileSync(path.join(root,'.venv/Scripts/python.exe'),[path.join(root,'tools/merge_interaction_curve_slides.py'),b,'data'],{stdio:'inherit'});
const data=JSON.parse(await fs.readFile(path.join(b,'data.json'),'utf8')),p=Presentation.create({slideSize:{width:1280,height:720}});
const colors=['#0072B2','#E69F00','#009E73'];
function txt(s,t,x,y,w,h,size=22,color='#10253F',bold=false){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:'Arial',fontSize:size,color,bold,insets:0,autoFit:'none'};}
function line(s,x,y,color,style){s.shapes.add({geometry:'line',position:{left:x,top:y,width:40,height:1},line:{fill:color,width:3,style}});}
for(const metric of ['success','reward'])for(const task of ['reach3d','door']){
 const s=p.slides.add();s.background.fill='#FFFFFF';const name=task==='reach3d'?'Reaching':'Door pushing';
 txt(s,`${name}: ${metric==='success'?'success per interaction':'average reward per interaction'}`,70,42,1140,90,40,'#10253F',true);
 txt(s,'30 seeds per curve · dashed = HER 0.2 · solid = uniform · color = worker count',72,133,1136,40,23,'#007F86');
 const relevant=data.filter(g=>g.task===task&&g.metric===metric),all=relevant.flatMap(g=>g.y);
 const low=metric==='success'?0:Math.floor(Math.min(...all)/10)*10,high=metric==='success'?1:Math.ceil(Math.max(...all)/10)*10;
 for(const [j,alg] of ['NAF','DDPG'].entries()){
  const series=[];
  for(const replay of ['uniform','her'])for(const [k,w] of [1,2,4].entries()){
   const g=relevant.find(g=>g.algorithm===alg&&g.replay===replay&&g.workers===w);if(!g)throw Error('Missing group');
   series.push({name:`${w} workers / ${replay==='her'?'HER 0.2':'uniform'}`,xValues:g.x,values:g.y.map(v=>Number(v.toFixed(8))),smooth:false,marker:{symbol:'none'},line:{fill:colors[k],width:replay==='her'?3:2.5,style:replay==='her'?'dashed':'solid'}});
  }
  const ch=s.charts.add('scatter',{position:{left:65+590*j,top:190,width:550,height:385},title:alg==='NAF'?'NAF (Adam 0.01)':'DDPG (actor / critic 0.001)',titleTextStyle:{typeface:'Arial',fontSize:25},series,scatterOptions:{style:'line'},hasLegend:false,xAxis:{min:0,max:20,numberFormatCode:'0',title:{text:'Total interactions (thousands)',textStyle:{typeface:'Arial',fontSize:20}},textStyle:{typeface:'Arial',fontSize:17}},yAxis:{min:low,max:high,numberFormatCode:metric==='success'?'0%':'0',title:{text:metric==='success'?'Success rate':'Average training episodic reward',textStyle:{typeface:'Arial',fontSize:17}},textStyle:{typeface:'Arial',fontSize:17},majorGridlines:{fill:'#DCE4EC',width:1}}});applyPresentationChartFont(ch,{fontFamily:'Arial'});
 }
 for(const [j,w] of [1,2,4].entries()){line(s,85+j*215,594,colors[j],'solid');txt(s,`${w} worker${w===1?'':'s'}`,136+j*215,580,150,33,19);}
 line(s,770,594,'#10253F','solid');txt(s,'Uniform',821,580,120,33,19);line(s,1005,594,'#10253F','dashed');txt(s,'HER 0.2',1056,580,150,33,19);
 const caption=metric==='success'?'Mean monitoring success at matched aggregate-interaction checkpoints; 20 noise-free trials per seed.':'Mean return of completed training episodes in each 2,000-interaction interval, then averaged across 30 seeds.';
 txt(s,caption,72,635,1136,49,20,'#516172');
 s.speakerNotes.text=`${name}, ${metric} versus aggregate environment interactions. NAF and DDPG are separate panels. Worker counts use consistent colors; uniform is solid and HER candidate fraction 0.2 is dashed. Every point has 30 seeds. ${caption} ${metric==='reward'?'This is the interval mean training_mean_return, not the cumulative run mean in the Average episodic rewards table and not relabeled replay reward. The initial checkpoint has no training episodes and is omitted; reward curves begin at 2,000 interactions. Training includes exploration.':'Success uses success_rate, including the initial checkpoint, at intervals of 2,000 interactions.'} All paths have 20,000 total real interactions across workers, not per worker. These descriptive curves do not establish significance of worker differences. Sources: results/naf-her-p02-both-tasks-30-seeds/evaluation-history.csv (task, method, workers, seed, step, success_rate, training_mean_return); ddpg/parallel.py (monitor and reward_window clearing).`;
}
const draft=path.join(b,'four-slides.pptx');await(await PresentationFile.exportPptx(p)).save(draft);const stamp=Date.now();await fs.mkdir(path.join(b,'validated'),{recursive:true});
const fresh=await finalizePresentation({workspaceDir:root,candidatePath:draft,finalPath:path.join(b,'validated',`four-slides-${stamp}.pptx`),pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:4,requiredNativeChartOwnerSlides:[1,2,3,4],materializeLiteralChartWorkbooks:true,layoutArgs:['--expected-slide-size-emu','12192000,6858000'],verifyArtifactToolImport:true,receiptPath:path.join(b,`four-slides-${stamp}.validation.json`)});
execFileSync(path.join(root,'.venv/Scripts/python.exe'),[path.join(root,'tools/merge_interaction_curve_slides.py'),b,'merge',fresh.finalPath],{stdio:'inherit'});
const candidate=path.join(b,'candidate.pptx'),normalized=path.join(b,'normalized.pptx');
execFileSync(path.join(runtime,'python/python.exe'),[path.join(root,'tools/restore_presentation_chart_data.py'),path.join(b,'source.pptx'),candidate,normalized,path.join(b,'changed-charts.json')],{stdio:'inherit'});await fs.copyFile(normalized,candidate);
const edited=await PresentationFile.importPptx(await FileBlob.load(candidate));
for(const n of [27,28,29,30,31,32,33])await fs.writeFile(path.join(b,`after-${n}.png`),new Uint8Array(await(await edited.export({slide:edited.slides.items[n-1],format:'png',scale:1})).arrayBuffer()));
const final=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:path.join(b,'validated',`merged-${stamp}.pptx`),pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:old.slides.items.length+2,requiredNativeChartOwnerSlides:[27,28,30,31],layoutArgs:['--expected-slide-size-emu','12192000,6858000'],verifyArtifactToolImport:true,receiptPath:path.join(b,`merged-${stamp}.validation.json`)});
await fs.writeFile(path.join(b,'ready.json'),JSON.stringify({final:final.finalPath,target}));console.log('Interaction curve slides validated.');
