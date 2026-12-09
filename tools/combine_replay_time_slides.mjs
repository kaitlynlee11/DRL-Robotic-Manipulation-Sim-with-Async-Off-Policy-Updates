import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=process.cwd(),build=path.join(root,'tmp/combine-replay-time');
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const require=createRequire(path.join(runtime,'node/node_modules/__runtime__.cjs'));
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const source=path.join(build,'source-asynchronous-ddpg-research-presentation.pptx');
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const data=JSON.parse(await fs.readFile(path.join(build,'data.json'),'utf8'));
let script=await fs.readFile(path.join(build,'source-speaker-script.md'),'utf8');
function text(s,t,x,y,w,h,size=19){const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=t;a.text.style={typeface:'Arial',fontSize:size,color:'#10253F',insets:0,autoFit:'none'};}
function line(s,x,y,color,style){s.shapes.add({geometry:'line',position:{left:x,top:y,width:40,height:1},line:{fill:color,width:3,style}});}
const colors=['#0072B2','#E69F00','#009E73'];
const narration=[
 'These combined graphs compare replay types within the same algorithm against actual elapsed training time. NAF is on the left and DDPG on the right. Worker count keeps the same color, while uniform replay is solid and HER point two is dotted. Compare lines of the same color at the same time to assess the replay effect. In reaching, HER generally attains high success earlier despite adding computation to a full training run. Each line averages thirty seeds. Curves stop at the end observed for every seed within that replay type, so different endpoints do not indicate different interaction budgets. Both replay types still receive twenty thousand real interactions.',
 'For door pushing, the combined graphs make the replay timing comparison explicit. Compare solid and dotted lines of the same worker color within NAF or DDPG. Uniform DDPG learns quickly, and HER does not show a consistent elapsed-time advantage. NAF also has mixed replay effects rather than a universal HER benefit. The numerical x-axis is shared by HER and uniform within each algorithm. We retain each replay type’s observed time range without extending its last value, so compare overlapping times rather than reading different endpoints as a success difference. All six curves retain thirty seeds, with uncertainty and paired comparisons reported separately.'
];
for(const [index,task] of ['reach3d','door'].entries()){
 const i=23+index,s=p.slides.items[i];
 for(const ch of [...s.charts.items])s.charts.deleteById(ch.id);
 for(const [j,algorithm] of ['NAF','DDPG'].entries()){
  const series=[];
  for(const replay of ['uniform','her'])for(const [n,w] of [1,2,4].entries()){
   const d=data[task][algorithm][replay];
   series.push({name:`${w} worker${w===1?'':'s'} / ${replay==='her'?'HER 0.2':'uniform'}`,xValues:d.x,values:d.series[w],smooth:false,marker:{symbol:'none'},line:{fill:colors[n],width:replay==='her'?3:2.5,style:replay==='her'?'dotted':'solid'}});
  }
  const end=Math.max(...series.flatMap(s=>s.xValues));
  const ch=s.charts.add('scatter',{position:{left:65+590*j,top:190,width:550,height:385},title:algorithm==='NAF'?'NAF (Adam 0.01)':'DDPG (actor / critic 0.001)',titleTextStyle:{typeface:'Arial',fontSize:25},series,scatterOptions:{style:'line'},hasLegend:false,
   xAxis:{min:0,max:Math.ceil(end/10)*10,numberFormatCode:'0',title:{text:'Training wall-clock seconds',textStyle:{typeface:'Arial',fontSize:20}},textStyle:{typeface:'Arial',fontSize:17}},
   yAxis:{min:0,max:1,numberFormatCode:'0%',title:{text:'Success rate',textStyle:{typeface:'Arial',fontSize:18}},textStyle:{typeface:'Arial',fontSize:17},majorGridlines:{fill:'#DCE4EC',width:1}}});
  applyPresentationChartFont(ch,{fontFamily:'Arial'});
 }
 for(const sh of s.shapes.items){
  if(sh.position.top===133)sh.text='Within each algorithm: same color = same worker count; dotted = HER; solid = uniform';
  if(sh.position.top===643||sh.position.top===609){sh.position={left:74,top:637,width:1120,height:28};sh.text='30 seeds per curve. Each replay retains its common observed time range; no extrapolation.';sh.text.style={typeface:'Arial',fontSize:18,color:'#516172'};}
 }
 for(const [j,w] of [1,2,4].entries()){line(s,85+j*215,594,colors[j],'solid');text(s,`${w} worker${w===1?'':'s'}`,136+j*215,580,150,33);}
 line(s,770,594,'#10253F','solid');text(s,'Uniform',821,580,120,33);
 line(s,1005,594,'#10253F','dotted');text(s,'HER 0.2',1056,580,150,33);
 const notes='Sources: results/naf-her-p02-both-tasks-30-seeds/evaluation-history.csv; tmp/combine-replay-time/data.json; docs/naf-her-vs-ddpg-both-tasks-30-seed-comparison.md. Curves are 30-seed noise-free monitoring means. Numerical scatter axes use actual seconds. Every curve begins at the latest initial evaluation across both replay types within its algorithm. Each replay ends at the earliest final evaluation across its 90 seeds/configurations, retaining all 30 seeds per curve. Sixty-one uniformly spaced time samples per replay are linearly interpolated from observed evaluations without extrapolation. Within an algorithm, compare replay curves only where both have observations. Time includes setup, optimization, collection, monitoring and logging. Historical controls and new runs were collected at different times.';
 s.speakerNotes.text=String(s.speakerNotes.text).split('\n\n')[0]+'\n\nTimed narration:\n'+narration[index]+'\n\n'+notes;
 const re=new RegExp(`(## Slide ${i+1} [^\\n]*\\n\\n\\*\\*Delivery: [^\\n]*\\*\\*\\n\\n)[\\s\\S]*?(?=\\n## Slide ${i+2} )`);
 if(!re.test(script))throw Error('Missing script section');script=script.replace(re,(_,header)=>header+narration[index]+'\n\n'+notes+'\n');
 const image=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(build,`after-${i+1}.png`),new Uint8Array(await image.arrayBuffer()));
}
const rev=process.argv[2]??'v1',draft=path.join(build,`candidate-${rev}.pptx`);await(await PresentationFile.exportPptx(p)).save(draft);
const restored=path.join(build,`restored-${rev}.pptx`);execFileSync(path.join(runtime,'python/python.exe'),[path.join(root,'tools/restore_presentation_chart_data.py'),source,draft,restored,path.join(build,'changed-charts.json')],{stdio:'inherit'});
const tables=p.slides.items.flatMap((s,i)=>s.tables.items.length?[i+1]:[]),charts=p.slides.items.flatMap((s,i)=>s.charts.items.length?[i+1]:[]);
await fs.mkdir(path.join(build,'validated'),{recursive:true});const result=await finalizePresentation({workspaceDir:build,candidatePath:restored,finalPath:path.join(build,'validated',`combined-replay-time-${rev}.pptx`),pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:p.slides.items.length,requiredNativeTableOwnerSlides:tables,requiredNativeChartOwnerSlides:charts,materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:['Arial']},layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...tables.flatMap(n=>['--require-native-table-slide',String(n)])],verifyArtifactToolImport:true,receiptPath:path.join(build,`validation-${rev}.json`)});
await fs.writeFile(path.join(build,'speaker-script.md'),script);await fs.writeFile(path.join(build,'ready.json'),JSON.stringify({final:result.finalPath}));console.log('Combined replay-time slides validated.');
