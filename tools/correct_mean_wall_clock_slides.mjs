import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=process.cwd(),build=path.join(root,'tmp/mean-checkpoint-time');
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const require=createRequire(path.join(runtime,'node/node_modules/__runtime__.cjs'));
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const source=path.join(build,'source-asynchronous-ddpg-research-presentation.pptx');
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const data=JSON.parse(await fs.readFile(path.join(build,'data.json'),'utf8'));
let script=await fs.readFile(path.join(build,'source-speaker-script.md'),'utf8');
const narrations=[
 'These graphs compare mean training progress against mean elapsed time for NAF and DDPG. Solid lines show uniform replay, dotted lines show HER, and color identifies worker count. Each evaluation point averages both its recorded time and success across the same thirty seeds at the same interaction checkpoint. This differs from averaging success at a fixed elapsed time. The final point marks mean full-budget training completion using the final policy’s evaluation score; there are no further learner updates between final evaluation and shutdown. The curves therefore show the average full run without truncating all seeds to the fastest run. Compare both learning progress and the full-budget computational cost.',
 'The corrected door graphs now extend to the average full-budget training times. NAF with HER takes about one hundred four point five to one hundred six seconds, while uniform NAF takes about seventy-eight point seven to seventy-nine point nine seconds. DDPG with HER takes about ninety-one point seven to ninety-three point three seconds, versus fifty-six point two to fifty-seven point one for uniform replay. Each curve averages thirty seeds at matching interaction checkpoints. Its last point marks average training completion, using the final policy’s measured success. These show mean progress trajectories, not success averaged across policies at an identical elapsed time. The shared numerical axis makes replay costs directly visible.'
];
for(const [index,task] of ['reach3d','door'].entries()){
 const i=23+index,s=p.slides.items[i];
 const before=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(build,`before-${i+1}.png`),new Uint8Array(await before.arrayBuffer()));
 if(s.charts.items.length!==2)throw Error('Expected two combined replay charts');
 const end=Math.max(...Object.values(data[task]).flatMap(alg=>Object.values(alg).flatMap(replay=>Object.values(replay).map(g=>g.mean_training_seconds))));
 for(const [j,algorithm] of ['NAF','DDPG'].entries()){
  const chart=s.charts.items[j];
  for(let n=0;n<6;n++){
   const replay=n<3?'uniform':'her',workers=[1,2,4][n%3],g=data[task][algorithm][replay][workers];
   const series=chart.series.getItemAt(n);series.xValues=g.x;series.values=g.y;series.smooth=false;
  }
  chart.xAxis={min:0,max:Math.ceil(end/10)*10,numberFormatCode:'0',title:{text:'Mean training wall-clock seconds',textStyle:{typeface:'Arial',fontSize:19}},textStyle:{typeface:'Arial',fontSize:17}};
  chart.yAxis={min:0,max:1,numberFormatCode:'0%',title:{text:'Success rate',textStyle:{typeface:'Arial',fontSize:18}},textStyle:{typeface:'Arial',fontSize:17},majorGridlines:{fill:'#DCE4EC',width:1}};
 }
 for(const sh of s.shapes.items){
  if(sh.position.top===133)sh.text='Mean checkpoint trajectories (30 seeds); dotted = HER 0.2; solid = uniform';
  if(sh.position.top===637){sh.text='Points average time and success at matched checkpoints. Last point: mean full-budget completion, final policy score.';sh.position={left:74,top:635,width:1120,height:36};sh.text.style={typeface:'Arial',fontSize:17,color:'#516172'};}
 }
 const sources='Sources: results/naf-her-p02-both-tasks-30-seeds/evaluation-history.csv (wall_seconds, success_rate, step); comparison-run-results.csv (training_seconds); combined-wall-clock-checkpoint-means.csv. Every evaluation point is (mean wall_seconds, mean success_rate) at the same aggregate-interaction checkpoint, over all 30 seeds in its method/worker group. The extra terminal point uses mean training_seconds and the final evaluation score: model parameters do not change between final evaluation and shutdown. This is a mean checkpoint trajectory, not a time-aligned mean E[success(t)]. The earlier plot truncated at the earliest final evaluation across seeds; its endpoints were not average full-budget runtimes. No training data or performance scores were changed.';
 s.speakerNotes.text=String(s.speakerNotes.text).split('\n\n')[0]+'\n\nTimed narration:\n'+narrations[index]+'\n\n'+sources;
 const re=new RegExp(`(## Slide ${i+1} [^\\n]*\\n\\n\\*\\*Delivery: [^\\n]*\\*\\*\\n\\n)[\\s\\S]*?(?=\\n## Slide ${i+2} )`);
 if(!re.test(script))throw Error('Missing script section');script=script.replace(re,(_,header)=>header+narrations[index]+'\n\n'+sources+'\n');
 const after=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(build,`after-${i+1}.png`),new Uint8Array(await after.arrayBuffer()));
}
const rev=process.argv[2]??'v1';const draft=path.join(build,`candidate-${rev}.pptx`);await(await PresentationFile.exportPptx(p)).save(draft);
const prepared=path.join(build,`prepared-${rev}.pptx`);execFileSync(path.join(runtime,'python/python.exe'),[path.join(root,'tools/restore_presentation_chart_data.py'),source,draft,prepared,path.join(build,'changed-charts.json')],{stdio:'inherit'});
const tables=p.slides.items.flatMap((s,i)=>s.tables.items.length?[i+1]:[]),charts=p.slides.items.flatMap((s,i)=>s.charts.items.length?[i+1]:[]);
await fs.mkdir(path.join(build,'validated'),{recursive:true});const result=await finalizePresentation({workspaceDir:build,candidatePath:prepared,finalPath:path.join(build,'validated',`mean-checkpoint-time-${rev}.pptx`),pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:p.slides.items.length,requiredNativeTableOwnerSlides:tables,requiredNativeChartOwnerSlides:charts,materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:['Arial']},layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...tables.flatMap(n=>['--require-native-table-slide',String(n)])],verifyArtifactToolImport:true,receiptPath:path.join(build,`validation-${rev}.json`)});
await fs.writeFile(path.join(build,'speaker-script.md'),script);await fs.writeFile(path.join(build,'ready.json'),JSON.stringify({final:result.finalPath}));
console.log('Mean-checkpoint time graphs validated.');
