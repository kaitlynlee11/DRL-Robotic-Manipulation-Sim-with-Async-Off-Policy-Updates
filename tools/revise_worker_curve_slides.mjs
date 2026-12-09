import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=process.cwd(),b=path.join(root,'tmp/collector-policy-slides');
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const require=createRequire(path.join(runtime,'node/node_modules/__runtime__.cjs'));
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const source=path.join(b,'source-asynchronous-ddpg-research-naf.pptx');
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const data=JSON.parse(await fs.readFile(path.join(b,'data.json'),'utf8'));
const methods=['NAF 0.01','DDPG HER 0.2','DDPG uniform'];
const conclusions=[
 'No consistent sample-efficiency gain: HER favors 2 collectors early; uniform often favors 4.',
 'Four collectors help early NAF and later HER performance; uniform curves largely overlap.',
 'No consistent time advantage across policies; timings include learner and collection overhead.',
 'Uniform curves overlap; HER favors 4 collectors later. NAF has no sustained worker ordering.'
];
const narration=[
 'Our question is whether two or four collectors improve learning over one. Each panel now fixes the policy training type, so compare the three collector-count curves within a panel. All curves average thirty seeds and use the same twenty-thousand aggregate interaction budget. The reaching results show no consistent collector ranking across policies. NAF generally favors one collector through much of learning. HER with two collectors improves earlier, while uniform DDPG often benefits from four in the middle of training. These are descriptive mean-curve differences. The report shows substantial seed variability, so curve ordering alone does not establish a statistically reliable advantage.',
 'For door pushing, compare collector counts within each policy panel. Four collectors improve the early NAF mean curve, but that advantage does not persist uniformly to the end. HER with four collectors has stronger later monitoring success, while one and two collectors fluctuate more. Uniform replay already learns quickly with one collector, and its three curves largely converge. More collectors can therefore improve some parts of learning without producing a universal benefit. This axis measures real interactions, so a better curve means more useful experience at the same budget. Monitoring success here is separate from the final fresh-test results.',
 'The reaching time plots ask whether additional collectors deliver useful performance sooner. Each policy panel uses the time interval observed for every seed and collector count in that panel. We interpolate between recorded evaluations and never extrapolate. One, two and four collectors still share a single learner with the same update budget. The curves show no consistent elapsed-time improvement across all three policies. Benefits in a particular part of a curve should be assessed with seed uncertainty and time to a sustained success threshold. A higher curve at a fixed interaction count does not automatically imply proportionally faster wall-clock learning.',
 'Door pushing also shows policy-dependent collector effects. Uniform replay has closely overlapping time curves, giving little evidence of a practical timing benefit from additional collectors. Four collectors improve the later HER mean success curve, which suggests a reliability benefit within this configuration. NAF does not maintain a single collector ranking throughout training. Compare workers inside each panel, and use the report for seed variability. The displayed time range is common to all worker groups and seeds within each policy, so some final evaluations lie beyond it. These results support selective performance benefits, rather than a general twofold or fourfold speedup.'
];
let script=await fs.readFile(path.join(b,'source-speaker-script.md'),'utf8');
for(let k=0;k<4;k++){
 const i=19+k,s=p.slides.items[i],task=k%2===0?'reach3d':'door',axis=k<2?'step':'time';
 const before=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(b,`before-${i+1}.png`),new Uint8Array(await before.arrayBuffer()));
 if(s.charts.items.length!==3)throw Error('Expected three policy panels');
 for(const [j,ch] of s.charts.items.entries()){
  const g=data[task][methods[j]],x=axis==='step'?Array.from({length:11},(_,n)=>n*2):g.seconds;
  ch.title=methods[j];ch.categories=x.map(v=>axis==='step'?String(v):v.toFixed(1));
  for(const [n,w] of [1,2,4].entries()){
   const series=ch.series.getItemAt(n);series.name=`${w} collector${w===1?'':'s'}`;
   series.categories=x.map(v=>axis==='step'?String(v):v.toFixed(1));
   series.values=g.series[w][axis].map(v=>Number(v.toFixed(8)));series.line={fill:['#0072B2','#E69F00','#009E73'][n],width:3};
  }
  ch.legend={position:'bottom',textStyle:{typeface:'Arial',fontSize:16}};
  ch.xAxis={title:{text:axis==='step'?'Interactions (thousands)':'Wall seconds',textStyle:{typeface:'Arial',fontSize:19}},textStyle:{typeface:'Arial',fontSize:16}};
 }
 for(const sh of s.shapes.items){
  if(sh.position.top===133)sh.text='30-seed means  /  1, 2 and 4 collectors per policy  /  variability in report';
  if(sh.position.top===609)sh.text=conclusions[k];
 }
 const sources='Sources: docs/naf-ddpg-both-tasks-30-seed-comparison.md; results/naf-door-001-30-seeds/evaluation-history.csv. Time curves use a common observed interval across all 90 runs per policy, with linear interpolation and no extrapolation. Means only on slides; seed SD in the report.';
 const notes=String(s.speakerNotes.text);s.speakerNotes.text=notes.split('\n\n')[0]+'\n\nTimed narration:\n'+narration[k]+'\n\n'+sources;
 const re=new RegExp(`(## Slide ${i+1} [^\\n]*\\n\\n\\*\\*Delivery: [^\\n]*\\*\\*\\n\\n)[\\s\\S]*?(?=\\n## Slide ${i+2} )`);
 if(!re.test(script))throw Error('Script section missing');
 script=script.replace(re,(_,header)=>header+narration[k]+'\n\n'+sources+'\n');
 const img=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(b,`after-${i+1}.png`),new Uint8Array(await img.arrayBuffer()));
}
const revision=process.argv[2]??'v1';
const draft=path.join(b,`candidate-${revision}.pptx`);await(await PresentationFile.exportPptx(p)).save(draft);
const restored=path.join(b,`restored-${revision}.pptx`);
execFileSync(path.join(runtime,'python/python.exe'),[path.join(root,'tools/restore_presentation_chart_data.py'),source,draft,restored,path.join(b,'changed-charts.json')],{stdio:'inherit'});
await fs.mkdir(path.join(b,'validated'),{recursive:true});
const result=await finalizePresentation({workspaceDir:root,candidatePath:restored,finalPath:path.join(b,'validated',`worker-policy-${revision}.pptx`),
 pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 explicitTotalSlideCount:27,requiredNativeTableOwnerSlides:[7,12,18,24],requiredNativeChartOwnerSlides:[13,14,15,16,17,19,20,21,22,23],materializeLiteralChartWorkbooks:true,
 fontPolicy:{basis:'design',families:['Arial']},layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...[7,12,18,24].flatMap(n=>['--require-native-table-slide',String(n)])],verifyArtifactToolImport:true,receiptPath:path.join(b,`validation-${revision}.json`)});
await fs.writeFile(path.join(b,'speaker-script.md'),script);await fs.writeFile(path.join(b,'ready.json'),JSON.stringify({final:result.finalPath}));
console.log('Revised deck and script staged for review.');

