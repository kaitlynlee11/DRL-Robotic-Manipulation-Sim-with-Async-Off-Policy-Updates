import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';

const root=process.cwd();
const build=path.join(root,'tmp/naf-background-slides');
const output=path.join(root,'docs/presentation');
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const require=createRequire(path.join(runtime,'node/node_modules/__runtime__.cjs'));
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const hash=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');
await fs.mkdir(build,{recursive:true});
const metadataPath=path.join(build,'source.json');
if(process.argv[2]==='inspect'){
 const hashes={};
 for(const name of ['asynchronous-ddpg-research.pptx','speaker-script.md']){
  const bytes=await fs.readFile(path.join(output,name));
  await fs.writeFile(path.join(build,'source-'+name),bytes);hashes[name]=hash(bytes);
 }
 await fs.writeFile(metadataPath,JSON.stringify({hashes},null,2));
}
const source=path.join(build,'source-asynchronous-ddpg-research.pptx');
const p=await PresentationFile.importPptx(await FileBlob.load(source));
if(process.argv[2]==='inspect'){
 const inspection=await p.inspect({select:'$.slides[*]',include:['id','index','title','layout','elements.id','elements.kind','elements.text','elements.position'],fileName:path.join(build,'source-inspection.ndjson')});
 console.log(inspection.ndjson??inspection);
 for(const i of [5,7,8]){
  const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});
  await fs.writeFile(path.join(build,`before-${i+1}.png`),new Uint8Array(await blob.arrayBuffer()));
 }
 console.log(JSON.stringify({masters:p.masters.items.map(m=>({id:m.id,name:m.name})),layouts:p.layouts.items.map(l=>({id:l.id,name:l.name,placeholders:l.placeholders.summary()}))}));
 process.exit(0);
}
const metadata=JSON.parse(await fs.readFile(metadataPath,'utf8'));
const originalSlides=[...p.slides.items];
if(originalSlides.length!==25)throw Error('Expected the completed 25-slide study deck');
const her=originalSlides.find(s=>s.shapes.items.some(sh=>String(sh.text)==='Hindsight experience replay'));
if(!her)throw Error('HER insertion anchor missing');
const navy='#10253F',teal='#007F86',gray='#516172',font='Arial';
function text(slide,value,x,y,w,h,size=27,color=navy,bold=false){
 const shape=slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
 shape.text=value;
 shape.text.style={typeface:font,fontSize:size,color,bold,insets:0,autoFit:'none'};
 return shape;
}
function newSlide(after,title){
 const {slide}=p.slides.insert({after});
 slide.setLayout(p.layouts.items.find(l=>l.name==='Blank'));
 slide.background.fill='#FFFFFF';
 text(slide,title,70,42,1140,96,43,navy,true);
 return slide;
}
const naf=newSlide(her,'Normalized Advantage Functions (NAF)');
text(naf,'Continuous-action Q-learning with an analytic greedy action',74,162,1110,58,28,navy,true);
text(naf,'Q(s, a) = V(s) − ½(a − μ(s))ᵀ P(s)(a − μ(s))',74,247,1120,65,32,teal,true);
text(naf,'P(s) = L(s)L(s)ᵀ is positive definite. The maximizing action is μ(s)',74,332,1110,67);
text(naf,'Train V, μ and P together using one Bellman-error objective',74,412,1110,58);
text(naf,'Target:  y = r + γ(1 − done) V′(s′)',74,491,1110,54,30,teal,true);
text(naf,'DDPG trains a separate actor objective to increase its critic’s value',74,570,1110,48,26,gray);
text(naf,'Gu et al. (2016), Continuous Deep Q-Learning with Model-based Acceleration, §4',74,635,1100,28,18,gray);
const relation=newSlide(naf,'NAF in Gu et al.’s robotic learning study');
text(relation,'The paper’s main algorithm is asynchronous NAF',74,165,1110,48,28,navy,true);
text(relation,'One trainer learns from shared replay fed by independent robot collectors',74,238,1110,62);
text(relation,'Robots act with noisy μ(s) and refresh policy parameters each episode',74,318,1110,62);
text(relation,'DDPG is a simulation comparison. Real-robot experiments use NAF',74,398,1110,62);
text(relation,'This project uses that collection/learning split with 1, 2 and 4 workers',74,491,1110,88,29,teal,true);
text(relation,'Our simplified MuJoCo tasks and chunk-based policy synchronization differ',74,593,1110,40,24,gray);
text(relation,'Gu et al., Asynchronous Off-Policy Updates (ICRA 2017), §III–IV and Algorithm 1',74,641,1100,27,18,gray);
const additions=new Map([
 [naf.id,{title:'Normalized Advantage Functions (NAF)',seconds:60,
  narration:'NAF extends Q-learning to continuous actions by choosing a Q-function whose maximum is available analytically. Its branches produce the value V, greedy action mu, and curvature P. A triangular L with positive diagonal makes P positive definite. The quadratic advantage is zero at mu and negative elsewhere, which explains the normalization. All branches learn together through Bellman regression. Since the maximum next-state Q-value equals the target value branch, the target needs only V-prime. DDPG instead improves a separate actor through its critic. The tradeoff is that NAF permits only a single quadratic action peak at each state. Our implementation uses uniform replay and a single optimizer.',
  sources:'Gu et al. (2016), Continuous Deep Q-Learning with Model-based Acceleration, §4 and Algorithm 1. https://arxiv.org/abs/1603.00748\nddpg/naf.py'}],
 [relation.id,{title:'NAF in Gu et al.’s robotic learning study',seconds:60,
  narration:'NAF is central to the reference paper. Gu and colleagues compare it with DDPG in simulation, then use NAF variants for physical-robot experiments. Their asynchronous design has one learner, shared replay, and robot collectors that exchange experience and policy parameters. Separating learning from control lets robots continue acting during network updates. Our project adopts this structure for one, two and four workers and compares NAF with both DDPG replay variants. Our simulated Cartesian robot and chunk-based synchronization are implementation differences. The study examines how well the approach carries over to these tasks. Faster experience collection helps wall time most when collection is the bottleneck.',
  sources:'Gu et al. (ICRA 2017), Deep Reinforcement Learning for Robotic Manipulation with Asynchronous Off-Policy Updates, §III–IV and Algorithm 1. https://arxiv.org/abs/1610.00633\nddpg/parallel.py\nddpg/naf.py\ndocs/naf-ddpg-both-tasks-30-seed-comparison.md'}],
]);
const sourceScript=await fs.readFile(path.join(build,'source-speaker-script.md'),'utf8');
const sections=sourceScript.split(/^## Slide /m).slice(1).map(section=>{
 const lines=section.split('\n');
 const title=lines.shift().replace(/^\d+\s*[—–-]\s*/,'').trim();
 const content=lines.join('\n').trim();
 const delivery=content.match(/^\*\*Delivery: [^\n]*\((\d+) seconds\)\.\*\*/);
 if(!delivery)throw Error(`Missing timed narration for ${title}`);
 const body=content.slice(delivery[0].length).trim();
 return {title,body,seconds:Number(delivery[1])};
});
if(sections.length!==25||sections.reduce((n,s)=>n+s.seconds,0)!==1200)throw Error('Unexpected source timing');
const times=sections.map(s=>Math.floor(s.seconds*.9));
let remainder=1080-times.reduce((a,b)=>a+b,0);
const order=sections.map((s,i)=>({i,fraction:s.seconds*.9-times[i]})).sort((a,b)=>b.fraction-a.fraction);
for(const {i} of order){if(remainder--<=0)break;times[i]++;}
const time=value=>`${Math.floor(value/60)}:${String(value%60).padStart(2,'0')}`;
const script=['# Speaker script: asynchronous robotic learning','','27 slides · 20:00 planned delivery. Two NAF background slides follow hindsight replay. Q&A is separate. Rehearse to adjust pace.',''];
let elapsed=0;
for(const [i,slide] of p.slides.items.entries()){
 const added=additions.get(slide.id),oldIndex=originalSlides.findIndex(s=>s.id===slide.id);
 const seconds=added?added.seconds:times[oldIndex];
 const title=added?added.title:sections[oldIndex].title;
 let body=added?`${added.narration}\n\nSources:\n${added.sources}`:sections[oldIndex].body;
 if(title==='Final success and worker efficiency')body=body.replace(/reach3d, NAF 0\.01:[\s\S]*?(?=\n\nSources:)/,'The report provides paired confidence intervals for worker timing differences. Compare sample efficiency with the interaction curves and elapsed-time learning with the time curves.');
 const schedule=`${time(elapsed)}–${time(elapsed+seconds)}`;
 const oldNotes=String(slide.speakerNotes.text??'');
 if(added)slide.speakerNotes.text=`Slide ${i+1} | ${schedule} | ${seconds} seconds\n\nTimed narration:\n${body}`;
 else {
  let notes=oldNotes.replace(/^Slide \d+ \|[^\n]+/,`Slide ${i+1} | ${schedule} | ${seconds} seconds`);
  if(title==='Final success and worker efficiency')notes=notes.replace(/Timed narration:\n[\s\S]*?(?=\n\nDetailed reference notes)/,`Timed narration:\n${body.split(/\n\nSources:/)[0]}`);
  slide.speakerNotes.text=notes;
 }
 let footer=false;
 for(const shape of slide.shapes.items)if(/^\d+ \/ 25$/.test(String(shape.text))){shape.text=`${String(i+1).padStart(2,'0')} / 27`;footer=true;}
 if(!footer)text(slide,`${String(i+1).padStart(2,'0')} / 27`,1120,674,90,24,16,gray);
 script.push(`## Slide ${i+1} — ${title}`,'',`**Delivery: ${schedule} (${seconds} seconds).**`,'',body,'');
 elapsed+=seconds;
}
if(elapsed!==1200||p.slides.items.length!==27)throw Error('Slide count or twenty-minute schedule failed');
const revision=process.argv[3]??'v1';
const draft=path.join(build,`candidate-${revision}.pptx`);
await(await PresentationFile.exportPptx(p)).save(draft);
const restored=path.join(build,`candidate-with-source-data-${revision}.pptx`);
execFileSync(path.join(runtime,'python/python.exe'),[path.join(root,'tools/restore_presentation_chart_data.py'),source,draft,restored],{stdio:'inherit'});
await fs.writeFile(path.join(build,'speaker-script.md'),script.join('\n'));
for(const [i,slide] of p.slides.items.entries()){
 const blob=await p.export({slide,format:'png',scale:1});
 await fs.writeFile(path.join(build,`after-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
}
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const tables=[7,12,18,24],charts=[13,14,15,16,17,19,20,21,22,23];
await fs.mkdir(path.join(build,'validated'),{recursive:true});
const result=await finalizePresentation({
 workspaceDir:root,candidatePath:restored,finalPath:path.join(build,'validated',`naf-background-${revision}.pptx`),
 pythonExecutable:path.join(runtime,'python/python.exe'),
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 explicitTotalSlideCount:27,requiredNativeTableOwnerSlides:tables,requiredNativeChartOwnerSlides:charts,
 fontPolicy:{basis:'reference',families:[font],referencePath:source,referenceSha256:hash(await fs.readFile(source))},
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...tables.flatMap(n=>['--require-native-table-slide',String(n)])],
 verifyArtifactToolImport:true,receiptPath:path.join(build,`validation-${revision}.json`),
});
await fs.writeFile(path.join(build,'ready.json'),JSON.stringify({validated:result.finalPath,sourceHashes:metadata.hashes},null,2));
console.log('Validated 27-slide deck staged for visual review.');
