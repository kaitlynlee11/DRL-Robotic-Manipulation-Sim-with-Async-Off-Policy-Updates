import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=process.cwd(),b=path.join(root,'tmp/episode-comparison-slide'),out=path.join(root,'docs/presentation');
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const require=createRequire(path.join(runtime,'node/node_modules/__runtime__.cjs'));
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
await fs.mkdir(b,{recursive:true});
for(const name of ['asynchronous-ddpg-research-naf-learning-rate.pptx','speaker-script.md']){
 try{await fs.access(path.join(b,'source-'+name));}catch{await fs.copyFile(path.join(out,name),path.join(b,'source-'+name));}
}
const source=path.join(b,'source-asynchronous-ddpg-research-naf-learning-rate.pptx');
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const originals=[...p.slides.items];if(originals.length!==28)throw Error('Expected 28 source slides');
const before=await p.export({slide:originals[19],format:'png',scale:1});await fs.writeFile(path.join(b,'before-20.png'),new Uint8Array(await before.arrayBuffer()));
const {slide:s}=p.slides.insert({after:originals[19]});s.setLayout(p.layouts.items.find(l=>l.name==='Blank'));s.background.fill='#FFFFFF';
function text(slide,t,x,y,w,h,size=27,color='#10253F',bold=false){const sh=slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});sh.text=t;sh.text.style={typeface:'Arial',fontSize:size,color,bold,insets:0,autoFit:'none'};return sh;}
const title='Episodes until first 100% monitoring success';
text(s,title,70,42,1140,96,40,'#10253F',true);
const data=JSON.parse(await fs.readFile(path.join(root,'docs/episodes-to-100-percent-success.json'),'utf8')).matched_policy_comparison;
for(const [index,task] of ['reach3d','door'].entries()){
 const left=70+index*590;
 text(s,task==='door'?'Door pushing':'3D reaching',left,145,550,40,28,'#007F86',true);
 const groups=data.groups.filter(g=>g.task===task&&g.seeds===30);
 if(groups.length!==9)throw Error('Expected nine groups per task');
 const values=[['Workers','Policy training','Episodes: mean ± SD','Reached'],...groups.map(g=>[String(g.workers),g.method,g.mean.toFixed(2)+' ± '+g.sd.toFixed(2),g.reached+'/30'])];
 const t=s.tables.add({rows:10,columns:4,left,top:196,width:550,height:410,columnWidths:[85,150,210,105],values});
 t.borders.assign({fill:'#DCE4EC',width:1});
 for(let r=0;r<10;r++)for(let c=0;c<4;c++){
  const cell=t.getCell(r,c);cell.fill=r===0?'#10253F':(Math.floor((r-1)/3)%2?'#FFFFFF':'#F1F5F8');
  cell.text.style={typeface:'Arial',fontSize:r===0?16:18,color:r===0?'#FFFFFF':'#10253F',bold:r===0};
 }
}
text(s,'First 20/20 monitoring checkpoint. Mean ± seed SD uses reached seeds only; unreached seeds are censored.',74,625,1130,49,22,'#516172');
const narration='These tables compare how many completed training episodes were observed before the first evaluation with twenty successful episodes out of twenty. We count episodes across all collectors and average equally over training seeds. For reaching, HER point two has the lowest observed mean episode count at each worker count, with all thirty seeds reaching the checkpoint. NAF reaches it in twenty-seven, twenty-four and twenty-seven seeds for one, two and four workers. For door pushing, uniform DDPG and HER point two reach the checkpoint in every seed. NAF reaches it in twenty-eight, twenty-eight and twenty-nine seeds. Four-worker NAF has a lower reached-only mean episode count than one-worker NAF for the door, but this does not establish faster learning in interactions or seconds. Episode lengths vary, and the means exclude seeds that never reached the checkpoint. A first perfect monitoring result also does not guarantee sustained success or perfect performance on fresh starts.';
const sources='Sources: docs/episodes-to-100-percent-success.md; docs/episodes-to-100-percent-success.json, matched_policy_comparison. Seeds 0-29 per method and worker count; first noise-free 20/20 monitoring checkpoint at 2,000-interaction intervals; episode counts verified against episodes.csv. Unreached seeds are censored at 20,000 aggregate interactions. Evaluation episodes are excluded. NAF rate 0.01 and DDPG actor/critic rates 0.001 differ intentionally.';
const oldScript=await fs.readFile(path.join(b,'source-speaker-script.md'),'utf8');
const sections=oldScript.split(/^## Slide /m).slice(1).map(part=>{
 const [head,...lines]=part.split('\n');const content=lines.join('\n').trim();
 const match=content.match(/^\*\*Delivery: [^\n]*\((\d+) seconds\)\.\*\*/);if(!match)throw Error('Timing missing');
 return {title:head.replace(/^\d+\s*[—–-]\s*/,''),seconds:Number(match[1]),body:content.slice(match[0].length).trim()};
});
const script=['# Speaker script: asynchronous robotic learning','','29 slides · 22:30 planned delivery. The two-task episode comparison adds 75 seconds after slide 20. Q&A is separate.',''];
const time=n=>`${Math.floor(n/60)}:${String(n%60).padStart(2,'0')}`;let elapsed=0;
for(const [i,slide] of p.slides.items.entries()){
 const index=originals.findIndex(o=>o.id===slide.id),added=slide.id===s.id;
 const sec=added?75:sections[index].seconds,heading=added?title:sections[index].title,body=added?narration+'\n\n'+sources:sections[index].body;
 const label=`${time(elapsed)}–${time(elapsed+sec)}`,header=`Slide ${i+1} | ${label} | ${sec} seconds`;
 slide.speakerNotes.text=added?header+'\n\nTimed narration:\n'+body:String(slide.speakerNotes.text).replace(/^Slide \d+ \|[^\n]+/,header);
 let footer=false;for(const sh of slide.shapes.items){if(/^\d+ \/ 28$/.test(String(sh.text))){sh.text=`${String(i+1).padStart(2,'0')} / 29`;footer=true;}if(String(sh.text).includes('21:15 planned'))sh.text='Research presentation · 22:30 planned';}
 if(!footer)text(slide,`${String(i+1).padStart(2,'0')} / 29`,1120,674,90,24,16,'#516172');
 script.push(`## Slide ${i+1} — ${heading}`,'',`**Delivery: ${label} (${sec} seconds).**`,'',body,'');elapsed+=sec;
}
if(elapsed!==1350)throw Error('Expected 22:30 duration');
const rev=process.argv[2]??'v1';const draft=path.join(b,`candidate-${rev}.pptx`);await(await PresentationFile.exportPptx(p)).save(draft);
const restored=path.join(b,`restored-${rev}.pptx`);execFileSync(path.join(runtime,'python/python.exe'),[path.join(root,'tools/restore_presentation_chart_data.py'),source,draft,restored],{stdio:'inherit'});
for(const n of [20,21,22]){const blob=await p.export({slide:p.slides.items[n-1],format:'png',scale:1});await fs.writeFile(path.join(b,`after-${n}.png`),new Uint8Array(await blob.arrayBuffer()));}
await fs.mkdir(path.join(b,'validated'),{recursive:true});const tables=[7,12,18,21,26];
const result=await finalizePresentation({workspaceDir:root,candidatePath:restored,finalPath:path.join(b,'validated',`episode-comparison-${rev}.pptx`),pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:29,requiredNativeTableOwnerSlides:tables,requiredNativeChartOwnerSlides:[13,14,15,16,17,19,22,23,24,25],fontPolicy:{basis:'design',families:['Arial']},layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...tables.flatMap(n=>['--require-native-table-slide',String(n)])],verifyArtifactToolImport:true,receiptPath:path.join(b,`validation-${rev}.json`)});
await fs.writeFile(path.join(b,'speaker-script.md'),script.join('\n'));await fs.writeFile(path.join(b,'ready.json'),JSON.stringify({final:result.finalPath}));console.log('29-slide revision staged; 22:30 script.');
