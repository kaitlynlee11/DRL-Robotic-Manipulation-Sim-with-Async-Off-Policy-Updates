import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';
const root=process.cwd(),b=path.join(root,'tmp/naf-selection-slide'),out=path.join(root,'docs/presentation');
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const require=createRequire(path.join(runtime,'node/node_modules/__runtime__.cjs'));
const {PresentationFile,FileBlob}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
await fs.mkdir(b,{recursive:true});
for(const name of ['asynchronous-ddpg-research-naf.pptx','speaker-script.md']){
 try{await fs.access(path.join(b,'source-'+name));}catch{await fs.copyFile(path.join(out,name),path.join(b,'source-'+name));}
}
const source=path.join(b,'source-asynchronous-ddpg-research-naf.pptx');
const p=await PresentationFile.importPptx(await FileBlob.load(source));
const originals=[...p.slides.items];if(originals.length!==27)throw Error('Expected 27 source slides');
const before=await p.export({slide:originals[18],format:'png',scale:1});await fs.writeFile(path.join(b,'before-19.png'),new Uint8Array(await before.arrayBuffer()));
const {slide:s}=p.slides.insert({after:originals[18]});s.setLayout(p.layouts.items.find(l=>l.name==='Blank'));s.background.fill='#FFFFFF';
function text(slide,t,x,y,w,h,size=27,color='#10253F',bold=false){const sh=slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});sh.text=t;sh.text.style={typeface:'Arial',fontSize:size,color,bold,insets:0,autoFit:'none'};return sh;}
const title='NAF learning-rate selection for reaching';
text(s,title,70,42,1140,96,43,'#10253F',true);
const figure=await fs.readFile(path.join(root,'results/naf-reach3d-decay-10-seeds/fresh-success-all-settings.png'));
s.images.add({blob:figure,contentType:'image/png',alt:'NAF reaching learning-rate comparison from the report: fixed 0.01, 0.001, 0.0001 and linear 0.03 to 0.01; ten seeds at 1, 2 and 4 workers',fit:'contain',position:{left:74,top:140,width:1120,height:509}});
text(s,'Fixed 0.01 has the highest observed mean at every worker count. Error bars: one seed SD.',74,650,1090,26,18,'#516172');
const narration='This figure explains why we selected fixed NAF learning rate zero point zero one. The original fixed-rate sweep used ten reaching seeds at each collector count and the same twenty-thousand interaction budget. Fixed zero point zero one achieved mean fresh success of ninety-six point five, seventy-five point four and eighty-four point one percent with one, two and four collectors. Each exceeds the corresponding mean at zero point zero zero one or zero point zero zero zero one. That motivated the chosen rate. The purple bars show a later follow-up schedule that decayed from zero point zero three to zero point zero one. It did not exceed fixed zero point zero one in observed mean success. Error bars show seed standard deviation, not confidence intervals, and can extend beyond one hundred percent. This is a practical tuning decision for this workload, rather than proof of a globally optimal rate. The expanded thirty-seed reaching comparison reuses these first ten seeds, so its aggregate is not independent confirmation.';
const sources='Sources: docs/naf-reach3d-learning-rate-comparison.md, Comparison figure and Mean fresh success; results/naf-reach3d-decay-10-seeds/fresh-success-all-settings.png; results/naf-reach3d-decay-10-seeds/comparison-run-results.csv. Ten training seeds per rate/worker setting, 100 fresh evaluation episodes per completed policy. Decay was tested after the fixed-rate sweep. No new training was performed for this slide.';
const oldScript=await fs.readFile(path.join(b,'source-speaker-script.md'),'utf8');
const sections=oldScript.split(/^## Slide /m).slice(1).map(part=>{
 const [head,...lines]=part.split('\n');const content=lines.join('\n').trim();
 const match=content.match(/^\*\*Delivery: [^\n]*\((\d+) seconds\)\.\*\*/);if(!match)throw Error('Timing missing');
 return {title:head.replace(/^\d+\s*[—–-]\s*/,''),seconds:Number(match[1]),body:content.slice(match[0].length).trim()};
});
const script=['# Speaker script: asynchronous robotic learning','','28 slides · 21:15 planned delivery. The learning-rate selection slide adds 75 seconds after slide 19. Q&A is separate.',''];
const time=n=>`${Math.floor(n/60)}:${String(n%60).padStart(2,'0')}`;let elapsed=0;
for(const [i,slide] of p.slides.items.entries()){
 const index=originals.findIndex(o=>o.id===slide.id),added=slide.id===s.id;
 const sec=added?75:sections[index].seconds,heading=added?title:sections[index].title,body=added?narration+'\n\n'+sources:sections[index].body;
 const label=`${time(elapsed)}–${time(elapsed+sec)}`,header=`Slide ${i+1} | ${label} | ${sec} seconds`;
 slide.speakerNotes.text=added?header+'\n\nTimed narration:\n'+body:String(slide.speakerNotes.text).replace(/^Slide \d+ \|[^\n]+/,header);
 let footer=false;for(const sh of slide.shapes.items){if(/^\d+ \/ 27$/.test(String(sh.text))){sh.text=`${String(i+1).padStart(2,'0')} / 28`;footer=true;}if(String(sh.text)==='20-minute research presentation')sh.text='Research presentation · 21:15 planned';}
 if(!footer)text(slide,`${String(i+1).padStart(2,'0')} / 28`,1120,674,90,24,16,'#516172');
 script.push(`## Slide ${i+1} — ${heading}`,'',`**Delivery: ${label} (${sec} seconds).**`,'',body,'');elapsed+=sec;
}
if(elapsed!==1275)throw Error('Expected 21:15 duration');
const rev=process.argv[2]??'v1';const draft=path.join(b,`candidate-${rev}.pptx`);await(await PresentationFile.exportPptx(p)).save(draft);
const restored=path.join(b,`restored-${rev}.pptx`);execFileSync(path.join(runtime,'python/python.exe'),[path.join(root,'tools/restore_presentation_chart_data.py'),source,draft,restored],{stdio:'inherit'});
for(const n of [19,20,21]){const blob=await p.export({slide:p.slides.items[n-1],format:'png',scale:1});await fs.writeFile(path.join(b,`after-${n}.png`),new Uint8Array(await blob.arrayBuffer()));}
await fs.mkdir(path.join(b,'validated'),{recursive:true});const tables=[7,12,18,25];
const result=await finalizePresentation({workspaceDir:root,candidatePath:restored,finalPath:path.join(b,'validated',`naf-selection-${rev}.pptx`),pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:28,requiredNativeTableOwnerSlides:tables,requiredNativeChartOwnerSlides:[13,14,15,16,17,19,21,22,23,24],fontPolicy:{basis:'design',families:['Arial']},layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...tables.flatMap(n=>['--require-native-table-slide',String(n)])],verifyArtifactToolImport:true,receiptPath:path.join(b,`validation-${rev}.json`)});
await fs.writeFile(path.join(b,'speaker-script.md'),script.join('\n'));await fs.writeFile(path.join(b,'ready.json'),JSON.stringify({final:result.finalPath}));console.log('28-slide revision staged; 21:15 script.');
