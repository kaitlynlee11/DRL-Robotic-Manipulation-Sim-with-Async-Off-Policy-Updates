import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
const root=process.cwd(),build=path.join(root,'tmp/implementation-diagrams');
const runtime='C:/Users/kaitl/.cache/codex-runtimes/codex-primary-runtime/dependencies';
const skill='C:/Users/kaitl/.codex/plugins/cache/openai-primary-runtime/presentations/26.1112.11217/skills/presentations';
const require=createRequire(path.join(runtime,'node/node_modules/__runtime__.cjs'));
const {Presentation,PresentationFile}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
await fs.mkdir(build,{recursive:true});
const p=Presentation.create({slideSize:{width:1280,height:720}});
const C={navy:'#10253F',teal:'#007F86',blue:'#247BA0',orange:'#C36D24',purple:'#8551B6',gray:'#516172',light:'#EDF4F7',green:'#19855A',line:'#9AAEBD'};
const titles=[];
function txt(s,t,x,y,w,h,size=26,color=C.navy,bold=false){const sh=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});sh.text=t;sh.text.style={typeface:'Arial',fontSize:size,color,bold,insets:0,autoFit:'none'};return sh;}
function box(s,t,x,y,w,h,color=C.teal,size=24){const sh=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:C.light,line:{fill:color,width:2}});sh.text=t;sh.text.style={typeface:'Arial',fontSize:size,color:C.navy,insets:12,alignment:'center',autoFit:'none'};return sh;}
function arrow(s,a,b,from='right',to='left',color=C.line,dashed=false){return s.shapes.connect(a,b,{kind:from==='right'&&to==='left'&&Math.abs((a.position.top+a.position.height/2)-(b.position.top+b.position.height/2))<2?'straight':'elbow',fromSide:from,toSide:to,line:{fill:color,width:2.5,style:dashed?'dashed':'solid'},tail:{type:'triangle',width:'med',length:'med'}});}
function segment(s,x1,y1,x2,y2,color=C.line,width=2,style='solid'){return s.shapes.add({geometry:'custom',position:{left:Math.min(x1,x2),top:Math.min(y1,y2),width:Math.max(1,Math.abs(x2-x1)),height:Math.max(1,Math.abs(y2-y1))},fill:'none',line:{fill:color,width,style},customPaths:[{width:Math.max(1,Math.abs(x2-x1)),height:Math.max(1,Math.abs(y2-y1)),commands:[{moveTo:{x:x1-Math.min(x1,x2),y:y1-Math.min(y1,y2)}},{lineTo:{x:x2-Math.min(x1,x2),y:y2-Math.min(y1,y2)}}]}]});}
function dot(s,x,y,r,color){return s.shapes.add({geometry:'ellipse',position:{left:x-r,top:y-r,width:2*r,height:2*r},fill:color,line:{fill:'#FFFFFF',width:2}});}
function slide(title,subtitle,notes,sources){const s=p.slides.add();s.background.fill='#FFFFFF';titles.push(title);txt(s,title,65,36,1150,100,42,C.navy,true);if(subtitle)txt(s,subtitle,70,133,1140,46,24,C.teal);s.speakerNotes.text=notes+'\n\nSources: '+sources;return s;}
function caption(s,t){txt(s,t,70,628,1130,46,21,C.gray);}

// 1. A high-level map uses the same components as the detailed diagrams.
{
 const s=slide('Robotic RL: implementation diagrams','Reaching and door pushing with NAF, DDPG, HER and uniform replay',
 'This deck documents the current matched-input implementation. The simulator exposes a numeric observation vector. Independent collectors execute policy snapshots and feed one centralized replay buffer. The learner combines either DDPG or NAF with either uniform replay or future-goal HER. All figures are editable conceptual diagrams, not screenshots or measured trajectories. The robot is a Cartesian end effector controlled by three slide joints; it is not an articulated arm reproduction of the reference paper.',
 'ddpg/tasks.py; ddpg/her.py; ddpg/parallel.py; ddpg/agent.py; ddpg/naf.py; ddpg/naf_her_study.py.');
 const env=box(s,'MuJoCo tasks\nReaching / door',70,245,240,130),obs=box(s,'Goal-conditioned\nobservations',370,245,240,130),policy=box(s,'Policy snapshot\n3D action',670,245,240,130),step=box(s,'Velocity control\nPhysics step',970,245,240,130);
 arrow(s,env,obs);arrow(s,obs,policy);arrow(s,policy,step);
 arrow(s,step,env,'top','top');txt(s,'Next physical state',465,188,320,35,23,C.gray);
 const replay=box(s,'Shared replay\nUniform or HER',370,475,240,100,C.orange),learner=box(s,'Central learner\nDDPG or NAF',760,475,280,100,C.purple);
 arrow(s,env,replay,'bottom','left');arrow(s,replay,learner);arrow(s,learner,policy,'top','bottom',C.teal,true);
 caption(s,'Solid arrows carry observations, actions or experience. Dashed arrows publish learned policy parameters.');
}
// 2. Reaching environment, projected cube and target error.
{
 const s=slide('Environment design: 3D reaching','A continuous Cartesian task with randomized target position',
 'Three velocity-controlled slide joints move a spherical end effector in X, Y and Z. The target is sampled uniformly from the shown position ranges. The reset position is [0.25, -0.12, 0.27] m. Success requires distance at most 0.025 m for five consecutive control steps. The illustration is a perspective schematic and is not to scale. There is no expert controller. Dense distance and action penalties provide feedback before success, and successful termination adds five reward units.',
 'ddpg/tasks.py: CartesianTask.__init__, reset, step; ddpg/robot_visual.py.');
 const a=[160,500],b=[500,500],c=[610,410],d=[270,410],up=200;
 for(const [u,v] of [[a,b],[b,c],[c,d],[d,a]]){segment(s,...u,...v,C.line);segment(s,u[0],u[1]-up,v[0],v[1]-up,C.line);segment(s,...u,u[0],u[1]-up,C.line);}
 dot(s,350,390,16,C.orange);txt(s,'End effector p',230,430,230,40,24,C.orange,true);
 dot(s,530,290,14,C.green);txt(s,'Goal g',535,245,140,40,24,C.green,true);segment(s,365,380,520,300,C.green,3,'dashed');txt(s,'g − p',395,332,110,35,24,C.green);
 txt(s,'X',495,540,35,40,22);segment(s,165,545,485,545,C.navy);txt(s,'Y',630,400,35,40,22);txt(s,'Z',115,260,35,40,22);
 txt(s,'Target volume (m)',740,205,440,40,28,C.teal,true);
 txt(s,'x: 0.12 to 0.40\ny: −0.05 to 0.32\nz: 0.15 to 0.42',740,260,445,135,27);
 txt(s,'Success: distance ≤ 0.025 m\nfor 5 consecutive steps',740,420,445,95,27,C.navy,true);
 txt(s,'r = −5d − 0.01‖a‖² + 5·success',740,535,460,55,25,C.teal);
 caption(s,'Projected workspace schematic, not to scale. The policy receives numeric state information, not rendered pixels.');
}
// 3. Door task: the hinge is passive and only contact opens the panel.
{
 const s=slide('Environment design: door pushing','Three effector controls interact with a passive door hinge',
 'The door has one passive rotational joint about the vertical axis. Policy actions move only the spherical end effector, and contact dynamics change the door angle. The handle site provides geometric information; the policy does not directly actuate the door. Success requires opening at least pi/4 radians for five consecutive steps. The progress_v2 reward uses a discount-consistent potential difference, a time cost, a control cost, and a fifty-unit completion term. The shaping potential is zero at successful termination. The top view is schematic and not a trajectory from a run.',
 'ddpg/tasks.py: door_progress_reward and CartesianTask.__init__/step.');
 segment(s,180,500,600,500,C.line,8,'dashed');txt(s,'Closed panel',320,525,230,35,24,C.gray);
 segment(s,180,500,460,220,C.blue,13);dot(s,180,500,13,C.navy);txt(s,'Passive hinge',70,550,220,40,24,C.navy,true);
 dot(s,410,270,11,'#D9AC24');txt(s,'Handle site',470,235,200,40,24,C.orange);
 dot(s,435,390,20,C.orange);segment(s,435,368,435,305,C.orange,4);s.shapes.add({geometry:'triangle',position:{left:426,top:295,width:18,height:18},fill:C.orange,line:{fill:'none',width:0}});txt(s,'Push contact',460,375,210,40,24,C.orange,true);
 txt(s,'θ ≥ 45°',295,435,170,45,30,C.teal,true);
 txt(s,'Door goal',740,205,400,40,28,C.teal,true);
 txt(s,'Open ≥45° for 5 steps\nNo hinge control action\n100-step episode limit',740,260,445,145,27);
 txt(s,'Dense progress shaping',740,425,445,40,27,C.navy,true);
 txt(s,'r = 0.98Φ′ − Φ − 0.1\n     − 0.01‖a‖² + 50·success',740,480,445,105,26,C.teal);
 caption(s,'Φ = 10·clip(θ / goal, 0, 1) − 2·clip(handle distance, 0, 1). Set terminal Φ′ = 0 on success.');
}
// 4. Exact observation layout and task-dependent goal semantics.
{
 const s=slide('Policy state spaces: exact observation layout','Current goal-conditioned studies use 15 inputs for reaching and 16 for door pushing',
 'The base environment returns fourteen values, concatenated in the displayed order. Position and velocity each have three values. Indices 6:9 are the desired Cartesian target for reaching but the current physical handle position for the door. Indices 9:12 are that point minus effector position. Hinge angle and velocity are zero placeholders in reaching. GoalTask appends h/5 for reaching, giving fifteen inputs; it appends the desired door angle and h/5 for the door, giving sixteen. h is the consecutive success dwell count capped at five. The desired reaching goal is already represented at 6:9. Observations include redundant features and are not minimal physical state coordinates. Remaining episode time is not appended; timeouts bootstrap.',
 'ddpg/tasks.py: _observation; ddpg/her.py: GoalTask.');
 const fields=[['Position p\n3 values','0:3'],['Velocity v\n3 values','3:6'],['Target / handle\n3 values','6:9'],['Point minus p\n3 values','9:12'],['Hinge θ, θ̇\n2 values','12:14']];
 for(const [i,[name,index]] of fields.entries()){box(s,name,70+i*230,205,215,105,C.blue,23);txt(s,index,75+i*230,320,200,30,21,C.gray);}
 const base=box(s,'Base observation\n14 values',70,430,235,115,C.blue),reach=box(s,'+ dwell h/5\n15 inputs',440,400,285,100,C.green),door=box(s,'+ desired θgoal + h/5\n16 inputs',440,525,360,90,C.orange);
 arrow(s,base,reach);arrow(s,base,door);
 txt(s,'Reaching: goal = target XYZ\nDoor: goal = desired opening angle',850,420,360,120,25);
 caption(s,'The door handle position is physical state information. The desired opening angle is a separate goal input.');
}
// 5. Action pipeline and time scales.
{
 const s=slide('Action space and simulation timing','A three-dimensional action controls desired slide-joint velocity',
 'The deterministic policy uses tanh to produce three normalized action components. Collectors add independent Gaussian exploration and clip actions to [-1,1]. The environment multiplies each component by 0.4 and sends the resulting velocity setpoints to the X, Y and Z actuators. Physics advances ten substeps of 0.004 simulated seconds per action, or 0.04 simulated seconds. Simulation runs as fast as the computer allows; this is not a real-time wall-clock rate. Exploration uses the global interaction ticket, with sigma max(0.05, 0.2*(1-(ticket+1)/20000)). The first 1000 real actions are random warmup rather than actor actions.',
 'ddpg/agent.py: Actor; ddpg/parallel.py: _collector; ddpg/tasks.py: action_space, step.');
 const a=box(s,'Policy mean\nμ(o), tanh',70,250,200,120),b=box(s,'Exploration\n+ Gaussian noise',340,250,230,120,C.orange),c=box(s,'Clip each axis\n−1 ≤ aᵢ ≤ 1',640,250,230,120),d=box(s,'Scale × 0.4\nm/s setpoints',940,250,270,120,C.blue);
 arrow(s,a,b);arrow(s,b,c);arrow(s,c,d);
 txt(s,'a = [aₓ, aᵧ, a_z]',80,185,450,40,30,C.teal,true);
 const physics=box(s,'10 physics substeps\n10 × 0.004 = 0.04 simulated seconds',650,480,560,100,C.blue);arrow(s,d,physics,'bottom','right');
 txt(s,'Joint travel limits (m)\nX: 0.04–0.48   Y: −0.30–0.50\nZ: 0.08–0.52',75,450,525,145,27);
 caption(s,'Only XYZ motion is commanded. A 25 Hz simulated control interval does not imply 25 actions per wall-clock second.');
}
// 6. Shared-memory parameters and centralized replay.
{
 const s=slide('Asynchronous collection, centralized learning','Workers collect independently; one learner owns replay and optimizer state',
 'Use one, two or four spawned collector processes. Each has an independent environment and random stream, and an inference-only copy of the actor or NAF mean branch. A global reservation counter assigns unique tickets in chunks of sixteen, enforcing exactly 20000 executed actions in aggregate. A bounded queue holds eight chunks for every worker configuration. The central process appends transitions to one replay buffer and updates the learner. A locked shared-memory policy vector is published every 64 updates, and workers check at chunk boundaries. Workers never compute gradients. Policy lag is the learner update count minus the snapshot version on a received transition.',
 'ddpg/parallel.py: _collector, train_parallel, publish.');
 const pool=s.shapes.add({geometry:'rect',position:{left:55,top:192,width:250,height:390},fill:'none',line:{fill:C.teal,width:1,style:'dashed'}});
 const workers=[];for(let i=0;i<4;i++)workers.push(box(s,`Worker ${i}\nOwn env + snapshot`,65,205+i*95,230,80,C.blue,21));
 const queue=box(s,'Bounded queue\n8 × 16 transitions',370,310,230,120,C.blue),replay=box(s,'Shared replay\n100,000 real slots',675,310,230,120,C.orange),learner=box(s,'One learner\nNAF or DDPG',980,310,230,120,C.purple);
 for(const w of workers)arrow(s,w,queue);arrow(s,queue,replay);arrow(s,replay,learner);
 const snapshot=box(s,'Locked policy snapshot\nPublish every 64 updates',660,520,340,85,C.teal,23);arrow(s,learner,snapshot,'bottom','right',C.teal,true);arrow(s,snapshot,pool,'left','bottom',C.teal,true);
 caption(s,'1 / 2 / 4 collectors are alternative configurations. Each checks for new parameters at a 16-action chunk boundary.');
}
// 7. Uniform replay and HER are alternative sampling paths.
{
 const s=slide('Replay architecture: uniform versus HER','Both paths start by sampling the same kind of stored real transition',
 'Uniform ReplayBuffer samples 128 distinct slots uniformly from current replay. HERReplayBuffer also selects real slots uniformly without replacement, then independently attempts hindsight substitution with probability 0.2 per row. The remaining rows, and rejected candidates, retain their original observations, goal, reward and termination. HER selects a future achieved goal from the sampled worker and episode prefix already received, reconstructs goal-dependent fields and passes the resulting batch to the same algorithm update. Capacity counts real transitions; relabeling is on demand and does not add environment steps or optimizer steps.',
 'ddpg/agent.py: ReplayBuffer.sample; ddpg/her.py: HERReplayBuffer.sample.');
 const stored=box(s,'Shared real transitions\n+ worker / episode context',70,280,270,145,C.orange),sample=box(s,'Uniform slot selection\n128 without replacement',425,280,280,145,C.orange);
 const uniform=box(s,'Uniform replay\nKeep original goal / r / done',815,190,395,115,C.blue),her=box(s,'HER replay\nAttempt future-goal relabeling',815,365,395,115,C.green);
 arrow(s,stored,sample);arrow(s,sample,uniform);arrow(s,sample,her);
 txt(s,'0.2 candidate probability per row\nRejected proposals retain the original row',815,515,395,85,24,C.green);
 caption(s,'Replay is a batch-construction choice. The NAF or DDPG learner consumes the resulting tensors unchanged.');
}
// 8. DDPG uses two learned objectives and separate target copies.
{
 const s=slide('DDPG: actor–critic update architecture','Separate actor and critic optimizers, with slowly updated target networks',
 'In this repository the critic concatenates the observation and action at its input, unlike implementations that inject the action later. Actor and critic each use two 128-unit ReLU hidden layers; the actor has a 3-output tanh layer, while the critic outputs one Q value. The target actor and target critic provide the detached Bellman target. Critic MSE and actor negative-Q objectives use separate Adam optimizers at 0.001. The actor gradient passes through the critic with critic parameter gradients disabled during that update. Both targets use Polyak tau 0.005. Replay can be uniform or HER. d denotes success termination, not time-limit truncation.',
 'ddpg/agent.py: DDPG.__init__, update; ddpg/parallel.py: train_parallel.');
 const batch=box(s,'Replay batch\n(o, a, r, o′, d)',70,200,235,110,C.orange),target=box(s,'Target actor μ′(o′)\nTarget critic Q′(o′, μ′)',390,200,350,110,C.blue),bellman=box(s,'Detached target\ny = r + γ(1−d)Q′',850,200,360,110,C.blue);
 arrow(s,batch,target);arrow(s,target,bellman);
 const critic=box(s,'Online Q(o, a)\n128 ReLU → 128 ReLU → 1',390,375,350,105,C.purple),loss=box(s,'Critic MSE: (Q − y)²\nAdam 0.001 updates Q',850,375,360,105,C.purple);
 arrow(s,batch,critic,'bottom','left');arrow(s,critic,loss);arrow(s,bellman,loss,'bottom','top');
 const actor=box(s,'Actor μ(o)\n128 → 128 → 3 tanh',70,520,270,90,C.teal,23),objective=box(s,'Actor loss: −Q(o, μ(o))\nAdam 0.001 updates μ',850,520,360,90,C.teal,23);
 arrow(s,actor,critic,'right','bottom');arrow(s,critic,objective,'bottom','top');arrow(s,objective,actor,'left','right',C.teal,true);
 caption(s,'γ = 0.98. Targets: θ′ ← 0.005θ + 0.995θ′ after learning. Target outputs do not receive gradients.');
}
// 9. NAF has three separate branch networks rather than one shared trunk.
{
 const s=slide('NAF: value, mean and curvature branches','Three independent networks trained jointly through one Bellman objective',
 'The implementation has three independent two-hidden-layer 128-ReLU networks. The mean branch uses the same bounded Actor module as the collectors. The value branch outputs one scalar; the precision branch outputs six numbers for a three-by-three lower-triangular matrix. Diagonal raw entries are clipped to [-5,5] then exponentiated, ensuring a positive diagonal. P=LL^T is positive definite and the quadratic advantage is nonpositive. Thus mu is the analytic greedy action and max Q_target equals V_target. All branches use one Adam optimizer at 0.01, gradient-norm clipping at 10 and Polyak tau 0.005. There is no separate actor loss. Uniform replay and HER supply the same tensor interface.',
 'ddpg/naf.py: NAFNetwork, NAF.update; ddpg/naf_her_study.py: NAFHERExperiment.');
 const obs=box(s,'Observation o\n15 or 16 inputs',70,315,230,130,C.blue);
 const v=box(s,'V branch: 128 → 128 → 1\nValue at greedy action',390,190,350,100,C.purple),mu=box(s,'μ branch: 128 → 128 → 3\ntanh-bounded action',390,350,350,100,C.teal),l=box(s,'L branch: 128 → 128 → 6\nTriangular curvature factor',390,510,350,100,C.orange);
 arrow(s,obs,v);arrow(s,obs,mu);arrow(s,obs,l);
 const q=box(s,'Q(o,a) = V(o) + A(o,a)\nA = −½(a−μ)ᵀP(a−μ)\nP = LLᵀ',850,315,360,150,C.purple,25);arrow(s,v,q);arrow(s,mu,q);arrow(s,l,q);
 const loss=box(s,'One MSE / Adam 0.01\ny = r + γ(1−d)V′(o′)',850,520,360,90,C.purple,23);arrow(s,q,loss,'bottom','top');
 caption(s,'No shared feature trunk and no separate actor optimizer. Replay choices change samples, not the NAF objective.');
}
// 10. A counterfactual goal must reconstruct history-dependent success.
{
 const s=slide('HER example: reconstructing a door goal','A future achieved angle can become a training goal without changing the real task',
 'This is a hypothetical example, not a measured rollout. A sampled transition belongs to one stored worker episode. A future observed door angle of 25 degrees may be proposed even though actual evaluation requires 45 degrees. Relabeling changes the desired opening-angle input, recomputes old and next dwell counters from the received episode history, recomputes the progress potential under the alternative goal, and replaces success termination. Merely choosing a future goal does not automatically make the transition successful: five consecutive steps are still required. Door candidates below 0.05 radians are rejected. Transitions occurring after an earlier counterfactual success are also rejected, retaining the original sample. Reaching analogously relabels target XYZ and its relative offset.',
 'ddpg/her.py: relabel_transition; HERReplayBuffer.sample.');
 const episode=box(s,'One worker episode\nθ: 0°, 10°, …, 25°\nObserved prefix only',70,220,275,150,C.blue,25),future=box(s,'Propose future goal\nθgoal = 25°',450,220,280,150,C.green,27),recompute=box(s,'Recompute\ngoal + dwell + reward\n+ success termination',840,220,370,150,C.green,26);
 arrow(s,episode,future);arrow(s,future,recompute);
 const gate=box(s,'Validate history\nNo earlier virtual success\nDoor goal ≥ 0.05 rad',450,460,335,130,C.orange,23),keep=box(s,'Rejected proposal\nKeep original sample',70,465,275,100,C.gray,23),use=box(s,'Accepted proposal\nUse relabeled batch row',900,465,310,100,C.green,23);
 arrow(s,recompute,gate,'bottom','top');arrow(s,gate,keep,'left','right',C.orange);arrow(s,gate,use);
 caption(s,'A 25° alternative goal is not automatic success. Actual evaluation still requires ≥45° for five steps.');
}
// 11. The four training configurations share observations, budgets and collectors.
{
 const s=slide('Four training paths in the matched comparison','Change the algorithm or replay construction while retaining the task interface',
 'All four paths use goal-conditioned observations, including in the uniform-replay controls. This is necessary to isolate replay effects within each algorithm. NAF uniform and HER share the same three-branch model, one optimizer at 0.01, and stabilization. DDPG uniform and HER share actor/critic architectures and 0.001 learning rates. Architectures and optimizer rates differ intentionally between NAF and DDPG, so comparisons across algorithms are tuned-method comparisons. Within each task the observation, action, reward, aggregate interaction budget, monitoring targets and fresh tests match. There are thirty seeds, three collector counts and two tasks for each method, or 720 completed policies.',
 'ddpg/naf_her_study.py: NAFHERExperiment, report; results/naf-her-p02-both-tasks-30-seeds/manifest.json.');
 const rows=[['Training path','Policy inputs','Replay batch','Learned objective','Adam rate'],['DDPG uniform','15 / 16 values','Original goals','Critic MSE + actor loss','0.001 / 0.001'],['DDPG HER 0.2','15 / 16 values','Original + hindsight','Critic MSE + actor loss','0.001 / 0.001'],['NAF uniform','15 / 16 values','Original goals','One Q-regression MSE','0.01'],['NAF HER 0.2','15 / 16 values','Original + hindsight','One Q-regression MSE','0.01']];
 const t=s.tables.add({rows:5,columns:5,left:70,top:205,width:1140,height:325,columnWidths:[245,180,240,270,205],values:rows});t.borders.assign({fill:'#DCE4EC',width:1});
 for(let r=0;r<5;r++)for(let c=0;c<5;c++){const cell=t.getCell(r,c);cell.fill=r===0?C.navy:r%2?C.light:'#FFFFFF';cell.text.style={typeface:'Arial',fontSize:r===0?22:23,color:r===0?'#FFFFFF':C.navy,bold:r===0};}
 txt(s,'Each path uses 1, 2 or 4 collectors feeding the same centralized-learning design.',75,560,1120,50,27,C.teal,true);
 caption(s,'“Same policy” means a matched goal-conditioned architecture and optimizer within an algorithm, not identical learned weights.');
}
// 12. Where transitions and evaluation results go.
{
 const s=slide('Training, termination and evaluation pipeline','A fixed experience budget separates learning from policy assessment',
 'Training executes 20000 aggregate real actions across collectors, not 20000 per collector. The first 1000 are random warmup and the learner performs 19000 updates, one per received transition after warmup. Success terminates an episode and disables bootstrapping. The 100-step time limit truncates rather than terminates, so the implementation bootstraps at timeouts. Monitoring runs 20 fixed starts without exploration every 2000 received interactions, including the initial checkpoint. After the full budget and shutdown, the final policy is tested on 100 fresh starts. Evaluation experience never enters replay. Monitoring success can fluctuate after a first perfect checkpoint. The report distinguishes interaction efficiency, stability, final fresh performance and elapsed runtime.',
 'ddpg/parallel.py: train_parallel, monitor, final testing; ddpg/experiment.py: evaluate_policy; ddpg/tasks.py: step.');
 const warm=box(s,'Random warmup\n1,000 real actions',70,215,245,110,C.blue),learn=box(s,'Learning continues\n19,000 updates',410,215,280,110,C.purple),end=box(s,'Budget ends\n20,000 real actions',820,215,390,110,C.blue);
 arrow(s,warm,learn);arrow(s,learn,end);
 const monitor=box(s,'Monitoring\n20 fixed starts every 2,000 steps',410,445,390,115,C.teal),test=box(s,'Final fresh test\n100 starts per policy',900,445,310,115,C.green);
 arrow(s,learn,monitor,'bottom','top');arrow(s,end,test,'bottom','top');
 const stop=box(s,'Success: no bootstrap\nTimeout: bootstrap',70,445,250,115,C.orange,23);arrow(s,learn,stop,'bottom','top');
 caption(s,'Evaluation transitions stay out of replay. A simulation timestep, an interaction count and wall-clock time are different quantities.');
}

for(const [i,s] of p.slides.items.entries())txt(s,`${String(i+1).padStart(2,'0')} / ${p.slides.items.length}`,1120,679,100,23,15,C.gray);
const rev=process.argv[2]??'v1';const draft=path.join(build,`candidate-${rev}.pptx`);await(await PresentationFile.exportPptx(p)).save(draft);
for(const [i,s] of p.slides.items.entries()){const blob=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(build,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));}
await fs.mkdir(path.join(build,'validated'),{recursive:true});
const result=await finalizePresentation({workspaceDir:build,candidatePath:draft,finalPath:path.join(build,'validated',`implementation-diagrams-${rev}.pptx`),pythonExecutable:path.join(runtime,'python/python.exe'),integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),explicitTotalSlideCount:12,requiredNativeTableOwnerSlides:[11],fontPolicy:{basis:'design',families:['Arial']},layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit','--require-native-table-slide','11'],verifyArtifactToolImport:true,receiptPath:path.join(build,`validation-${rev}.json`)});
await fs.writeFile(path.join(build,'ready.json'),JSON.stringify({final:result.finalPath,titles}));console.log('12-slide implementation diagram deck staged for review.');
