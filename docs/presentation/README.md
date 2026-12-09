# Research presentation

- [Slide deck](asynchronous-ddpg-research-naf-learning-rate.pptx): 29 PowerPoint slides with the full script and citations embedded in speaker notes.
- [Speaker script](speaker-script.md): timed narration with a slide-by-slide schedule totaling 22 minutes 30 seconds. Rehearse to adjust pace; separate Q&A time is not included.

The presentation covers the research motivation, reinforcement-learning, DDPG and NAF background, asynchronous collection, hindsight experience replay, corrected reward, experimental protocol, measured results, limitations, and conclusions.

Results are drawn from the completed project studies. The original worker-count studies use 14-input policies. The replay comparisons use matching goal-conditioned inputs in both arms. The ten-seed HER-fraction ablation and the 30-seed HER 0.2 follow-up are identified separately; the follow-up reuses its first ten seeds. The presentation does not treat those studies as independent replications or claim that the reference paper's articulated robot experiments were reproduced.

The images show the local MuJoCo scenes. Colored XYZ rails on the cover are render-only linkage illustrations. Native charts and tables remain editable in PowerPoint; uncertainty and comparison scope are explained in the notes and script.

The robot-task animations play in Slide Show mode; edit or static preview may show the first frame. Their provenance is recorded in assets/animation-provenance.json. Five added slides compare NAF 0.01, HER 0.2 and uniform DDPG on both tasks.

Slides 9 and 10 follow hindsight experience replay and explain Normalized Advantage Functions and their role in Gu et al.’s asynchronous robotic learning study. The script and slide notes cite both the original NAF paper and the robotic manipulation paper.

Slide 20 shows the reaching learning-rate comparison figure and explains the choice of NAF 0.01. The collector-comparison curves now occupy slides 21?24. The original NAF deck filename will update after PowerPoint releases it, provided it has no intervening changes.

Slide 21 compares episodes to first 20/20 monitoring success for both tasks. The mean excludes unreached seeds; the table reports how many seeds reached the checkpoint.

[Implementation diagrams](robotic-rl-implementation-diagrams.pptx): a separate 12-slide editable companion covering task environments, observation/action spaces, collector architecture, NAF/DDPG updates, replay processing and evaluation. Code references and explanatory notes are embedded in each slide.
