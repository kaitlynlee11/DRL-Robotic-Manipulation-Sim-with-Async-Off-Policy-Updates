# Research presentation

- [Slide deck](asynchronous-ddpg-research.pptx): 25 editable PowerPoint slides with the full script and citations embedded in speaker notes.
- [Speaker script](speaker-script.md): approximately 2,400 words, with a slide-by-slide schedule totaling 20 minutes. Rehearse to adjust pace; separate Q&A time is not included.

The presentation covers the research motivation, reinforcement-learning and DDPG background, asynchronous collection, hindsight experience replay, corrected reward, experimental protocol, measured results, limitations, and conclusions.

Results are drawn from the completed project studies. The original worker-count studies use 14-input policies. The replay comparisons use matching goal-conditioned inputs in both arms. The ten-seed HER-fraction ablation and the 30-seed HER 0.2 follow-up are identified separately; the follow-up reuses its first ten seeds. The presentation does not treat those studies as independent replications or claim that the reference paper's articulated robot experiments were reproduced.

The images show the local MuJoCo scenes. Colored XYZ rails on the cover are render-only linkage illustrations. Native charts and tables remain editable in PowerPoint; uncertainty and comparison scope are explained in the notes and script.

The robot-task animations play in Slide Show mode; edit or static preview may show the first frame. Their provenance is recorded in assets/animation-provenance.json. Five added slides compare NAF 0.01, HER 0.2 and uniform DDPG on both tasks.
