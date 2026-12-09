"""Render the audited learning-rate/HER summary at presentation font sizes."""
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
data=json.loads(open(sys.argv[1]).read())['learning_rates']
settings=['Fixed 0.01','Fixed 0.001','Fixed 0.0001','Linear 0.03 to 0.01','Fixed 0.01 + HER 0.2']
labels=['Uniform 0.01','Uniform 0.001','Uniform 0.0001','Uniform decay 0.03 to 0.01','HER 0.2 at 0.01']
with plt.rc_context({'font.size':14}):
    fig,ax=plt.subplots(figsize=(11.2,4.4),layout='constrained')
    for j,(setting,label,color) in enumerate(zip(settings,labels,['#d37a24','#247ba0','#009E73','#b74747','#8551b6'])):
        rows=[next(r for r in data if r['setting']==setting and r['workers']==w) for w in (1,2,4)]
        values=[r['mean'] if r['mean'] is not None else np.nan for r in rows]
        sd=[r['sd'] or 0 for r in rows]
        ax.bar(np.arange(3)+(j-2)*.15,values,.15,yerr=sd,label=label,color=color,capsize=3)
    ax.set(xticks=np.arange(3),xticklabels=['1 collector','2 collectors','4 collectors'],ylabel='Fresh success (%)')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.23),ncol=3,fontsize=11,frameon=False)
    ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(sys.argv[2],dpi=180);plt.close(fig)
