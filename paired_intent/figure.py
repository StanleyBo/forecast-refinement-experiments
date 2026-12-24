"""Plot independent confirmation results and their paired, adjusted intervals."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = Path(__file__).resolve().parent
data = [json.loads((p/f'confirm_{phase}.json').read_text()) for phase in 'CD']
fig, ax = plt.subplots(figsize=(8.2,3.7))
rows = [('H minus Direct','Original H vs. Direct'),
        ('joint minus Direct','Joint selector vs. Direct'),
        ('plugin minus no_query_bound','Clearance model vs. no-query bound'),
        ('fixed_read_Direct minus no_query_bound','Fixed-read Direct vs. no-query bound')]
ax.axvline(0,color='#56616c',lw=.9,ls='--')
for i, (key, label) in enumerate(rows):
    for j,(d,color,marker) in enumerate(zip(data,['#086677','#aa5036'],['o','s'])):
        m,l,u=d['contrasts'][key]
        ax.errorbar(m,i+(j-.5)*.25,xerr=[[m-l],[u-m]],fmt=marker,color=color,
                    ms=5,capsize=3,lw=1.4,label=f'Replication {"CD"[j]}' if i==0 else None)
ax.set_yticks(range(len(rows)),[v for _,v in rows])
ax.invert_yaxis()
ax.set_ylim(3.55,-.55)
ax.spines[['left','right','top']].set_visible(False)
ax.tick_params(axis='y',length=0)
ax.set_xlabel('Paired mean regret difference (first method minus comparator)')
ax.set_title('Three-agent junction with a 90%-accurate intent cue',loc='left',fontsize=12,pad=12)
ax.legend(loc='upper right',frameon=False,fontsize=9)
fig.tight_layout()
for ext in ('pdf','png'):
    fig.savefig(p/f'confirmation_figure.{ext}',dpi=190,bbox_inches='tight')
