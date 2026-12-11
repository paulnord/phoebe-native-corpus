"""Plot non-sealed pilot convergence from the measured reconstruction errors."""
from common import ROOT,read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
m=read(ROOT/'reports/pilot-fft-all-native.json')['orders']
order=[x['harmonics'] for x in m]
fig,ax=plt.subplots(figsize=(6.6,3.7),layout='constrained')
for label,key,color,marker in [('Worst sample','worst_sample','#a64821','s'),('Pooled RMS','pooled_rms','#175b74','o')]:
    ax.semilogy(order,[x[key] for x in m],marker=marker,label=label,color=color,linewidth=2,markersize=5)
ax.set(xlabel='Highest retained harmonic',ylabel='Error in median-normalized flux',xticks=order)
ax.spines[['top','right']].set_visible(False)
ax.grid(axis='y',which='major',alpha=.22)
ax.legend(frameon=False)
fig.savefig(ROOT/'reports/pilot-convergence.png',dpi=165)
