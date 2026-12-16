"""Exports reproducible diagnostics; never fabricates metric curves."""
from pathlib import Path
import numpy as np


def make_dashboard(records, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    out=Path(out)
    frames=np.array([r['frame'] for r in records],dtype=float)
    if len(frames)==0:
        return
    conf=np.array([float(r['ball_confidence']) if r['ball_confidence']!='' else np.nan for r in records])
    dist=np.array([float(r['ball_to_foot_norm']) if r['ball_to_foot_norm']!='' else np.nan for r in records])
    bx=np.array([float(r['ball_x']) if r['ball_x']!='' else np.nan for r in records])
    by=np.array([float(r['ball_y']) if r['ball_y']!='' else np.nan for r in records])
    fig,axs=plt.subplots(3,1,figsize=(11,8),sharex=True,constrained_layout=True)
    from itertools import groupby
    for index, (_, grouped) in enumerate(groupby(range(len(records)),key=lambda i:records[i]['segment_id'])):
        idx=list(grouped)
        axs[0].plot(frames[idx],conf[idx],'o-',ms=2,color='#245d79',label='Detector confidence' if index==0 else None)
        axs[1].plot(frames[idx],dist[idx],color='#176857',label='Distance / torso length' if index==0 else None)
        axs[2].plot(frames[idx],bx[idx],color='#245d79',label='Ball x' if index==0 else None)
        axs[2].plot(frames[idx],by[idx],color='#ac6442',label='Ball y' if index==0 else None)
        if index:
            for ax in axs:ax.axvline(frames[idx[0]]-.5,color='gray',ls='--',lw=1)
    axs[0].set_ylabel('Confidence');axs[0].set_ylim(-0.05,1.05);axs[0].legend(fontsize=8,loc='lower right')
    axs[1].set_ylabel('Relative distance');axs[1].legend(fontsize=8)
    axs[2].set_ylabel('Image position (px)');axs[2].set_xlabel('Frame index')
    axs[2].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle('CrickVision observed evidence (missing values are not interpolated)',fontsize=12)
    fig.savefig(out,dpi=145)
    plt.close(fig)
