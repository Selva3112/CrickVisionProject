"""Plot the three published frame-classification rows without re-estimating them."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    out=Path('outputs/paper_reference');out.mkdir(parents=True,exist_ok=True)
    labels=['Accuracy','Precision','Recall','F1','ROC-AUC']
    rows=[('YOLOv8 baseline',[78.35,63.89,78.69,70.52,91.26]),
          ('YOLO + ResNet-50',[83.82,74.98,80.84,77.80,91.78]),
          ('Domain-based',[89.90,92.50,87.30,89.82,95.60])]
    with (out/'table_ii.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['Configuration',*labels])
        for name,values in rows:writer.writerow([name,*values])
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    x=np.arange(5)
    for i,(name,values) in enumerate(rows):
        ax.bar(x+(i-1)*.25,values,.24,label=name,color=['#487992','#a0b2a4','#bf7443'][i])
    ax.set(xticks=x,xticklabels=labels,ylim=(0,108),ylabel='Reported value (%)',
           title='CrickTrack frame classification • source-reported Table II')
    ax.legend(loc='lower center',ncol=3);fig.savefig(out/'figure_6.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':main()
