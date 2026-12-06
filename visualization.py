# BIO427 — AutoPrognosis: visualizing synthetic UC relapse experiments
# Run after experiment_3.py. No model retraining is required.
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# (1) Load the final comparison table
root = Path(__file__).resolve().parent
names = ['FC-only Logistic Regression', 'Multivariable Logistic Regression',
         'AutoPrognosis - Complete Data', 'AutoPrognosis - Missing Data',
         'AutoPrognosis - Randomized Labels']
for path in [root / 'model_comparison.csv', root / 'model_comparison(1).csv']:
    if path.exists():
        data = pd.read_csv(path)
        if set(names).issubset(data['Model']):
            break
else:
    raise ValueError('Please provide the final model_comparison.csv with all five models.')
df = data.set_index('Model').loc[names]
out = root / 'figures'
out.mkdir(exist_ok=True)
labels = ['FC-only LR', 'Multivariable LR', 'AutoPrognosis: complete',
          'AutoPrognosis: missing', 'AutoPrognosis: shuffled']
colors = ['#EAB5C9', '#CF8FB0', '#BCA5DE', '#9067B5', '#655079']
ink = '#35283F'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':12,
                     'text.color':ink, 'axes.labelcolor':ink,
                     'xtick.color':ink, 'ytick.color':ink,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'figure.facecolor':'white', 'axes.facecolor':'white'})

def finish(fig, ax, title, filename, note):
    ax.set_title(title, loc='left', fontsize=19, fontweight='bold', pad=18)
    fig.text(.02,.025,note,fontsize=10,color='#655A70')
    fig.tight_layout(rect=(0,.07,1,1))
    fig.savefig(out / filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

# (2) ROC-AUC: discrimination on the held-out test set
fig, ax = plt.subplots(figsize=(10,5.3))
y = np.arange(len(labels))
ax.barh(y, df.ROC_AUC, color=colors, height=.62)
ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlim(0,1.04)
ax.axvline(.5, color=ink, linestyle='--', linewidth=1.4, label='Chance (0.50)')
for i,v in enumerate(df.ROC_AUC): ax.text(v+.015,i,f'{v:.3f}',va='center',fontweight='bold')
ax.set_xlabel('ROC-AUC'); ax.legend(loc='lower right',frameon=False)
finish(fig,ax,'Relapse prediction performance','01_roc_auc.png','Synthetic data | 100 held-out patients | One run per condition')

# (3) Threshold-dependent performance metrics
fig, ax = plt.subplots(figsize=(11,6))
for j,(metric,c) in enumerate(zip(['Accuracy','Sensitivity','Specificity'],['#EAB5C9','#B49AD8','#79529E'])):
    bars=ax.bar(y+(j-1)*.25,df[metric],width=.23,color=c,label=metric)
    ax.bar_label(bars,labels=[f'{v:.0%}' for v in df[metric]],fontsize=9,padding=3)
ax.set_xticks(y,['FC-only\nLR','Multivariable\nLR','AI\ncomplete','AI\nmissing','AI\nshuffled'])
ax.set_ylim(0,1.16); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_ylabel('Performance')
ax.legend(ncol=3,loc='upper center',frameon=False)
finish(fig,ax,'Accuracy, sensitivity and specificity','02_metrics.png','Synthetic data | Classification threshold = 0.5')

# (4) Ensemble weights transcribed from the three actual training logs.
# These are not stored in model_comparison.csv. Update if models are retrained.
fig, ax = plt.subplots(figsize=(10,4.5))
weights=np.array([[100,0,0],[75,12.5,12.5],[0,0,100]])
left=np.zeros(3)
for j,(name,c) in enumerate(zip(['Logistic regression','Random forest','XGBoost'],['#DFA5C2','#B49AD8','#79529E'])):
    ax.barh(range(3),weights[:,j],left=left,color=c,height=.58,label=name)
    for i,v in enumerate(weights[:,j]):
        if v: ax.text(left[i]+v/2,i,f'{v:g}%',ha='center',va='center',fontweight='bold',color='white' if j==2 else ink)
    left+=weights[:,j]
ax.set_yticks(range(3),['Complete data','Missing data','Shuffled labels']); ax.invert_yaxis()
ax.set_xlim(0,100); ax.xaxis.set_major_formatter(PercentFormatter(100)); ax.set_xlabel('Ensemble weight')
ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.23),frameon=False)
finish(fig,ax,'Automated model selection','03_ensemble_weights.png','Weights from recorded AutoPrognosis runs, rounded for display.')

# (5) True positives and false negatives among actual relapse cases
fig, ax = plt.subplots(figsize=(10,5.3))
ax.barh(y,df.TP,color='#9067B5',height=.62,label='Detected relapse (TP)')
ax.barh(y,df.FN,left=df.TP,color='#EAB5C9',height=.62,label='Missed relapse (FN)')
for i,(tp,fn) in enumerate(zip(df.TP,df.FN)):
    ax.text(tp/2,i,str(tp),ha='center',va='center',color='white',fontweight='bold')
    ax.text(tp+fn/2,i,str(fn),ha='center',va='center',fontweight='bold')
ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlim(0,44); ax.set_xlabel('Number of actual relapse cases')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.16),ncol=2,frameon=False)
finish(fig,ax,'Detected versus missed relapses','04_relapse_detection.png','Synthetic data | 41 actual relapse cases in the test set | Threshold = 0.5')
print(f'Four figures saved to: {out}')
