"""Fit the bundled front-pitch-view filter. Run from the project root."""
import csv
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crickvision.view_model import features

def main():
    root = Path('data/view')
    rows = list(csv.DictReader((root/'manifest.csv').open()))
    x = np.array([features(cv2.imread(str(root/r['image']))) for r in rows])
    y = np.array([int(r['fpv']) for r in rows])
    split = np.array([r['split'] for r in rows])
    train = split == 'train'
    def objective(theta):
        logits = x[train] @ theta[:-1] + theta[-1]
        loss = np.logaddexp(0, logits) - y[train] * logits
        residual = expit(logits) - y[train]
        return loss.sum() + 0.05 * sum(theta[:-1]**2), np.r_[x[train].T @ residual + 0.1 * theta[:-1], residual.sum()]
    fit = minimize(objective, np.zeros(x.shape[1]+1), method='L-BFGS-B', jac=True)
    if not fit.success:
        raise RuntimeError(fit.message)
    w, bias = fit.x[:-1], fit.x[-1]
    out = Path('models'); out.mkdir(exist_ok=True)
    (out/'view.json').write_text(json.dumps(dict(weights=w.tolist(), bias=bias, threshold=0.5)))
    predicted = expit(x@w+bias) >= 0.5
    report = {s:dict(images=int(sum(split==s)),correct=int(sum((split==s)&(predicted==y)))) for s in ('train','val','test')}
    Path('outputs/view_evaluation.json').write_text(json.dumps(report,indent=2))
    print(report)

if __name__ == '__main__':
    main()
