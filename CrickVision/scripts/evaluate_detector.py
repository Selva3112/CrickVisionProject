"""Only this script reports actual test-set detection AP after GT labels exist."""
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',required=True)
    p.add_argument('--data',default='data/context/data.yaml')
    p.add_argument('--split',default='test',choices=['val','test'])
    p.add_argument('--device',default='cpu')
    p.add_argument('--output',default='outputs/detector_evaluation.json')
    a=p.parse_args()
    if not Path(a.weights).is_file():p.error('Trained weights file missing')
    if not Path(a.data).is_file():p.error('data.yaml missing')
    from ultralytics import YOLO
    m=YOLO(a.weights)
    metrics=m.val(data=str(a.data),split=a.split,device=a.device,batch=2,workers=0,plots=True,project='outputs/detector_plots',name=Path(a.weights).stem)
    names=m.names
    report={'evaluated_checkpoint':str(a.weights),
            'dataset_yaml':str(a.data),'split':a.split,
            'mAP50_all_classes':float(metrics.box.map50),
            'mAP50_95_all_classes':float(metrics.box.map),
            'mean_precision_all_classes':float(metrics.box.mp),
            'mean_recall_all_classes':float(metrics.box.mr),
            'class_results':{},
            'warning':'Detection AP is not identity tracking accuracy or bounce-event accuracy.'}
    for i,idx in enumerate(metrics.box.ap_class_index):
        idx=int(idx)
        nm=names[idx] if isinstance(names,dict) else names[idx]
        pcls,rcls,ap50,ap=metrics.box.class_result(i)
        report['class_results'][str(nm)]={'class_id':idx,'precision':float(pcls),
                   'recall':float(rcls),'AP50':float(ap50),'AP50_95':float(ap)}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
