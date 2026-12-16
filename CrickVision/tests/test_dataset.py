from pathlib import Path
import subprocess,sys,yaml,csv,json
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def test_prepare_group_split_and_negatives(tmp_path):
    src=tmp_path/'input'
    for folder in ('images/train','labels/train'):(src/folder).mkdir(parents=True)
    (src/'data.yaml').write_text('names: [cricket_ball]\nnc: 1\n',encoding='utf-8')
    for name in ('clipA_frame001','clipA_frame002','clipB_frame001',
                 'clipC_frame001','clipD_frame001','clipE_frame001'):
        image=np.full((40,60,3),ord(name[4])*2,np.uint8)
        cv2.putText(image,name[-2:],(1,18),cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,255),1)
        assert cv2.imwrite(str(src/'images/train'/f'{name}.png'),image)
        txt='' if name.startswith('clipE') else '0 0.5 0.5 0.25 0.25\n'
        (src/'labels/train'/f'{name}.txt').write_text(txt,encoding='utf-8')
    out=tmp_path/'output'
    result=subprocess.run([sys.executable,str(ROOT/'scripts/prepare_dataset.py'),
        '--sources',str(src),'--out',str(out)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    conf=yaml.safe_load((out/'data.yaml').read_text())
    assert conf['names'][0]=='ball'
    rows=list(csv.DictReader((out/'manifest.csv').open()))
    assert len(rows)>=5  # duplicates may be skipped if byte-identical
    assert len(set(r['sha256'] for r in rows))==len(rows)
    groups={}
    for r in rows:
        assert r['group'] not in groups or groups[r['group']]==r['split']
        groups[r['group']]=r['split']
    assert set(groups.values())=={'train','val','test'}
    assert any(r['negative_sample']=='1' for r in rows)
    report=json.loads((out/'preparation_report.json').read_text())
    assert report['images_included']==len(rows)
