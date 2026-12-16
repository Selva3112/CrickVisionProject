"""Safely import YOLO image/label datasets; deduplicate and group-split.

Does not assume all datasets share the same class-id ordering. Explicit YAML
class names are required unless --assume-single-class-ball is provided.
"""
import argparse,csv,hashlib,json,random,re,shutil,tempfile,zipfile
from collections import Counter
from pathlib import Path
import yaml

CLASSES=['ball','batter','pitch','stumps']
ALIASES={'cricket ball':'ball','cricket_ball':'ball','sports ball':'ball',
         'leather_ball':'ball','cricketball':'ball','ball':'ball','batsman':'batter','batsmen':'batter',
         'batter':'batter','pitch':'pitch','stump':'stumps','stumps':'stumps','wicket':'stumps'}
EXTS={'.jpg','.jpeg','.png','.bmp','.webp'}


def safe_unzip(archive,target):
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            path=Path(info.filename)
            if path.is_absolute() or '..' in path.parts or info.file_size>3_000_000_000:
                raise ValueError(f'Unsafe ZIP member: {info.filename}')
            dest=(target/path).resolve()
            if not dest.is_relative_to(target.resolve()):
                raise ValueError(f'Unsafe ZIP destination: {info.filename}')
            # Reject POSIX symlinks inside ZIP archives.
            if ((info.external_attr >>16) & 0o170000)==0o120000:
                raise ValueError(f'ZIP symlink unsupported: {info.filename}')
        z.extractall(target)


def names_from_yaml(root):
    yaml_paths=sorted(root.rglob('data.yaml'))+sorted(root.rglob('dataset.yaml'))
    for yp in yaml_paths:
        try:
            data=yaml.safe_load(yp.read_text(encoding='utf-8'))
        except (yaml.YAMLError,UnicodeDecodeError):
            continue
        if isinstance(data,dict) and 'names' in data:
            raw=data['names']
            names={int(k):str(v) for k,v in raw.items()} if isinstance(raw,dict) else dict(enumerate(raw))
            return names,yp
    return None,None


def find_label(img):
    # Most exported YOLO archives use <root>/images/<split>/x.jpg
    parts=list(img.parts)
    for i in range(len(parts)-2,-1,-1):
        if parts[i].lower()=='images':
            candidate=Path(*parts[:i],'labels',*parts[i+1:]).with_suffix('.txt')
            if candidate.exists():return candidate
    # Alternate format: adjacent directory labels next to images.
    for candidate in [img.with_suffix('.txt'), img.parent.parent/'labels'/(img.stem+'.txt')]:
        if candidate.exists():return candidate
    return None


def group_key(img,root):
    # Consecutive "clip42_frame00012" are grouped together. Do not randomly
    # split neighboring frames from one broadcast clip.
    stem=img.stem.lower()
    group=re.sub(r'(?:[_-]?frame[_-]?\d+|[_-]f\d+)$','',stem,flags=re.I)
    if group==stem:
        group=re.sub(r'[_-]\d{4,}$','',stem)
    if not group or group in {'frame','image','img'}:group='frames_in_'+str(img.parent.relative_to(root))
    return f'{group}::{img.parent.relative_to(root)}'


def validate_label(path,class_map):
    cleaned=[]
    for ln,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip():continue
        parts=line.split()
        if len(parts)!=5:raise ValueError(f'{path}:{ln}: expected YOLO cls x y w h, got {len(parts)} values')
        cls=int(float(parts[0]))
        if cls not in class_map:raise ValueError(f'{path}:{ln}: unmapped class {cls} (check data.yaml names)')
        x,y,w,h=map(float,parts[1:])
        if not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1 and
                x-w/2>=-0.001 and x+w/2<=1.001 and y-h/2>=-0.001 and y+h/2<=1.001):
            raise ValueError(f'{path}:{ln}: invalid normalized YOLO box')
        cleaned.append(f'{class_map[cls]} {x:.8f} {y:.8f} {w:.8f} {h:.8f}')
    return '\n'.join(cleaned)+ ('\n' if cleaned else '')


def main():
    p=argparse.ArgumentParser(description='Prepare leakage-aware four-class YOLO dataset from original archives')
    p.add_argument('--sources',nargs='*',help='Archives or extracted YOLO dataset folders (default data/raw_archives/*.zip)')
    p.add_argument('--out',default='data/imported')
    p.add_argument('--assume-single-class-ball',action='store_true',
            help='Only if every input image has labels using class 0 = ball and no data.yaml')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--val-ratio',type=float,default=.15)
    p.add_argument('--test-ratio',type=float,default=.15)
    args=p.parse_args()
    if args.val_ratio<=0 or args.test_ratio<=0 or args.val_ratio+args.test_ratio>=.75:
        p.error('Choose valid positive split ratios with enough training groups')
    sources=[Path(s) for s in args.sources] if args.sources else sorted(Path('data/raw_archives').glob('*.zip'))
    if not sources:p.error('No dataset archives found. Put YOLO archives in data/raw_archives, or pass --sources.')
    output=Path(args.out).resolve();output.mkdir(parents=True,exist_ok=True)
    records=[];rejects=[];seen_hashes={};source_details=[]
    with tempfile.TemporaryDirectory(prefix='cv_yo_import_') as temp:
        for i,src in enumerate(sources):
            if not src.exists():p.error(f'Source not found: {src}')
            if src.is_file():
                if src.suffix.lower()!='.zip':p.error(f'Expected ZIP or directory: {src}')
                root=Path(temp)/f'archive_{i}'
                root.mkdir()
                safe_unzip(src,root)
            else:root=src.resolve()
            names,yaml_path=names_from_yaml(root)
            if names is None:
                if args.assume_single_class_ball:names={0:'ball'}
                else:
                    raise ValueError(f'{src}: No data.yaml with class names. Supply a YAML or use '
                      '--assume-single-class-ball ONLY for true class-0 ball-only labels.')
            class_map={}
            for k,name in names.items():
                normalized=ALIASES.get(str(name).lower().strip().replace('-', '_'),str(name).lower().strip())
                if normalized not in CLASSES:
                    raise ValueError(f'Unknown class {name!r} in {src}; manually map/remove it instead of silently treating as ball')
                class_map[k]=CLASSES.index(normalized)
            images=sorted(x for x in root.rglob('*') if x.is_file() and x.suffix.lower() in EXTS and 'labels' not in x.parts)
            source_details.append({'source':str(src),'names':names,'images_discovered':len(images),'data_yaml':str(yaml_path) if yaml_path else None})
            for img in images:
                label=find_label(img)
                if label is None:
                    rejects.append({'image':str(img),'reason':'missing_label_file_not_verified_negative'})
                    continue
                try:
                    normalized=validate_label(label,class_map)
                except (ValueError,UnicodeError) as exc:
                    rejects.append({'image':str(img),'reason':str(exc)})
                    continue
                sha=hashlib.sha256(img.read_bytes()).hexdigest()
                if sha in seen_hashes:
                    if seen_hashes[sha]['label']!=normalized:
                        rejects.append({'image':str(img),'reason':'duplicate_image_conflicting_labels'})
                    else:
                        rejects.append({'image':str(img),'reason':'exact_duplicate_skipped'})
                    continue
                rec={'image':img,'label':normalized,'hash':sha,'source':str(src),
                     'group':f'{i}:{group_key(img,root)}','negative':int(normalized=='')}
                seen_hashes[sha]=rec
                records.append(rec)
        groups={}
        for r in records:groups.setdefault(r['group'],[]).append(r)
        if len(groups)<3:raise ValueError(f'Only {len(groups)} distinct image/clip groups were found. '
            'At least 3 groups are needed for nonleaking train/val/test splits; supply more clips.')
        rng=random.Random(args.seed)
        groupnames=sorted(groups);rng.shuffle(groupnames)
        ratios={'train':1-args.val_ratio-args.test_ratio,'val':args.val_ratio,'test':args.test_ratio}
        counts=Counter()
        splits={}
        for group in sorted(groupnames,key=lambda g:-len(groups[g])):
            subset=max(ratios,key=lambda s:len(records)*ratios[s]-counts[s])
            splits[group]=subset
            counts[subset]+=len(groups[group])
        if len(set(splits.values()))<3:
            raise ValueError('Cannot create three populated partitions from these groups.')
        # Prevent stale files from a previous build being silently included.
        for subset in ('train','val','test'):
            for subfolder in ('images','labels'):
                folder=output/subfolder/subset
                if folder.exists():shutil.rmtree(folder)
                folder.mkdir(parents=True)
        counts=Counter();class_counts=Counter();manifest=[]
        for idx,r in enumerate(records):
            subset=splits[r['group']]
            suffix=r['image'].suffix.lower()
            name=f'{idx:07d}_{r["hash"][:10]}'
            dest_img=output/'images'/subset/f'{name}{suffix}'
            dest_lab=output/'labels'/subset/f'{name}.txt'
            shutil.copy2(r['image'],dest_img)
            dest_lab.write_text(r['label'],encoding='utf-8')
            counts[subset]+=1
            for line in r['label'].splitlines():class_counts[(subset,CLASSES[int(line.split()[0])])]+=1
            manifest.append({'split':subset,'group':r['group'],'image':dest_img.relative_to(output).as_posix(),
                             'original_path':r['image'].name,'source':r['source'],
                             'sha256':r['hash'],'negative_sample':r['negative']})
        config={'train':'images/train','val':'images/val','test':'images/test',
                'nc':4,'names':{i:v for i,v in enumerate(CLASSES)}}
        (output/'data.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
        with (output/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(manifest[0]));writer.writeheader();writer.writerows(manifest)
        report={'sources':source_details,'images_included':len(records),'split_image_counts':dict(counts),
                'split_group_counts':dict(Counter(splits.values())),'class_annotation_counts':
                {f'{k[0]}:{k[1]}':v for k,v in class_counts.items()},
                'excluded_image_count':len(rejects),'exclusion_examples':rejects[:200],
                'duplicate_policy':'SHA256 exact duplicate removal',
                'leakage_note':'Group split by source and filename clip prefix; cross-camera near-duplicates need manual match/video grouping audit',
                'label_policy':'Missing labels skipped; true empty annotations preserved as negatives',
                'warning':'Image split proportions may differ from group proportions; no model has been trained by this script.'}
        (output/'preparation_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))

if __name__=='__main__':main()
