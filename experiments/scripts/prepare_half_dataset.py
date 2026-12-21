"""Create a seeded multilabel-balanced 50% training list; preserve all source files."""
from pathlib import Path
import json,csv,hashlib,math
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'hospital58_clean'
OUT=ROOT/'data'/'hospital58_half_seed42'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    rng=np.random.default_rng(42)
    images=sorted((DATA/'train'/'images').iterdir())
    images=[p for p in images if p.is_file()]
    cfg=yaml.safe_load((DATA/'data.yaml').read_text('utf-8'))
    nc=len(cfg['names']);n=len(images);size=math.ceil(n*.5)
    assert n==3091 and size==1546
    counts=np.zeros((n,nc),dtype=np.int64)
    label_hashes={}
    for i,img in enumerate(images):
        label=DATA/'train'/'labels'/(img.stem+'.txt')
        assert label.exists()
        label_hashes[label.name]=sha(label)
        for line in label.read_text('utf-8').splitlines():
            c,x,y,w,h=map(float,line.split());assert 0<=int(c)<nc and w>0 and h>0
            counts[i,int(c)]+=1
    presence=counts>0
    remaining=np.ones(n,dtype=bool);assignment=np.full(n,-1,dtype=np.int8)
    capacity=np.array([size,n-size]);desired=np.outer(capacity/n,presence.sum(0).astype(float))
    # Two-fold iterative stratification: process rare labels first, then distribute by label deficit.
    while remaining.any():
        available=presence[remaining].sum(0)
        labels=np.flatnonzero(available>0)
        if not len(labels):
            pending=np.flatnonzero(remaining);rng.shuffle(pending)
            for i in pending:
                fold=int(np.argmax(capacity));assignment[i]=fold;capacity[fold]-=1;remaining[i]=False
            break
        rare=labels[available[labels]==available[labels].min()]
        label=int(rng.choice(rare))
        candidates=np.flatnonzero(remaining & presence[:,label]);rng.shuffle(candidates)
        for i in candidates:
            eligible=np.flatnonzero(capacity>0)
            best=eligible[desired[eligible,label]==desired[eligible,label].max()]
            best=best[capacity[best]==capacity[best].max()]
            fold=int(rng.choice(best));assignment[i]=fold;capacity[fold]-=1
            desired[fold]-=presence[i];remaining[i]=False
    selected=assignment==0
    # Keep at least one image for every class that occurs in the original training split.
    for label in np.flatnonzero((presence.sum(0)>0)&(presence[selected].sum(0)==0)):
        candidates=np.flatnonzero((~selected)&presence[:,label]);rng.shuffle(candidates)
        incoming=int(candidates[0]);support=presence[selected].sum(0)
        safe=[i for i in np.flatnonzero(selected) if np.all((support-presence[i]+presence[incoming])[presence.sum(0)>0]>0)]
        outgoing=int(rng.choice(safe));selected[outgoing]=False;selected[incoming]=True
    assert selected.sum()==1546 and np.all(presence[selected].sum(0)[presence.sum(0)>0]>0)
    OUT.mkdir(parents=True,exist_ok=True)
    subset=[images[i] for i in np.flatnonzero(selected)]
    train_list=OUT/'train.txt'
    content='\n'.join(str(p.resolve()).replace('\\','/') for p in subset)+'\n'
    if train_list.exists():assert train_list.read_text('utf-8')==content,'Existing subset changed'
    else:train_list.write_text(content,encoding='utf-8')
    cfg['path']=str(DATA);cfg['train']=str(train_list);cfg['val']='valid/images';cfg['test']='test/images'
    (OUT/'data.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False),encoding='utf-8')
    # A quick data-path regression gate uses selected images only; validation stays separate.
    smoke_images=[]
    for cid in [21,2,24,52,55]:
        for i in np.flatnonzero(selected & presence[:,cid])[:3]:
            if images[i] not in smoke_images:smoke_images.append(images[i])
    for i in sorted(np.flatnonzero(selected),key=lambda i:-counts[i].sum())[:2]:
        if images[i] not in smoke_images:smoke_images.append(images[i])
    for img in subset:
        if len(smoke_images)>=32:break
        if img not in smoke_images:smoke_images.append(img)
    (OUT/'smoke_train.txt').write_text('\n'.join(str(x) for x in smoke_images)+'\n',encoding='utf-8')
    smoke=dict(cfg);smoke['train']=str(OUT/'smoke_train.txt');smoke['val']=str(ROOT/'data'/'ablation_smoke'/'valid.txt');smoke.pop('test',None)
    (OUT/'smoke.yaml').write_text(yaml.safe_dump(smoke,allow_unicode=True,sort_keys=False),encoding='utf-8')
    with (OUT/'class_distribution.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['class_id','name','full_train_images','selected_train_images','full_train_boxes','selected_train_boxes'])
        for c,name in enumerate(cfg['names']):writer.writerow([c,name,int(presence[:,c].sum()),int(presence[selected,c].sum()),int(counts[:,c].sum()),int(counts[selected,c].sum())])
    for name,digest in label_hashes.items():assert sha(DATA/'train'/'labels'/name)==digest
    manifest={'seed':42,'algorithm':'two-fold iterative multilabel stratification with class-coverage repair',
        'full_train_images':n,'selected_train_images':size,'fraction':size/n,
        'full_train_boxes':int(counts.sum()),'selected_train_boxes':int(counts[selected].sum()),
        'observed_train_classes':int((presence.sum(0)>0).sum()),'selected_train_classes':int((presence[selected].sum(0)>0).sum()),
        'validation_images':882,'test_images':442,'validation_subset_changed':False,'test_subset_changed':False,
        'image_or_label_files_modified':False,'train_list_sha256':sha(train_list),'yaml_sha256':sha(OUT/'data.yaml'),
        'B0_training_data':'full 3091 images; reference only, not a matched-data architecture ablation',
        'A2_initialization':'restart from official COCO checkpoint; prior full-data 6 epochs archived',
        'A4_initialization':'independent official COCO checkpoint; complete model required'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
