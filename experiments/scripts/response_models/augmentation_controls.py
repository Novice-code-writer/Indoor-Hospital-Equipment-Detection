"""Image/box transformation audit. """
from experiments.scripts.shared.revision_paths import LEGACY
from pathlib import Path
import csv,json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageOps

PACKAGE=LEGACY
ROOT=PACKAGE/'records/augmentation_control'
MATERIALS=PACKAGE/'materials/augmentation_control'
POLICIES=['G','C','S'];SEEDS=[17,29,42,67,101];SIDE=640

def export(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def source_images():
    rng=np.random.default_rng(20261215);images=[];labels=[]
    colors=['#3d72a8','#d8992f','#429477','#9f6b9b','#c86655']
    for image_id in range(48):
        im=Image.new('RGB',(640,640),(236,239,242));draw=ImageDraw.Draw(im)
        draw.rectangle([15,15,625,625],outline='#c3cbd1',width=2)
        for j in range(8):
            w=float(rng.uniform(4,46) if j<6 else rng.uniform(70,180));h=float(w*rng.uniform(.6,1.7))
            x=float(rng.uniform(24,616-w));y=float(rng.uniform(24,616-h));cls=j%5
            box=[x,y,x+w,y+h];draw.rectangle(box,fill=colors[cls],outline='#233448')
            if w>15 and h>15:draw.line([x+2,y+h/2,x+w-2,y+h/2],fill='#e7eef4',width=2)
            labels.append(dict(source_id=image_id,gt_id=j,category=cls,split='train' if image_id<32 else 'validation' if image_id<40 else 'test',
                x1=x,y1=y,x2=x+w,y2=y+h,source_area_ratio=w*h/(640*640)))
        images.append(im)
        folder=MATERIALS/'images/source';folder.mkdir(parents=True,exist_ok=True);im.save(folder/f'input_{image_id:03d}.png')
    export(ROOT/'inputs/source_boxes.csv',labels)
    manifest=[]
    for i in range(48):
        p=MATERIALS/f'images/source/input_{i:03d}.png'
        manifest.append(dict(source_id=i,split='train' if i<32 else 'validation' if i<40 else 'test',
            path=p.relative_to(PACKAGE).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    export(ROOT/'inputs/source_manifest.csv',manifest)
    return images,labels

def intersection(full):
    clipped=np.clip(full,0,640);w=np.maximum(clipped[:,2]-clipped[:,0],0);h=np.maximum(clipped[:,3]-clipped[:,1],0)
    total=(full[:,2]-full[:,0])*(full[:,3]-full[:,1]);visibility=w*h/np.maximum(total,1e-12)
    return clipped,w,h,visibility

def main():
    ROOT.mkdir(parents=True,exist_ok=True);images,labels=source_images();labelmap={i:[r for r in labels if r['source_id']==i] for i in range(48)}
    config=dict(status='image_box_diagnostic',input_side=640,seeds=SEEDS,outputs_per_seed_policy=32,
        policies={'G':{'scale':[.5,1.5],'crop_probability':0},'C':{'scale':[.5,1.5],'crop_probability':.5,'crop_side':320},'S':{'scale':[.85,1.15],'crop_probability':0}},
        translation_fraction=.1,horizontal_flip_probability=.5,mosaic_layout='four fixed 320x320 tiles',
        visibility_threshold=.6,minimum_side_pixels=4,source_small_area_max=.01,
        training_sources=32,validation_sources=8,test_sources=8,detector_training_executed=False)
    (ROOT/'configuration.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    records=[];plans=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        for output_id in range(32):
            ids=rng.integers(0,32,4);u=float(rng.random());dx=float(rng.uniform(-.1,.1)*640);dy=float(rng.uniform(-.1,.1)*640)
            flip=bool(rng.random()<.5);crop_draw=float(rng.random());selection=float(rng.random())
            mosaic=Image.new('RGB',(640,640),'#f0f1f3');boxes=[];info=[]
            for slot,source_id in enumerate(ids):
                x=slot%2*320;y=slot//2*320;mosaic.paste(images[source_id].resize((320,320),Image.Resampling.BILINEAR),(x,y))
                for row in labelmap[int(source_id)]:
                    boxes.append(np.array([row['x1'],row['y1'],row['x2'],row['y2']])*.5+np.array([x,y,x,y]));info.append((slot,row))
            baseboxes=np.array(boxes)
            for policy in POLICIES:
                low,high=config['policies'][policy]['scale'];scale=low+(high-low)*u
                tx=320*(1-scale)+dx;ty=320*(1-scale)+dy
                im=mosaic.transform((640,640),Image.Transform.AFFINE,(1/scale,0,-tx/scale,0,1/scale,-ty/scale),resample=Image.Resampling.BILINEAR,fillcolor=(240,241,243))
                full=baseboxes*scale+np.array([tx,ty,tx,ty]);crop_x=crop_y=0.;zoom=1.;selected=-1
                crop_active=policy=='C' and crop_draw<.5
                if crop_active:
                    clipped,w,h,visible=intersection(full)
                    eligible=[j for j,(_,r) in enumerate(info) if r['source_area_ratio']<=.01 and w[j]>0 and h[j]>0]
                    if eligible:
                        selected=eligible[min(int(selection*len(eligible)),len(eligible)-1)]
                        center=(clipped[selected,:2]+clipped[selected,2:])/2
                        crop_x=int(np.clip(center[0]-160,0,320));crop_y=int(np.clip(center[1]-160,0,320));zoom=2.
                        im=im.crop((crop_x,crop_y,crop_x+320,crop_y+320)).resize((640,640),Image.Resampling.BILINEAR)
                        full=(full-np.array([crop_x,crop_y,crop_x,crop_y]))*2
                if flip:
                    im=ImageOps.mirror(im);left=640-full[:,2];right=640-full[:,0];full[:,0]=left;full[:,2]=right
                clipped,w,h,visibility=intersection(full);retained=(visibility>=.6)&(np.minimum(w,h)>=4)
                plans.append(dict(seed=seed,output_id=output_id,policy=policy,source_ids=';'.join(map(str,ids)),scale=scale,translation_x=dx,translation_y=dy,flip=int(flip),crop_active=int(zoom==2),crop_x=crop_x,crop_y=crop_y,zoom=zoom,selected_target=selected))
                for j,(slot,row) in enumerate(info):
                    records.append(dict(seed=seed,output_id=output_id,policy=policy,slot=slot,source_id=row['source_id'],gt_id=row['gt_id'],
                        source_small=int(row['source_area_ratio']<=.01),source_min_side=min(row['x2']-row['x1'],row['y2']-row['y1']),
                        full_x1=full[j,0],full_y1=full[j,1],full_x2=full[j,2],full_y2=full[j,3],
                        x1=clipped[j,0],y1=clipped[j,1],x2=clipped[j,2],y2=clipped[j,3],
                        width=w[j],height=h[j],visible_fraction=visibility[j],retained=int(retained[j]),selected=int(j==selected)))
                folder=MATERIALS/f'images/transformed/seed{seed}/{policy}';folder.mkdir(parents=True,exist_ok=True);im.save(folder/f'output_{output_id:03d}.png')
                if seed==42 and output_id<4:
                    display=im.copy();draw=ImageDraw.Draw(display)
                    for b,keep in zip(clipped,retained):
                        if b[2]>b[0] and b[3]>b[1]:draw.rectangle(b.tolist(),outline='#14824b' if keep else '#e98e23',width=2)
                    folder=MATERIALS/'images/annotated';folder.mkdir(parents=True,exist_ok=True);display.save(folder/f'{policy}_{output_id:03d}.png')
    export(ROOT/'transforms/parameters.csv',plans);export(ROOT/'transforms/box_records.csv',records)
    print('Outputs',len(plans),'GT records',len(records),flush=True)

if __name__=='__main__':main()
