"""Freeze a controlled, image-plane controlled benchmark before any inference."""
from common_local import *
import math
import random


def image_read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def image_save(p, im):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imencode(p.suffix, im)[0]
    cv2.imencode(p.suffix, im)[1].tofile(str(p))


def collect_assets():
    train = [Path(s) for s in (EXP/'data/hospital58_half_seed42/train.txt').read_text('utf-8-sig').splitlines()]
    candidates = {21: [], 55: []}
    backgrounds = []
    rng = random.Random(42)
    for p in sorted(train):
        label = p.parent.parent/'labels'/f'{p.stem}.txt'
        boxes = [[float(v) for v in s.split()] for s in label.read_text('utf-8').splitlines() if s.strip()]
        if not any(int(b[0]) in (21,55) for b in boxes):
            backgrounds.append(p)
        for index,b in enumerate(boxes):
            c,x,y,w,h = b
            c=int(c)
            if c not in candidates or w*h < .025 or min(w,h)<.1:
                continue
            # Prefer isolated examples without another object box covering the crop.
            overlap = 0
            for j,q in enumerate(boxes):
                if j == index:
                    continue
                inter=max(0,min(x+w/2,q[1]+q[3]/2)-max(x-w/2,q[1]-q[3]/2))*max(0,min(y+h/2,q[2]+q[4]/2)-max(y-h/2,q[2]-q[4]/2))
                overlap=max(overlap,inter/(w*h))
            candidates[c].append({'image':str(p),'label':str(label),'line_index0':index,
                                  'bbox_normalized':b[1:],'overlap_ratio':overlap,'quality_rank':w*h*(1-overlap)})
    assets=[]
    for c, options in candidates.items():
        options.sort(key=lambda r:(-r['quality_rank'],r['image'],r['line_index0']))
        if c==21 and (ROOT/'asset_visual_selection.json').exists():
            selected=read(ROOT/'asset_visual_selection.json')['bed_instances']
            options=[o for s in selected for o in options if o['image']==s['image'] and o['line_index0']==s['line']]
        assert len(options)>=2, (c,len(options))
        used=set()
        for o in options:
            if o['image'] in used:
                continue
            image=image_read(o['image'])
            h,w=image.shape[:2]
            x,y,bw,bh=o['bbox_normalized']
            x1=max(0,int((x-bw/2)*w));y1=max(0,int((y-bh/2)*h))
            x2=min(w,int(math.ceil((x+bw/2)*w)));y2=min(h,int(math.ceil((y+bh/2)*h)))
            crop=image[y1:y2,x1:x2].copy()
            if min(crop.shape[:2])<35:
                continue
            # Rectangular instance crops: no claim of pixel-perfect segmentation.
            dest=ROOT/'controlled/assets'/f'class{c}_{len(used)+1}.png'
            image_save(dest,crop)
            assets.append({**o,'model_class_id':c,'class_name':'hospital_bed' if c==21 else 'wheelchair',
                           'crop':str(dest),'crop_pixel_box':[x1,y1,x2,y2],
                           'source_sha256':sha(o['image']),'crop_sha256':sha(dest)})
            used.add(o['image'])
            if len(used)==2:
                break
    rng.shuffle(backgrounds)
    assert len(backgrounds)>=3
    selected=backgrounds[:3]
    for i,p in enumerate(selected):
        image_save(ROOT/f'controlled/background_{i+1}.png',cv2.resize(image_read(p),(640,480)))
    dump(ROOT/'controlled/source_assets.json',{'seed':42,'assets':assets,'backgrounds':[
        {'image':str(p),'sha256':sha(p),'output':str(ROOT/f'controlled/background_{i+1}.png')}
        for i,p in enumerate(selected)],'selection':'rank by GT area*(1-max overlap), unique images; backgrounds seed42 shuffle; train-only; no detector scoring',
        'crop_policy':'rectangular GT-instance crops, retains source context, not segmentation masks'})
    sheets=[]
    for a in assets:
        tile=cv2.resize(image_read(a['crop']),(300,210))
        cv2.putText(tile,a['class_name'],(5,23),0,.6,(0,0,255),2)
        sheets.append(tile)
    image_save(ROOT/'controlled/asset_contact_sheet.jpg',np.vstack([np.hstack(sheets[:2]),np.hstack(sheets[2:])]))
    return assets


def zone(x):
    return 'Zone A' if x<.4 else 'Transfer Zone' if x<.6 else 'Zone B'


def generate():
    target=ROOT/'controlled/pre_inference_freeze.json'
    assert not target.exists(), 'Frozen benchmark exists; do not regenerate after inference.'
    assets=collect_assets()
    specs=[('S01','translation'),('S02','scale_variation'),('S03','partial_occlusion'),
           ('S04','short_disappearance'),('S05','re_entry'),('S06','same_class_crossing')]
    fps=15; n=180; gt=[]; latent=[]; manifests=[]; snapshots=[]
    for si,(name,condition) in enumerate(specs):
        background=image_read(ROOT/f'controlled/background_{si%3+1}.png')
        selected=([assets[0],assets[1]] if condition=='same_class_crossing' else [assets[0],assets[2]])
        writer=cv2.VideoWriter(str(ROOT/f'controlled/{name}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(640,480))
        assert writer.isOpened()
        seqrows=[]
        for fid in range(1,n+1):
            t=(fid-1)/(n-1)
            image=background.copy()
            for j,asset in enumerate(selected):
                # Fixed linear scene-coordinate path. Both traverse all three regions.
                u=.19+.62*t if j==0 else .81-.62*t
                v=.58 if j==0 else .89
                if condition=='same_class_crossing':
                    v=.72+.035*(1 if j==0 else -1)
                scale=(.78+.42*math.sin(math.pi*t)) if condition=='scale_variation' else 1.
                crop=image_read(asset['crop'])
                cw=round((150 if asset['model_class_id']==21 else 100)*scale)
                ch=min(165,round(cw*crop.shape[0]/crop.shape[1]))
                cw=max(40,cw);ch=max(40,ch)
                x1=round(u*640-cw/2);y2=round(v*480);y1=y2-ch;x2=x1+cw
                assert 0<=x1<x2<=640 and 0<=y1<y2<=480
                visible=not (j==0 and ((condition=='short_disappearance' and 75<=fid<=84) or
                                       (condition=='re_entry' and 70<=fid<=104)))
                partial=j==0 and condition=='partial_occlusion' and 60<=fid<=105
                visibility=.6 if partial else 1. if visible else 0.
                row={'sequence':name,'condition':condition,'frame_id':fid,'gt_track_id':j+1,
                     'gt_class':asset['class_name'],'model_class_id':asset['model_class_id'],
                     'x':x1,'y':y1,'w':cw,'h':ch,'gt_bottom_center_x':(x1+x2)/2,
                     'gt_bottom_center_y':y2,'plane_x':(x1+x2)/1280,'plane_y':y2/480,
                     'gt_region':zone((x1+x2)/1280),'visible':int(visible),'visibility':visibility,
                     'timestamp_seconds':(fid-1)/fps}
                # Plane x is image_x/640; keep explicit correction separate from path specification.
                row['plane_x']=row['gt_bottom_center_x']/640
                row['gt_region']=zone(row['plane_x'])
                latent.append(row)
                if visible:
                    image[y1:y2,x1:x2]=cv2.resize(crop,(cw,ch))
                    if partial:
                        cv2.rectangle(image,(x1,y1),(x1+round(.4*cw),y2-1),(125,130,135),-1)
                    gt.append(row)
                    seqrows.append(row)
            image_save(ROOT/f'controlled/frames/{name}/{fid:06d}.jpg',image)
            writer.write(image)
            if fid in (1,60,90,120,180):
                overlay=image.copy()
                for x in (256,384):
                    cv2.line(overlay,(x,0),(x,479),(0,220,220),1)
                cv2.putText(overlay,f'{name} {condition} frame {fid}',(6,22),0,.5,(0,0,255),1)
                snapshots.append(cv2.resize(overlay,(320,240)))
        writer.release()
        manifests.append({'sequence':name,'condition':condition,'frames':n,'fps':fps,
                          'GT_detections':len(seqrows),'GT_tracks':2,'background':si%3+1,
                          'assets':[a['crop'] for a in selected]})
    export(ROOT/'controlled_tracking_gt.csv',gt)
    export(ROOT/'controlled/latent_presence_gt.csv',latent)
    export(ROOT/'controlled/sequence_manifest.csv',manifests)
    image_save(ROOT/'controlled/benchmark_contact_sheet.jpg',np.vstack([np.hstack(snapshots[i:i+5]) for i in range(0,len(snapshots),5)]))
    dump(ROOT/'controlled/geometry.json',{'coordinates':'controlled normalized plane, not metres or a calibrated hospital floor',
        'H_image_to_plane':[[1/640,0,0],[0,1/480,0],[0,0,1]],
        'regions':{'Zone A':[[0,0],[.4,0],[.4,1],[0,1]],
                   'Transfer Zone':[[.4,0],[.6,0],[.6,1],[.4,1]],
                   'Zone B':[[.6,0],[1,0],[1,1],[.6,1]]},
        'boundary':'x<0.4 A; 0.4<=x<0.6 Transfer; x>=0.6 B'})
    frozen={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'controlled/frames').rglob('*.jpg')}
    for p in [ROOT/'controlled_tracking_gt.csv',ROOT/'controlled/latent_presence_gt.csv',
              ROOT/'controlled/source_assets.json',ROOT/'controlled/geometry.json',Path(__file__).resolve(),
              ROOT/'controlled_tracking_protocol.md']:
        frozen[str(p.relative_to(ROOT))]=sha(p)
    dump(target,{'created_at':now(),'seed':42,'GT_frozen_before_inference':True,'files':frozen,
                 'model':'A4 architectural full model, not best overall detector',
                 'conf':.1,'iou':.7,'imgsz':640,'max_det':100,'half':False,
                 'tracker':read(OLD/'config.json')['tracker'],'fps':fps,
                 'baseline':'class-separated consecutive-frame IoU Hungarian >=0.5, no motion or memory',
                 'regeneration_after_prediction':'forbidden','source_split':'fixed 1546-image train only',
                 'scope':'controlled controlled mechanics validation, not independent real-video generalization'})
    print('Frozen 6 sequences, 1080 frames; GT records:',len(gt),flush=True)


if __name__=='__main__':
    torch,cv2,np=setup_ml()
    generate()
