"""Source-image-held-out diagnostic cohort; candidate inputs use GT geometry."""
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
import json, math
import numpy as np
from PIL import Image, ImageEnhance, ImageDraw
from experiments.scripts.tracking import candidate_replay as q

REC=q.PACKAGE/'records/tracking_holdout'
MAT=q.PACKAGE/'materials/tracking_holdout'

def frame_iou(candidates,seqs):
    out=[];by=defaultdict(list)
    for r in candidates:by[r['sequence'],int(r['frame_id'])].append(r)
    for s in seqs:
        trackers={c:q.spatial.FrameIoU() for c in (21,55)}
        for f in range(1,181):
            active=q.nms(by[s['sequence'],f])
            for c,tr in trackers.items():
                raw=[[float(r['x']),float(r['y']),float(r['x'])+float(r['w']),float(r['y'])+float(r['h']),float(r['confidence']),c] for r in active if int(r['model_class_id'])==c]
                for x1,y1,x2,y2,tid,score,cls in tr.update(SimpleNamespace(data=np.asarray(raw).reshape(-1,6))):
                    u=(x1+x2)/1280
                    out.append(dict(sequence=s['sequence'],frame_id=f,track_id=c*1000000+tid,class_id=c,x=x1,y=y1,w=x2-x1,h=y2-y1,score=score,point_x=(x1+x2)/2,point_y=y2,plane_x=u,plane_y=y2/480,region=zone(u)))
    return out

def zone(u):return 'Zone A' if u<.4 else 'Transfer Zone' if u<.6 else 'Zone B'

def components(gt,pred,seqs):
    metrics=q.load_metrics();results={}
    for s in seqs:
        name=s['sequence'];frames={f:dict(frame_ignore=False,boxes=[]) for f in range(1,181)}
        for g in gt:
            if g['sequence']==name:frames[g['frame_id']]['boxes'].append(dict(class_id=g['model_class_id'],track_id=g['gt_track_id'],ignore=0,**{k:g[k] for k in ('x','y','w','h')}))
        for c in (21,55):
            data,_=q.prepare_sequence(frames,[r for r in pred if r['sequence']==name],c)
            if not data['num_gt_dets'] and not data['num_tracker_dets']:continue
            results[f'{name}_{c}']={k:m.eval_sequence(data) for k,m in metrics.items()}
            results[f'{name}_{c}']['Fragmentation_canonical']=q.fragmentation(data)
    h=q.combine(metrics,results)['HOTA']
    return dict(DetA=100*float(np.mean(h['DetA'])),AssA=100*float(np.mean(h['AssA'])))

def main():
    REC.mkdir(parents=True,exist_ok=True)
    protected=[q.SOURCE/'controlled_tracking_gt.csv',q.SOURCE/'controlled/e2e_detections.csv',q.SOURCE/'controlled_tracking_e2e_results.csv']
    oldhash={str(p):q.sha(p) for p in protected}
    test=json.loads((q.PROJECT/'data/test_ground_truth.json').read_text('utf-8'))
    train={Path(p).name for p in (q.PROJECT/'experiments/data/hospital58_half_seed42/train.txt').read_text('utf-8-sig').splitlines()}
    old=json.loads((q.SOURCE/'controlled/source_assets.json').read_text('utf-8'))
    oldnames={Path(a['image']).name for a in old['assets']+old['backgrounds']}
    manifest=[];assets=[];background=None
    for p in sorted((q.PROJECT/'data/case_images').glob('*.jpg')):
        r=next(a for a in test if a['image_name']==p.name)
        assert p.name not in train|oldnames
        image=Image.open(p).convert('RGB');assert image.size==(r['width'],r['height'])
        eligible=[(i,b) for i,b in enumerate(r['boxes']) if int(b[0]) in (21,55)]
        base=dict(source_image=p.name,source_path=str(p.relative_to(q.PROJECT)),split='test',source_sha256=q.sha(p),absent_from_train_list=True,absent_from_original_assets=True,physical_device_id='unavailable')
        if not eligible:
            background=image.resize((640,480));dest=MAT/'images/assets/background.png';dest.parent.mkdir(parents=True,exist_ok=True);background.save(dest)
            manifest.append(dict(**base,role='background',class_id='',label_index='',asset_path=str(dest.relative_to(q.PACKAGE))))
            continue
        idx,b=max(eligible,key=lambda a:a[1][3]*a[1][4]);c,x,y,w,h=b;W,H=image.size
        rect=(max(0,int((x-w/2)*W)),max(0,int((y-h/2)*H)),min(W,math.ceil((x+w/2)*W)),min(H,math.ceil((y+h/2)*H)))
        crop=image.crop(rect);dest=MAT/f'images/assets/crop_{len(assets)+1}.png';dest.parent.mkdir(parents=True,exist_ok=True);crop.save(dest)
        assets.append(dict(image=crop,cls=int(c),source=p.name,path=dest))
        manifest.append(dict(**base,role='equipment_crop',class_id=int(c),label_index=idx,asset_path=str(dest.relative_to(q.PACKAGE))))
    q.write(REC/'source_manifest.csv',manifest)
    old_source_hashes={a['source_sha256'] for a in old['assets']}|{a['sha256'] for a in old['backgrounds']}
    assert all(a['source_sha256'] not in old_source_hashes for a in manifest)
    assert len({a['source_sha256'] for a in manifest})==5
    beds=[a for a in assets if a['cls']==21];wheel=next(a for a in assets if a['cls']==55)
    assert len(beds)==3 and background is not None
    config=q.configuration();config.update(series='H',seed=20261217,source_images=5,equipment_crops=4,background_sources=1,
        candidate_input='visible GT boxes with fixed retention/confidence/jitter; no detector inference',
        block_retention={'21':.55,'55':.35},frame_retention=.94,jitter_fraction=.025,independence_unit='source image, with physical identity unknown',
        scope='held-out source-image tracking diagnostics; reused wheelchair/background; no unseen-detector or physical-identity generalization claim')
    q.dump(REC/'configuration.json',config)
    rng=np.random.default_rng(config['seed']);gt=[];latent=[];seqs=[];tiles=[];candidates=[];draws=[]
    specs=['translation','scale_variation','partial_occlusion','short_disappearance','re_entry','same_class_crossing']
    for si,condition in enumerate(specs):
        name=f'H{si+1:02d}';selected=[beds[si%3],beds[(si+1)%3] if si==5 else wheel]
        n0=len(gt);blocks={}
        for j in (0,1):
            for k in range(9):blocks[j,k]=rng.random(2)
        for f in range(1,181):
            t=(f-1)/179;im=ImageEnhance.Brightness(background).enhance([1.,.8,1.15,.9,1.1,1.][si])
            for j,a in enumerate(selected):
                u=.19+.62*t if j==0 else .81-.62*t;v=(.72+.035*(1 if j==0 else -1)) if si==5 else (.58 if j==0 else .89)
                scale=.78+.42*math.sin(math.pi*t) if si==1 else 1
                cw=max(40,round((150 if a['cls']==21 else 100)*scale));ch=max(40,min(165,round(cw*a['image'].height/a['image'].width)))
                x=round(u*640-cw/2);y=round(v*480)-ch
                visible=not(j==0 and ((si==3 and 75<=f<=84) or (si==4 and 70<=f<=104)))
                partial=j==0 and si==2 and 60<=f<=105
                g=dict(sequence=name,condition=condition,frame_id=f,gt_track_id=j+1,gt_class='hospital_bed' if a['cls']==21 else 'wheelchair',model_class_id=a['cls'],x=x,y=y,w=cw,h=ch,gt_bottom_center_x=x+cw/2,gt_bottom_center_y=y+ch,plane_x=(x+cw/2)/640,plane_y=(y+ch)/480,gt_region=zone((x+cw/2)/640),visible=int(visible),visibility=.6 if partial else int(visible),timestamp_seconds=(f-1)/15)
                latent.append(g)
                if visible:
                    gt.append(g);im.paste(a['image'].resize((cw,ch)),(x,y))
                    if partial:ImageDraw.Draw(im).rectangle((x,y,x+round(.4*cw),y+ch-1),fill=(125,130,135))
                    keep,conf=blocks[j,(f-1)//20];u0=rng.random();z=rng.normal(size=4)
                    draws.append(dict(sequence=name,frame_id=f,gt_track_id=j+1,block_draw=keep,confidence_draw=conf,frame_draw=u0,dx=z[0],dy=z[1],dw=z[2],dh=z[3]))
                    if keep<config['block_retention'][str(a['cls'])] and u0<.94:
                        xx=max(0,x+z[0]*cw*.025);yy=max(0,y+z[1]*ch*.025)
                        candidates.append(dict(sequence=name,frame_id=f,model_class_id=a['cls'],x=xx,y=yy,w=max(4,min(640-xx,cw*(1+z[2]*.025))),h=max(4,min(480-yy,ch*(1+z[3]*.025))),confidence=.45+.4*conf))
            dest=MAT/f'images/frames/{name}/{f:06d}.jpg';dest.parent.mkdir(parents=True,exist_ok=True);im.save(dest,quality=85)
            if f==90:
                ImageDraw.Draw(im).text((8,8),f'{name}: {condition}',fill='red');tiles.append(im.resize((320,240)))
        for f in range(41,61):candidates.append(dict(sequence=name,frame_id=f,model_class_id=55,x=18+si*4,y=18,w=44,h=36,confidence=.68))
        seqs.append(dict(sequence=name,condition=condition,frames=180,fps=15,GT_detections=len(gt)-n0,GT_tracks=2,equipment_sources=';'.join(a['source'] for a in selected),background_source=next(a['source_image'] for a in manifest if a['role']=='background')))
    q.write(REC/'visible_gt.csv',gt);q.write(REC/'latent_gt.csv',latent);q.write(REC/'sequence_manifest.csv',seqs);q.write(REC/'candidate_draws.csv',draws)
    candidates.sort(key=lambda r:(r['sequence'],r['frame_id'],r['model_class_id'],r['x']))
    oracle=[{k:g[k] for k in ('sequence','frame_id','model_class_id','x','y','w','h')}|{'confidence':.99} for g in gt]
    q.write(REC/'candidates/perturbed.csv',candidates);q.write(REC/'candidates/oracle.csv',oracle)
    frozen=[REC/n for n in ('configuration.json','source_manifest.csv','visible_gt.csv','latent_gt.csv','sequence_manifest.csv','candidate_draws.csv')]
    q.dump(REC/'pre_replay_freeze.json',{str(p.relative_to(q.PACKAGE)):q.sha(p) for p in frozen})
    summary=[];perseq=[]
    for layer,raw in [('oracle',oracle),('perturbed',candidates)]:
        for assoc in ('FrameIoU','ByteTrack'):
            pred=frame_iou(raw,seqs) if assoc=='FrameIoU' else q.run_tracker(config,raw,seqs)[0]
            q.write(REC/f'tracks/{layer}_{assoc}.csv',pred)
            overall,rows,_,detail=q.evaluate(layer+'_'+assoc,gt,latent,pred,seqs);overall.update(layer=layer,association=assoc,**components(gt,pred,seqs))
            summary.append(overall);perseq.extend(rows);q.dump(REC/f'evaluation/{layer}_{assoc}.json',detail)
    q.write(MAT/'tables/H1_cohort_sources.csv',manifest);q.write(MAT/'tables/H2_pooled_metrics.csv',summary);q.write(MAT/'tables/H3_sequence_metrics.csv',perseq);q.write(MAT/'tables/H4_sequence_design.csv',seqs)
    sheet=Image.new('RGB',(960,480),'white')
    for i,im in enumerate(tiles):sheet.paste(im,((i%3)*320,(i//3)*240))
    sheet.save(MAT/'images/contact_sheet.png')
    checks={'all_five_test_sources':len(manifest)==5,'three_bed_one_wheelchair':len(beds)==3 and len(assets)==4,'one_background':sum(a['role']=='background' for a in manifest)==1,'six_sequences':len(seqs)==6,'visible_GT':len(gt)==2115,'latent_GT':len(latent)==2160,'train_name_disjoint':all(a['source_image'] not in train for a in manifest),'old_source_name_disjoint':all(a['source_image'] not in oldnames for a in manifest),'original_inputs_unchanged':all(q.sha(p)==h for p,h in ((Path(p),h) for p,h in oldhash.items())),'frozen_inputs_unchanged':all(q.sha(q.PACKAGE/p)==h for p,h in json.loads((REC/'pre_replay_freeze.json').read_text('utf-8')).items())}
    for a in summary:
        name=a['model'];checks[name+'_denominators']=a['GT_boxes']==2115 and a['GT_tracks']==12 and a['GT_switches']==24 and a['dwell_cells']==36
        checks[name+'_MOTA']=bool(np.isclose(a['MOTA'],100*(1-(a['FP']+a['FN']+a['IDSW'])/2115)))
        checks[name+'_region_bounds']=0<=a['Region_Accuracy_all_GT']<=1
    q.dump(REC/'protected_source_hashes.json',oldhash);q.dump(REC/'verification.json',dict(passed=all(checks.values()),checks=checks));assert all(checks.values())
    print(json.dumps(summary,ensure_ascii=False),flush=True);print(len(checks),'checks passed',flush=True)

if __name__=='__main__':main()
