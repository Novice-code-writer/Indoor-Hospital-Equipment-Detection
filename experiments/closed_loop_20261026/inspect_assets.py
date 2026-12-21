from common_local import *

torch,cv2,np=setup_ml()
candidates=[]
for path in (EXP/'data/hospital58_half_seed42/train.txt').read_text('utf-8-sig').splitlines():
    p=Path(path)
    for idx,line in enumerate((p.parent.parent/'labels'/f'{p.stem}.txt').read_text('utf-8').splitlines()):
        v=list(map(float,line.split()))
        if int(v[0])==21 and v[3]*v[4]>=.04:
            candidates.append({'image':str(p),'line':idx,'bbox':v[1:],'area':v[3]*v[4]})
candidates.sort(key=lambda a:(-a['area'],a['image']))
tiles=[]
for idx,a in enumerate(candidates[:60]):
    im=cv2.imdecode(np.fromfile(a['image'],np.uint8),1);h,w=im.shape[:2]
    x,y,bw,bh=a['bbox'];box=[max(0,int((x-bw/2)*w)),max(0,int((y-bh/2)*h)),min(w,int((x+bw/2)*w)),min(h,int((y+bh/2)*h))]
    a['index']=idx;a['pixel_bbox']=box
    x1,y1,x2,y2=box
    crop=cv2.resize(im[y1:y2,x1:x2],(160,120))
    cv2.putText(crop,str(idx),(4,18),0,.6,(0,0,255),2)
    tiles.append(crop)
dump(ROOT/'controlled/visual_candidates.json',candidates[:60])
cv2.imencode('.jpg',np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,60,6)]))[1].tofile(str(ROOT/'controlled/bed_candidates.jpg'))
