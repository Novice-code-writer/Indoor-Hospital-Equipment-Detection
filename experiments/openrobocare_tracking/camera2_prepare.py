"""Pre-register visually chosen camera-2 windows and polygons before inference."""
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'experiment_20261020_A4'))
from common import *
import cv2
import numpy as np

OUT=BASE/'camera2_supplement_20261020'
windows={'10-1-9_2_rgb':(15,45),'11-1-9_2_rgb':(150,180),'13-1-9_2_rgb':(240,270),
         '10-1-15_2_rgb':(350,380),'11-1-15_2_rgb':(350,380),'13-1-15_2_rgb':(455,485)}
selected=[]
for video in read_csv(OUT/'camera2_inventory.csv'):
    cid=video['video_id']; start,end=windows[cid];fps=float(video['fps'])
    first=int(round(start*fps)); count=int(round((end-start)*fps))
    folder=OUT/'inputs'/cid; folder.mkdir(parents=True,exist_ok=False)
    cap=cv2.VideoCapture(video['path']);cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    panel=[]; hashes=[]
    writer=cv2.VideoWriter(str(folder/'selected_clip.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(640,480))
    assert writer.isOpened()
    for i in range(count):
        ok,im=cap.read();assert ok
        path=folder/f'{i+1:06d}.png'
        cv2.imencode('.png',im)[1].tofile(str(path));writer.write(im)
        hashes.append(dict(frame_id=i+1,source_frame_id=first+i+1,sha256=sha(path)))
        if i%max(1,int(round(fps*2)))==0:
            p=cv2.resize(im,(320,240));cv2.putText(p,f'{start+i/fps:.1f}s',(8,24),0,.65,(0,255,255),2);panel.append(p)
    writer.release();cap.release()
    while len(panel)%3: panel.append(np.zeros((240,320,3),np.uint8))
    cv2.imencode('.jpg',np.vstack([np.hstack(panel[i:i+3]) for i in range(0,len(panel),3)]))[1].tofile(str(OUT/(cid+'_selected_review.jpg')))
    write_csv(folder/'frame_manifest.csv',list(hashes[0]),hashes)
    selected.append(dict(clip_id=cid,source_video=video['path'],fps=fps,start_seconds=start,end_seconds=end,
        start_frame0=first,frames=count,input_directory=str(folder),smoke_start_frame=1,smoke_frames=200,
        selection_basis='visual wheelchair visibility, before prediction; device translation not confirmed',
        full_gate='wheelchair detection count >0 AND both classes have >=15-frame continuous predicted track',
        source_sha256=sha(video['path'])))
polygons={s['clip_id']:{'Bed Zone':[[0,345],[640,345],[640,480],[0,480]],
             'Wheelchair Zone':[[0,0],[220,0],[220,345],[0,345]],
             'Transfer Zone':[[220,0],[640,0],[640,345],[220,345]]} for s in selected}
write_csv(OUT/'selected_camera2_clips.csv',list(selected[0]),selected)
dump(OUT/'preregistered_regions.json',{'created_at':now(),'definition_source':'assistant visual source-frame review; not user-confirmed GT',
    'regions':polygons,'coordinates':'640x480 image pixels, fixed before model inference',
    'boundary_priority':['Bed Zone','Wheelchair Zone','Transfer Zone'],'real_device_region_change_confirmed':False})
prior=BASE/'functional_tracking_20261020'
dump(OUT/'protected_previous_results.json',{str(p):sha(p) for p in prior.rglob('*') if p.is_file()})
dump(OUT/'pre_inference_freeze.json',{'created_at':now(),'selection_sha256':sha(OUT/'selected_camera2_clips.csv'),
    'regions_sha256':sha(OUT/'preregistered_regions.json'),'prediction_seen_at_selection':False,
    'stop_rule':'one 200-frame smoke per video; zero wheelchair detections => no full run, no retry on different window',
    'benchmark_clip':'13-1-9_2_rgb','benchmark_frames':'1..200','benchmark_precision':'FP32 on CPU and GPU',
    'full_gate':'both classes >=15-frame continuous track AND wheelchair detection>0; lifecycle resets per clip'})
print('Prepared and froze six windows. Inspect selected-review sheets before running detector.',flush=True)
