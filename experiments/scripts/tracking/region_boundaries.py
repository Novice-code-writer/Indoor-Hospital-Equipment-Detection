"""Reassign archived returned observations under fixed polygon perturbations."""
from pathlib import Path
from collections import defaultdict,Counter
import json,math
from experiments.scripts.tracking import candidate_replay as q

REC=q.PACKAGE/'records/region_boundary'
MAT=q.PACKAGE/'materials/region_boundary'
ROOT=q.PROJECT/'experiments/openrobocare_tracking'

def label(x,y,polygons):
    for name,points in polygons.items():
        xs=[p[0] for p in points];ys=[p[1] for p in points]
        if min(xs)<=x<=max(xs) and min(ys)<=y<=max(ys):return name
    return 'Outside'

def distance(x,y,polygons,W,H,include_perimeter=False):
    best=float('inf')
    for points in polygons.values():
        for a,b in zip(points,points[1:]+points[:1]):
            if not include_perimeter and a[0]==b[0] and a[0] in (0,W):continue
            if not include_perimeter and a[1]==b[1] and a[1] in (0,H):continue
            dx=b[0]-a[0];dy=b[1]-a[1];t=max(0,min(1,((x-a[0])*dx+(y-a[1])*dy)/(dx*dx+dy*dy)))
            best=min(best,math.hypot(x-a[0]-t*dx,y-a[1]-t*dy))
    return best

def main():
    sources=[];clips=[];gp=ROOT/'functional_tracking_20261020';cam=ROOT/'camera2_supplement_20261020'
    gpoly=json.loads((gp/'region_polygons.json').read_text('utf-8'))['clips'];cpoly=json.loads((cam/'preregistered_regions.json').read_text('utf-8'))['regions']
    sources.extend([gp/'region_polygons.json',cam/'preregistered_regions.json',gp/'openrobocare_region_tracks.csv',gp/'selected_tracking_clips.csv',cam/'selected_camera2_clips.csv',q.PROJECT/'data/paper_tables/table_12.csv'])
    grow=q.read(gp/'openrobocare_region_tracks.csv')
    for s in q.read(gp/'selected_tracking_clips.csv'):
        cid=s['ClipID'];clips.append(dict(clip_id=cid,short='GP-'+cid[:3],width=1920,height=1080,fps=float(s['FPS']),polygons=gpoly[cid],rows=[a for a in grow if a['clip_id']==cid]))
    for s in q.read(cam/'selected_camera2_clips.csv'):
        cid=s['clip_id'];p=cam/f'smoke/{cid}/region_tracks.csv'
        if cid=='13-1-9_2_rgb':p=cam/'benchmark_gpu/region_tracks.csv'
        sources.append(p)
        clips.append(dict(clip_id=cid,short='C2-'+cid.replace('_2_rgb',''),width=640,height=480,fps=float(s['fps']),polygons=cpoly[cid],rows=q.read(p)))
    hashes={str(p.relative_to(q.PROJECT)):q.sha(p) for p in sources};q.dump(REC/'source_hashes.json',hashes)
    q.dump(REC/'configuration.json',dict(axes=['x','y'],offset_pixels=[-10,-5,0,5,10],unique_conditions=17,near_original_boundary_pixels=10,
        perturbation='internal-only shifts keep image perimeter fixed; all-edge shifts translate all polygons along one image axis, preserving priority and original gaps; no clipping or tracker changes',
        events='same predicted identity; partition successive-valid label changes into consecutive-frame and gap-spanning changes',
        near_event='either endpoint lies within 10 pixels of any original internal polygon segment',
        time='returned observation count/source FPS, summed over predicted identities; includes Outside; per-region reallocations preserve total',
        evidence='existing returned predictions and polygons; no new image inference, motion GT or true-event accuracy'))
    conditions=[('baseline','none',0)]+[(family,axis,delta) for family in ('internal','all_edges') for axis in ('x','y') for delta in (-10,-5,5,10)]
    rows=[];events=[];allocations=[];audit=[];checks={};original=q.read(q.PROJECT/'data/paper_tables/table_12.csv')
    for c in clips:
        normalized=[]
        for a in c['rows']:
            x=float(a['point_x']);y=float(a['point_y']);base=label(x,y,c['polygons'])
            assert base==a['region'],(c['clip_id'],a['frame_id'],base,a['region'])
            normalized.append(dict(frame_id=int(a['frame_id']),class_id=int(a['class_id']),track_id=int(a['track_id']),point_x=x,point_y=y,original_region=base,boundary_distance=distance(x,y,c['polygons'],c['width'],c['height'],True),internal_boundary_distance=distance(x,y,c['polygons'],c['width'],c['height'])))
        for family,axis,delta in conditions:
            polygons=json.loads(json.dumps(c['polygons']));dim=0 if axis=='x' else 1;limit=c['width'] if axis=='x' else c['height']
            if delta:
                for points in polygons.values():
                    for p in points:
                        if family=='all_edges' or p[dim] not in (0,limit):p[dim]+=delta
            by=defaultdict(list);counts=Counter();changed=0
            for a in normalized:
                z=label(a['point_x'],a['point_y'],polygons);row=dict(a,region=z);by[a['class_id'],a['track_id']].append(row);counts[z]+=1;changed+=z!=a['original_region']
                audit.append(dict(clip_id=c['clip_id'],family=family,axis=axis,offset_pixels=delta,**row))
            count=consecutive=gap=near=near_internal=outside=0
            for key,seq in by.items():
                seq.sort(key=lambda a:a['frame_id'])
                for a,b in zip(seq,seq[1:]):
                    if a['region']==b['region']:continue
                    span=b['frame_id']-a['frame_id'];assert span>0
                    n=min(a['boundary_distance'],b['boundary_distance'])<=10
                    count+=1;consecutive+=span==1;gap+=span>1;near+=n;near_internal+=min(a['internal_boundary_distance'],b['internal_boundary_distance'])<=10;outside+='Outside' in (a['region'],b['region'])
                    events.append(dict(clip_id=c['clip_id'],family=family,axis=axis,offset_pixels=delta,class_id=key[0],track_id=key[1],frame_before=a['frame_id'],frame_after=b['frame_id'],missing_frames=span-1,from_region=a['region'],to_region=b['region'],consecutive=int(span==1),near_original_boundary=int(n)))
            total=len(normalized)/c['fps']
            rows.append(dict(clip=c['short'],clip_id=c['clip_id'],family=family,axis=axis,offset_pixels=delta,relative_axis_pct=100*delta/limit if delta else 0,observations=len(normalized),label_changes_from_original=changed,successive_valid_changes=count,consecutive_changes=consecutive,gap_spanning_changes=gap,near_boundary_changes=near,near_internal_boundary_changes=near_internal,outside_label_changes=outside,cumulative_track_observation_seconds=total))
            for z in list(c['polygons'])+['Outside']:allocations.append(dict(clip=c['short'],family=family,axis=axis,offset_pixels=delta,region=z,observations=counts[z],cumulative_track_observation_seconds=counts[z]/c['fps']))
            key=c['short']+'_'+family+'_'+axis+str(delta);checks[key+'_events_partition']=count==consecutive+gap;checks[key+'_time_partition']=math.isclose(sum(counts.values())/c['fps'],total)
            if not delta:
                anchor=next(a for a in original if a['Clip']==c['short']);checks[c['short']+'_original_switches']=count==int(anchor['Switches']);checks[c['short']+'_original_time']=f'{total:.2f}'==anchor['Stay seconds']
    q.write(MAT/'tables/B1_clip_sensitivity.csv',rows);q.write(REC/'per_observation_assignments.csv',audit);q.write(REC/'label_change_events.csv',events);q.write(MAT/'tables/B3_region_times.csv',allocations)
    pooled=[];regional=[]
    for family,axis,delta in conditions:
        subset=[a for a in rows if a['family']==family and a['axis']==axis and a['offset_pixels']==delta]
        pooled.append(dict(family=family,axis=axis,offset_pixels=delta,**{k:sum(a[k] for a in subset) for k in ('observations','label_changes_from_original','successive_valid_changes','consecutive_changes','gap_spanning_changes','near_boundary_changes','near_internal_boundary_changes','outside_label_changes','cumulative_track_observation_seconds')}))
        regional.append(dict(family=family,axis=axis,offset_pixels=delta,**{z:sum(a['cumulative_track_observation_seconds'] for a in allocations if a['family']==family and a['axis']==axis and a['offset_pixels']==delta and a['region']==z) for z in ('Bed Zone','Wheelchair Zone','Transfer Zone','Outside')}))
    q.write(MAT/'tables/B2_pooled_sensitivity.csv',pooled);q.write(MAT/'tables/B4_pooled_region_times.csv',regional)
    renamed=[{('Cumulative track-observation time (s)' if k=='Stay seconds' else k):v for k,v in a.items()} for a in original]
    q.write(MAT/'tables/B5_S18_output_statistics.csv',renamed)
    q.write(MAT/'tables/B6_resolution_offsets.csv',[dict(width=W,height=H,axis=axis,pixels=v,relative_axis_pct=100*v/(W if axis=='x' else H)) for W,H in ((1920,1080),(640,480)) for axis in ('x','y') for v in (5,10)])
    checks['source_hashes_unchanged']=all(q.sha(q.PROJECT/p)==h for p,h in hashes.items());checks['nine_clips_seventeen_conditions']=len(rows)==153
    checks['baseline_labels_exact']=all(a['original_region']==a['region'] for a in audit if a['offset_pixels']==0)
    checks['pooled_time_fixed']=all(math.isclose(a['cumulative_track_observation_seconds'],pooled[0]['cumulative_track_observation_seconds']) for a in pooled)
    checks['S18_numbers_unchanged']=all(list(a.values())==list(b.values()) for a,b in zip(original,renamed))
    q.dump(REC/'verification.json',dict(passed=all(checks.values()),checks=checks));assert all(checks.values()),[k for k,v in checks.items() if not v]
    print(json.dumps(pooled,ensure_ascii=False));print('Passed',len(checks),'checks')

if __name__=='__main__':main()
