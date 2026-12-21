"""NumPy specification for A4 weighting, not an executable YOLO training adapter."""
import numpy as np

def weights(gt_area, valid_gt, assigned_gt, foreground, probabilities, soft_targets,
            gt_classes, matched_iou, mode, gain=1., epsilon=1e-6, gamma=2., eta=.5):
    area=np.asarray(gt_area,dtype=float);valid=np.asarray(valid_gt,dtype=bool)
    assigned=np.asarray(assigned_gt,dtype=int);fg=np.asarray(foreground,dtype=bool)
    p=np.asarray(probabilities,dtype=float);q=np.asarray(soft_targets,dtype=float)
    classes=np.asarray(gt_classes,dtype=int);overlap=np.asarray(matched_iou,dtype=float)
    assert mode in ['uniform','area','area_difficulty','area_matched']
    assert gain>=0 and epsilon>0 and gamma>0 and 0<=eta<=1
    assert area.ndim==1 and valid.shape==area.shape and classes.shape==area.shape
    assert p.ndim==2 and q.shape==p.shape and assigned.shape==fg.shape==(len(p),) and overlap.shape==fg.shape
    assert np.isfinite(p).all() and np.isfinite(q).all() and ((p>=0)&(p<=1)).all() and ((q>=0)&(q<=1)).all()
    assert np.isfinite(area[valid]).all() and (area[valid]>0).all()
    assert ((classes[valid]>=0)&(classes[valid]<p.shape[1])).all()
    mean_area=float(area[valid].mean()) if valid.any() else 0.
    delta=np.zeros_like(area)
    delta[valid]=np.maximum(mean_area-area[valid],0)/(mean_area+epsilon)
    count=np.zeros(len(area),dtype=int);dc=np.zeros_like(area);miou=np.zeros_like(area)
    if fg.any():
        index=assigned[fg]
        assert ((index>=0)&(index<len(area))).all() and valid[index].all()
        assert np.isfinite(overlap[fg]).all() and ((overlap[fg]>=0)&(overlap[fg]<=1)).all()
        labels=classes[index];prob=p[fg];target=q[fg];ii=np.arange(len(index))
        other=prob.copy();other[ii,labels]=0
        location_dc=np.maximum(abs(prob[ii,labels]-target[ii,labels]),other.max(1))
        count=np.bincount(index,minlength=len(area))
        dc=np.bincount(index,weights=location_dc,minlength=len(area))/np.maximum(count,1)
        miou=np.bincount(index,weights=overlap[fg],minlength=len(area))/np.maximum(count,1)
    difficulty=np.where(count>0,eta*dc+(1-eta)*(1-miou),0.)
    effective_gain=gain
    if mode=='area_matched' and fg.any():
        denominator=delta[assigned[fg]].sum()
        effective_gain=gain*float((delta[assigned[fg]]*difficulty[assigned[fg]]**gamma).sum()/denominator) if denominator>0 else 0.
    gt_weight=np.ones_like(area)
    if mode in ['area','area_matched']:gt_weight[valid]+=effective_gain*delta[valid]
    if mode=='area_difficulty':gt_weight[valid]+=gain*delta[valid]*difficulty[valid]**gamma
    location_weight=np.ones(len(p))
    location_weight[fg]=gt_weight[assigned[fg]]
    return dict(mean_area=mean_area,gt_weight=gt_weight,location_weight=location_weight,
        mean_classification_difficulty=dc,mean_iou=miou,gt_difficulty=difficulty,
        assignment_count=count,effective_gain=effective_gain)

def reference_groups(gt_area, valid_gt, assignment_count, dc, miou):
    area=np.asarray(gt_area);valid=np.asarray(valid_gt);n=np.asarray(assignment_count)
    dc=np.asarray(dc);miou=np.asarray(miou)
    group=np.full(len(area),'invalid',dtype='<U24')
    group[valid & (area>.01)]='other_foreground'
    group[valid & (area<=.01)]='small_intermediate'
    group[valid & (area<=.01) & (n>0) & (dc<=.1) & (miou>=.75)]='small_easy'
    group[valid & (area<=.01) & (n>0) & ((dc>=.3)|(miou<.5))]='small_hard'
    group[valid & (n==0)]='reference_unassigned'
    return group
