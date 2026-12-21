"""NumPy reference for loss multipliers; no detector training is implied."""
import numpy as np

def foreground_weights(areas, probability=None, iou=None, mode='area', gain=1., gamma=2.):
    areas=np.asarray(areas,dtype=float)
    if not len(areas):return areas.copy()
    if np.any(areas<=0):raise ValueError('Pass only valid positive GT areas')
    extra=gain*np.maximum(areas.mean()-areas,0)/(areas.mean()+1e-6)
    if mode=='uniform':return np.ones_like(areas)
    if mode=='area':return 1+extra
    if mode!='area_difficulty':raise ValueError(mode)
    p=np.asarray(probability,dtype=float);overlap=np.asarray(iou,dtype=float)
    if p.shape!=areas.shape or overlap.shape!=areas.shape:raise ValueError('Matched per-GT arrays required')
    difficulty=.5*(1-np.clip(p,0,1))+.5*(1-np.clip(overlap,0,1))
    return 1+extra*difficulty**gamma

def background_weights(probability, near_small, gain=1., threshold=.5):
    p=np.asarray(probability,dtype=float);near=np.asarray(near_small,dtype=bool)
    return 1+gain*near*np.maximum(p-threshold,0)/(1-threshold)

def fixed_groups(areas, probability, iou):
    a,p,o=map(np.asarray,(areas,probability,iou));small=a<=.01
    return np.where(~small,'other_foreground',np.where((p>=.9)&(o>=.75),'small_easy',np.where((p<=.7)|(o<.5),'small_hard','small_intermediate')))

def check_rules():
    assert foreground_weights([]).size==0
    assert foreground_weights([.001])[0]==1
    assert np.allclose(foreground_weights([.01,.01]),1)
    a=np.array([.001,.001,.05]);w=foreground_weights(a)
    d=foreground_weights(a,[.99,.1,.8],[.95,.2,.8],mode='area_difficulty')
    assert 1<=d[0]<d[1]<=w[1] and w[-1]==1
    assert np.allclose(background_weights([.9,.2,.9],[True,True,False]),[1.8,1,1])
    return {'empty_batch':True,'single_target_unit':True,'equal_area_unit':True,'difficulty_order':True,'local_hard_background':True}
