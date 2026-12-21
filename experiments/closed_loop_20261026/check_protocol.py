from common_local import *
import run_controlled as r


def main():
    torch,cv2,np=setup_ml();r.np=np;r.cv2=cv2;r.torch=torch
    gt=rows(ROOT/'controlled_tracking_gt.csv')
    perfect=[{'sequence':g['sequence'],'frame_id':int(g['frame_id']),'track_id':int(g['gt_track_id']),
              'class_id':int(g['model_class_id']),**{k:float(g[k]) for k in ('x','y','w','h')},
              'score':.99,'region':g['gt_region']} for g in gt]
    measured=r.evaluate('protocol_selftest','perfect_identity',perfect)[-1]
    assert measured['IDF1']==100 and measured['HOTA']==100 and measured['MOTA']==100
    assert measured['IDSW']==0 and measured['FP']==0 and measured['FN']==0
    assert measured['Region_Accuracy']==1 and measured['Region_Switch_Accuracy']==1
    assert measured['Visible_dwell_time_MAE_seconds']==0
    assert abs(measured['Dwell_time_MAE_seconds']-3/36)<1e-9
    empty=r.evaluate('protocol_selftest','empty',[])[-1]
    assert empty['FN']==len(gt) and empty['Track_Recall']==0 and empty['Region_Accuracy'] is None
    t=r.FrameIoU();b=r.input_boxes([[10,10,50,50,.99,21]])
    first=t.update(b)[0][4];t.update(r.input_boxes([]));after=t.update(b)[0][4]
    assert first!=after
    from ultralytics.trackers.byte_tracker import BYTETracker
    from types import SimpleNamespace
    tracker=BYTETracker(SimpleNamespace(**read(OLD/'config.json')['tracker']),frame_rate=15)
    first=tracker.update(b)[0][4]
    for _ in range(5):
        tracker.update(r.input_boxes([]))
    returned=tracker.update(b)
    assert len(returned)==1 and returned[0][4]==first
    assert tracker.max_time_lost==15
    dump(ROOT/'protocol_checks.json',{'passed':True,'time':now(),'perfect_tracking':measured,
        'empty_prediction_FN':empty['FN'],'missing_predictions_not_perfect_accuracy':True,
        'FrameIoU_no_memory':True,'ByteTrack_short_gap_same_identity':True,'ByteTrack_buffer_frames':15,
        'GT_records':len(gt),'visible_and_latent_dwell_distinguished':True})
    print('Protocol checks passed',flush=True)


if __name__=='__main__':
    main()
