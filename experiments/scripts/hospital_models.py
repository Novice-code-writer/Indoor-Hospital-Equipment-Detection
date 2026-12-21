"""Hospital detection models isolated from the pinned Ultralytics installation.

Method definitions confirmed by the user on 2026-10-15.
All custom checkpoint classes live here so torch.load can import them in workers.
"""
from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.nn.modules import Conv,C2f,Detect
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.utils.torch_utils import initialize_weights
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors

CONFIRMED_METHOD = {'fusion_rounds':2,'fusion_shared_operators':True,'fusion_residual':'previous_same_scale',
    'channels':64,'attention_reduction':16,'attention_head':'original_four_scale_detect',
    'area_lambda':1.0,'area_epsilon':1e-6,'area_mean':'all_valid_GT_in_current_input_batch',
    'classification_background_weight':1.0,'effective_box_cls_dfl':[7.5,.5,1.5],
    'alpha_box_cls_dfl':[7.5/9.5,.5/9.5,1.5/9.5],'global_loss_scale':9.5,
    'confirmed_by_user':True,'confirmation_date':'2026-10-15'}

class P2Extension(nn.Module):
    def __init__(self,channels):
        super().__init__()
        p2,p3,_,_=channels
        self.align=Conv(p2,p3,1)
        self.merge=C2f(p3*2,p3,n=1)
    def forward(self,features):
        p2,p3,p4,p5=features
        small=self.merge(torch.cat((self.align(p2),F.interpolate(p3,size=p2.shape[-2:],mode='nearest')),dim=1))
        return [small,p3,p4,p5]

class SmallAttention(nn.Module):
    def __init__(self,channels,reduction=16):
        super().__init__()
        hidden=max(channels//reduction,1)
        self.channel=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(channels,hidden,1),
            nn.ReLU(inplace=True),nn.Conv2d(hidden,channels,1),nn.Sigmoid())
        self.spatial=nn.Sequential(nn.Conv2d(2,1,7,padding=3),nn.Sigmoid())
        self.refine=Conv(channels,channels,3)
    def forward(self,p2,f3):
        mc=self.channel(f3)
        ms=self.spatial(torch.cat([p2.mean(1,keepdim=True),p2.amax(1,keepdim=True)],dim=1))
        semantic=F.interpolate(f3,size=p2.shape[-2:],mode='nearest')
        return self.refine(p2+mc*ms*semantic)

class SynchronousFusion(nn.Module):
    def __init__(self,channels,method,attention=False):
        super().__init__()
        width=method['channels']
        self.rounds=method['fusion_rounds']
        self.align=nn.ModuleList([Conv(c,width,1) for c in channels])
        self.down=nn.ModuleList([Conv(width,width,3,2) for _ in range(3)])
        self.cbr=nn.ModuleList([Conv(width,width,3) for _ in range(4)])
        self.attention=None
        if attention:
            # New attention parameters must not shift initialization of common head parameters.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(420016)
                self.attention=SmallAttention(width,method['attention_reduction'])
    def forward(self,features):
        p=[align(x) for align,x in zip(self.align,features)]
        current=p
        for _ in range(self.rounds):
            previous=current
            current=[]
            for level in range(4):
                fused=p[level]
                if level<3:fused=fused+F.interpolate(previous[level+1],size=p[level].shape[-2:],mode='nearest')
                if level>0:fused=fused+self.down[level-1](previous[level-1])
                current.append(previous[level]+self.cbr[level](fused))
        if self.attention is not None:current[0]=self.attention(p[0],current[1])
        return current

class AreaWeightedDetectionLoss(v8DetectionLoss):
    """Original TAL/BCE/CIoU/DFL; GT area weights only alter foreground contributions."""
    def __init__(self,model):
        super().__init__(model)
        self.area_lambda=model.hospital_method['area_lambda']
        self.area_epsilon=model.hospital_method['area_epsilon']
    def gt_area_weights(self,boxes,mask,imgsz):
        relative=((boxes[...,2]-boxes[...,0])*(boxes[...,3]-boxes[...,1]))/(imgsz[0]*imgsz[1])
        valid=mask.squeeze(-1).bool()
        mean=relative[valid].mean() if valid.any() else relative.new_zeros(())
        return 1+self.area_lambda*torch.relu(mean-relative)/(mean+self.area_epsilon)
    def __call__(self,preds,batch):
        loss=torch.zeros(3,device=self.device)
        feats=preds[1] if isinstance(preds,tuple) else preds
        distribution,scores=torch.cat([x.view(feats[0].shape[0],self.no,-1) for x in feats],2).split((self.reg_max*4,self.nc),1)
        scores=scores.permute(0,2,1).contiguous();distribution=distribution.permute(0,2,1).contiguous()
        dtype=scores.dtype;batch_size=scores.shape[0]
        imgsz=torch.tensor(feats[0].shape[2:],device=self.device,dtype=dtype)*self.stride[0]
        anchors,strides=make_anchors(feats,self.stride,.5)
        targets=torch.cat((batch['batch_idx'].view(-1,1),batch['cls'].view(-1,1),batch['bboxes']),1)
        targets=self.preprocess(targets.to(self.device),batch_size,scale_tensor=imgsz[[1,0,1,0]])
        labels,boxes=targets.split((1,4),2);mask=boxes.sum(2,keepdim=True).gt_(0)
        predicted_boxes=self.bbox_decode(anchors,distribution)
        _,target_boxes,target_scores,fg,gt_index=self.assigner(scores.detach().sigmoid(),
            (predicted_boxes.detach()*strides).type(boxes.dtype),anchors*strides,labels,boxes,mask)
        denominator=max(target_scores.sum(),1)
        anchor_weights=torch.ones_like(target_scores[...,:1])
        if fg.any():
            gt_weights=self.gt_area_weights(boxes,mask,imgsz)
            gathered=gt_weights.gather(1,gt_index.long()).unsqueeze(-1)
            anchor_weights=torch.where(fg.unsqueeze(-1),gathered,anchor_weights)
        loss[1]=(self.bce(scores,target_scores.to(dtype))*anchor_weights).sum()/denominator
        if fg.any():
            target_boxes/=strides
            loss[0],loss[2]=self.bbox_loss(distribution,predicted_boxes,anchors,target_boxes,
                target_scores*anchor_weights,denominator,fg)
        loss[0]*=self.hyp.box;loss[1]*=self.hyp.cls;loss[2]*=self.hyp.dfl
        return loss.sum()*batch_size,loss.detach()

def attach(module,index,source):
    module.i=index;module.f=source;module.type=module.__class__.__name__
    module.np=sum(p.numel() for p in module.parameters())
    return module

class HospitalDetectionModel(DetectionModel):
    def __init__(self,cfg='yolov8n.yaml',ch=3,nc=58,verbose=False,stage='A1',method=None):
        if stage not in ['A1','A2','A3','A4']:raise ValueError(stage)
        super().__init__(deepcopy(cfg),ch=ch,nc=nc,verbose=False)
        self.hospital_stage=stage
        self.hospital_method=deepcopy(method or CONFIRMED_METHOD)
        self.yaml['hospital_stage']=stage
        self.yaml['hospital_method']=self.hospital_method
        features=[2,15,18,21] if stage=='A1' else [2,4,6,9]
        channels=[self.model[i].cv2.conv.out_channels for i in features]
        retained=22 if stage=='A1' else 10
        neck=attach(P2Extension(channels) if stage=='A1' else SynchronousFusion(channels,self.hospital_method,stage in ['A3','A4']),retained,features)
        output_channels=[channels[1],*channels[1:]] if stage=='A1' else [self.hospital_method['channels']]*4
        head=attach(Detect(nc,output_channels),retained+1,retained)
        self.model=nn.Sequential(*list(self.model.children())[:retained],neck,head)
        self.save=sorted(set((self.save if stage=='A1' else [])+features+[retained]))
        head.inplace=self.inplace
        with torch.no_grad():
            raw=self.forward(torch.zeros(1,ch,256,256))
        self.stride=head.stride=torch.tensor([256/x.shape[-2] for x in raw])
        assert self.stride.tolist()==[4.,8.,16.,32.]
        head.bias_init();initialize_weights(self)
        self.initialization_manifest=None
        if verbose:self.info()

    def load(self,weights,verbose=True):
        source=weights['model'] if isinstance(weights,dict) else weights
        if getattr(source,'hospital_stage',None)==self.hospital_stage:
            super().load(source,verbose=verbose)
            self.initialization_manifest={'kind':'same-stage checkpoint','stage':self.hospital_stage}
            return
        src=source.float().state_dict();dest=self.state_dict()
        transfers={};mapping=[]
        source_head=len(source.model)-1;dest_head=len(self.model)-1
        for key,value in src.items():
            parts=key.split('.')
            retained=22 if self.hospital_stage=='A1' else 10
            if len(parts)>2 and parts[0]=='model' and int(parts[1])<retained:
                if key in dest and value.shape==dest[key].shape:
                    transfers[key]=value;mapping.append({'source':key,'destination':key})
        for branch in ['cv2','cv3']:
            for level in range(3):
                prefix=f'model.{source_head}.{branch}.{level}.'
                for key,value in src.items():
                    if key.startswith(prefix):
                        target=f'model.{dest_head}.{branch}.{level+1}.'+key[len(prefix):]
                        if target in dest and value.shape==dest[target].shape:
                            transfers[target]=value;mapping.append({'source':key,'destination':target})
        self.load_state_dict(transfers,strict=False)
        self.initialization_manifest={'kind':'COCO pretrained compatible tensors','transferred_tensors':len(transfers),
            'total_tensors':len(dest),'new_P2_branch':'random initialization','mapping':mapping}
        if verbose:print(f'Transferred {len(transfers)}/{len(dest)} compatible tensors to {self.hospital_stage}',flush=True)

    def init_criterion(self):
        return AreaWeightedDetectionLoss(self) if self.hospital_stage=='A4' else super().init_criterion()

class HospitalTrainer(DetectionTrainer):
    stage='A1'
    def get_model(self,cfg=None,weights=None,verbose=True):
        model=HospitalDetectionModel(cfg=cfg or 'yolov8n.yaml',nc=self.data['nc'],stage=self.stage,verbose=verbose)
        if weights:model.load(weights)
        return model
