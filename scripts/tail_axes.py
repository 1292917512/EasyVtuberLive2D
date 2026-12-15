"""Connected-component tail axes shared by segmentation and legacy merged layers."""
import cv2
import numpy as np


def twin_masks(mask, cx):
    n,lab,stats,c=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    if n<3:return {}
    area=stats[1:,4];keep=np.flatnonzero(area>=max(24,.12*area.max()))+1
    groups={s:keep[test] for s,test in [('R',c[keep,0]<cx),('L',c[keep,0]>=cx)]}
    if any(not len(ids) for ids in groups.values()):return {}
    # Assign complete islands, including curved tips crossing the facial midline.
    return {s:np.isin(lab,ids) for s,ids in groups.items()}


def axes(layer,center,measure):
    masks=twin_masks(layer['rgba'][...,3]>32,center[0]-layer['x0'])
    if not masks:return [measure(layer,center)]
    result=[]
    for mask in masks.values():
        rgba=layer['rgba'].copy();rgba[~mask]=0
        result.append(measure(dict(layer,rgba=rgba),center))
    return result


def swing(rest,roots,cx,p1,p2,rotate):
    disps=[]
    for base,tip in roots:
        axis=np.subtract(tip,base)
        t=np.clip(((rest-base)@axis)/max(1e-4,axis@axis),0,1)[...,None]
        disps.append((rotate(rest,base,5.2*p1)-rest)*t**1.3+(rotate(rest,base,4*p2)-rest)*t**2.2)
    if len(disps)==1:return rest+disps[0]
    width=max(1.,.25*abs(roots[1][0][0]-roots[0][0][0]))
    u=np.clip(.5+(rest[...,0:1]-cx)/width,0,1);w=u*u*(3-2*u)
    return rest+(1-w)*disps[0]+w*disps[1]
