"""Face-relative planning guards and measured stroke supports."""
import cv2 as cv
import numpy as np


def hair_guard(m):
    """Reassign detached low islands, never truncate a connected long strand."""
    if 'face' not in m:return {}
    _,y,w,h=cv.boundingRect(m['face'].astype('uint8'))
    if min(w,h)<2:return {}
    removed={};lost=np.zeros_like(m['face'],bool)
    for k in ('front_hair','side_hair','back_hair'):
        if k not in m:continue
        _,labels,stats,_=cv.connectedComponentsWithStats(m[k].astype('uint8'))
        low=stats[:,cv.CC_STAT_TOP]>y+1.85*h;low[0]=False
        drop=low[labels];lost |= drop;m[k][drop]=False
        removed[k]=int(drop.sum())
    roles=[k for k in ('leg','skirt','shirt','arm') if k in m and m[k].any()]
    if lost.any() and roles:
        from scipy.ndimage import distance_transform_edt
        ids=np.zeros_like(lost,'uint8')
        for i,k in enumerate(roles,1):ids[m[k].astype(bool)]=i
        nearest=distance_transform_edt(ids==0,return_distances=False,return_indices=True)
        iy,ix=np.nonzero(lost);owner=ids[tuple(nearest[:,iy,ix])]
        for i,k in enumerate(roles,1):m[k][iy[owner==i],ix[owner==i]]=True
    return removed


def localize(m):
    # Never take the union with the mouth before anchoring the face.
    n, lab, stats, _ = cv.connectedComponentsWithStats(m['face'].astype('uint8'))
    if n == 1:
        raise ValueError('missing face anchor; review ID')
    main = stats[1:,4].argmax()+1
    x,y,w,h,count = stats[main].astype(int)
    if count < .5*m['face'].sum() or min(w,h)<16 or not .45<w/h<2.3:
        raise ValueError('ambiguous face anchor; review ID')
    cy,cx=y+h*.5,x+w*.5
    Y,X=np.ogrid[:lab.shape[0],:lab.shape[1]]
    X=(X-cx)/w; Y=(Y-cy)/h
    cleaned={}; report={}
    def retain(role, region):
        raw=m[role].astype(bool)
        if (raw & region).sum()==0 and raw.any():
            raise ValueError('no supported '+role+'; review ID')
        cleaned[role]=raw & region
        report[role]=int((raw & ~region).sum())
    retain('face',(abs(X)<.65)&(abs(Y)<.64))
    retain('eye',(abs(X)<.67)&(abs(Y)<.38))
    centers=[]
    for sign in (-1,1):
        a=cleaned['eye']&(sign*X>0)
        if not a.any(): raise ValueError('missing eye; review ID')
        n,l,s,c=cv.connectedComponentsWithStats(a.astype('uint8'))
        i=1+s[1:,4].argmax()
        if s[i,4]<.65*a.sum():raise ValueError('ambiguous eye; review ID')
        centers.append(c[i])
    mid=np.mean(centers,axis=0);axis=np.subtract(centers[1],centers[0]);sep=np.linalg.norm(axis)
    if not .28*w<sep<1.05*w or abs(axis[1])>.48*sep:raise ValueError('review face scale / tilt')
    def frame(rx,ry):
        return ((rx-mid[0])*axis[0]+(ry-mid[1])*axis[1])/sep**2, ((ry-mid[1])*axis[0]-(rx-mid[0])*axis[1])/sep**2
    # Sparse projection of feature pixels, relative to measured interocular distance.
    def band(role,u0,u1,v0,v1):
        iy,ix=np.nonzero(m[role]);u,v=frame(ix,iy);a=np.zeros_like(lab,bool)
        a[iy,ix]=(abs(u)>=u0)&(abs(u)<=u1)&(v>=v0)&(v<=v1)
        retain(role,a)
    band('eye',.08,.91,-.30,.31)
    band('brow',.06,.94,-.85,-.06)
    band('mouth',0,.39,.17,1.02)
    if 'neck' in m:retain('neck',(abs(X)<.6)&(Y>.22)&(Y<1.8))
    m.update(cleaned)
    report.update(hair_guard(m))
    return dict(removed_px=report,anchors_xy=np.round(centers,2).tolist(),review_required=True)


def supported_line(draw, face, box, anchor, kind):
    """Use a measured feature support and reject silhouette deltas before estimating ink."""
    from p1_core_ops import extract_line_on_known_bg
    x,y,r,b=box; fg=anchor[y:b,x:r].astype('uint8')
    if not fg.any():raise ValueError('missing '+kind+' support')
    l,t,w,h=cv.boundingRect(fg); yy,xx=np.indices(fg.shape)
    mouth=kind=='mouth_closed'
    ok=(abs(xx-l-.5*w)<.64*w)&(abs(yy-t-.5*h)<max(.23*w,.66*h))
    bg=face[y:b,x:r]; a=draw[y:b,x:r].copy()
    inside=cv.distanceTransform(np.pad((bg[...,3]>245).astype('uint8'),1),cv.DIST_L2,5)[1:-1,1:-1]
    ok &= (inside>max(2,.055*w))&(a[...,3]>235)
    a[~ok]=bg[~ok]
    line,info=extract_line_on_known_bg(a,bg,(0,0,r-x,b-y))
    X,Y,W,H=cv.boundingRect((line[...,3]>24).astype('uint8'))
    if not (.42*w<=W<=1.26*w and 0<H<(.48 if mouth else .69)*W):
        raise ValueError(f'{kind} ambiguous line {W}x{H} vs {w}; review before rigging')
    out=np.zeros_like(face);out[y:b,x:r]=line
    return out,{**info,'bbox':[x+X,y+Y,x+X+W,y+Y+H],'review_required':True}
