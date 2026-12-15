"""Measure facial geometry from a layered PSD. No rig, teacher or prior geometry required."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

from psd_packager import read_psd_layers

EYE = ('eye_white','eye_upper_lash','eye_lower_lash','eye_closed','eye_smile','iris','brow')
EYE_OPTIONAL = ('outer_corner_hook',)
LIPS = ('mouth_mask','mouth_inner','mouth_closed','mouth_upper_lip','mouth_lower_lip')
LIPS_OPTIONAL = ('mouth_teeth',)
REQUIRED = [k+'_'+s for s in 'RL' for k in EYE] + list(LIPS)
OPTIONAL = [k+'_'+s for s in 'RL' for k in EYE_OPTIONAL] + list(LIPS_OPTIONAL)
STEP = .5


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def clean(x):
    if isinstance(x, dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x, (np.ndarray,tuple,list)): return [clean(i) for i in x]
    if isinstance(x, (float,np.floating)): return round(float(x),5)
    if isinstance(x,np.integer): return int(x)
    return x


def dump(path,obj):
    path.write_text(json.dumps(clean(obj),ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')


def load_layers(psd,manifest):
    m=json.loads(manifest.read_text(encoding='utf-8-sig'))
    layers,_=read_psd_layers(str(psd))
    index={l.name:l for l in layers}
    if len(index)!=len(layers): raise ValueError('duplicate PSD names')
    images={}; names={}
    tracked=set(REQUIRED)|set(OPTIONAL)
    for item in m['layers']:
        r=item['role']
        if r not in tracked: continue
        name=item['name']
        if r in names or name in names.values(): raise ValueError('duplicate role/name: '+r)
        im=index[name].rgba
        if not im[...,3].any():
            if r in OPTIONAL: continue
            raise ValueError('empty layer '+r)
        names[r]=name; images[r]=im
    missing=set(REQUIRED)-images.keys()
    # Allow pure native-mouth PSDs where runtime MouthGate replaces static mouth_mask
    if missing == {'mouth_mask'} and {'mouth_inner','mouth_upper_lip','mouth_lower_lip'} <= images.keys():
        from psd_packager import encode_mouth_mask_sqrt
        up_a=images['mouth_upper_lip'][...,3]>24; lo_a=images['mouth_lower_lip'][...,3]>24
        H,W=up_a.shape; synth=np.zeros((H,W),np.float32)
        xs=np.flatnonzero(up_a.any(0)&lo_a.any(0))
        for cx in xs:
            y0=int(np.median(np.nonzero(up_a[:,cx])[0])); y1=int(np.median(np.nonzero(lo_a[:,cx])[0]))
            if y1>y0: synth[y0:y1+1,cx]=1.0
        synth=cv2.GaussianBlur(synth,(0,0),1.0)
        images['mouth_mask']=encode_mouth_mask_sqrt(synth,[220,130,136])
        missing=set()
    if missing: raise ValueError('missing roles: '+str(sorted(missing)))
    return images,names,m.get('head_tilt_deg')


def center(im):
    x,y,w,h=cv2.boundingRect(np.ascontiguousarray(im[...,3]))
    return np.array([x+.5*w,y+.5*h])


def sample(im,origin,basis,decode=False):
    # Work relative to a tight crop, avoiding any dependency on the full canvas offset.
    x,y,w,h=cv2.boundingRect(np.ascontiguousarray(im[...,3]))
    uv=(np.array([[x,y],[x+w,y],[x,y+h],[x+w,y+h]])-origin)@basis.T
    grid=[np.arange(np.floor(z.min())-1,np.ceil(z.max())+1.5,STEP) for z in uv.T]
    u,v=grid
    xy=np.stack(np.meshgrid(u,v),axis=-1)@basis+(origin-[x+.5,y+.5])
    a=im[y:y+h,x:x+w,3].astype('float32')/255
    if decode: a=1-(1-a)**2
    a=cv2.remap(a,xy.astype('float32'),None,cv2.INTER_LINEAR)
    return u,v,a


def runs(mask):
    ends=np.flatnonzero(np.diff(np.r_[False,mask,False].astype('int8')))
    return list(zip(ends[::2],ends[1::2]))


def edges(im,origin,basis,decode=False):
    u,v,a=sample(im,origin,basis,decode)
    sel=np.flatnonzero(a.max(0)>.5)
    if sel.size<6 or (np.diff(sel)>1).any(): raise ValueError('incomplete aperture')
    # An exterior notch can cross a scanline twice. Only an enclosed void is a hole.
    count,_,stats,_=cv2.connectedComponentsWithStats((a<=.5).astype('uint8'),connectivity=4)
    holes=[int(n) for x,y,w,h,n in stats[1:] if x>0 and y>0 and x+w<a.shape[1] and y+h<a.shape[0]]
    if sum(holes)*STEP**2>1: raise ValueError('enclosed void in opening: '+str(holes))
    lo=[];hi=[];notches=[]
    for ix in sel:
        c=a[:,ix]; parts=runs(c>.5)
        if len(parts)>1:
            notches.append(u[ix])
        i,j=parts[0][0],parts[-1][1]
        lo.append(v[i-1]+STEP*(.5-c[i-1])/(c[i]-c[i-1]))
        hi.append(v[j-1]+STEP*(c[j-1]-.5)/(c[j-1]-c[j]))
    return dict(u=u[sel],top=np.array(lo),bottom=np.array(hi),notch_u=notches,void_px2=sum(holes)*STEP**2)


def trace(im,origin,basis,role,guide=None):
    u,v,a=sample(im,origin,basis)
    keep=np.flatnonzero(a.max(0)>.10)
    if len(keep)<6: raise ValueError('insufficient stroke '+role)
    sl=slice(keep[0],keep[-1]+1); u=u[sl]; a=a[:,sl]
    path=[];prev=None; branches=[];weak=[]
    for j,c in enumerate(a.T):
        if c.max()<=.10:
            path.append(None);continue
        # The split is relative to local strength: pale strokes must not disappear.
        parts=runs(c>max(.035,.12*c.max()))
        if len(parts)>1: branches.append(u[j])
        if c.max()<.5: weak.append(u[j])
        choices=[]
        for i,k in parts:
            w=c[i:k]; t=v[i:k]; mass=w.sum()
            mid=float(w@t/mass)
            score=np.log(mass)
            if prev is not None: score-=.24*abs(mid-prev)
            choices.append((score,i,k,mid))
        _,i,k,mid=max(choices); prev=mid
        w=c[i:k]; t=v[i:k]
        core=runs(w>=.95)
        width=dc=0.
        if core:
            b,e=max(core,key=lambda p:p[1]-p[0]); width=(e-b)*STEP; dc=.5*(t[b]+t[e-1])-mid
        path.append((mid,w.sum()*STEP/c.max(),float(c.max()),width,dc,t[0],t[-1]))
    good=np.array([p is not None for p in path]); holes=runs(~good)
    if any((j-i)*STEP>max(1.5,.03*np.ptp(u)) for i,j in holes): raise ValueError('discontinuous stroke '+role)
    raw=np.array([p for p in path if p is not None])
    mid,th,peak,core,dc,top,bot=[np.interp(u,u[good],col) for col in raw.T]
    core[~good]=0;peak[~good]=0
    folds=[]
    if guide is not None:
        # The descending return at each corner belongs to the upper stroke, not its axis.
        anchor=np.interp(u,guide['u'],guide['top'])
        tail=(bot-top)>max(4.,2.2*np.median(bot-top))
        for j in np.flatnonzero(tail & (np.abs(u-np.mean(u))>.33*np.ptp(u))):
            q=np.clip(anchor[j],top[j],bot[j]); folds.append([u[j],top[j],bot[j],mid[j]])
            mid[j]=q
    y=gaussian_filter1d(mid,1.3,mode='nearest')
    if role=='eye_upper_lash':
        # A broad vertical corner stroke biases the column centroid toward the lower lid.
        # Robustly follow the main arc, preserving local deviations on unbranched segments.
        p=(u-u.mean())/(.5*np.ptp(u))
        w=np.sqrt(peak)
        for _ in range(6):
            arc_fit=np.polyval(np.polyfit(p,y,4,w=w),p)
            error=abs(y-arc_fit)
            scale=max(.6,1.4826*np.median(error))
            w=np.sqrt(peak)/np.maximum(1.,error/(2*scale))
        limit=max(.8,.009*np.ptp(u))
        excess=abs(y-arc_fit)>limit*1.5
        folds=[[u[i],top[i],bot[i],mid[i]] for i in np.flatnonzero(excess)]
        main=arc_fit+gaussian_filter1d(np.clip(y-arc_fit,-limit,limit),max(2.,.018*len(u)))
        y=gaussian_filter1d(np.clip(main,top,bot),1.6,mode='nearest')
        # Propagate narrow tip constraints inward, so a corner cannot pull only the last sample.
        bound=1.55*STEP
        low=top.copy(); high=bot.copy()
        for j,c in enumerate(a.T):
            support=np.flatnonzero((c>=max(.085,.22*peak[j])) & (v>=top[j]) & (v<=bot[j]))
            if support.size:
                low[j],high[j]=v[support[0]],v[support[-1]]
        for j in range(1,len(u)):
            low[j]=max(low[j],low[j-1]-bound)
            high[j]=min(high[j],high[j-1]+bound)
        if (low>high).any(): raise ValueError('no smooth path inside upper lash')
        for j in reversed(range(len(u))):
            if j+1<len(u):
                low[j]=max(low[j],y[j+1]-bound)
                high[j]=min(high[j],y[j+1]+bound)
            y[j]=np.clip(y[j],low[j],high[j])
        dc+=mid-y
        core[excess]=0
    arc=np.r_[0,np.cumsum(np.hypot(np.diff(u),np.diff(y)))];arc/=arc[-1]
    return dict(u=u,v=y,s=arc,peak=peak,width=th,core_width=core,core_dc=dc,
                branch_u=branches,weak_u=weak,folds=folds,interpolated_u=u[~good])


def eye(images,side,origin,basis):
    def im(role):return images[role+'_'+side]
    aperture=edges(im('eye_white'),origin,basis)
    lines={r:trace(im(r),origin,basis,r) for r in EYE if r not in ('eye_white','iris')}
    u=aperture['u']; up=lines['eye_upper_lash']; n=max(1,int(round(.03*np.ptp(u)/STEP)))
    core=minimum_filter1d(up['core_width'],2*n+1,mode='constant')
    aperture['core_safe']=np.interp(u,up['u'],core,left=0,right=0)
    aperture['core_offset']=np.interp(u,up['u'],up['core_dc'])
    # Raw native curves are authoritative. Corresponding targets use normalized arc length.
    s=np.linspace(0,1,len(u))
    targets={k:np.column_stack([np.interp(s,t['s'],t[c]) for c in ('u','v')]) for k,t in lines.items() if k!='brow'}
    yy,xx=np.where(im('iris')[...,3]>127)
    if len(xx)<5:raise ValueError('empty iris '+side)
    xy=np.stack([xx+.5,yy+.5],1);uv=(xy-origin)@basis.T
    iris=(uv.min(0)+uv.max(0))/2
    mid=(aperture['top']+aperture['bottom'])/2
    corners=np.stack([u,mid],1)[[0,-1]]
    if not u[0]<iris[0]<u[-1]:raise ValueError('iris outside eye '+side)
    hook_info=None
    if 'outer_corner_hook_'+side in images:
        hk=images['outer_corner_hook_'+side]
        hx,hy,hw,hh=cv2.boundingRect((hk[...,3]>24).astype('uint8'))
        if hw>0 and hh>0:
            hook_info=dict(bbox_xyxy=[int(hx),int(hy),int(hx+hw),int(hy+hh)],
                           alpha_mass=round(float(hk[...,3].sum()/255.0),2))
    res=dict(origin_xy=origin,aperture=aperture,corners_uv=corners,strokes=lines,arc_targets=targets,
             iris_center_uv=iris,iris_extent_uv=[uv.min(0),uv.max(0)],
             center_limits_uv=[u[[0,-1]], [np.interp(iris[0],u,aperture[k]) for k in ('top','bottom')]])
    if hook_info is not None:
        res['outer_corner_hook']=hook_info
    return res


def mouth(images,origin,basis):
    mask=edges(images['mouth_mask'],origin,basis,True)
    lines={r:trace(images[r],origin,basis,r,mask if r=='mouth_upper_lip' else None) for r in LIPS[2:]}
    u=mask['u'];s=np.linspace(0,1,len(u));closed=lines['mouth_closed']
    v=[]
    for name in ('mouth_upper_lip','mouth_lower_lip'):
        line=lines[name]
        if min(line['u'][-1],u[-1])-max(line['u'][0],u[0])<.85*np.ptp(u): raise ValueError('lip coverage '+name)
        v.append(np.interp(u,line['u'],line['v']))
    top,bot=v
    if np.any(top>=bot):raise ValueError('lip intersection')
    uc=closed['u'][0]+s*np.ptp(closed['u']);vc=np.interp(uc,closed['u'],closed['v'])
    corners=np.stack([u,(top+bot)*.5],1)[[0,-1]]
    return dict(origin_xy=origin,mask=mask,strokes=lines,open_joint_uv=corners,
                closed_joint_uv=np.stack([uc,vc],1)[[0,-1]],
                tracks=dict(s=s,u_open=u,v_upper=top,v_lower=bot,u_closed=uc,v_closed=vc))


def measure(images,names,tilt):
    origins={s:center(images['eye_white_'+s]) for s in 'RL'}
    d=origins['L']-origins['R']; measured=np.degrees(np.arctan2(d[1],d[0]))
    gamma=round(float(measured if tilt is None else tilt),3)
    if not np.isfinite(gamma) or d[0]<=0 or abs(measured-gamma)>8:raise ValueError('eye axis vs manifest tilt mismatch')
    a=np.radians(gamma); basis=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    geometry=dict(schema='facial/v8.1.0',canvas_wh=images['mouth_closed'].shape[:2][::-1],
                  coordinates='xy = origin_xy + [u,v] @ basis; pixel centers i+0.5; y down',
                  head_tilt_deg=gamma,eye_axis_deg=measured,basis=basis,layer_names=names,
                  eyes={s:eye(images,s,origins[s],basis) for s in 'RL'},
                  mouth=mouth(images,center(images['mouth_mask']),basis))
    return clean(geometry)


def extract(psd,manifest,out):
    images,names,tilt=load_layers(psd,manifest)
    g=measure(images,names,tilt)
    g['source_sha256']=dict(psd=sha(psd),manifest=sha(manifest))
    out.mkdir(exist_ok=True,parents=True)
    dump(out/'geometry.json',g)
    return g,images


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['psd','manifest','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();extract(a.psd,a.manifest,a.out)
