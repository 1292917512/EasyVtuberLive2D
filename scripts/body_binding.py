"""Light full-body rig. Dimensionless weights; anchors computed from this character."""
import numpy as np
from itertools import product
from p2_distill_cli import rect_grid


def smooth(t):
    u=np.clip(t,0.,1.);return u*u*(3-2*u)


def shape(d,rows,cols,names,fn):
    keys=[-1.,0.,1.];rest=rect_grid(d['box'],rows,cols)
    d.update(rest=rest,kfs=[fn(rest.copy(),*values[::-1]) for values in product(keys,repeat=len(names))],bindings=[(p,keys) for p in names])


def apply(D,layers,links,pivots,active):
    from p3_compiler import _enclosing_box,_rot2d
    boxes={l['role']:(l['x0'],l['y0'],l['x0']+l['rgba'].shape[1],l['y0']+l['rgba'].shape[0]) for l in layers}
    for leg in ('leg_R','leg_L'):
        if leg in D:D[leg]['parent']=None
    cx,hip=pivots['waist_pivot'];h=pivots['face_h'];chest=hip-1.15*h
    d=D['BodyRoot'];rest=rect_grid(d['box'],24,12);x,y=rest[...,0],rest[...,1]
    upper=smooth((hip+.43*h-y)/h);band=smooth((y-chest+.95*h)/(.9*h))*smooth((hip+.25*h-y)/(.86*h))
    kfs=[]
    for z,turn in product([-1.,0.,1.],repeat=2):
        g=rest.copy();g[...,0]+=turn*h*(.028+.074*band*np.exp(-((x-cx)/(.57*h))**2))-.036*turn**2*(x-cx)*band
        g[...,1]-=.016*h*turn*band*np.tanh((x-cx)/(.52*h))
        g+=(_rot2d(g,(cx,hip),6.7*z)-g)*(.23+.77*upper)[...,None];g[...,0]+=z*.018*h;kfs.append(g)
    d.update(rest=rest,kfs=kfs)
    if 'NeckZ' in D:
        if 'measured_collar_y' in pivots:
            stop=float(pivots['measured_collar_y'])
        elif 'collar' in boxes:
            stop=float(boxes['collar'][1])
        else:
            stop=float(pivots['collar_y'])
        pivots['collar_y']=stop
        neck=D['NeckZ'];rn=rect_grid(neck['box'],24,2);w=smooth((stop-rn[...,1])/(.28*h))
        neck.update(rest=rn,kfs=[rn+w[...,None]*(_rot2d(rn,pivots['head_pivot'],a*.5)-rn) for a in neck['bindings'][0][1]])
    casts=[l for l in layers if l['role'].startswith('SkirtCast_')]
    if casts:
        cast_parent='Phys_Skirt' if 'Phys_Skirt' in D else ('skirt' if 'skirt' in D else None)
        if cast_parent is None:raise ValueError('skirt group is required for cast')
        bb=np.array([boxes[l['role']] for l in casts]);r=rect_grid([*(bb[:,:2].min(0)-12),*(bb[:,2:].max(0)+12)],4,8)
        D['cast_surface']=dict(parent=cast_parent,box=[*r[0,0],*r[-1,-1]],rest=r,kfs=[r],kind='body_part',bindings=[])
        for l in casts:links[l['name']]='cast_surface'
    arms=[D[k] for k in ('arm_R','arm_L') if k in D]
    if arms:
        children=arms+([D['Phys_CoatFlap']] if 'Phys_CoatFlap' in D else [])
        box=_enclosing_box(children,pad=24.);D['SleeveFollow']={'parent':'UpperBody','box':box,'kind':'phys'}
        def sleeve(g,a,t):
            u=np.clip(((g[...,1]-box[1])/(box[3]-box[1])-.16)/.8,0,1);side=np.tanh((g[...,0]-cx)/(.25*h))
            g[...,0]+=h*(.036*a*u+.031*t*u*u)*u;g[...,1]-=.008*h*(abs(t)+side*a)*u*u;return g
        shape(D['SleeveFollow'],7,4,['ParamSleeve1','ParamSleeve2'],sleeve)
        for c in children:c['parent']='SleeveFollow'
        active.append('sleeve')
    if any(k.startswith('ShirtCast_') for k in boxes):
        from scipy.interpolate import RegularGridInterpolator
        # Preserve the real garment as the initial pivot/domain. Extend its identity
        # surface only after waist and chest are defined; don't extrapolate a leg warp.
        domain=np.array([boxes[l['role']] for l in layers if l['group']=='shirt'])
        margin=.09*h
        D['shirt']['box']=(*domain[:,:2].min(0)-margin,*domain[:,2:].max(0)+margin)
        top=min(boxes['leg_R'][1],boxes['leg_L'][1])
        if not boxes['shirt'][1]<top<hip:
            raise ValueError('measure concealed leg roots before enabling shirt cast')
        d=D['BodyRoot'];q=d['rest'];fade=.24+.76*smooth((top-.06*h-q[...,1])/(.75*h))
        d['kfs']=[q+(kf-q)*fade[...,None] for kf in d['kfs']]
        for name in ('UpperBody','shirt','SleeveFollow'):
            if name not in D:continue
            d=D[name];rest=d['rest'];new=rect_grid(d['box'],30,8)
            if name=='shirt':
                if d['bindings']:raise ValueError('expected identity shirt surface')
                d['kfs']=[new]
            else:
                d['kfs']=[RegularGridInterpolator((rest[:,0,1],rest[0,:,0]),kf,bounds_error=False,fill_value=None)(new[...,::-1]) for kf in d['kfs']]
            d['rest']=new
    if 'Phys_Ribbon' in D:
        l,t,r,bot=boxes['ribbon'];length=bot-t
        def bow(g,a,b):
            u=np.clip(((g[...,1]-t)/length-.4)/.6,0,1);side=np.tanh((g[...,0]-(l+r)*.5)/(.06*(r-l)))
            v=(a+b)*.5+(b-a)*.5*side
            g[...,0]+=.08*length*v*u**1.35;g[...,1]-=length*(.013*abs(v)+.021*side*v)*u**1.6;return g
        shape(D['Phys_Ribbon'],10,10,['ParamRibbonSwing','ParamBowTipL'],bow)
    for n,p,a1,a2 in [('Phys_Skirt','ParamSkirtSwing',.034,.046),('Phys_CoatFlap','ParamCoatFlap',.023,.027)]:
        if n not in D:continue
        l,t,r,bot=D[n]['box']
        def cloth(g,a,b):
            u=smooth(((g[...,1]-t)/(bot-t)-.23)/.72);side=np.clip(2*(g[...,0]-cx)/(r-l),-1,1)
            g[...,0]+=h*(a1*a+a2*b*u+.008*side*abs(b))*u;g[...,1]-=h*(.01*abs(b)+.015*b*side)*u;return g
        shape(D[n],6,6,[p+'1',p+'2'],cloth)
