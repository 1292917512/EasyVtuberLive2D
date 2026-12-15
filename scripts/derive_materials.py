"""Prepare reviewable full-body hem cast shadow overrides for a skirt/shirt over two exposed legs.
Estimate a cast from the registered hem and each receiver's light transition. Do not modify PSD.
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, median_filter
from PIL import Image
from facial_geometry import sha, dump
from psd_packager import read_psd_layers
from p1_core_ops import alpha_bbox
from body_binding import smooth


def project(legs,skirt):
    h,w=skirt.shape[:2];xx=np.arange(w);yy=np.arange(h)[:,None];a=skirt[...,3]>128
    x0,y0,x1,y1=alpha_bbox(skirt);width=x1-x0;u=width/820
    hem=h-1-np.argmax(a[::-1],axis=0);valid=np.zeros(w,bool);low=np.zeros(w);shaded=[];bases=[];clean=[]
    for rgba in legs:
        l,t,r,b=alpha_bbox(rgba);rgb=rgba[t:b,l:r,:3].astype(float);g=rgb[...,1];dist=distance_transform_edt(np.pad(rgba[t:b,l:r,3]>100,1))[1:-1,1:-1]
        test=(dist>7*u)&(yy[t:b]>hem[l:r]+max(3,8*u))&(yy[t:b]<hem[l:r]+132*u)&(yy[t:b]>y1-52*u)&(yy[t:b]<y1+112*u)
        score=np.where(test,gaussian_filter1d(g,max(.7,1.5*u),axis=0,order=1),-1)
        col=np.flatnonzero((score.max(0)>3.5/max(1,u))&(np.arange(r-l)>.09*(r-l))&(np.arange(r-l)<.91*(r-l)))
        if len(col)<.42*(r-l):raise ValueError('no reliable baked cast: provide clean receiver and projection manually')
        j=score[:,col].argmax(0)
        start=np.maximum.reduce([np.zeros_like(j),hem[l+col]-t+2,j-round(28*u)])
        ref=np.minimum(b-t-1,j+max(2,round(26*u)))
        ok=(start<j-1)&(dist[ref,col]>7*u)
        j,col,start,ref=[z[ok] for z in (j,col,start,ref)]
        if len(col)<.42*(r-l):raise ValueError('insufficient interior shadow samples')
        low[col+l]=t+j+.5;valid[col+l]=True
        def quartile(band):return band[np.argsort(band[:,1])[round(.25*(len(band)-1))]]
        shades=np.array([quartile(rgb[p:q-1,x]) for p,q,x in zip(start,j,col)])
        light=rgb[ref,col]
        light_curve=np.stack([np.interp(np.arange(r-l),col,c) for c in light.T],1)
        light_curve=gaussian_filter1d(light_curve,max(.8,.009*width),axis=0)
        if np.percentile(abs(light-light_curve[col]),95)>17 or np.median(light[:,1]-shades[:,1])<18:
            raise ValueError('patterned, translucent or low contrast receiver, do not flatten')
        bases.append(np.median(light,0));shaded.append(np.median(shades,0));clean.append((l,t,r,b,rgb,dist,light_curve))
    if np.max(abs(bases[0]-bases[1]))>15:raise ValueError('different receiver colours, separate authored casts required')
    curve=np.interp(xx,xx[valid],low[valid]);left,right=xx[valid][[0,-1]]
    curve-=np.maximum(0,left-xx)*.30+np.maximum(0,xx-right)*.40
    curve=gaussian_filter1d(median_filter(curve,size=3),max(.6,.85*u))
    mat=np.zeros_like(skirt);ymin=max(0,round(y1-248*u));ymax=min(h,round(curve.max()+6*u+2));xs=xx[x0:x1]
    depth=(curve[x0:x1]-yy[ymin:ymax])/u
    a=np.clip((depth+1.9)/4,0,1)*(.47+.12*smooth(depth/65))*smooth((yy[ymin:ymax]-ymin)/(50*u))
    a*=smooth((xs-x0)/(15*u))*smooth((x1-xs)/(15*u))
    sub=mat[ymin:ymax,x0:x1];color=(np.mean(shaded,0)-.43*np.mean(bases,0))/.57
    sub[...,:3]=np.uint8(np.clip(color,0,255));sub[...,3]=np.rint(a*255);sub[sub[...,3]==0]=0
    for leg,(l,t,r,b,rgb,dist,lit) in zip(legs,clean):
        base=lit-np.exp(-dist[...,None]/(12*u))*[4,9,9]
        old_bottom=np.maximum(curve[l:r]+25*u,np.minimum(b-12*u,y1+103*u))
        weight=smooth((dist-1.35*u)/(4*u))*smooth((old_bottom-yy[t:b])/(18*u))
        weight*=smooth((rgb[...,1]-65)/78)
        leg[t:b,l:r,:3]=np.uint8(np.rint(rgb+(base-rgb)*weight[...,None]).clip(0,255))
    return mat


def shirt_cast(legs,shirt):
    """Estimate a slowly varying receiver from clean samples below a measured shadow break."""
    l,t,r,hem=alpha_bbox(shirt,128);w=r-l;h=shirt.shape[0]
    mat=np.zeros_like(shirt);colors=[];receivers=[]
    for leg in legs:
        x0,top,x1,b=alpha_bbox(leg);u=x1-x0;z=min(h,hem+round(.39*w));im=leg[top:z,x0:x1]
        if top>=hem or z-top<.3*w:raise ValueError('insufficient leg overlap')
        rgb=im[...,:3].astype(float);g=rgb[...,1];y=np.arange(top,z)[:,None];x=np.arange(u)
        dist=distance_transform_edt(np.pad(im[...,3]>128,1))[1:-1,1:-1]
        test=(dist>.016*w)&(y>hem+.02*w)&(y<hem+.23*w)
        score=np.where(test,gaussian_filter1d(g,max(.8,.004*w),axis=0,order=1),0)
        good=x[score.max(0)>3];edge=score.argmax(0)
        if len(good)<.55*u:raise ValueError('ambiguous shirt shadow')
        for _ in range(2):
            p=np.polyfit(good,edge[good],2);good=good[abs(np.polyval(p,good)-edge[good])<.025*w]
            if len(good)<.5*u:raise ValueError('irregular shadow; supply authored separation')
        curve=np.polyval(p,x);curve[good]=edge[good];curve=gaussian_filter1d(median_filter(curve,5),max(.7,.007*w))
        ref=np.clip(np.rint(curve+.055*w).astype(int),0,len(g)-1);shade=np.clip(np.rint(curve-.045*w).astype(int),0,len(g)-1)
        keep=good[(dist[ref[good],good]>.022*w)&(dist[shade[good],good]>.018*w)]
        if len(keep)<.42*u:raise ValueError('insufficient interior light samples')
        bright=rgb[ref[keep],keep];dark=rgb[shade[keep],keep]
        light=np.stack([np.interp(x,keep,c) for c in bright.T],1)
        light=gaussian_filter1d(light,max(.7,.009*w),axis=0)
        if np.percentile(abs(bright-light[keep]),95)>17 or np.median(bright[:,1]-dark[:,1])<18 or np.percentile(abs(dark-np.median(dark,0)),95)>17:
            raise ValueError('patterned receiver or ambiguous shadow')
        base=light[None]-np.exp(-dist[...,None]/(.015*w))*np.maximum(0,np.median(bright-dark,0))*.18
        depth=curve[None]-(y-top);wt=smooth((dist-.0035*w)/(.009*w))*smooth((depth+.045*w)/(.028*w))
        im[...,:3]=np.rint(np.clip(rgb+(base-rgb)*wt[...,None],0,255))
        receivers.append(np.median(bright,0));colors.append(np.median(dark,0))
        pad=round(.085*w);xx=np.arange(max(l,x0-pad),min(r,x1+pad));dep=np.interp(xx-x0,x,curve)[None]-(y-top)
        coverage=smooth((dep+.01*w)/(.02*w))*(.46+.15*smooth(dep/(.18*w)))*smooth((y-top)/(.045*w))
        mat[top:z,xx,3]=np.maximum(mat[top:z,xx,3],np.rint(255*coverage).astype('uint8'))
    if np.max(abs(receivers[0]-receivers[1]))>15:raise ValueError('separate receiver colours')
    mat[...,:3]=np.rint(np.clip((np.mean(colors,0)-.48*np.mean(receivers,0))/.52,0,255));mat[mat[...,3]==0]=0
    return mat


def geometric_cast(caster):
    """Soft contact shadow derived from lower contour only, never rewrite leg pixels."""
    h,w=caster.shape[:2];a=caster[...,3]>128
    x=np.flatnonzero(a.any(0))
    if len(x)<8:raise ValueError('missing hem support')
    span=x[-1]-x[0]+1
    bottom=h-1-a[::-1,x].argmax(0)
    hem=gaussian_filter1d(np.interp(np.arange(w),x,bottom),max(.7,.006*span))
    depth=(np.arange(h)[:,None]-hem)/span
    gain=smooth((np.arange(w)-x[0])/(.032*span))*smooth((x[-1]-np.arange(w))/(.032*span))
    shadow=np.zeros_like(caster)
    shadow[...,3]=np.rint(255*.27*gain*smooth((depth+.045)/.04)*(1-smooth(depth/.095)))
    shadow[shadow[...,3]>0,:3]=[62,38,57]
    return shadow


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['psd','manifest','out']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--cast',action='store_true')
    p.add_argument('--geometric-cast',nargs='?',const='auto',choices=('auto','skirt','shirt'))
    p.add_argument('--shirt-cast',action='store_true');args=p.parse_args()
    if not (args.cast or args.shirt_cast or args.geometric_cast):p.error('select a shadow method')
    if sum(bool(x) for x in (args.cast,args.shirt_cast,args.geometric_cast))!=1:p.error('choose one shadow method')
    if args.out.exists() and any(args.out.iterdir()):p.error('fresh materials directory required')
    ls,_=read_psd_layers(str(args.psd));man=json.loads(args.manifest.read_text('utf8'));layers={l.name:l.rgba for l in ls};by={m['role']:layers[m['name']] for m in man['layers']}
    cfg=dict(source_sha256=dict(psd=sha(args.psd),manifest=sha(args.manifest)));args.out.mkdir(parents=True,exist_ok=True)
    def image(k,im):
        name=k+'.png';Image.fromarray(im).save(args.out/name);return name
    if args.geometric_cast:
        role=args.geometric_cast
        if role=='auto':role='skirt' if 'skirt' in by else 'shirt'
        if role=='shirt' and 'skirt' in by:p.error('skirt is the lower caster')
        if not {role,'leg_R','leg_L'}<=by.keys():p.error('need caster and both receivers')
        cfg[role+'_cast']=image('geometric_cast',geometric_cast(by[role]))
        cfg['clean_legs_confirmed']=False
    if args.shirt_cast:
        if 'skirt' in by:raise ValueError('use the actual caster; shirt cast requires skirtless full body')
        legs=[by['leg_'+s] for s in 'RL'];cfg['shirt_cast']=image('shirt_cast',shirt_cast(legs,by['shirt']))
        cfg['replace']={'leg_'+s:image('leg_'+s,legs[j]) for j,s in enumerate('RL')};cfg['clean_legs_confirmed']=False
    if args.cast:
        legs=[by['leg_'+s] for s in 'RL'];cfg['skirt_cast']=image('skirt_cast',project(legs,by['skirt']))
        cfg['replace']={'leg_'+s:image('leg_'+s,legs[j]) for j,s in enumerate('RL')};cfg['clean_legs_confirmed']=False
    dump(args.out/'materials.json',cfg)

if __name__=='__main__':main()
