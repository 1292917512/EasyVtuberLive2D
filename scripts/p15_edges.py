"""P1.5: conservative edge coverage fit and matte decontamination for straight RGBA.

Never blur a layer. Re-estimate coverage only across locally single, near-linear
edges with enough support on both sides. All measurements are in source pixels.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SOLIDS = {'face_base','neck','body','ear_R','ear_L','front_hair','side_hair_R','side_hair_L',
          'back_hair','ponytail','ponytail_R','ponytail_L','long_lock_R','long_lock_L',
          'pendant','ornament','shirt','collar','coat_back','coat_flap_R','coat_flap_L',
          'arm_R','arm_L','hand_R','hand_L','forearm_R','forearm_L','skirt','leg_R','leg_L','ribbon'}
COLOR_ONLY = {'lower_eyelid_skin_R','lower_eyelid_skin_L','hair_accessory','ahoge','accessory'}
K3 = np.ones((3,3),np.uint8)


def _build_simple_point_lut() -> np.ndarray:
    """Precompute exact 256-entry (8-fg, 4-bg) digital topology simple-point LUT."""
    coords = [(0,0),(0,1),(0,2),(1,0),(1,2),(2,0),(2,1),(2,2)]
    lut = np.zeros(256, dtype=bool)
    for code in range(256):
        g = np.zeros((3,3), dtype=np.uint8)
        for bit, (r, c) in enumerate(coords):
            if (code >> bit) & 1:
                g[r, c] = 1
        g[1, 1] = 0
        if ndi.label(g, structure=K3)[1] != 1:
            continue
        bg = 1 - g
        bg[1, 1] = 0
        lab_bg, _ = ndi.label(bg)
        n4 = {int(lab_bg[r, c]) for r, c in ((0,1),(1,0),(1,2),(2,1)) if lab_bg[r, c] > 0}
        if len(n4) == 1:
            lut[code] = True
    return lut


_SIMPLE_LUT = _build_simple_point_lut()


def bleed_cell(cell, radius=3):
    """P3 only: extend pigment inside ONE allocated atlas rectangle, never coverage."""
    a=cell[...,3]; empty=a==0
    if not empty.any() or empty.all():return 0
    # Nearest colour only inside this allocation. Low-alpha decontamination belongs to P1.5.
    dist,(iy,ix)=ndi.distance_transform_edt(empty,return_indices=True)
    y,x=np.nonzero(empty & (dist<=radius))
    cell[y,x,:3]=cell[iy[y,x],ix[y,x],:3]
    return len(y)


def lower_strip(white,lower,upper,skin,angle):
    """Only the band OUTSIDE the sclera, never an opaque duplicate of the white."""
    a=white[...,3]; wh=a>0; ys,xs=np.nonzero(wh)
    if not len(xs):raise ValueError('Empty eye white')
    y,x=np.ogrid[:a.shape[0],:a.shape[1]]; rad=np.deg2rad(angle)
    below=(y-ys.mean())*np.cos(rad)>(x-xs.mean())*np.sin(rad)
    radius=np.clip((xs.max()-xs.min()+1)/66.,1.,4.)
    dist=cv2.distanceTransform(np.uint8(~(wh|(lower[...,3]>0))),cv2.DIST_L2,5)
    zone=below & ~wh & (cv2.dilate(upper[...,3],K3)==0)
    out=np.zeros_like(white);out[...,3]=np.rint(np.clip(radius+.5-dist,0,1)*zone*skin[...,3])
    live=out[...,3]>0;out[live,:3]=skin[live,:3]
    return out


def _repair_matte(src,out):
    # Only a nearly neutral, extreme-colour fringe next to matching opaque material.
    # A dark material or ambiguous edge/outline is not evidence of a black matte.
    a=src[...,3];rgb=src[...,:3];lo=rgb.min(2);hi=rgb.max(2)
    weak=(a>0)&(a<=48)&(cv2.erode(a,K3)==0)
    suspect=weak&((hi<=5)|(lo>=250))
    y,x=np.nonzero(suspect); candidates=len(y)
    if not candidates:return 0,0
    padded=np.pad(src,((2,2),(2,2),(0,0)))
    repaired=0
    for first in range(0,len(y),4096):
        yy,xx=y[first:first+4096],x[first:first+4096]
        dy,dx=np.mgrid[-2:3,-2:3].reshape(2,-1)
        nb=padded[yy[:,None]+2+dy,xx[:,None]+2+dx]
        solid=nb[...,3]>=128
        near=(solid & (dx*dx+dy*dy<=2))
        index=np.argmax(near*nb[...,3],axis=1)
        pigment=nb[np.arange(len(yy)),index,:3].astype(np.int16)
        same=(np.abs(nb[...,:3].astype(np.int16)-pigment[:,None]).max(2)<=26)&solid
        contrast=np.abs(pigment-rgb[yy,xx].astype(np.int16)).min(1)
        ok=near.any(1)&(same.sum(1)>=3)&(contrast>=42)&(~(near&~same).any(1))
        out[yy[ok],xx[ok],:3]=pigment[ok];repaired+=int(ok.sum())
    return candidates,repaired


def _coverage(a):
    # Each patch is 9 scanlines of 15 samples. Avoid tips, junctions, thin strands,
    # non-monotone profiles, soft effects, corners and the original canvas border.
    core=np.uint8(a>=128); boundary=cv2.dilate(core,K3)!=cv2.erode(core,K3)
    dx=cv2.Sobel(a,cv2.CV_16S,1,0);dy=cv2.Sobel(a,cv2.CV_16S,0,1)
    vertical=abs(dx)>=abs(dy);new=a.copy();grid=np.arange(-4,5);offset=np.arange(-7,8)
    for trans in (False,True):
        src=a.T if trans else a;dest=new.T if trans else new
        sel=boundary&(~vertical if trans else vertical)
        yy,xx=np.nonzero(sel.T if trans else sel)
        valid=(xx>=7)&(xx<src.shape[1]-7)&(yy>=4)&(yy<src.shape[0]-4)
        yy,xx=yy[valid],xx[valid]
        for start in range(0,len(xx),2048):
            x=xx[start:start+2048];y=yy[start:start+2048]
            p=src[y[:,None,None]+grid[None,:,None],x[:,None,None]+offset].astype(np.float32)/255
            # Reverse falling/rising edges to the same opaque-left convention.
            p=np.where((p[:,4,0]<p[:,4,-1])[:,None,None],p[:,:,::-1],p)
            ok=((p[:,:,0]>.975)&(p[:,:,-1]<.025)).all(1)
            ok&=(np.diff(p,axis=2).max((1,2))<.035)&(((p>.08)&(p<.92)).sum(2).max(1)<=2)
            # Integral of the alpha profile estimates the continuous crossing.
            z=p.sum(2)-7.5; intercept=z.mean(1); slope=(z*grid).sum(1)/60
            resid=z-intercept[:,None]-slope[:,None]*grid
            rms=np.sqrt(np.mean(resid**2,axis=1))
            # Skip already accurate AA, strong curvature and hard turns even on a solid layer.
            # A perfectly periodic staircase (e.g. 45 degrees) also has zero residual.
            hard=((p<.015)|(p>.985)).all((1,2))
            ok&=((rms>.075)|(hard&(abs(slope)>.08)))&(rms<.35)&(abs(slope)<=1.08)
            ok&=np.abs(resid).max(1)<.65
            ok&=(abs((z[:,0]+z[:,-1])*.5-z[:,4])<=.73)
            # Pixel-area integration along the tangent (8 subrows, exact normal overlap).
            sub=(np.arange(8)+.5)/8-.5
            coverage=np.clip(.5+intercept[:,None]+slope[:,None]*sub,0,1).mean(1)
            old=src[y,x].astype(float)/255;change=np.clip(coverage-old,-.42,.42)
            # Keep the original half-coverage silhouette bit-for-bit.
            value=np.rint(255*(old+change));value=np.where(old>=.5,np.maximum(value,128),np.minimum(value,127))
            value=np.where((old==0)&(value<5),0,value)
            dest[y[ok],x[ok]]=value[ok].astype(np.uint8)
    return new


def _topology(a):
    # 8-connected foreground / 4-connected complement with explicit exterior.
    fg=np.uint8(a>0);bg=np.pad(1-fg,1,constant_values=1)
    return (ndi.label(fg,structure=K3)[1],ndi.label(bg)[1]-1)


def _apply_topology_safe_alpha(orig_a: np.ndarray, target_a: np.ndarray, max_area_drift: float = 0.005) -> np.ndarray:
    """Pointwise (8,4) digital-topology protection so a single non-simple pixel never aborts the whole layer."""
    safe = target_a.copy()
    flips = (orig_a > 0) != (safe > 0)
    if flips.any():
        pfg = np.pad(np.uint8(orig_a > 0), 1, constant_values=0)
        fy, fx = np.nonzero(flips)
        for y, x in zip(fy.tolist(), fx.tolist()):
            py, px = y + 1, x + 1
            code = (
                int(pfg[py-1, px-1])
                | (int(pfg[py-1, px]) << 1)
                | (int(pfg[py-1, px+1]) << 2)
                | (int(pfg[py, px-1]) << 3)
                | (int(pfg[py, px+1]) << 4)
                | (int(pfg[py+1, px-1]) << 5)
                | (int(pfg[py+1, px]) << 6)
                | (int(pfg[py+1, px+1]) << 7)
            )
            if _SIMPLE_LUT[code]:
                pfg[py, px] ^= 1
            else:
                safe[y, x] = 0 if orig_a[y, x] == 0 else max(1, min(int(orig_a[y, x]), 4))
    area = max(1.0, float(orig_a.sum()) / 255.0)
    diff = safe.astype(np.float32) - orig_a.astype(np.float32)
    drift = abs(float(diff.sum()) / 255.0) / area
    if drift > max_area_drift * 0.96:
        scale = (max_area_drift * 0.92) / drift
        scaled = np.rint(orig_a.astype(np.float32) + diff * scale)
        scaled = np.where(orig_a >= 128, np.maximum(scaled, 128.0), np.minimum(scaled, 127.0))
        scaled = np.where(safe > 0, np.maximum(scaled, 1.0), 0.0)
        safe = scaled.astype(np.uint8)
    return safe


def refine(im,role):
    """Returns a new RGBA array and evidence for one tight crop; never edits the input."""
    dst=im.copy();a=im[...,3];info={'policy':'preserve','suspect':0,'repaired':0,'alpha_changed':0,'review':[]}
    if role not in SOLIDS|COLOR_ONLY:return dst,info
    info['policy']='contour+rgb' if role in SOLIDS else 'rgb_only'
    info['suspect'],info['repaired']=_repair_matte(im,dst)
    if info['suspect']>info['repaired']:info['review'].append('ambiguous_matte_or_ink')
    if role in SOLIDS and min(a.shape)>=15:
        target=_apply_topology_safe_alpha(a,_coverage(a));diff=target.astype(np.int16)-a
        if diff.any():
            area=max(1.,a.sum()/255);drift=abs(float(diff.sum())/255)/area
            info['area_drift']=round(drift,7)
            if drift>.005 or _topology(a)!=_topology(target) or not np.array_equal(a>=128,target>=128):
                info['review'].append('coverage_rejected_area_or_topology')
            else:
                # New antialiased edge samples inherit the colour on the opaque side, never transparent black.
                add=(target>0)&(a==0)
                if add.any():
                    iy,ix=ndi.distance_transform_edt(a<128,return_distances=False,return_indices=True)
                    dst[add,:3]=dst[iy[add],ix[add],:3]
                dst[...,3]=target;dst[target==0]=0
                info['alpha_changed']=int(np.count_nonzero(diff))
    return dst,info


def _compare(before,after,where,path):
    # Reproducible, bounded evidence: highest density of edits, not a random good-looking crop.
    score=cv2.boxFilter(where.astype(np.float32),-1,(65,65),normalize=False,borderType=cv2.BORDER_CONSTANT)
    y,x=np.unravel_index(np.argmax(score),score.shape);y=max(0,int(y)-64);x=max(0,int(x)-64)
    def cell(im,bg):
        patch=im[y:y+128,x:x+128].astype(np.float32);a=patch[...,3:]/255
        return np.uint8(np.clip(patch[...,:3]*a+bg*(1-a),0,255))
    tile=np.vstack([np.hstack([cell(im,bg) for im in (before,after)]) for bg in (20,235)])
    Image.fromarray(cv2.resize(tile,None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST)).save(path)
    return [x,y]


def refine_package(psd,manifest,out_dir,tag,orig,export_400=True,only=None,reuse_refined=None,tiles_only=None):
    from psd_packager import read_psd_layers,write_psd,validate_manifest,composite_ps, _read_psd_binary
    from p1_core_ops import alpha_bbox
    from p1_qc_gate import run_qc_gate
    from facial_geometry import sha
    start=time.monotonic();src=Path(psd);man=Path(manifest);out=Path(out_dir)
    if not Path(orig).is_file():raise FileNotFoundError(orig)
    m=json.loads(man.read_text(encoding='utf-8-sig'))
    had_edge_stage=bool((m.get('meta') or {}).get('edge_stage'))
    if had_edge_stage and not reuse_refined:raise ValueError('Already refined; always restart from raw P1')
    if reuse_refined and not only:raise ValueError('--reuse-refined requires --only <changed_roles>')
    if Path(tag).name!=tag or not tag:raise ValueError('tag must be a filename stem')
    files={'psd':out/(tag+'.psd'),'manifest':out/('layers_manifest_'+tag+'.json'),'composite':out/(tag+'_closed_mouth_composite.png')}
    if out.resolve() in (src.parent.resolve(),man.parent.resolve()):raise ValueError('Use a different output directory')
    if any(f.resolve() in {src.resolve(),man.resolve(),Path(orig).resolve()} for f in files.values()):raise ValueError('output overlaps input')
    layers,wh=read_psd_layers(str(src));errors=validate_manifest(m,layers)
    if errors or list(wh)!=m['canvas']:raise ValueError(str(errors or 'canvas mismatch'))
    if only and set(only)-{i['role'] for i in m['layers']}:raise ValueError('unknown role in --only')
    prev_layers=None;prev_path=None
    if reuse_refined:
        prev_path=Path(reuse_refined)
        if not prev_path.is_file():raise FileNotFoundError(prev_path)
        if any(f.resolve()==prev_path.resolve() for f in files.values()):raise ValueError('output overlaps --reuse-refined')
        prev_layers,prev_wh=read_psd_layers(str(prev_path))
        if list(prev_wh)!=m['canvas'] or len(prev_layers)!=len(layers):
            raise ValueError('--reuse-refined canvas or layer count mismatch')
    review=out/'edges';review.mkdir(parents=True,exist_ok=True)
    entries=[]
    for i,(layer,md) in enumerate(zip(layers,m['layers'])):
        r=md['role'];bb=alpha_bbox(layer.rgba)
        if bb is None:raise ValueError('empty layer '+r)
        if layer.visible!=md['visible_default'] or bool(layer.clipping)!=bool(md.get('clip_to')):raise ValueError('state mismatch '+layer.name)
        if only and r not in only:
            if prev_layers is not None:
                pl=prev_layers[i]
                if pl.name!=layer.name or pl.visible!=layer.visible or bool(pl.clipping)!=bool(layer.clipping) or pl.opacity!=layer.opacity:
                    raise ValueError(f'--reuse-refined layer metadata mismatch at {layer.name}')
                if alpha_bbox(pl.rgba) is None:raise ValueError('empty layer in --reuse-refined: '+r)
                layer.rgba=pl.rgba.copy()
                md['bbox_xyxy']=alpha_bbox(layer.rgba)
                entries.append(dict(role=r,name=layer.name,policy='reused_refined'));continue
            entries.append(dict(role=r,name=layer.name,policy='not_selected'));continue
        if prev_layers is not None and had_edge_stage and np.array_equal(layer.rgba,prev_layers[i].rgba):
            raise ValueError(f'Already refined: selected --only role {r} is identical to --reuse-refined')
        x,y,u,v=bb;x=max(0,x-8);y=max(0,y-8);patch=layer.rgba[y:v+8,x:u+8]
        fixed,stat=refine(patch,r);stat.update(role=r,name=layer.name)
        changed=(fixed!=patch).any(2)
        if changed.any() or stat['review']:
            fn=review/f'{i:03d}_ab.png';xy=_compare(patch,fixed,changed if changed.any() else patch[...,3]>0,fn)
            stat['ab']=fn.name;stat['crop_origin']=[x+xy[0],y+xy[1]]
            patch[:]=fixed
            md['bbox_xyxy']=alpha_bbox(layer.rgba)
        entries.append(stat)
    del prev_layers
    stamp={'version':'8.5','raw_psd_sha256':sha(src),'raw_manifest_sha256':sha(man)}
    if prev_path is not None:
        stamp['reused_refined_psd_sha256']=sha(prev_path)
        stamp['refined_only']=sorted(set(only))
    m.setdefault('meta',{})['edge_stage']=stamp;m['psd']=files['psd'].name
    errors=validate_manifest(m,layers)
    if errors:raise ValueError(str(errors))
    write_psd(str(files['psd']),layers)
    files['manifest'].write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf8')
    import hashlib
    def signature(layer):
        return (layer.name,layer.opacity,bool(layer.visible),bool(layer.clipping),hashlib.sha256(layer.rgba).hexdigest())
    expected=[signature(l) for l in layers]
    Image.fromarray(composite_ps(layers)).save(files['composite']);del layers
    reread,wh2=_read_psd_binary(str(files['psd']))
    if tuple(wh2)!=tuple(wh) or expected!=[signature(l) for l in reread]:
        raise ValueError('P1.5 PSD roundtrip changed pixels or layer state')
    polish_sec=round(time.monotonic()-start,3)
    eff_tiles_only=tiles_only if tiles_only is not None else (only if prev_path is not None else None)
    pkg={k:str(p) for k,p in files.items()}
    qc=run_qc_gate(pkg['psd'],pkg['manifest'],str(orig),str(out/'qc'),export_400=export_400,tiles_only=eff_tiles_only,preloaded=(reread,wh2))
    del reread
    report=dict(**stamp,package=pkg,psd_sha256=sha(files['psd']),layers=entries,review_required=True,
                elapsed_sec=round(time.monotonic()-start,3),polish_sec=polish_sec,roundtrip=True,
                changed_alpha_px=sum(r.get('alpha_changed',0) for r in entries),
                repaired_rgb_px=sum(r.get('repaired',0) for r in entries),
                review_layers=[r['name'] for r in entries if r.get('review')],
                qc_pass=qc['pass'],qc_errors=qc['all_errors'],
                rest_psnr_db=qc['rest_composite_psnr_db'],qc_report=str(out/'qc/qc_report.json'),edge_report=str(review/'report.json'))
    (review/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return {k:v for k,v in report.items() if k!='layers'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('psd','manifest','out-dir','tag','orig'):parser.add_argument('--'+key,required=True)
    parser.add_argument('--only',nargs='+',help='refine selected roles only; copy remaining layers unmodified (or from --reuse-refined)')
    parser.add_argument('--reuse-refined',default=None,help='inherit unselected layers from a previously P1.5-refined PSD (requires --only)')
    parser.add_argument('--tiles-only',nargs='+',default=None,help='export 400%% QC tiles only for selected roles (defaults to --only when --reuse-refined is set; pass "all" for full tiles)')
    parser.add_argument('--no-400',action='store_true')
    import gate_policy;gate_policy.add_args(parser)
    args=vars(parser.parse_args());args['export_400']=not args.pop('no_400')
    bypass,reason=args.pop('bypass_gate'),args.pop('bypass_reason');gate_policy.validate(bypass,reason)
    result=refine_package(**args);print(json.dumps(result,ensure_ascii=False,indent=2))
    gate_policy.enforce(result['qc_errors'],bypass,reason,'p15_edges / P1 QC')
