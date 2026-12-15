"""Gate 3: compare native Core geometry with THA4, without tracking or physics."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageDraw
from compare_core import Probe, raster
from facial_geometry import sha


def metrics(core, warped, stop):
    a,b=core[:stop],warped[:stop]
    mse=float(np.mean((a-b)**2))
    u,v=a[...,3]>.5,b[...,3]>.5
    return -10.*float(np.log10(max(mse,1e-12))),float((u&v).sum()/max(1,(u|v).sum()))


def foreground_metrics(core, target, ranges=((0,214),(40,448))):
    """Premultiplied RGBA uint8, per-pose metrics. Never dilute with empty space."""
    import cv2
    scores=[]
    for top,bottom in ranges:
        a,b=core[top:bottom],target[top:bottom]
        mask=cv2.compare(cv2.max(a[:,:,3],b[:,:,3]),25,cv2.CMP_GT)
        count=max(1,4*cv2.countNonZero(mask))
        mse=cv2.norm(a,b,cv2.NORM_L2SQR,mask)/count
        mae=cv2.norm(a,b,cv2.NORM_L1,mask)/count
        x,y=cv2.compare(a[:,:,3],127,cv2.CMP_GT),cv2.compare(b[:,:,3],127,cv2.CMP_GT)
        iou=cv2.countNonZero(x&y)/max(1,cv2.countNonZero(x|y))
        scores.append([float(10*np.log10(255**2/max(mse,1e-12))),mae,iou])
    return scores


def gate(scores):
    a=np.array(scores)
    if a.shape!=(8,2) or not np.isfinite(a).all():raise ValueError('expected eight finite non-neutral pairs')
    psnr,iou=map(float,a.mean(0))
    return dict(mean_psnr_vs_warped_db=psnr,mean_silhouette_iou=iou,automated_pass=psnr>=26.5 and iou>=.955)


def audit(md,anchors,out):
    p=Probe(md)
    indices=[(i,j) for i in (0,2,4) for j in (0,2,4)]
    poses=[dict(ParamAngleX=30-15*j,ParamAngleY=15*i-30,ParamCheek=1.) for i,j in indices]
    p.run(poses)
    if p.d['info']['engine']!='cubism':raise RuntimeError('official Core required')
    scores=[];rows=[];tiles=[]
    with np.load(anchors,allow_pickle=False) as d:
        f=json.loads(str(d['framing_json']))
        if list(d['canvas_wh'])!=[p.cv['w'],p.cv['h']]:raise ValueError('wrong teacher canvas')
        sp=SimpleNamespace(s=f['S'],tx=f['TX'],ty=f['TY'],w=512,h=512)
        stop=min(512,round(f['chin_y']*sp.s+sp.ty+16))
        def paper(a):return a[...,:3]+(1-a[...,3:])*np.array([.28,.39,.43])
        for k,(i,j) in enumerate(indices):
            cur=raster.render(p.d,k,sp,p.atlas).clip(0,1)
            w,m=[d[f'{key}_{i}_{j}'] for key in ('warped','merged')]
            score=metrics(cur,w,stop)
            if (i,j)!=(2,2):scores.append(score)
            rows.append(dict(pose=poses[k],psnr_db=score[0],iou=score[1]))
            # Full 0:512 width so lateral hair, ears and outer crown are never cropped off;
            # Diff x4 compares against the golden-standard THA4 Merged frame (numeric metrics stay on Warped).
            strip=np.hstack([a[:stop] for a in (paper(m),paper(w),paper(cur),4*abs(paper(m)-paper(cur)))])
            tile=Image.fromarray(np.uint8(np.clip(strip,0,1)*255+.5))
            draw=ImageDraw.Draw(tile)
            for col,title in enumerate(['THA4 Merged','THA4 Warped','Cubism Core v9','Diff vs Merged x4']):
                draw.text((col*sp.w+5,4),f'{title}   X{30-15*j:+d} Y{15*i-30:+d}',fill='white')
            tiles.append(np.asarray(tile))
    out.mkdir(exist_ok=True,parents=True)
    fn='tha4_vs_core_9pose.png';Image.fromarray(np.vstack(tiles)).save(out/fn)
    return dict(**gate(scores),anchors_sha256=sha(anchors),roi_y_stop=stop,poses=rows,comparison=fn)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('model-dir','anchors','out'):ap.add_argument('--'+key,type=Path,required=True)
    import gate_policy;gate_policy.add_args(ap)
    a=ap.parse_args();r=audit(a.model_dir,a.anchors,a.out);print(json.dumps(r,indent=2))
    # Soft gate: blocks by default; bypass only after fixing attempts + THA side-by-side comparison.
    gate_policy.enforce([] if r['automated_pass'] else ['tha4_teacher_mismatch'],a.bypass_gate,a.bypass_reason,'tha4_audit')
