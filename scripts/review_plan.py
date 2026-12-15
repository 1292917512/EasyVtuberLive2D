"""Apply reviewed ownership to the normalized canvas, then remeasure all crops. No network."""
import argparse,json
from pathlib import Path
import numpy as np
from p1_parse_color_id import COLOR_ID_PALETTE,load_rgba,save_rgba,render_color_id_overlay,compute_scene_plan
from facial_geometry import sha


def apply(work,cfg):
    path=work/'scene_plan.json';plan=json.loads(path.read_text('utf8'));art=load_rgba(plan['paths']['orig_normalized'])
    if cfg.get('input_sha256')!=plan['input_sha256'] or cfg.get('canvas_wh')!=plan['canvas_wh']:raise ValueError('stale ownership')
    if cfg.get('reviewed') is not True:raise ValueError('review ownership first')
    if sha(Path(plan['paths']['orig_normalized']))!=plan.get('orig_sha256'):raise ValueError('changed normalized art')
    if set(cfg)-{'input_sha256','canvas_wh','reviewed','replace','transbrow','masks','masks_sha256'}:raise ValueError('unknown ownership option')
    mpath=Path(plan['paths']['masks_npz']);fg=art[...,3]>24
    with np.load(mpath) as z:m={k:z[k].astype(bool) for k in COLOR_ID_PALETTE if k in z}
    if 'masks' in cfg:
        source=Path(cfg['masks'])
        if sha(source)!=cfg['masks_sha256']:raise ValueError('mask checksum mismatch')
        with np.load(source) as z:
            for k in m:
                if k not in z:raise ValueError('missing ownership '+k)
                m[k]=z[k].astype(bool)
                if m[k].shape!=fg.shape or (m[k]&~fg).any():raise ValueError('outside silhouette: '+k)
    for role,fn in cfg.get('replace',{}).items():
        if role not in m:raise ValueError('unknown role '+role)
        from PIL import Image
        with Image.open(fn) as image:
            if 'A' not in image.getbands():raise ValueError('replacement needs an explicit alpha mask')
        a=load_rgba(fn)[...,3]
        if a.shape!=fg.shape:raise ValueError('canvas mismatch')
        m[role]=(a>128)&fg
    for role in ('eye','face','mouth'):
        if not m[role].any():raise ValueError('missing reference '+role)
    plan.update(compute_scene_plan(art,m,plan['normalization'],plan['tier']))
    if not all(m['eye_'+s].any() for s in 'RL'):raise ValueError('missing eye')
    if 'transbrow' in cfg:
        if not isinstance(cfg['transbrow'],bool):raise ValueError('transbrow must be boolean')
        plan['transbrow_recommended']=cfg['transbrow']
    plan['ownership_reviewed']=True
    if not (work/'initial_plan.json').exists():
        (work/'initial_plan.json').write_bytes(path.read_bytes());(work/'initial_masks.npz').write_bytes(mpath.read_bytes())
    np.savez_compressed(mpath,**{k:v.astype('uint8') for k,v in m.items()});plan['ownership_sha256']=sha(mpath)
    save_rgba(plan['paths']['overlay_preview'],render_color_id_overlay(art,m));path.write_text(json.dumps(plan,indent=2),'utf8');return plan

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('config',type=Path);a=p.parse_args()
    print(apply(a.work,json.loads(a.config.read_text('utf8')))['macro_boxes_16x9'])
