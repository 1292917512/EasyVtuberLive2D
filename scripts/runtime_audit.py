"""Runtime acceptance evidence. Runs only on a user-provided Core; not equivalent to VTS."""
import argparse, json, os, subprocess, tempfile, shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import raster
from env_doctor import find_cubism_core_js
from p3_verifier import verify_model_dir
from facial_geometry import sha


def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))


def runtime(moc,poses):
    js=find_cubism_core_js()
    if not js or not shutil.which('node'):raise RuntimeError('Node and licensed CUBISM_CORE required; Python geometry alone is not final verification')
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/'poses.json';dest=Path(tmp)/'dump.json';src.write_text(json.dumps(poses))
        subprocess.run(['node',Path(__file__).with_name('core_dump.cjs'),moc,src,dest],env=dict(os.environ,CUBISM_CORE=js),check=True,timeout=150,stdout=subprocess.DEVNULL)
        d=load(dest)
    if d['info']['consistency']!=1 or not d['info']['loaded'] or len(d['frames'])!=len(poses):raise ValueError('inconsistent Core result')
    return d


def audit(md,composite,out):
    out.mkdir(exist_ok=True,parents=True)
    build=load(md/'build_report.json');name=build['name'];mapping=load(md/'roles.json');refs=load(md/(name+'.model3.json'))['FileReferences']
    failures=[];structure=verify_model_dir(str(md))
    if not structure['pass']: failures.extend(structure['errors'])
    poses={'rest':{},'blink':{'ParamEyeLOpen':0,'ParamEyeROpen':0},'smile':{'ParamEyeLOpen':0,'ParamEyeROpen':0,'ParamEyeRSmile':1,'ParamEyeLSmile':1}}
    for o in (.75,.5,.375,.25,.125):poses[f'eye{o}']=dict(ParamEyeROpen=o,ParamEyeLOpen=o)
    for o in (.025,.05,.075,.1,.15,.25,.5,.75,1):poses[f'mouth{o}']={'ParamMouthOpenY':o}
    for sign in (-1,1):
        poses[f'wink{sign}']={'ParamEyeROpen' if sign==1 else 'ParamEyeLOpen':0,'ParamEyeBallX':sign}
        poses[f'lean{sign}']=dict(ParamAngleZ=sign*30,ParamAngleY=sign*30,ParamAngleX=sign*30,ParamBodyAngleZ=sign*9,ParamBodyAngleX=sign*9,ParamBreath=1,ParamEyeROpen=0,ParamEyeLOpen=0)
        poses[f'hem{sign}']=dict(ParamSkirtSwing1=sign,ParamSkirtSwing2=sign,ParamSleeve1=sign,ParamSleeve2=sign,ParamRibbonSwing=sign,ParamBowTipL=-sign)
        for j in (-1,0,1):poses[f'hair{sign}_{j}']=dict(ParamHairSide1=sign,ParamHairSide2=sign,ParamHairFront1=j,ParamHairFront2=j,ParamAngleX=sign*25)
    for i in (-1,0,1):
        for j in (-1,0,1):poses[f'split{i}_{j}']=dict(ParamHairSide1=i,ParamHairSide2=i,ParamHairFront1=j,ParamHairFront2=j)
    # The same two ears can move *against* pitch while the bangs swing.
    for sign in (-1,1):
        poses[f'root{sign}']=dict(ParamAngleY=-25,ParamAngleX=15*sign,ParamEarTwitchL=sign,ParamEarTwitchR=-sign,ParamHairSide1=-sign,ParamHairFront1=sign)
    shirt_cast=any(v.startswith('ShirtCast_') for v in mapping.values())
    if 'shirt' in mapping.values() or 'body' in mapping.values():
        from itertools import product
        for x,y,z in product((-1,1),repeat=3):
            poses[f'body{x}_{y}_{z}']=dict(ParamBodyAngleX=10*x,ParamBodyAngleY=10*y,ParamBodyAngleZ=10*z,ParamBreath=1,ParamSleeve1=-z,ParamSleeve2=-z,ParamAngleX=30*x,ParamAngleY=30*y,ParamAngleZ=30*z)
    dump=runtime(md/refs['Moc'],list(poses.values()));meta=dump['meta'];frames=dump['frames'];cv=dump['info']['canvas']
    if dump['info'].get('engine')!='cubism': failures.append('nonstandard_core')
    names=[mapping[m['id']] for m in meta];ni={n:i for i,n in enumerate(names)}; atlas=raster.Atlas([np.array(Image.open(md/t).convert('RGBA')) for t in refs['Textures']])
    full=SimpleNamespace(tx=0,ty=0,s=1,w=int(cv['w']),h=int(cv['h']))
    def verts(j,r):return raster._verts_px(frames[j]['dr'][ni[r]]['pos'],cv,full)
    def area(roles,pad=.1,scale=1):
        v=np.concatenate([verts(j,r) for r in roles for j in range(len(frames))]);lo=v.min(0);hi=v.max(0);margin=(hi-lo)*pad
        return SimpleNamespace(tx=-scale*(lo[0]-margin[0]),ty=-scale*(lo[1]-margin[1]),w=int(scale*(hi[0]-lo[0]+2*margin[0]))+1,h=int(scale*(hi[1]-lo[1]+2*margin[1]))+1,s=scale)
    def image(key,sp,roles=None):
        only=None if roles is None else {ni[k] for k in roles};return raster.render(dump,list(poses).index(key),sp,atlas,only=only)
    def paper(pm):return np.uint8(np.clip(pm[...,:3]+np.float32([.2,.65,.56])*(1-pm[...,3:]),0,1)*255+.5)
    def sheet(label,sp,keys,cols):
        tiles=[paper(image(k,sp)) for k in keys]
        while len(tiles)%cols:tiles.append(np.zeros_like(tiles[0]))
        Image.fromarray(np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)])).save(out/(label+'.png'))
    rest=image('rest',full);ref=np.asarray(Image.open(composite).convert('RGBA'),np.float32)/255
    ref[...,:3]*=ref[...,3:];psnr=round(-10*np.log10(max(1e-12,float(np.mean((rest-ref)**2)))),2)
    Image.fromarray(paper(rest)).save(out/'rest.png');del rest,ref
    if psnr<28:failures.append('check_render_vs_psd')
    lash={};leak={};leg={};hook_clear={}
    import cv2
    for s in 'RL':
        lid='eye_upper_lash_'+s;ap='aperture_'+s;eye=['eye_white_'+s,'iris_'+s];hk='outer_corner_hook_'+s
        if any(meta[ni[r]]['masks']!=[ni[ap]] for r in eye):failures.append('eye_clip_'+s)
        sp=area([lid,ap]+([hk] if hk in ni else []));baseline=image('rest',sp,[lid])[...,3].sum()
        for k in ('blink','smile','lean-1','lean1'):
            leak[k+s]=float(image(k,sp,eye)[...,3].max())
            if leak[k+s]>.05:failures.append('eye_leak_'+k+s)
            if k in ('blink','smile'):
                lash[k+s]=float(image(k,sp,[lid])[...,3].sum()/max(.001,baseline))
                if not .75<=lash[k+s]<=1.25:failures.append('lash_area_'+k+s)
        if hk in ni:
            up_cl=np.uint8(np.clip(image('blink',sp,[lid])[...,3]*255+.5,0,255))
            hk_cl=np.uint8(np.clip(image('blink',sp,[hk])[...,3]*255+.5,0,255))
            # C+ gate: closed outer-corner hook must not spike below closed lid baseline or flip above it
            up_ys,up_xs=np.nonzero(up_cl>=80)
            hk_ys,hk_xs=np.nonzero(hk_cl>=80)
            if len(up_ys) and len(hk_ys):
                up_w=max(8,int(up_xs.max()-up_xs.min()+1))
                tol_px=max(5,int(round(0.06*up_w)))
                over_down=max(0,int(hk_ys.max())-int(up_ys.max())-tol_px)
                over_up=max(0,int(up_ys.min())-int(hk_ys.min())-tol_px)
                hook_clear[s]=dict(over_down_px=over_down,over_up_px=over_up,tol_px=tol_px)
                if over_down>0 or over_up>0:failures.append('outer_hook_protrusion_'+s)
        r='leg_'+s
        if r in ni:
            leg[s]=float(max(np.abs(verts(j,r)-verts(0,r)).max() for j in range(len(frames))))
            if leg[s]>.01:failures.append('leg_drift_'+s)
            cast='SkirtCast_'+s
            if 'skirt' in ni and cast in ni and meta[ni[cast]]['masks']!=[ni[r]]:failures.append('wrong_cast_receiver_'+s)
    native_mouth = (build.get('mouth_mode') == 'native_cels') or ('mouth_inner' in ni)
    inside_key = 'mouth_inner' if native_mouth else 'MouthInside'
    if native_mouth:
        overlay = [n for n in ('mouth_closed','mouth_upper_lip','mouth_lower_lip') if n in ni]
        bad_refs = ('eye_closed_','eye_smile_','mouth_mask')
    else:
        overlay = [n for n in names if n.startswith('Mouth') and n not in ('MouthInside','MouthGate')]
        bad_refs = ('eye_closed_','eye_smile_','mouth_closed')
    if meta[ni[inside_key]]['masks']!=[ni['MouthGate']]:failures.append('mouth_mask')
    if 'mouth_teeth' in ni and meta[ni['mouth_teeth']]['masks']!=[ni['MouthGate']]:failures.append('mouth_teeth_mask')
    if any(n.startswith(bad_refs) for n in names):failures.append('reference_layer_in_runtime')
    sp=area(['MouthGate',inside_key],.05,2);mouth={}
    for k in ['rest']+[k for k in poses if k.startswith('mouth')]:
        val=image(k,sp,[inside_key])[...,3]*(1-image(k,sp,overlay)[...,3]);mouth[k]=[float(val.sum()/4),float(val.max())]
    if mouth['rest'][1]>.05 or mouth['mouth1'][0]<1:failures.append('mouth_closure_or_opening')
    if min(np.diff([x[0] for x in mouth.values()]))<-.5:failures.append('nonmonotonic_mouth')
    seams={}
    if hook_clear:seams['outer_hook_clear_2px']=hook_clear
    if 'neck' in ni and ('shirt' in ni or 'body' in ni):
        neck_space=area(['neck'],.18)
        for k in ['lean-1','rest','lean1']+[n for n in poses if n.startswith('body')]:
            r=['face_base','neck','collar','shirt','body','ribbon','pendant','ornament','collar_fill']
            a=image(k,neck_space,[n for n in r if n in ni])[...,3]
            st=cv2.connectedComponentsWithStats(np.uint8(a<.5))[2][1:]
            holes=sum(int(n) for x,y,w,h,n in st if x>0 and y>0 and x+w<a.shape[1] and y+h<a.shape[0] and n>1)
            seams['neck_'+k]=holes
            if holes:failures.append('review_neck_gap_'+k)
        # Ornament-off backing continuity check (detects pinholes/cutouts hidden behind all movable ornaments/widgets)
        orn_keys=[k for k in ('pendant','ornament','ribbon') if k in ni]
        if orn_keys:
            under_roles=[n for n in ('face_base','neck','collar','shirt','body','collar_fill','skirt','coat_flap_R','coat_flap_L','arm_R','arm_L') if n in ni]
            enclosed_under_orn=0
            for orn_key in orn_keys:
                orn_sp=area([orn_key],.08)
                orn_a=image('rest',orn_sp,[orn_key])[...,3]>.5
                base_a=image('rest',orn_sp,under_roles)[...,3]
                st_o=cv2.connectedComponentsWithStats(np.uint8(base_a<.06))[2][1:]
                for x0,y0,ww,hh,cnt in st_o:
                    if x0>0 and y0>0 and x0+ww<base_a.shape[1] and y0+hh<base_a.shape[0] and cnt>1:
                        if orn_a[y0:y0+hh,x0:x0+ww].any():
                            enclosed_under_orn+=int(cnt)
            seams['ornament_off_enclosed_holes']=enclosed_under_orn
            if enclosed_under_orn>0:failures.append('ornament_backing_hole')
    if shirt_cast:
        body=['rest']+[k for k in poses if k.startswith(('body','lean'))]
        seams['shirt_cast']={}
        for side in 'RL':
            cast='ShirtCast_'+side;leg_role='leg_'+side
            if not {cast,leg_role,'shirt'}<=ni.keys() or meta[ni[cast]]['masks']!=[ni[leg_role]]:
                failures.append('wrong_cast_receiver_'+side);continue
            roi=area([cast],.05);leaks=[];coverage=[];travel=[]
            for k in body:
                a=image(k,roi,[cast])[...,3];receiver=image(k,roi,[leg_role])[...,3]
                leaks.append(int(((a>.01)&(receiver==0)).sum()));coverage.append(int((a>.01).sum()))
                travel.append(float(abs(verts(list(poses).index(k),cast)-verts(0,cast)).max()))
            seams['shirt_cast'][side]=dict(outside=sum(leaks),min_overlap=min(coverage),peak_travel=max(travel))
            if sum(leaks) or not min(coverage) or max(travel)<.01:failures.append('shirt_projection_'+side)
        sheet('hem',area(['ShirtCast_R','ShirtCast_L'],.15,.8),body,3)
    if {'skirt','leg_R','leg_L'}<=ni.keys():
        hem=area(['skirt'],.25);casts=[r for r in ni if r.startswith('SkirtCast_')]
        for k in ('hem-1','rest','hem1'):
            a=image(k,hem,['skirt'])[...,3];legs=image(k,hem,['leg_R','leg_L']);skin=image(k,hem,['leg_R','leg_L']+casts)
            if casts and ((image(k,hem,casts)[...,3]>.01)&(legs[...,3]==0)).any():failures.append('projection_outside_leg')
            edge=len(a)-1-(a[::-1]>.5).argmax(0);delta=np.arange(len(a))[:,None]-edge
            scale=max(.25,edge.size/1230);valid=(skin[...,3]>.98)&(a<.02)&(delta>3*scale)&(delta<18*scale)
            seams['hem_light_fraction_'+k]=round(float((skin[...,1][valid]>.85).mean()),4) if valid.any() else None
        seams['cast_count']=len(casts)
    sheet('eyes',area(['eye_upper_lash_R','eye_upper_lash_L','aperture_R','aperture_L']),['rest','eye0.75','eye0.5','eye0.375','eye0.25','eye0.125','blink','smile','wink-1','wink1'],2)
    sheet('mouth',sp,list(mouth),5)
    if 'front_hair' in ni:sheet('hair',area(['front_hair'],.03,.66),[k for k in poses if k.startswith('hair')],3)
    if 'front_hair' in ni:sheet('hair_split',area(['front_hair'],.03,.66),[k for k in poses if k.startswith('split')],3)
    if 'neck' in ni:sheet('neck',area(['neck'],.15),['lean-1','rest','lean1'],3)
    if 'skirt' in ni:sheet('hem',area(['skirt'],.28,.6),['hem-1','rest','hem1'],3)
    report=dict(model=name,moc_sha256=sha(md/refs['Moc']),core=dump['info']['core_version'],geometry=structure,static_pm_psnr=psnr,leg_drift_px=leg,lash_ratio=lash,closed_eye_alpha=leak,mouth_area_peak=mouth,review_poses=poses,preview_only=build.get('preview_only',True),failures=failures,automated_pass=not failures,release_approved=False,manual_review='required')
    from package_vts import inventory
    # Two filters, same poses/UV and final PNG. Use real native-space closeups,
    # not a magnification of an already composited low-resolution preview.
    windows=[]
    for side in 'RL':
        lid='aperture_'+side
        for key,role,zone in [('eye0.5',lid,'lid'),('root1','ear_'+side,'root'),
                              ('root-1','ear_'+side,'root'),('hair1_-1','side_hair_'+side,'lock')]:
            if role not in ni:continue
            v=verts(list(poses).index(key),role);lo=v.min(0);hi=v.max(0);center=(lo+hi)*.5
            if zone=='root':
                center[1]=lo[1]+.72*(hi[1]-lo[1]);center[0]+= (.24 if side=='R' else -.24)*(hi[0]-lo[0])
            if zone=='lock':center[1]=lo[1]+.78*(hi[1]-lo[1])
            if zone=='lid':center[1]+=.23*(hi[1]-lo[1])
            scale=4;sp=SimpleNamespace(tx=-(round(center[0])-96)*scale,ty=-(round(center[1])-72)*scale,s=scale,w=192*scale,h=144*scale)
            windows.append((key,role,sp,paper(image(key,sp))))
    del atlas
    atlas=raster.Atlas([np.array(Image.open(md/t).convert('RGBA')) for t in refs['Textures']],straight=True)
    edge_samples=[]
    for i,(key,role,sp,pre) in enumerate(windows):
        straight=paper(image(key,sp));diff=np.abs(pre.astype(np.int16)-straight).max(2)
        fn=f'filter_{i:02d}.png';Image.fromarray(np.hstack([pre,straight])).save(out/fn)
        edge_samples.append(dict(role=role,pose=key,file=fn,scale=sp.s,delta_gt18=int((diff>18).sum()),peak=int(diff.max())))
    report['filter_samples']=edge_samples
    report['edge_stage']=build.get('edge_stage')
    report['atlas_filter']=build.get('atlas_filter')
    if not report['edge_stage']:report['manual_review']='required: no P1.5 source record, review only'
    if not report['atlas_filter']:report['manual_review']='required: legacy atlas, review only'
    report['workflow']=build.get('workflow');report['source_sha256']=build.get('source_sha256')
    report['composite_sha256']=sha(Path(composite));report['build_sha256']=sha(md/'build_report.json');report['roles_sha256']=sha(md/'roles.json')
    report['files']=inventory(md)
    report['seams']=seams
    (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(name,psnr,failures,report['preview_only']);return report

if __name__=='__main__':
    import gate_policy
    p=argparse.ArgumentParser();p.add_argument('--model-dir',type=Path,required=True);p.add_argument('--composite',type=Path,required=True);p.add_argument('--out',type=Path,required=True);gate_policy.add_args(p);a=p.parse_args()
    gate_policy.enforce(audit(a.model_dir,a.composite,a.out)['failures'],a.bypass_gate,a.bypass_reason,'runtime_audit')
