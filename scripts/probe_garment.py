"""Supplemental independent Core checks. No acceptance flags or input modifications."""
from compare_core import Probe,rt,np,NS,cv2,Path,json,argparse


def check(md,poses):
    p=Probe(md);p.run(list(poses.values()));sp=p.window(['neck']);issues={}
    for i,k in enumerate(poses):
        roles=['face_base','neck','collar','shirt','ribbon','collar_fill']
        combined=p.alpha(roles,i,sp)
        n,lab,st,_=cv2.connectedComponentsWithStats(np.uint8(combined<.5))
        for j,(x,y,w,h,num) in enumerate(st[1:],1):
            if not (num>1 and x>0 and y>0 and x+w<sp.w and y+h<sp.h):continue
            q=lab==j;all_layers=p.alpha(p.idx,i,sp)
            pieces={r:float(p.alpha([r],i,sp)[q].max()) for r in roles if r in p.idx}
            issues.setdefault(k,[]).append(dict(px=int(num),min_subset=float(combined[q].min()),min_composite=float(all_layers[q].min()),peak_by_part=pieces))
    body={k:i for i,k in enumerate(poses) if k=='rest' or k.startswith('body')}
    garment={}
    for side in 'RL':
        leg='leg_'+side;v=p.v(leg,0);x,y=v.min(0);r,b=v.max(0);width=r-x
        area=NS(tx=-round(x-width*.2),ty=-round(y-width*.2),s=1,w=int(1.4*width),h=int(width))
        visible=p.alpha([leg],0,area)>.5;root=visible.argmax(0);xx=np.arange(area.w)
        # Measure the topmost alpha>0.5 samples that should remain hidden, not the whole thigh.
        cap=(visible.any(0))&(root<root[visible.any(0)].min()+.15*width)
        shirt0=p.alpha(['shirt'],0,area);depth=cv2.distanceTransform(np.pad((shirt0>.95).astype('uint8'),1),cv2.DIST_L2,5)[1:-1,1:-1]
        cols=xx[cap&(depth[root,xx]>2)]
        if not len(cols):raise ValueError('measure leg top manually')
        by={};motion=[]
        for k,i in body.items():
            sh=p.alpha(['shirt'],i,area);by[k]=int((sh[root[cols],cols]<.5).sum())
            motion.append(float(abs(p.v(leg,i)-p.v(leg,0)).max()))
        garment[side]=dict(columns=len(cols),exposed_top_columns=by,drift=max(motion))
    return dict(holes=issues,hem=garment)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('audit',type=Path);ap.add_argument('out',type=Path);ap.add_argument('models',type=Path,nargs='+');a=ap.parse_args()
    poses=rt.load(a.audit)['review_poses'];out={}
    for md in a.models:
        out[str(md)]=check(md,poses);a.out.write_text(json.dumps(out,indent=2));print(md,[(k,max(t['exposed_top_columns'].values())) for k,t in out[str(md)]['hem'].items()]);
