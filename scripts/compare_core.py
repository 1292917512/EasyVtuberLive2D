"""Paired Core diagnostics using identical poses and viewports. No model writes."""
from pathlib import Path
import json, argparse
from types import SimpleNamespace as NS
import numpy as np
from PIL import Image
import cv2
from itertools import product
import runtime_audit as rt
import raster

class Probe:
    def __init__(self,md):
        self.md=md;name=rt.load(md/'build_report.json')['name']
        self.refs=rt.load(md/(name+'.model3.json'))['FileReferences'];self.mapping=rt.load(md/'roles.json')
        self.atlas=raster.Atlas([np.asarray(Image.open(md/f).convert('RGBA')) for f in self.refs['Textures']])
    def run(self,poses):
        self.d=rt.runtime(self.md/self.refs['Moc'],poses)
        self.idx={self.mapping[m['id']]:j for j,m in enumerate(self.d['meta'])}
        self.cv=self.d['info']['canvas']
    def v(self,k,i):return raster._verts_px(self.d['frames'][i]['dr'][self.idx[k]]['pos'],self.cv,NS(tx=0,ty=0,s=1))
    def alpha(self,roles,i,sp):return raster.render(self.d,i,sp,self.atlas,only={self.idx[r] for r in roles if r in self.idx})[...,3]
    def window(self,roles,sc=1):
        v=np.concatenate([self.v(r,i) for r in roles for i in range(len(self.d['frames']))]);lo=v.min(0);hi=v.max(0);pad=(hi-lo)*.18
        return NS(tx=-sc*(lo[0]-pad[0]),ty=-sc*(lo[1]-pad[1]),s=sc,w=int(sc*(hi-lo+2*pad)[0])+1,h=int(sc*(hi-lo+2*pad)[1])+1)
    def shift(self,k,pt):
        tri=np.array(self.d['meta'][self.idx[k]]['idx']).reshape(-1,3);t=self.v(k,0)[tri]
        # Use actual ArtMesh triangle connectivity, not a Delaunay retriangulation.
        a=np.concatenate([t,np.ones(t.shape[:2]+(1,))],axis=2);ok=abs(np.linalg.det(a))>1e-8
        w=np.r_[pt,1.]@np.linalg.inv(a[ok]);j=np.argmax(w.min(1))
        if w[j].min() < -1e-5:raise ValueError('off mesh probe')
        return np.array([w[j]@self.v(k,i)[tri[ok][j]]-pt for i in range(len(self.d['frames']))])

def neck(p,poses):
    p.run(list(poses.values()));report={};roles=['face_base','neck','collar','shirt','body','ribbon','pendant','ornament','collar_fill']
    for s in [1,4]:
        sp=p.window(['neck'],s);d={}
        for i,k in enumerate(poses):
            a=p.alpha(roles,i,sp)
            st=cv2.connectedComponentsWithStats(np.uint8(a<.5))[2][1:]
            holes=[[round((x-sp.tx)/s,2),round((y-sp.ty)/s,2),int(n)] for x,y,w,h,n in st if x>0 and y>0 and x+w<sp.w and y+h<sp.h and n>1]
            if holes:d[k]=holes
        report[str(s)]=d
    return report

def roots(p):
    p.run([{}]+[dict(ParamAngleX=x,ParamAngleY=y) for x,y in product([-30,0,30],repeat=2)])
    ref='front_hair';sp=p.window([ref]);front=p.alpha([ref],0,sp);d={}
    for k in ['side_hair_R','side_hair_L','ear_R','ear_L']:
        if k not in p.idx:continue
        overlap=(front>.75)&(p.alpha([k],0,sp)>.75);rows,cols=np.nonzero(overlap)
        if len(rows)<4:d[k]={'unmeasured':'no supported overlap'};continue
        pts=[];dist=cv2.distanceTransform(overlap.astype('uint8'),cv2.DIST_L2,5)
        for i in np.array_split(np.unique(rows),3):
            if not len(i):continue
            sub=dist[i];y,x=np.unravel_index(sub.argmax(),sub.shape);pt=[float(x+.5-sp.tx),float(i[y]+.5-sp.ty)]
            pts.append(dict(xy=pt,peak=float(np.linalg.norm(p.shift(k,pt)-p.shift(ref,pt),axis=1).max())))
        d[k]=dict(overlap_px=len(rows),probes=pts)
    return d

def speech(p):
    opens=[i*.005 for i in range(31)]+[i*.1 for i in range(2,11)];report={}
    p.run([{}])
    native='mouth_inner' in p.idx
    inside_role='mouth_inner' if native else 'MouthInside'
    if native:
        mouth=[r for r in p.idx if r in ('MouthGate','mouth_closed','mouth_upper_lip','mouth_lower_lip','mouth_inner','mouth_teeth')]
    else:
        mouth=[r for r in p.idx if r.startswith('Mouth')]
    lips=[r for r in mouth if r not in (inside_role,'MouthGate','mouth_teeth')]
    def areas(k,i):
        t=p.v(k,i)[np.array(p.d['meta'][p.idx[k]]['idx']).reshape(-1,3)];return np.linalg.det(t[:,1:]-t[:,0:1])
    rest={k:areas(k,0) for k in mouth};sp=p.window(mouth,3)
    for f in (-1,0,1):
        samples=[];flip=0
        for j in range(0,len(opens),10):
            seq=opens[j:j+10];p.run([dict(ParamMouthOpenY=o,ParamMouthForm=f) for o in seq])
            for i,o in enumerate(seq):
                a=p.alpha([inside_role],i,sp)*(1-p.alpha(lips,i,sp));samples.append([o,float(a.sum()/9),float(a.max())]);flip+=sum(int((areas(k,i)*rest[k]<0).sum()) for k in mouth)
        report[str(f)]=dict(flips=flip,min_step=float(np.diff(np.array(samples)[:,1]).min()),samples=samples)
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('audit',type=Path);ap.add_argument('out',type=Path);ap.add_argument('models',type=Path,nargs='+');ap.add_argument('--speech',action='store_true');a=ap.parse_args()
    poses=rt.load(a.audit)['review_poses'];data={}
    for md in a.models:
        p=Probe(md);q=data[str(md)]={'neck':neck(p,poses),'roots':roots(p)}
        if a.speech:q['speech']=speech(p)
        a.out.write_text(json.dumps(data,indent=2,allow_nan=False));print(md,q['neck']);del p
