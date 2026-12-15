"""Deterministic synthetic regression for the P1.5 and P3 boundary contracts."""
import io
import numpy as np
import cv2
from PIL import Image
from moc3_writer import pack_atlas
from p15_edges import refine, lower_strip, _topology


def run():
    Y,X=np.mgrid[:172,:212]
    def material(a,c=(105,132,168)):
        img=np.zeros((*a.shape,4),np.uint8);img[a>0,:3]=c;img[...,3]=a;return img
    metrics={}
    # Integrated half-plane ground truth, including nearly vertical, horizontal and periodic edges.
    # A hard 45-degree staircase has *identical* samples at every subpixel offset in (0,1).
    # Require improvement for the original .19 negative case as well as the phase sweep;
    # use the 20% error-reduction target across phases, not a fictitious known subpixel origin.
    ratios={}
    for m,transpose in [(.12,False),(-.28,False),(.5,False),(.78,False),(1.,False),(.28,True)]:
      for phase in (.19,.4,.5,.74,.86):
        d=(X-105)-m*(Y-84)+phase
        sub=(np.arange(64)+.5)/64-.5
        gt=255*np.clip(.5-d[...,None]+m*sub,0,1).mean(2)
        if transpose:gt=gt.T
        a=np.uint8(gt>=127.5)*255;img=material(a);fixed,report=refine(img,'side_hair_R')
        error=lambda t:float(np.abs(t.astype(float)-gt).mean())
        ratio=error(fixed[...,3])/error(a)
        assert ratio<1,(m,phase,ratio,report)
        if phase==.19 and m!=1.:assert ratio<.8,(m,phase,ratio)
        ratios.setdefault(str((m,transpose)),[]).append(round(ratio,5))
        assert np.array_equal(fixed[...,3]>=128,a>=128)
        assert np.array_equal(fixed[a==255,:3],img[a==255,:3])
        assert not fixed[fixed[...,3]==0,:3].any()
        assert np.all(fixed[fixed[...,3]>0,:3]==[105,132,168])
    for k,r in ratios.items():
        assert np.mean(r)<.8,(k,r)
        metrics[k]=dict(mean=round(float(np.mean(r)),5),ratios=r)
    a=np.zeros_like(X,np.uint8);a[20:150,25:180]=255;a[59:118,84:131]=0
    a[15:21,84]=255;a[151:156,30:159]=0
    img=material(a);img[55:80,180]=[0,0,0,20];img[88:125,180]=[255,255,255,18]
    fixed,report=refine(img,'ear_L')
    assert report['repaired']==62,report
    assert _topology(fixed[...,3])==_topology(img[...,3])==(1,1)
    assert np.array_equal(fixed[14:24,79:91],img[14:24,79:91])
    assert (fixed[55:80,180,:3]==[105,132,168]).all()
    dark=material(a,(7,9,10));dark[56:76,180]=[0,0,0,25]
    assert np.array_equal(refine(dark,'front_hair')[0],dark)
    for role in ('mouth_mask','eye_lower_lash_R','iris_R','brow_L','cheek_blush','hair_shadow'):
        assert np.array_equal(refine(img,role)[0],img),role
    thin=np.zeros_like(a);cv2.line(thin,(10,56),(178,103),255,1)
    assert np.array_equal(refine(material(thin),'ponytail')[0],material(thin))
    wh=np.zeros_like(a);cv2.ellipse(wh,(106,85),(65,31),-10,0,360,255,-1)
    strip=lower_strip(material(wh),material(wh*0),material(wh*0),material(np.full_like(a,255)),-10)
    assert not (strip[...,3][wh>0]).any() and (strip[...,3]>0).any()
    # Two neighbouring atlas allocations must never exchange colour. A black source is intentional.
    cells=[]
    for col in [(239,40,16),(15,50,221),(0,0,0)]:
        rgba=material(np.full((16,16),255,np.uint8),col);rgba[6:9,6:9]=0
        cells.append(dict(name=str(col),rgba=rgba,x0=0,y0=0))
    rects,pages,_=pack_atlas(cells,page_size=48)
    stream=io.BytesIO();Image.fromarray(pages[0]).save(stream,'PNG');stream.seek(0);loaded=np.array(Image.open(stream))
    assert np.array_equal(loaded,pages[0])
    for layer,(_,ax,ay,x0,y0,w,h) in zip(cells,rects):
        patch=loaded[ay:ay+h,ax:ax+w];orig=layer['rgba'];color=orig[0,0,:3]
        assert np.array_equal(patch[4:20,4:20,3],orig[...,3])
        assert np.array_equal(patch[4:20,4:20][orig[...,3]>0],orig[orig[...,3]>0])
        assert np.all(patch[4:20,1:4,:3]==color) and not patch[4:20,1:4,3].any()
        assert np.all(patch[11,11,:3]==color) and patch[11,11,3]==0
        # At half a pixel, straight interpolation followed by premultiplication must agree with PM.
        p=patch[6,3:5].astype(float);assert np.allclose(p[:,:3].mean(0)*p[:,3].mean(),(p[:,:3]*p[:,3:]).mean(0))
    return dict(coverage_mae_after_over_before=metrics,matte_repaired=report['repaired'],tip_hole_and_thin='PASS',
                protected_roles='PASS',dark_ink='PASS',lid_strip='PASS',isolated_atlas_roundtrip='PASS')

if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2))
