"""Non-rigid motion parents sampled in the teacher viewport. No RGB or source paths stored."""
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
from v9_head_distiller import backward_to_dense_forward_512,local_untangle_grid

def capture(poser,image,pp,framing,zero):
    import torch
    # Positive model angles rotate clockwise in screen space. Positive teacher roll is CCW.
    turns=[-1.,-.5,0.,.5,1.];roll=np.linspace(-1.,1.,9).tolist();breath=[0.,.5,1.]
    axes={'HeadZ':[{'neck_z':-z} for z in roll],
          'BodyRoot':[{'body_y':-x,'body_z':-z} for z in turns for x in turns],
          'UpperBody':[{'breathing':b} for b in breath]}
    # Store one common field at each key (stride 4 in teacher pixels); 4K authoring stays in canvas units.
    data=dict(roll=roll,turns=turns,breath=breath,stride=4,framing=framing,poses=axes,fields={})
    for name,poses in axes.items():
        fields=[]
        for params in poses:
            if any(params.values()):
                pose=image.new_zeros((1,pp.get_parameter_count()))
                for k,v in params.items():pose[0,pp.get_parameter_index(k)]=v
                grid=poser.get_posing_outputs(image,pose)[3][0].cpu().numpy()*256.
                flow=backward_to_dense_forward_512(grid-zero,1.85 if name=='HeadZ' else 1.95)
            else:flow=np.zeros_like(zero)
            fields.append(np.round(flow[:,::4,::4].astype(float),5).tolist())
        data['fields'][name]=fields
    data['interaction']=interaction(poser,image,pp,zero)
    return data

def interaction(poser,image,pp,zero):
    """Residual of the *composed inverse maps*, not a sum of actor translations.

    Each isolated group is an exact identity residual. Combined anchors observe the
    cross terms the independent head/body parents cannot represent. Keep only
    low-frequency, foreground-supported corrections in output coordinates.
    """
    import cv2,itertools
    controls=['head_y','head_x','neck_z','body_y','body_z']
    samples=list(itertools.product((-1.,0.,1.),repeat=5))
    # Cubism's first parameter varies fastest.
    samples=[a[::-1] for a in samples]
    def evaluate(a):
        pose=image.new_zeros((1,pp.get_parameter_count()))
        for key,val,sign in zip(controls,a,(-1,1,-1,-1,-1)):pose[0,pp.get_parameter_index(key)]=val*sign
        result=poser.get_posing_outputs(image,pose)
        flow=result[3][0].cpu().numpy()*256.-zero
        alpha=(result[0][0,3].cpu().numpy()+1)*.5
        return flow,alpha
    def split(a):
        x,y,z,b,r=a
        return [(0.,0.,0.,b,r),(0.,0.,z,0.,0.),(x,y,0.,0.,0.)]
    basis={a:evaluate(a)[0] for a in samples if sum(any(k) for k in split(a))==1}
    yy,xx=np.mgrid[0:512:2,0:512:2].astype(np.float32);fields=[]
    for a in samples:
        parts=[k for k in split(a) if any(k)]
        if len(parts)<2:
            fields.append(None);continue
        gt,alpha=evaluate(a);pred=np.zeros((2,*xx.shape),np.float32)
        for k in parts:
            mx,my=xx+pred[0],yy+pred[1]
            pred+=np.stack([cv2.remap(b,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for b in basis[k]])
        w=np.clip(alpha[::2,::2],0,1)**2
        diff=pred-gt[:,::2,::2];diff/=np.sqrt(1+(diff**2).sum(0)/16.)
        den=gaussian_filter(w,3.5)+.065
        delta=gaussian_filter(diff*w,(0,3.5,3.5))/den
        fields.append(np.round(delta[:,::4,::4].astype(float),4).tolist())
    return dict(stride=8,fields=fields)

def bind(D,data,pivots):
    from p2_distill_cli import rect_grid
    from body_binding import smooth
    fr=data['framing'];s=fr['S'];h=fr['head_h'];body=[10*x for x in data['turns']];az=[30*z for z in data['roll']]
    # Cubism evaluates the parent only at child control points. A 2x2 identity child
    # can alias almost the entire garment field. Subdivide without altering the original
    # physical keyforms or the UVs. This also keeps hair physics coincident at its roots.
    for d in D.values():
        if d['kind'] not in ('body_part','phys') or d['parent'] is None:continue
        x,y,r,b=d['box'];ny,nx=np.subtract(d['rest'].shape[:2],1)
        ry=int(np.clip(np.ceil((b-y)*s/6.),ny,80));rx=int(np.clip(np.ceil((r-x)*s/6.),nx,64))
        if (ny,nx)==(ry,rx):continue
        rest=rect_grid(d['box'],ry,rx);ij=np.meshgrid(np.linspace(0,ny,ry+1),np.linspace(0,nx,rx+1),indexing='ij')
        def resample(form):
            delta=form-d['rest']
            return rest+np.stack([map_coordinates(v,ij,order=1,mode='nearest') for v in delta.transpose(2,0,1)],axis=-1)
        kfs=[resample(form) for form in d['kfs']];d.update(rest=rest,kfs=kfs)
    for name in ['BodyRoot','UpperBody','HeadZ','NeckZ']:
        if name not in D:continue
        d=D[name];box=d['box'];width,height=np.subtract(box[2:],box[:2]);step=3.6/s
        rest=rect_grid(box,int(np.clip(np.ceil(height/step),12,104)),int(np.clip(np.ceil(width/step),6,80)))
        y=rest[...,1];qy=y*s+fr['TY'];qx=rest[...,0]*s+fr['TX'];uv=[(qy-.5)/data['stride'],(qx-.5)/data['stride']]
        source='HeadZ' if name=='NeckZ' else name
        def sample(field):
            move=np.stack([map_coordinates(v,uv,order=3,mode='nearest') for v in field],axis=-1)/s
            # Use the observed long-hair falloff rather than carrying rigid head rotation to the waist.
            move*=smooth((512.-qy)/32.)[...,None]
            if name=='NeckZ':move*=smooth((fr['collar_y']-y)/(.14*h))[...,None]
            return move
        fields=[sample(f) for f in data['fields'][source]]
        if name=='BodyRoot':bindings=[('ParamBodyAngleX',body),('ParamBodyAngleZ',body)]
        elif name=='UpperBody':
            # THA4 has no body pitch. Retain a separate small thorax nod, zero on the skull.
            bindings=[('ParamBodyAngleY',[-10.,0.,10.]),('ParamBreath',data['breath'])]
            pitch=np.zeros_like(rest);pitch[...,1]=-.005*h*smooth((y-fr['chin_y'])/(.38*h))*smooth((pivots['waist_pivot'][1]-y)/h)
            fields=[f+p*pitch for f in fields for p in (-1,0,1)]
        else:bindings=[('ParamAngleZ',az)]
        d.update(rest=rest,bindings=bindings,kfs=[local_untangle_grid(rest+f,rest,min_ratio=.36) for f in fields])
    if 'interaction' in data:
        from p3_compiler import _enclosing_box
        root=D['BodyRoot'];box=_enclosing_box([root],.06*h);rest=rect_grid(box,46,34)
        y=rest[...,1];qy=y*s+fr['TY'];qx=rest[...,0]*s+fr['TX']
        inter=data['interaction'];uv=[(qy-.5)/inter['stride'],(qx-.5)/inter['stride']]
        gain=.86*smooth((fr['chin_y']+.64*h-y)/(.48*h))
        forms=[]
        for field in inter['fields']:
            if field is None:forms.append(rest);continue
            delta=np.stack([map_coordinates(v,uv,order=3,mode='nearest') for v in field],axis=-1)/s
            forms.append(local_untangle_grid(rest+delta*gain[...,None],rest,min_ratio=.60))
        bindings=[('Param'+name,[-peak,0.,peak]) for name,peak in zip(('AngleX','AngleY','AngleZ','BodyAngleX','BodyAngleZ'),(30.,30.,30.,10.,10.))]
        D['JointResidual']=dict(parent=None,box=box,rest=rest,kind='vts',bindings=bindings,kfs=forms)
        root['parent']='JointResidual'
