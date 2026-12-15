"""Optional, measured full-body lower-hem shadow projections (`SkirtCast_R/L`, `ShirtCast_R/L`).
A supplied shadow is a full-canvas RGBA cast, not an ordinary leg texture. Its receiver
must already be clean or explicitly replaced. Never guess whether a skin detail is a shadow.
"""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from psd_packager import PSDLayer


def apply(path,layers,manifest,rig):
    cfg=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if cfg['source_sha256']!=rig['geometry']['source_sha256']: raise ValueError('materials: stale source')
    W,H=manifest['canvas'];parts=manifest['layers'];roles={x['role']:i for i,x in enumerate(parts)}
    def image(fn):
        with Image.open(Path(path).parent/fn) as im:
            if im.size!=(W,H) or 'A' not in im.getbands():raise ValueError('full canvas RGBA required: '+fn)
            a=np.array(im.convert('RGBA'))
            if a[...,3].max()<8: raise ValueError('empty material '+fn)
            return a
    def before(role,key,a,group):
        i=next(i for i,x in enumerate(parts) if x['role']==role)
        layers.insert(i,PSDLayer(key,a));parts.insert(i,dict(name=key,role=key,group=group))
    for role,fn in cfg.get('replace',{}).items():
        if role not in ('leg_R','leg_L','front_hair','side_hair_R','side_hair_L'):raise ValueError('unsupported material override '+role)
        layer=layers[roles[role]];im=image(fn)
        if role.startswith('leg_') and not np.array_equal(layer.rgba[...,3],im[...,3]):raise ValueError('leg contour changed')
        layer.rgba=im
    if 'shirt_cast' in cfg:
        if 'skirt_cast' in cfg or 'skirt' in roles or manifest.get('tier')!='fullbody':
            raise ValueError('shirt cast requires skirtless full body')
        if cfg.get('clean_legs_confirmed') is not True or not {'leg_R','leg_L','shirt'}<=roles.keys():
            raise ValueError('shirt cast requires clean, confirmed receivers and shirt')
        if not all(roles['leg_'+s]<roles['shirt'] for s in 'RL'):
            raise ValueError('receivers must be drawn below shirt')
        cast=image(cfg['shirt_cast'])
        for s in 'RL':
            leg=layers[roles['leg_'+s]]
            if not np.any((cast[...,3]>8)&(leg.rgba[...,3]>8)):
                raise ValueError('no cast overlap with leg_'+s)
            key='ShirtCast_'+s
            rig['expressions']['clip'][key]=leg.name
            before('shirt',key,cast,'shirt')
    if 'skirt_cast' in cfg:
        if not cfg.get('clean_legs_confirmed'):raise ValueError('remove baked shadow on BOTH receivers before applying cast')
        if not {'skirt','leg_R','leg_L'}<=roles.keys():raise ValueError('missing skirt or legs')
        cast=image(cfg['skirt_cast'])
        for side in 'RL':
            role='leg_'+side;key='SkirtCast_'+side
            rig['expressions']['clip'][key]=next(x['name'] for x in parts if x['role']==role)
            before('skirt',key,cast,'skirt')
