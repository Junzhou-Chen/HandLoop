"""Shared corruption sampling, metrics, and training metadata helpers."""
from datetime import datetime, timezone
import json
import math

import torch
from handloop import geometry as g


def utc(): return datetime.now(timezone.utc).isoformat()


def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)


def sample_batch(batch, generator, mode='mixed', *, condition_on_beta=True):
    # This trainer supervises all 99D groups. Partial labels require a separate
    # masked/geometric objective; never use their finite placeholders as GT.
    for key in ('past_current_gt_mask','future_gt_mask'):
        if key in batch and not bool(batch[key].all()):
            raise ValueError('This full-state trainer requires complete MANO GT')
    clean=batch['past_current'].float()
    b,h1,_=clean.shape
    h=h1-1
    device=clean.device
    def rand(*shape): return torch.rand(*shape,device=device,generator=generator)
    def normal(*shape): return torch.randn(*shape,device=device,generator=generator)
    if mode=='mixed':
        draw=rand(b)
        clean_case=draw<0.15
        missing_case=(draw>=0.15)&(draw<0.55)
    else:
        clean_case=torch.full((b,),mode=='clean',device=device,dtype=torch.bool)
        missing_case=torch.full((b,),mode=='missing',device=device,dtype=torch.bool)
    active=(~clean_case).float()
    hist_delta=normal(b,h,51)
    hist_delta[...,:3]*=0.004
    hist_delta[...,3:]*=math.radians(1.5)
    hist_delta*=active[:,None,None]
    hist_world=g.state_apply_delta(clean[:,:h],hist_delta)
    anchor=hist_world[:,-1]
    anchor_r=g.state_to_rotmat(anchor)[:,0]
    def to_anchor(x):
        rotations=g.state_to_rotmat(x)
        extra=x.ndim-2
        ra=anchor_r.reshape(b,*([1]*extra),3,3)
        pa=anchor[:,:3].reshape(b,*([1]*extra),3)
        p=(ra.transpose(-1,-2)@(x[...,:3]-pa)[...,None]).squeeze(-1)
        rotations=rotations.clone()
        rotations[...,0,:,:]=ra.transpose(-1,-2)@rotations[...,0,:,:]
        return g.state_from_rotmat(p,rotations)
    history=to_anchor(hist_world)
    target=to_anchor(clean[:,-1])
    future=to_anchor(batch['future'].float())
    delta=normal(b,51)
    delta[:,:3]*=0.025
    delta[:,3:6]*=math.radians(12)
    delta[:,6:]*=math.radians(8)
    severe=(rand(b)<0.1)&~clean_case
    delta*=torch.where(severe,3.,1.)[:,None]
    delta*=active[:,None]
    raw=g.state_apply_delta(target,delta)
    available=torch.ones(b,17,device=device,dtype=torch.bool)
    available &= ~((rand(b,17)<0.2)&missing_case[:,None])
    whole_finger=(rand(b)<0.5)&missing_case
    finger=(rand(b)*5).long()
    groups=torch.arange(17,device=device)[None]
    finger_slots=(groups>=2+finger[:,None]*3)&(groups<2+(finger[:,None]+1)*3)
    available &= ~(whole_finger[:,None]&finger_slots)
    full_missing=(rand(b)<0.1)&missing_case
    available[full_missing]=False
    # Candidate fills unavailable slots ONLY from completed noisy history.
    base=history[:,-1]
    candidate=raw.clone()
    candidate[:,:3]=torch.where(available[:,:1],raw[:,:3],base[:,:3])
    raw_r=raw[:,3:].reshape(b,16,6)
    candidate[:,3:]=torch.where(available[:,1:,None],raw_r,base[:,3:].reshape(b,16,6)).flatten(1)
    raw[:,:3]=torch.where(available[:,:1],raw[:,:3],0.)
    raw[:,3:]=torch.where(available[:,1:,None],raw_r,g.identity_rotation_6d(device=device)).flatten(1)
    # Noisy, occasionally false-high quality hints, NOT calibrated GT error.
    quality=0.55+rand(b,17)*0.4
    false_high=rand(b,17)<0.2
    quality[false_high]=1.
    quality=torch.where(available,quality,0.)
    quality=torch.where((rand(b,17)<0.2)&available,-1.,quality)
    kwargs={'history_valid':torch.ones(b,h,device=device,dtype=torch.bool),
            'history_availability':torch.ones(b,h,17,device=device,dtype=torch.bool),
            'availability':available,'candidate_availability':torch.ones_like(available),
            'dt':batch['dt'],'beta':batch['beta'],'handedness':batch['handedness'],
            'quality':quality,'history_quality':None,'forecast_dt':batch['forecast_dt']}
    if 'beta_valid' in batch: kwargs['beta_valid']=batch['beta_valid']
    if not condition_on_beta:
        # Meta corrects left shapedirs whereas original Dex/Oak decoders do
        # not. Preserve source beta in storage, but do not present differently
        # defined shape coefficients as one canonical conditioning space.
        kwargs['beta_valid']=torch.zeros(b,device=device,dtype=torch.bool)
    return history,raw,candidate,kwargs,target,future


def metrics(output, batch):
    valid = batch['frame_valid'].bool() & batch['target_valid'].bool().all(-1)
    if not bool(valid.any()):
        raise ValueError('A clip batch has no complete valid current reference')
    target = torch.where(valid[..., None], batch['target_world'].float(),
                         g.identity_state(*valid.shape, device=valid.device))
    result = {'valid_states': int(valid.sum()), 'metric_counts': {}}
    def add(name, values, mask):
        count = int(mask.sum())
        result['metric_counts'][name] = count
        if count:
            result[name] = float(values[mask].mean())
    for name, state in (('raw', batch['raw_world']), ('candidate', output['candidate_world']),
                        ('final', output['state_world'])):
        groups = (batch['availability'].bool() if name == 'raw' else
                  torch.ones_like(batch['availability'], dtype=torch.bool))
        # Missing raw values may be NaN; they are not observations or metrics.
        position = torch.where(groups[..., :1], state[..., :3], 0.0)
        rotation = torch.where(groups[..., 1:, None], state[..., 3:].reshape(*valid.shape, 16, 6),
                               g.identity_rotation_6d(device=state.device))
        state = torch.cat((position, rotation.flatten(-2)), -1)
        angles = g.geodesic_angle(g.state_to_rotmat(state), g.state_to_rotmat(target)) * (180 / math.pi)
        add(name + '/wrist_mm', (state[..., :3] - target[..., :3]).norm(dim=-1) * 1000,
            valid & groups[..., 0])
        add(name + '/root_deg', angles[..., 0], valid & groups[..., 1])
        add(name + '/finger_deg', angles[..., 1:], valid[..., None] & groups[..., 2:])
    xyz_error = torch.linalg.vector_norm(output['state_world'][..., :3] - target[..., :3], dim=-1)
    raw_error = torch.linalg.vector_norm(batch['raw_world'][..., :3] - target[..., :3], dim=-1)
    add('wrist_degradation_over_1mm', ((xyz_error - raw_error) > .001).float(),
        valid & batch['availability'][..., 0].bool())
    # Evaluate the same anchor-space distribution that defines the objective.
    from handloop.models.visual_feedback import transform_state, inverse_rigid
    target_anchor = transform_state(target, inverse_rigid(output['anchor_world']))
    standardized = (target_anchor[..., :3] - output['state'][..., :3]) / output['state_translation_std']
    add('xyz_90pct_ellipsoid_coverage',
        (standardized.square().sum(-1) <= 6.251388631170325).float(), valid)
    add('xyz_std_mm', output['state_translation_std'].mean(-1) * 1000, valid)
    return result
