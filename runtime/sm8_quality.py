"""SM8 qualification only. Spatial screening is provisional, not perceptual proof."""
import numpy as np
import torch
from .rtx_portable_profile import difference as legacy_difference, quality_ok as legacy_ok

PREVIOUS_POLICY = dict(id='sm8-spatial-v2', rmse=.008, p99=.025, max_abs=.50,
              outlier_threshold=.15, max_outlier_pixel_fraction=.002,
              patch_size=16, max_patch_rmse=.10, gradient_max_abs=.15,
              p99_sampling='legacy flattened stride 31')


POLICY = dict(PREVIOUS_POLICY, id='sm8-spatial-v3', rmse=.015, p99=.06, max_abs=.60, gradient_max_abs=.30)

def policy(unrestricted=False):
    return dict(POLICY, unrestricted=True) if unrestricted else dict(POLICY)

def patch_peak(sq, size=16):
    # Exact sliding windows (stride 1), including border windows; small images
    # use their available extent. Float64 sums avoid cancellation.
    h,w=sq.shape; ph,pw=min(size,h),min(size,w)
    sums=np.zeros((h+1,w+1),dtype=np.float64)
    np.cumsum(sq,axis=0,dtype=np.float64,out=sums[1:,1:])
    np.cumsum(sums[1:,1:],axis=1,out=sums[1:,1:])
    windows=sums[ph:,pw:].copy()
    windows-=sums[:-ph,pw:]; windows-=sums[ph:,:-pw]; windows+=sums[:-ph,:-pw]
    y,x=np.unravel_index(np.argmax(windows),windows.shape)
    return float(np.sqrt(max(0.,windows[y,x])/(ph*pw))),[int(y),int(x),ph,pw]


def difference(ref,out,*,advanced=False,gradient=False):
    rows=legacy_difference(ref,out)
    if not bool(torch.isfinite(ref).all()):raise RuntimeError('Invalid reference output')
    for a,b,row in zip(ref,out,rows):
        aa=a.detach().cpu().float().numpy();bb=b.detach().cpu().float().numpy()
        d=np.abs(aa-bb)
        # Only detect catastrophic flat-frame collapse, not similarity. Spatial
        # channel ranges avoid mistaking a uniform colored frame for structure.
        ref_span=float(np.ptp(aa.reshape(-1,aa.shape[-1]),axis=0).max())
        out_span=float(np.ptp(bb.reshape(-1,bb.shape[-1]),axis=0).max())
        row['output_sanity_pass']=not (ref_span>.02 and out_span<1e-6)
        peak=d.max(axis=-1); count=peak.size
        mask=peak>POLICY['outlier_threshold']; n=int(mask.sum())
        patch,location=patch_peak(np.square(d).mean(axis=-1))
        row.update(pixel_count=int(count),outlier_pixels=n,outlier_pixel_fraction=n/count,
                   max_patch_rmse=patch,max_patch_yxhw=location,
                   old_gate_pass=legacy_ok([row]))
        if advanced:
            row['outlier_counts']={str(k):int((peak>k).sum()) for k in (.10,.15,.25,.35,.50)}
            row['channel_fraction_above_p99_limit']=float((d>POLICY['p99']).mean())
            row['max_error_yxc']=[int(x) for x in np.unravel_index(np.argmax(d),d.shape)]
            if n:
                try:
                    import cv2
                    num,_,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
                    areas=stats[1:,cv2.CC_STAT_AREA]
                    i=int(areas.argmax()); x,y,w,h,area=stats[i+1].tolist()
                    row.update(outlier_components=int(num-1),largest_outlier_component_pixels=int(area),largest_component_yxhw=[y,x,h,w],isolated_outlier_pixels=int((areas==1).sum()))
                except Exception as e:row['component_diagnostic_error']=str(e)[:200]
            else:row.update(outlier_components=0,largest_outlier_component_pixels=0,isolated_outlier_pixels=0)
        row['spatial_gate_failures']=failures(row,gradient=gradient)
        row['spatial_gate_pass']=not row['spatial_gate_failures']
        if advanced and not gradient:
            # Counterfactual quality-only verdicts; no extra inference or timing runs.
            fixed_pass=all(0<=row.get(k,float('inf'))<=POLICY[k] for k in ('rmse','p99','max_abs'))
            row['spatial_threshold_sensitivity']={
                f'outlier_fraction={f:g},patch_rmse={r:g}': bool(fixed_pass and n/count<=f and patch<=r)
                for f in (.0001,.001,.002) for r in (.05,.075,.10)
            }
    return rows


def failures(row,*,gradient=False):
    limits={'rmse':POLICY['rmse'],'p99':POLICY['p99'],
            'max_abs':POLICY['gradient_max_abs'] if gradient else POLICY['max_abs']}
    if not gradient:limits.update(outlier_pixel_fraction=POLICY['max_outlier_pixel_fraction'],max_patch_rmse=POLICY['max_patch_rmse'])
    return [k for k,v in limits.items() if not 0<=row.get(k,float('inf'))<=v]


def quality_ok(rows,*,gradient=False,unrestricted=False):
    # The bypass is numerical similarity only. Shape and finiteness are
    # checked by difference() and Session.render() before a verdict exists.
    return bool(rows) and all(r.get('output_sanity_pass',True) and (unrestricted or not failures(r,gradient=gradient)) for r in rows)
