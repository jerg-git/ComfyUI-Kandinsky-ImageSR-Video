"""Conservative native-only overlap flexibility; no learned or engine changes."""
import math
from contextvars import ContextVar
from .production_geometry import TILE, TARGET_POLICIES, axis, layout

BALANCED_REQUEST = ContextVar('kandinsky_balanced_overlap_request', default=False)
NOMINAL = .0625
FLOOR = .05


def native_overlap_plan(geom, preset_balanced=False, target_policy=TARGET_POLICIES[0]):
    """Return the original geometry unless a smaller fixed-tile grid is possible.

    Search only aligned step boundaries, retaining the greatest feasible scalar
    overlap that reaches the minimum tile count within the 5-6.25% band.
    Same output/canvas, same engines, unchanged original seam windows. Never
    mutate the input. No change for explicit/custom presets or Maximum quality.
    """
    if not preset_balanced or target_policy != TARGET_POLICIES[0] or geom['overlap'] != NOMINAL:
        return geom
    canvas=tuple(geom['canvas_hw'])
    def grid(o):
        ys,xs=(axis(n,t,o) for n,t in zip(canvas,TILE))
        return (len(ys),len(xs)),(ys,xs)
    before,_=grid(NOMINAL); minimum,_=grid(FLOOR)
    if minimum == before:return geom
    # The floor is always a candidate. Each possible integer stride change
    # defines a breakpoint. Include its immediately lower float in case the
    # existing planner's floor arithmetic rounds a breakpoint down by 8 pixels.
    candidates={FLOOR,NOMINAL}
    for side in TILE:
        for step in range(8,side+1,8):
            o=(side-step)/side
            if FLOOR<=o<=NOMINAL:
                candidates.add(o)
                below=math.nextafter(o,0.)
                if below>=FLOOR:candidates.add(below)
    for overlap in sorted(candidates,reverse=True):
        after,axes=grid(overlap)
        if after!=minimum:continue
        if math.prod(after)>=math.prod(before):return geom
        actual=[min((side-(b-a))/side for a,b in zip(pos,pos[1:])) if len(pos)>1 else None for side,pos in zip(TILE,axes)]
        # Defensive invariant: neither axis can have less than the declared floor.
        if any(x is not None and x<FLOOR for x in actual):continue
        return dict(geom,overlap=overlap,adaptive_overlap=dict(requested=NOMINAL,effective=overlap,floor=FLOOR,original_grid=list(before),effective_grid=list(after),original_tiles=math.prod(before),effective_tiles=math.prod(after),actual_minimum_overlap_hw=actual))
    return geom
