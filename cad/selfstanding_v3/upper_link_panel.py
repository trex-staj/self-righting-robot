"""Self-righting robot, upper link v3 with closed sides: the open rod cage of
04-upper-link (four 2 x 2 mm rods between two 18 x 18 mm plates) gets thin side walls
and a cap in the top plate's hole, so the link reads as one closed square tube.

The v3 link exists only as SLDPRT/STL, so it is rebuilt here from the StackForce
04-upper-link.stp (GPL-3.0-only) it was made from: the cage is cut at z=90, the top
moved up 13 mm and the rods extended across the gap. Same frame as
stl/04-upper-link.STL (sim/prepare_meshes.py places it); checked against that STL by
volume in the build.

  walls  outer faces flush with the plates (18 x 18, corner R1), z 44..144, WALL thick
  cap    disc in the top plate's R8 hole, flush with the top face, CAP thick
The tube stays hollow inside. Every number in the sim (sim/robot.xml, upper mass
0.0058 kg) is for the open cage: weigh the printed part and update it.

Check: cad model dfm "$ID" --process printing --technology fdm
"""
from pathlib import Path

import build123d as bd
from cad import model, step
from cad.build123d import leaves

HERE = Path(__file__).resolve().parent
SF_UPPER = HERE.parent / "stackforce" / "step" / "04-upper-link.stp"

WALL = model.param("wall", 0.8, min=0.4, max=2.0, unit="mm")   # 2 lines of a 0.4 nozzle
CAP = model.param("cap", 1.0, min=0.0, max=2.0, unit="mm")     # 0 leaves the top hole open

EXTEND = 13.0                 # v3 link is 13 mm longer than the StackForce one
CUT_Z = 90.0                  # where the cage is cut and lengthened (mid-rods)
CX = 3.71                     # plate / tube centre (x); y = 0
SIDE, CORNER_R = 18.0, 1.0    # plate outline
HOLE_R = 8.0                  # hole in both plates
CAGE_Z0, CAGE_Z1 = 44.0, 133.0 + EXTEND - 2.0   # bottom plate top .. top plate bottom (v3)
TOP_Z = 133.0 + EXTEND        # 146
V3_STL_VOLUME = 5253.5        # mm^3, stl/04-upper-link.STL (trimesh)


def _slab(z0, z1):
    return bd.Pos(0, 0, (z0 + z1) / 2) * bd.Box(200, 200, z1 - z0)


def upper_v3():
    """The v3 upper link as it is printed now (open cage), from the StackForce STEP."""
    sf = leaves(step.read(SF_UPPER))[0]
    low = sf & _slab(-100, CUT_Z)
    high = bd.Pos(0, 0, EXTEND) * (sf & _slab(CUT_Z, 300))
    rods = sf & _slab(CUT_Z - 1, CUT_Z)
    gap = bd.Compound([bd.extrude(f, EXTEND) for f in rods.faces()
                       if f.normal_at().Z > 0.99 and abs(f.center().Z - CUT_Z) < 1e-3])
    v3 = (low + high + gap).clean()
    return v3


def closed_sides(wall, cap):
    outer = bd.RectangleRounded(SIDE, SIDE, CORNER_R)
    inner = bd.RectangleRounded(SIDE - 2 * wall, SIDE - 2 * wall, max(CORNER_R - wall, 0.05))
    tube = bd.Pos(CX, 0, CAGE_Z0) * bd.extrude(outer - inner, CAGE_Z1 - CAGE_Z0)
    if cap > 0:
        tube += bd.Pos(CX, 0, TOP_Z - cap / 2) * bd.Cylinder(HOLE_R, cap)
    return tube


@model
def upper_link_v3():
    v3 = upper_v3()
    assert abs(v3.volume - V3_STL_VOLUME) / V3_STL_VOLUME < 0.01, v3.volume
    v3.label = "upper_link"
    v3.color = "#8aa6c1"
    return v3


@model
def upper_link_closed():
    part = (upper_v3() + closed_sides(WALL, CAP)).clean()
    assert len(part.solids()) == 1
    part.label = "upper_link_closed"
    part.color = "#8aa6c1"
    return part


if __name__ == "__main__":
    upper_link_v3()
    upper_link_closed()
