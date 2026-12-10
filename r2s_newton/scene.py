"""OpenUSD assembly for scenes authored with Newton-compatible topology."""

from .audit_usd_for_newton import fixed_weld_specs
from .contract import Blocked


def assemble(scene, output):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(scene), load=Usd.Stage.LoadAll)
    if not stage or stage.GetCompositionErrors():
        raise Blocked("Cannot compose the input USD")
    prims = list(stage.Traverse(Usd.TraverseInstanceProxies()))
    report = {
        "stage": {
            "used_layers": sorted(layer.realPath for layer in stage.GetUsedLayers() if layer.realPath),
            "prim_count": len(prims),
            "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
            "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        },
        "physics": {
            "rigid_bodies": sum(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in prims),
            "colliders": sum(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in prims),
            "joints": sum(prim.IsA(UsdPhysics.Joint) for prim in prims),
        },
    }
    layer = Sdf.Layer.CreateNew(str(output))
    layer.subLayerPaths = [scene.relative_to(output.parent).as_posix()]
    if stage.GetDefaultPrim():
        layer.defaultPrim = stage.GetDefaultPrim().GetName()
    for key in ("metersPerUnit", "upAxis"):
        if stage.HasAuthoredMetadata(key):
            layer.pseudoRoot.SetInfo(key, stage.GetMetadata(key))
    mapping = {"original_to_newton": {}, "unsupported_components": []}
    welds = fixed_weld_specs(stage)
    if welds:
        assembled = Usd.Stage.Open(layer)
        for path, spec in welds.items():
            if not assembled.GetPrimAtPath(path).AddAppliedSchema("MjcEqualityWeldAPI"):
                raise Blocked(f"Cannot apply weld schema to {path}")
            spec["newton_path"] = str(path)
        mapping["fixed_welds"] = list(welds.values())
    layer.Save()
    return report, mapping
