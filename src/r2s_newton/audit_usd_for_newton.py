"""Discover fixed joints that need explicit Newton weld constraints."""

import math


FLT_MAX = float.fromhex("0x1.fffffep127")


def break_thresholds(force, torque):
    if any(math.isnan(value) or value < 0 for value in (force, torque)):
        raise ValueError("Fixed-joint break thresholds must be nonnegative")
    # Centimeter-to-meter conversion scales force and torque by different powers.
    if (math.isclose(force, FLT_MAX * 0.01, rel_tol=2e-7)
            and math.isclose(torque, FLT_MAX * 0.01**2, rel_tol=2e-7)):
        return None, None
    return (force if force < FLT_MAX else None, torque if torque < FLT_MAX else None)


def fixed_weld_specs(stage):
    from pxr import UsdPhysics

    specs = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.FixedJoint):
            continue
        joint = UsdPhysics.FixedJoint(prim)
        if not joint.GetJointEnabledAttr().Get():
            continue
        try:
            force, torque = break_thresholds(joint.GetBreakForceAttr().Get(), joint.GetBreakTorqueAttr().Get())
        except ValueError as error:
            raise ValueError(f"Invalid fixed-joint break threshold at {prim.GetPath()}") from error
        if not (joint.GetExcludeFromArticulationAttr().Get() or force is not None or torque is not None):
            continue

        def rotation(attr):
            quat = attr.Get()
            return [quat.GetReal(), *quat.GetImaginary()]

        specs[prim.GetPath()] = {
            "path": str(prim.GetPath()),
            "body0": [str(path) for path in joint.GetBody0Rel().GetTargets()],
            "body1": [str(path) for path in joint.GetBody1Rel().GetTargets()],
            "local_pos0": list(joint.GetLocalPos0Attr().Get()),
            "local_pos1": list(joint.GetLocalPos1Attr().Get()),
            "local_rot0_wxyz": rotation(joint.GetLocalRot0Attr()),
            "local_rot1_wxyz": rotation(joint.GetLocalRot1Attr()),
            "break_force": force,
            "break_torque": torque,
            "collision_enabled": bool(joint.GetCollisionEnabledAttr().Get()),
        }
    return specs
