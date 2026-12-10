"""Restore recorded rigid-body poses for offline Newton rendering."""

def clock_advanced(before, after, step_dt, substeps):
    """Check both possible clock roundings at the precision reported by MJWarp."""
    import numpy as np
    cast = np.asarray(before).dtype.type
    if not np.isfinite(after) or after <= before:
        return False
    increment = cast(step_dt/substeps)
    per_substep = before
    for _ in range(substeps):
        per_substep = cast(per_substep + increment)
    # Depending on the backend, time is stored after every substep or once per tick.
    # Compare differences in double precision instead of rounding our tolerance to an absolute time.
    expected = (float(per_substep)-float(before),step_dt)
    observed = float(after)-float(before)
    return any(abs(observed-x) <= 1e-6 + .001*step_dt for x in expected)

def check_joint_mechanics(solver, robot):
    """Read DROID arm inertia, passive damping and coupled finger constraints from MJWarp."""
    import mujoco
    import numpy as np

    cpu,gpu = solver.mj_model,solver.mjw_model
    armature=gpu.dof_armature.numpy().reshape(-1,cpu.nv)[0]
    damping=gpu.dof_damping.numpy().reshape(-1,cpu.nv)[0]
    prefix=robot["path"].replace("/","_")+"_Joints_"
    expected=robot["joint_mechanics"]
    measured={}
    for name,reference in expected["joints"].items():
        dof=cpu.jnt_dofadr[cpu.joint(prefix+name).id]
        values=[float(armature[dof]),float(damping[dof])]
        if not np.allclose(values,reference):
            raise ValueError(f"Joint inertia or passive damping differs from USD source for {name}: {values}")
        measured[name]=values
    solref=gpu.eq_solref.numpy().reshape(-1,cpu.neq,2)[0]
    poly=gpu.eq_data.numpy().reshape(-1,cpu.neq,11)[0]
    followers={}
    for name,reference in expected["followers"].items():
        rows=np.flatnonzero((cpu.eq_type==mujoco.mjtEq.mjEQ_JOINT)
                            & (cpu.eq_obj1id==cpu.joint(prefix+name).id)
                            & (cpu.eq_obj2id==cpu.joint(prefix+reference["driver"]).id))
        if len(rows)!=1:
            raise ValueError(f"Missing unique native gripper linkage for {name}")
        row=rows[0]
        if not (np.allclose(solref[row],reference["solref"]) and np.allclose(poly[row,:5],[0,reference["slope"],0,0,0])):
            raise ValueError(f"Native gripper follower parameters differ from USD source for {name}")
        followers[name]=dict(solref=solref[row].tolist(),slope=float(poly[row,1]))
    return dict(joints=measured,followers=followers)


def recorded_body_indices(runtime, paths):
    labels = list(map(str, runtime.model.body_label))
    indices = []
    for path in paths:
        if labels.count(path) != 1:
            raise ValueError(f"Expected one Newton model body at {path}")
        indices.append(labels.index(path))
    return indices


def restore_body_poses(runtime, indices, poses):
    # Fabric reads body_q even for passive joint bodies with no robot DOF input.
    body_q = runtime.state_0.body_q
    transforms = body_q.numpy()
    transforms[indices] = poses
    body_q.assign(transforms)


class ArmGravityCompensation:
    """Evaluate static arm torque from Newton's imported model at the measured pose."""

    def __init__(self, model, actual, spec):
        import mujoco
        import numpy as np

        self.model = model
        self.scratch = mujoco.MjData(model)
        self.gravity = np.zeros(model.nv)
        self.selected = [actual.index(name) for name in spec["gravity_compensation_dofs"]]
        joint_names = [model.joint(i).name for i in range(model.njnt)]
        # Newton flattens the full USD paths into MJWarp object names. The two
        # fixed-base Pandas have identical joint and link names within each arm.
        prefix = spec.get("path", "").replace("/", "_") + "_"
        ids = []
        for name in actual:
            matches = [i for i, full in enumerate(joint_names) if full == prefix+"Joints_"+name]
            if not matches:
                matches = [i for i, full in enumerate(joint_names)
                           if full.startswith(prefix) and full.endswith("_"+name)]
            if not matches and not spec.get("path"):
                matches = [i for i, full in enumerate(joint_names) if full == name]
            if len(matches) != 1:
                raise ValueError(f"Cannot identify a unique native joint for gravity compensation: {name}")
            ids.append(matches[0])
        self.qpos = model.jnt_qposadr[ids]
        selected_joints = [ids[i] for i in self.selected]
        self.dofs = model.jnt_dofadr[selected_joints]
        self.stiffness = np.array([spec["stiffnesses"][spec["dofs"].index(actual[i])] for i in self.selected])
        self.limit = model.jnt_actfrcrange[selected_joints]
        expected = [spec["max_forces"][spec["dofs"].index(actual[i])] for i in self.selected]
        if (not np.all(model.jnt_actfrclimited[selected_joints]) or not np.allclose(self.limit[:,1],expected)
                or not np.allclose(self.limit[:,0],-np.array(expected)) or np.any(self.stiffness <= 0)):
            raise ValueError("Native arm effort limits or stiffness do not match the USD servo specification")

    def torque(self, positions):
        import mujoco
        import numpy as np

        # This scratch state has zero velocity, so inverse dynamics contains gravity only.
        self.scratch.qpos[self.qpos] = positions
        mujoco.mj_kinematics(self.model,self.scratch)
        mujoco.mj_comPos(self.model,self.scratch)
        mujoco.mj_comVel(self.model,self.scratch)
        mujoco.mj_rne(self.model,self.scratch,0,self.gravity)
        return np.clip(self.gravity[self.dofs],self.limit[:,0],self.limit[:,1])
