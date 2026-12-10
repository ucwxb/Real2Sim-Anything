"""Runtime break thresholds for explicit USD welds in Newton GPU replay."""

import json
import math

import mujoco
import numpy as np
import warp as wp
from mujoco_warp._src.math import mul_quat, quat_mul_axis
from mujoco_warp._src.types import vec5, vec11
from newton.solvers import SolverNotifyFlags


RIGID_WELD_SOLIMP = (0.99, 0.999, 0.0001, 0.5, 2.0)


@wp.kernel
def advance_step(step: wp.array(dtype=int)):
    step[0] += 1


@wp.kernel
def set_weld_properties(
    mapping: wp.array2d(dtype=int),
    anchor0: wp.array(dtype=wp.vec3),
    anchor1: wp.array(dtype=wp.vec3),
    migrated: wp.array(dtype=bool),
    equality_data: wp.array2d(dtype=vec11),
    solref: wp.array2d(dtype=wp.vec2),
    solimp: wp.array2d(dtype=vec5),
    weld_solref: wp.vec2,
    weld_solimp: vec5,
):
    world, eq = wp.tid()
    index = mapping[world, eq]
    if index < 0 or not migrated[index]:
        return
    data = equality_data[world, eq]
    for axis in range(3):
        data[axis] = anchor1[index][axis]
        data[axis + 3] = anchor0[index][axis]
    equality_data[world, eq] = data
    solref[world, eq] = weld_solref
    solimp[world, eq] = weld_solimp


@wp.func
def angular_jacobian(axis: wp.vec3, inv_q2: wp.quat, target_q: wp.quat, scale: float):
    q = mul_quat(quat_mul_axis(inv_q2, axis), target_q)
    return 0.5 * scale * wp.vec3(q[1], q[2], q[3])


@wp.func
def overload_ratio(load: float, limit: float):
    if load <= limit:
        return 0.0
    if limit == 0.0:
        return wp.inf
    return load / limit


@wp.kernel
def monitor_welds(
    equality: wp.array(dtype=int),
    world: wp.array(dtype=int),
    limits: wp.array(dtype=wp.vec2),
    step: wp.array(dtype=int),
    constraint_count: wp.array(dtype=int),
    constraint_type: wp.array2d(dtype=int),
    constraint_id: wp.array2d(dtype=int),
    multipliers: wp.array2d(dtype=float),
    equality_type: int,
    body1: wp.array(dtype=int),
    body2: wp.array(dtype=int),
    orientation: wp.array2d(dtype=wp.quat),
    equality_data: wp.array2d(dtype=vec11),
    active: wp.array2d(dtype=bool),
    broken: wp.array(dtype=int),
    confirmed: wp.array(dtype=int),
    invalid: wp.array(dtype=int),
    event_force: wp.array(dtype=wp.vec3),
    event_torque: wp.array(dtype=wp.vec3),
    overload: wp.array(dtype=float),
):
    i = wp.tid()
    overload[i] = 0.0
    if confirmed[i] != 0 or invalid[i] != 0:
        return
    w, eq = world[i], equality[i]
    first = int(-1)
    count = int(0)
    for row in range(wp.min(constraint_count[w], constraint_id.shape[1])):
        if constraint_type[w, row] == equality_type and constraint_id[w, row] == eq:
            if first == -1:
                first = row
            count += 1
    if broken[i] != 0:
        if count == 0 and not active[w, eq]:
            confirmed[i] = step[0]
        else:
            invalid[i] = step[0]
        return
    if count != 6 or not active[w, eq]:
        invalid[i] = step[0]
        return

    # Warp's first three rows act at the body2 weld anchor. The last three
    # are derivatives of a scaled quaternion residual, in wxyz order.
    force = -wp.vec3(multipliers[w, first], multipliers[w, first + 1], multipliers[w, first + 2])
    rotational = wp.vec3(multipliers[w, first + 3], multipliers[w, first + 4], multipliers[w, first + 5])
    data = equality_data[w % equality_data.shape[0], eq]
    q2 = orientation[w, body2[eq]]
    inv_q2 = wp.quat(q2[0], -q2[1], -q2[2], -q2[3])
    target_q = mul_quat(orientation[w, body1[eq]], wp.quat(data[6], data[7], data[8], data[9]))
    torque = -wp.vec3(
        wp.dot(angular_jacobian(wp.vec3(1.0, 0.0, 0.0), inv_q2, target_q, data[10]), rotational),
        wp.dot(angular_jacobian(wp.vec3(0.0, 1.0, 0.0), inv_q2, target_q, data[10]), rotational),
        wp.dot(angular_jacobian(wp.vec3(0.0, 0.0, 1.0), inv_q2, target_q, data[10]), rotational),
    )
    force_norm, torque_norm = wp.length(force), wp.length(torque)
    if not wp.isfinite(force_norm) or not wp.isfinite(torque_norm):
        invalid[i] = step[0]
        return
    ratio = wp.max(overload_ratio(force_norm, limits[i][0]), overload_ratio(torque_norm, limits[i][1]))
    if ratio > 0.0:
        event_force[i] = force
        event_torque[i] = torque
        overload[i] = ratio


@wp.func
def component_root(parent: wp.array(dtype=int), node: int):
    while node != parent[node]:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


@wp.kernel
def select_weld_breaks(
    edges: wp.array(dtype=wp.vec4i),
    target_edge: wp.array(dtype=int),
    target_newton_id: wp.array(dtype=int),
    active: wp.array2d(dtype=bool),
    overload: wp.array(dtype=float),
    parent: wp.array(dtype=int),
    winner: wp.array(dtype=int),
    step: wp.array(dtype=int),
    enabled: wp.array(dtype=bool),
    broken: wp.array(dtype=int),
):
    # Build the graph only when the solved loads require a break decision.
    candidate = int(0)
    while candidate < overload.shape[0] and overload[candidate] == 0.0:
        candidate += 1
    if candidate == overload.shape[0]:
        return
    for node in range(parent.shape[0]):
        parent[node] = node
        winner[node] = -1
    for i in range(edges.shape[0]):
        edge = edges[i]
        if active[edge[2], edge[3]]:
            a = component_root(parent, edge[0])
            b = component_root(parent, edge[1])
            parent[a] = b
    for i in range(candidate, overload.shape[0]):
        if overload[i] > 0.0:
            root = component_root(parent, edges[target_edge[i]][0])
            current = winner[root]
            # Keep the first candidate on a tie. Targets are sorted by equality ID.
            if current < 0 or overload[i] > overload[current]:
                winner[root] = i
    for node in range(winner.shape[0]):
        i = winner[node]
        if i >= 0:
            broken[i] = step[0]
            enabled[target_newton_id[i]] = False


@wp.kernel
def filter_weld_contacts(
    shape0: wp.array(dtype=int),
    shape1: wp.array(dtype=int),
    count: wp.array(dtype=int),
    shape_body: wp.array(dtype=int),
    pairs: wp.array(dtype=wp.vec3i),
    enabled: wp.array(dtype=bool),
):
    i = wp.tid()
    if i >= count[0] or shape0[i] < 0 or shape1[i] < 0:
        return
    a, b = shape_body[shape0[i]], shape_body[shape1[i]]
    lo, hi = wp.min(a, b), wp.max(a, b)
    for pair_index in range(pairs.shape[0]):
        pair = pairs[pair_index]
        if lo == pair[0] and hi == pair[1] and enabled[pair[2]]:
            shape0[i] = -1
            return


class BreakableWelds:
    def __init__(self, solver, specs, *, solver_dt, meters_per_unit=1.0, kilograms_per_unit=1.0):
        self.solver = solver
        self.model = solver.model
        self.device = self.model.device
        self.solref = (2 * solver_dt, 1.0)
        self.step = wp.zeros(1, dtype=int, device=self.device)
        self.settle_end = None
        self.physics_substeps = 1
        self.solver_substeps = 1
        self.mapped = []
        pairs = []
        mapping = solver.mjc_eq_to_newton_eq
        if solver.use_mujoco_cpu or mapping is None:
            raise RuntimeError("Fixed weld migration requires explicit MuJoCo Warp equality constraints")
        mj = solver.mj_model
        data = solver.mjw_data
        mapping = mapping.numpy()
        enabled = self.model.equality_constraint_enabled.numpy()
        bodies_a = self.model.equality_constraint_body1.numpy()
        bodies_b = self.model.equality_constraint_body2.numpy()
        labels = self.model.equality_constraint_label
        self.force_scale = meters_per_unit * kilograms_per_unit
        self.torque_scale = meters_per_unit * self.force_scale
        for spec in specs:
            indices = [i for i, label in enumerate(labels) if label == spec["newton_path"]]
            if len(indices) != 1:
                raise RuntimeError(f"Expected one explicit weld for {spec['newton_path']}, got {len(indices)}")
            index = indices[0]
            rows, cols = np.where(mapping == index)
            if len(rows) != 1:
                raise RuntimeError(f"Expected one MuJoCo mapping for weld {spec['path']}")
            world, eq = int(rows[0]), int(cols[0])
            if not enabled[index] or mj.eq_type[eq] != mujoco.mjtEq.mjEQ_WELD or mj.eq_objtype[eq] != mujoco.mjtObj.mjOBJ_BODY:
                raise RuntimeError(f"Expected active body weld for {spec['path']}")
            mapped = dict(spec, world=world, equality_id=eq, newton_equality_id=index)
            self.mapped.append(mapped)
            if not spec["collision_enabled"]:
                a, b = sorted((int(bodies_a[index]), int(bodies_b[index])))
                if a < 0:
                    raise ValueError(f"Weld {spec['path']} disables collision against world without a specific shape")
                pairs.append((a, b, index))
        if pairs and solver.mjw_model.opt.run_collision_detection:
            raise RuntimeError("Weld collision filtering requires Newton collision detection")
        targets = sorted(
            (spec for spec in self.mapped if spec["break_force"] is not None or spec["break_torque"] is not None),
            key=lambda spec: (spec["world"], spec["equality_id"]),
        )
        self.targets = targets
        migrated = np.zeros(len(labels), dtype=bool)
        anchor0 = np.zeros((len(labels), 3), dtype=np.float32)
        anchor1 = np.zeros_like(anchor0)
        for spec in self.mapped:
            i = spec["newton_equality_id"]
            migrated[i] = True
            anchor0[i], anchor1[i] = spec["local_pos0"], spec["local_pos1"]
        mjw = solver.mjw_model
        for name in ("eq_data", "eq_solref", "eq_solimp"):
            array = getattr(mjw, name)
            if array.shape != mapping.shape:
                values = array.numpy()
                expanded = np.broadcast_to(values, (*mapping.shape, values.shape[-1])).copy()
                setattr(mjw, name, wp.array(expanded, dtype=array.dtype, device=self.device))
        self.property_inputs = [
            solver.mjc_eq_to_newton_eq,
            wp.array(anchor0, dtype=wp.vec3, device=self.device),
            wp.array(anchor1, dtype=wp.vec3, device=self.device),
            wp.array(migrated, dtype=bool, device=self.device),
            mjw.eq_data, mjw.eq_solref, mjw.eq_solimp,
            wp.vec2(*self.solref), vec5(*RIGID_WELD_SOLIMP),
        ]
        self.pairs = wp.array(pairs, dtype=wp.vec3i, device=self.device) if pairs else None
        self.backup_shape0 = None
        self.active = data.eq_active
        n = len(targets)
        self.broken = wp.zeros(n, dtype=int, device=self.device)
        self.confirmed = wp.zeros_like(self.broken)
        self.invalid = wp.zeros_like(self.broken)
        self.event_force = wp.zeros(n, dtype=wp.vec3, device=self.device)
        self.event_torque = wp.zeros_like(self.event_force)
        if n:
            limits = [tuple(spec[key] if spec[key] is not None else math.inf
                            for key in ("break_force", "break_torque")) for spec in targets]
            overload = wp.zeros(n, dtype=float, device=self.device)
            self.inputs = [
                *(wp.array([t[key] for t in targets], dtype=int, device=self.device)
                  for key in ("equality_id", "world")),
                wp.array(limits, dtype=wp.vec2, device=self.device), self.step, data.nefc,
                data.efc.type, data.efc.id, data.efc.force, int(mujoco.mjtConstraint.mjCNSTR_EQUALITY),
                solver.mjw_model.eq_obj1id, solver.mjw_model.eq_obj2id, data.xquat, solver.mjw_model.eq_data,
                self.active, self.broken, self.confirmed,
                self.invalid, self.event_force, self.event_torque, overload,
            ]
            # Keep separate vertices per world, including that world's static body.
            # Include native and permanent welds so they can connect breakable edges.
            edges, edge_indices = [], {}
            for world in range(mapping.shape[0]):
                for eq in np.flatnonzero(mj.eq_type == mujoco.mjtEq.mjEQ_WELD):
                    a, b = int(mj.eq_obj1id[eq]), int(mj.eq_obj2id[eq])
                    if mj.eq_objtype[eq] == mujoco.mjtObj.mjOBJ_SITE:
                        a, b = int(mj.site_bodyid[a]), int(mj.site_bodyid[b])
                    edge_indices[world, eq] = len(edges)
                    edges.append((world * mj.nbody + a, world * mj.nbody + b, world, eq))
            edges = np.asarray(edges, dtype=np.int32)
            nodes, endpoints = np.unique(edges[:, :2], return_inverse=True)
            edges[:, :2] = endpoints.reshape(-1, 2)
            self.selection_inputs = [
                wp.array(edges, dtype=wp.vec4i, device=self.device),
                wp.array([edge_indices[t["world"], t["equality_id"]] for t in targets],
                         dtype=int, device=self.device),
                wp.array([t["newton_equality_id"] for t in targets], dtype=int, device=self.device),
                self.active, overload,
                wp.empty(len(nodes), dtype=int, device=self.device),
                wp.empty(len(nodes), dtype=int, device=self.device),
                self.step, self.model.equality_constraint_enabled, self.broken,
            ]

    def install(self):
        solver = self.solver
        step = solver.step
        notify = solver.notify_model_changed

        def update_weld_properties(flags):
            notify(flags)
            if flags & SolverNotifyFlags.CONSTRAINT_PROPERTIES:
                # The exporter writes relative translation to data[3:6].
                # Warp interprets that slot as the anchor in the first body.
                wp.launch(set_weld_properties, dim=solver.mjc_eq_to_newton_eq.shape,
                          inputs=self.property_inputs, device=self.device)

        solver.notify_model_changed = update_weld_properties
        update_weld_properties(SolverNotifyFlags.CONSTRAINT_PROPERTIES)
        mjw = solver.mjw_model
        solref, solimp, eq_data = (a.numpy() for a in (mjw.eq_solref, mjw.eq_solimp, mjw.eq_data))
        self.compiled = []
        for spec in self.mapped:
            slot = (spec["world"], spec["equality_id"])
            if not (np.allclose(solref[slot], self.solref, rtol=1e-6, atol=0)
                    and np.allclose(solimp[slot], RIGID_WELD_SOLIMP, rtol=1e-6, atol=0)):
                raise RuntimeError(f"Unexpected weld stiffness for {spec['path']}")
            self.compiled.append({
                "path": spec["path"], "world": slot[0], "equality_id": slot[1],
                "eq_solref": solref[slot].tolist(), "eq_solimp": solimp[slot].tolist(),
                "torquescale": float(eq_data[slot][10]),
            })
        if self.pairs is not None:
            convert = solver._convert_contacts_to_mjwarp

            def convert_filtered(model, state, contacts):
                shape0 = contacts.rigid_contact_shape0
                if self.backup_shape0 is None or self.backup_shape0.shape != shape0.shape:
                    self.backup_shape0 = wp.empty_like(shape0)
                wp.copy(self.backup_shape0, shape0)
                wp.launch(filter_weld_contacts, dim=shape0.shape[0], inputs=[
                    shape0, contacts.rigid_contact_shape1, contacts.rigid_contact_count, model.shape_body,
                    self.pairs, model.equality_constraint_enabled,
                ], device=self.device)
                solver._invalidate_contact_fast_path()
                convert(model, state, contacts)
                wp.copy(shape0, self.backup_shape0)

            solver._convert_contacts_to_mjwarp = convert_filtered

        if self.targets:
            def step_and_check(*args, **kwargs):
                step(*args, **kwargs)
                wp.launch(advance_step, dim=1, inputs=[self.step], device=self.device)
                wp.launch(monitor_welds, dim=len(self.targets), inputs=self.inputs, device=self.device)
                wp.launch(select_weld_breaks, dim=1, inputs=self.selection_inputs, device=self.device)
                solver.notify_model_changed(SolverNotifyFlags.CONSTRAINT_PROPERTIES)

            solver.step = step_and_check

    def mark_control_start(self, physics_substeps, solver_substeps):
        self.settle_end = int(self.step.numpy()[0])
        self.physics_substeps = physics_substeps
        self.solver_substeps = solver_substeps

    def write_report(self, path, *, cuda_graph_used):
        broken, confirmed, invalid = (array.numpy() for array in (self.broken, self.confirmed, self.invalid))
        forces, torques = (array.numpy() for array in (self.event_force, self.event_torque))
        active = self.active.numpy()
        events = []
        for i, target in enumerate(self.targets):
            step = int(broken[i])
            event = dict(target, broken_solver_step=step or None, confirmed_solver_step=int(confirmed[i]) or None,
                         invalid_solver_step=int(invalid[i]) or None, active_at_end=bool(active[target["world"], target["equality_id"]]))
            if step:
                event["force_world_N"] = (forces[i] * self.force_scale).tolist()
                event["torque_world_Nm"] = (torques[i] * self.torque_scale).tolist()
                event["force_N"] = float(np.linalg.norm(forces[i])) * self.force_scale
                event["torque_Nm"] = float(np.linalg.norm(torques[i])) * self.torque_scale
                event["break_force_N"] = None if target["break_force"] is None else target["break_force"] * self.force_scale
                event["break_torque_Nm"] = None if target["break_torque"] is None else target["break_torque"] * self.torque_scale
                if self.settle_end is not None and step > self.settle_end:
                    outer, inner = divmod(step - self.settle_end - 1, self.solver_substeps)
                    frame, substep = divmod(outer, self.physics_substeps)
                    event.update(control_frame=frame + 1, physics_substep=substep + 1, solver_substep=inner + 1)
            events.append(event)
        path.write_text(json.dumps({
            "welds": self.mapped, "compiled_before_step": self.compiled,
            "events": events, "cuda_graph_used": cuda_graph_used,
            "solver_steps": int(self.step.numpy()[0]), "solver_step_before_control": self.settle_end,
        }, indent=2) + "\n")
        if any(invalid) or any(step and check != step + 1 for step, check in zip(broken, confirmed)):
            raise RuntimeError(f"Weld constraint-row readback or next-step disable check failed, see {path}")
