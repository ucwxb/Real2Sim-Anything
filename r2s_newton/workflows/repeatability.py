"""Compare two native Oracle executions on the same controls and physics clock."""
import numpy as np


def compare(first, second):
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        identity = all(np.array_equal(a[key], b[key]) for key in ("object_names", "controls", "time"))
        fields = {}
        for key in ("q", "object_poses", "contact_forces"):
            x, y = a[key], b[key]
            same_shape = x.shape == y.shape
            entry = {"same_shape":same_shape}
            if same_shape:
                mask = ~np.isclose(x,y,rtol=1e-4,atol=1e-4)
                failed = np.flatnonzero(mask.reshape(len(mask),-1).any(axis=1))
                if len(failed):
                    sample = int(failed[0])
                    clock_offset = len(a["time"])-len(x)
                    entry["first_difference_s"] = float(a["time"][sample+clock_offset])
                    entry["different_samples"] = len(failed)
                finite = np.isfinite(x).all() and np.isfinite(y).all()
                if finite and x.size:
                    delta = np.abs(x-y)
                    idx = np.unravel_index(delta.argmax(),delta.shape)
                    entry["max_component_error"] = float(delta[idx])
                    if key != "q":
                        entry["most_divergent_body"] = str(a["object_names"][idx[1]])
                    if key == "object_poses":
                        entry["max_translation_m"] = float(np.linalg.norm(x[...,:3]-y[...,:3],axis=-1).max())
                        u,v=x[...,3:].astype(float),y[...,3:].astype(float)
                        norm=np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
                        if np.all(norm>0):
                            cosine=np.abs((u*v).sum(axis=-1))/norm
                            entry["max_rotation_deg"] = float(np.degrees(2*np.arccos(np.clip(cosine,0,1))).max())
                entry["agrees"] = bool(finite and not len(failed))
            else:
                entry["agrees"] = False
            fields[key] = entry
    return dict(trajectory_agrees=bool(identity and all(v["agrees"] for v in fields.values())),
                same_clock_controls_and_object_order=identity, fields=fields)
