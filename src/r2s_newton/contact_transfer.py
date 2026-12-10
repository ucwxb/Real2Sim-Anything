"""Preserve Newton's sorted contact order through MJWarp's atomic compaction."""
import numpy as np


FIELDS = ("dist", "pos", "frame", "includemargin", "friction", "solref", "solreffriction",
          "solimp", "dim", "geom", "efc_address", "worldid")


def reorder(contact, mapping, count):
    """Align every compacted contact field and the converter's cached Newton-to-MJWarp lookup."""
    ids = mapping.numpy()
    active = np.flatnonzero(ids >= 0)
    order = ids[active]
    expected = np.arange(count, dtype=ids.dtype)
    if np.array_equal(order, expected):
        return False
    if not np.array_equal(np.sort(order), expected):
        raise RuntimeError("Newton contact transfer did not produce a bijection over active MJWarp contacts")
    for name in FIELDS:
        field = getattr(contact, name)
        values = field.numpy()
        values[:count] = values[order]
        field.assign(values)
    ids[active] = expected
    mapping.assign(ids)
    return True


def install(solver):
    if hasattr(solver, "_r2s_transfer_readback"):
        return
    convert = solver._convert_contacts_to_mjwarp
    stats = dict(calls=0, reordered=0, max_active=0)
    def convert_in_newton_order(model, state, contacts):
        convert(model, state, contacts)
        data = solver.mjw_data
        count = int(data.nacon.numpy()[0])
        stats["reordered"] += int(reorder(data.contact, solver._contact_tid_to_cid, count))
        stats["calls"] += 1
        stats["max_active"] = max(stats["max_active"], count)
    solver._convert_contacts_to_mjwarp = convert_in_newton_order
    solver._r2s_transfer_readback = stats
