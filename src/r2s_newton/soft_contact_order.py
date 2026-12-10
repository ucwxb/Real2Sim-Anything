"""Order cloth contact rows by particle and shape after Warp compaction."""

import numpy as np


SOFT_ROWS = ("particle", "shape", "body_pos", "body_vel", "normal")


def order_soft_contacts(contacts):
    """Keep the active rows and the collision kernel's thread lookup aligned."""
    count = int(contacts.soft_contact_count.numpy()[0])
    if count < 2:
        return
    if count > contacts.soft_contact_max:
        raise RuntimeError("Cannot order a truncated cloth contact buffer")

    rows = {key: getattr(contacts, f"soft_contact_{key}").numpy() for key in ("particle", "shape")}
    order = np.lexsort((rows["shape"][:count], rows["particle"][:count]))
    if np.array_equal(order, np.arange(count)):
        return

    for key in SOFT_ROWS:
        array = getattr(contacts, f"soft_contact_{key}")
        values = rows[key] if key in rows else array.numpy()
        values[:count] = values[order]
        array.assign(values)

    ids = contacts.soft_contact_tids.numpy()
    active = (ids >= 0) & (ids < count)
    if active.any():
        inverse = np.empty(count, dtype=ids.dtype)
        inverse[order] = np.arange(count, dtype=ids.dtype)
        ids[active] = inverse[ids[active]]
        contacts.soft_contact_tids.assign(ids)
