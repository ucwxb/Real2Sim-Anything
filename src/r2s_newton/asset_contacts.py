"""Archive the active Newton contact pairs between authored scene assets."""
import numpy as np


class AssetContacts:
    def __init__(self, assets, mapping, shape_labels, geom_shapes):
        self.names = sorted(assets)
        lookup = {}
        moving_links = set()
        for index, name in enumerate(self.names):
            parent = "/World/Assets/" + name
            model = assets[name].get("physics", {})
            for part in range(len(assets[name]["parts"])):
                body = parent
                if model.get("kind") == "hinge":
                    body += "/Moving" if part in model["moving_parts"] else "/Base"
                path = f"{body}/part_{part}"
                label = mapping.get(path, mapping.get(body, body) + f"/part_{part}")
                lookup[label] = index
                if model.get("kind") == "hinge" and part in model["moving_parts"]:
                    moving_links.add(label)
        self.geom = np.array([lookup.get(str(shape_labels[i]), -1) if 0 <= i < len(shape_labels) else -1
                              for i in geom_shapes], dtype=int)
        self.labels = [str(shape_labels[i]) if 0 <= i < len(shape_labels) else "" for i in geom_shapes]
        self.hinge_geoms = np.array([label in moving_links for label in self.labels], dtype=bool)
        self.record_hinges = self.hinge_geoms.any()
        self.link_pairs = []
        self.moving = np.array([assets[name]["dynamic"] for name in self.names], dtype=bool)
        self.samples, self.pairs, self.gaps = [], [], []

    def add(self, sample, geom, dist):
        if not self.names:
            return
        valid = ((geom >= 0) & (geom < len(self.geom))).all(axis=1)
        if self.record_hinges:
            ids = geom[valid]
            gaps = dist[valid]
            near = self.hinge_geoms[ids].any(axis=1) & (gaps <= .001)
            if near.any():
                ordered = np.sort(ids[near], axis=1)
                pairs, inverse = np.unique(ordered, axis=0, return_inverse=True)
                minimum = np.full(len(pairs), np.inf)
                np.minimum.at(minimum, inverse, gaps[near])
                self.link_pairs.extend((sample,a,b,float(gap)) for (a,b),gap in zip(pairs,minimum))
        ids = self.geom[geom[valid]]
        a, b = ids.T
        keep = (a >= 0) & (b >= 0) & (a != b) & (self.moving[a] | self.moving[b])
        if not keep.any():
            return
        a, b = a[keep], b[keep]
        pairs, inverse = np.unique(np.minimum(a,b)*len(self.names) + np.maximum(a,b), return_inverse=True)
        gaps = np.full(len(pairs), np.inf)
        np.minimum.at(gaps, inverse, dist[valid][keep])
        self.samples.extend([sample]*len(pairs))
        self.pairs.extend(pairs)
        self.gaps.extend(gaps)

    def save(self, output, hz, substeps):
        if self.record_hinges:
            rows = np.asarray(self.link_pairs).reshape(-1,4)
            np.savez_compressed(output/"hinge-shape-contacts.npz", labels=self.labels,
                moving_geom=self.hinge_geoms, substep=rows[:,0].astype(np.int32),
                geom=rows[:,1:3].astype(np.int32), min_signed_distance_m=rows[:,3].astype(np.float32),
                substeps_per_second=hz*substeps)
        counts = np.bincount(self.geom[self.geom >= 0], minlength=len(self.names))
        np.savez_compressed(output/"asset-contacts.npz", names=self.names, geom_count=counts,
                            substep=np.asarray(self.samples,dtype=np.int32), pair=np.asarray(self.pairs,dtype=np.int32),
                            min_signed_distance_m=np.asarray(self.gaps,dtype=np.float32), substeps_per_second=hz*substeps)
