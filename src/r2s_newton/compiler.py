"""Run with the pinned image's standalone OpenUSD Python."""

import argparse
import os
from pathlib import Path
import shutil
import tempfile

from . import VERSION
from .contract import Blocked, digest, inventory, read_spec, write_json


def unresolved_in_inactive_variants(scene, root, stage, layers, paths, missing):
    from pxr import Sdf, Usd, UsdUtils

    selections = {}
    composed_specs = set()
    for prim in stage.Traverse(Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        for spec in prim.GetPrimStack():
            key = (spec.layer.realPath, spec.path)
            composed_specs.add(key)
            for name in spec.variantSets.keys():
                selected = prim.GetVariantSets().GetVariantSelection(name)
                selections.setdefault((*key, name), set()).add(selected)

    pruned = {}
    for layer in layers:
        for (identifier, path, name), selected in selections.items():
            if identifier != layer.realPath or "" in selected:
                continue
            variants = layer.GetPrimAtPath(path).variantSets[name]
            for variant in variants.variantList:
                if variant.name not in selected and (identifier, variant.path) not in composed_specs:
                    pruned.setdefault(identifier, []).append((path, name, variant.name))
    if not pruned:
        return []

    # Keep each layer's resolver anchor intact while pruning only proven unused opinions.
    with tempfile.TemporaryDirectory(prefix="r2s-usd-variants-") as temporary:
        proof = Path(temporary)
        for name in sorted(paths):
            target = proof / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
        for identifier, branches in pruned.items():
            layer = Sdf.Layer.FindOrOpen(str(proof / Path(identifier).relative_to(root)))
            for path, name, choice in sorted(branches, key=lambda branch: -branch[0].pathElementCount):
                variants = layer.GetPrimAtPath(path).variantSets[name]
                variants.RemoveVariant(variants.variants[choice])
            layer.Save()
        pruned_scene = proof / scene.relative_to(root)
        active_stage = Usd.Stage.Open(str(pruned_scene), load=Usd.Stage.LoadAll)
        if not active_stage or active_stage.GetCompositionErrors():
            return []
        _, _, active_missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(pruned_scene)))
        active_missing = {str(path).replace(str(proof) + "/", str(root) + "/", 1)
                          for path in active_missing}
    return sorted(Path(path).relative_to(root).as_posix() for path in missing - active_missing
                  if Path(path).is_relative_to(root))


def closure(scene, root, *, inactive_variant_unresolved=None):
    from pxr import Sdf, Usd, UsdUtils

    layers, assets, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene)))
    missing = set(map(str, missing))
    blocked = set()

    def check_authored(path):
        if Path(path).is_absolute() or "://" in path or "[" in path:
            blocked.add(f"non-portable asset {path}")
        return path

    for layer in layers:
        scratch = Sdf.Layer.CreateAnonymous()
        scratch.TransferContent(layer)
        UsdUtils.ModifyAssetPaths(scratch, check_authored)
    paths = set()
    for value in [*(layer.realPath for layer in layers), *assets]:
        path = Path(str(value)).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            blocked.add(f"asset outside delivery or missing: {value}")
        else:
            paths.add(path.relative_to(root).as_posix())
    stage = Usd.Stage.Open(str(scene), load=Usd.Stage.LoadAll)
    if not stage:
        blocked.add("cannot open USD stage")
    else:
        blocked.update(str(error) for error in stage.GetCompositionErrors())
    if missing and not blocked and inactive_variant_unresolved is not None:
        inactive = unresolved_in_inactive_variants(scene, root, stage, layers, paths, missing)
        inactive_variant_unresolved.extend(inactive)
        missing.difference_update(str(root / name) for name in inactive)
    blocked.update(missing)
    if blocked:
        raise Blocked("USD dependency closure: " + " | ".join(sorted(blocked)))
    return sorted(paths)


def compile_delivery(source, output, fingerprint, image_id, adapter_hash, *, expected_program_digest=None):
    from pxr import Work
    from .scene import assemble

    if os.environ.get("PXR_WORK_THREAD_LIMIT") != "1" or Work.GetConcurrencyLimit() != 1:
        raise Blocked("Compiler requires USD_CONCURRENCY=1")
    print("USD_CONCURRENCY=1", flush=True)
    contents = inventory(source)
    if expected_program_digest is not None and digest(contents) != expected_program_digest:
        raise Blocked("Delivery files failed integrity checks")
    stage = output / "source"
    shutil.copytree(source, stage)
    if contents != inventory(stage) or contents != inventory(source):
        raise Blocked("Delivery changed during snapshot")
    spec = read_spec(stage)
    scene = stage / "scene.usda"
    inactive = []
    dependencies = closure(scene, stage.resolve(), inactive_variant_unresolved=inactive)
    if spec["initial_state"]:
        dependencies = sorted(set(dependencies) | set(closure(stage / spec["initial_state"], stage.resolve())))
    report, mapping = assemble(scene, output / "assembly.usda")
    resolved = str(output.resolve()) + "/"

    def portable(value):
        if isinstance(value, dict):
            return {portable(k): portable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [portable(item) for item in value]
        if isinstance(value, str):
            return "<session-layer>" if value.startswith("anon:") else value.replace(resolved, "")
        return value

    report["stage"]["used_layers"].sort(key=portable)
    write_json(output / "audit.json", portable(report))
    write_json(output / "path_map.json", mapping)
    inputs = dict(twin_fingerprint=fingerprint, program=contents,
                  usd_dependencies={p: contents[p] for p in dependencies},
                  inactive_variant_unresolved=inactive,
                  task=spec, adapter_version=VERSION, adapter_hash=adapter_hash, image_id=image_id)
    write_json(output / "manifest.json", dict(key=digest(inputs), inputs=inputs, files=inventory(output)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fingerprint")
    parser.add_argument("image_id")
    parser.add_argument("adapter_hash")
    parser.add_argument("--expected-program-digest")
    args = parser.parse_args()
    args.image_id = args.image_id or None
    try:
        compile_delivery(**vars(args))
    except Blocked as error:
        print(f"BLOCKED: {error}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
