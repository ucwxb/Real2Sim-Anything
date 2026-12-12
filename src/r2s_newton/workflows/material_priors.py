"""Household material starting values and exploratory intervals (low, start, high).

Density uses SI units. Sliding friction is an effective dry-contact seed and
depends on both surfaces. Textile coefficients use Newton VBD conventions.
Intervals are tuning hypotheses, not measurement uncertainties.
"""

# Solid density (kg/m³), effective sliding friction (dimensionless).
SOLIDS = {
    "wood": ((300, 650, 950), (.2, .45, .8)),
    "glass": ((2200, 2500, 2800), (.1, .35, .8)),
    "glazed_ceramic": ((1900, 2400, 2800), (.12, .4, .85)),
    "aluminum": ((2600, 2700, 2850), (.15, .4, .85)),
    "steel": ((7600, 7850, 8100), (.12, .4, .85)),
    "polypropylene": ((890, 910, 960), (.12, .3, .65)),
    "hdpe": ((940, 955, 980), (.1, .25, .6)),
    "pet": ((1320, 1380, 1420), (.15, .35, .7)),
    "rigid_plastic": ((890, 1050, 1450), (.1, .35, .8)),
    "rubber": ((900, 1100, 1450), (.3, .8, 1.4)),
    "cardboard": ((100, 400, 850), (.25, .5, .85)),
}

# Areal mass (kg/m²) and solver stretch, bend, damping. Refit after remeshing.
TEXTILES = {
    "thin_cloth": ((.06, .16, .30), (300, 1000, 3000), (.001, .008, .03), (.002, .01, .04)),
    "pile_cloth": ((.25, .46, .8), (800, 2400, 4800), (.01, .04, .09), (.003, .01, .05)),
    "padded_textile": ((.25, .55, 1.2), (500, 1700, 4500), (.02, .07, .2), (.005, .03, .09)),
    "elastic_sheet": ((.1, .35, .9), (100, 500, 1800), (.001, .008, .04), (.003, .02, .08)),
}

# Density (kg/m³) and dynamic viscosity (Pa·s), nominal room temperature.
LIQUIDS = {
    "water_like": ((990, 998, 1030), (.0007, .001, .002)),
    "cooking_oil": ((890, 920, 940), (.025, .08, .15)),
    "viscous_liquid": ((950, 1150, 1450), (.02, .3, 8.)),
}


def ranges(profile):
    if profile in SOLIDS:
        return dict(zip(("density", "sliding_friction"), SOLIDS[profile]))
    if profile in TEXTILES:
        return dict(zip(("areal_density_kg_m2", "stretch", "bend", "damping"), TEXTILES[profile]))
    if profile in LIQUIDS:
        return dict(zip(("density_kg_m3", "viscosity_pa_s"), LIQUIDS[profile]))
    return {}


def seed_asset(asset, review):
    """Initialize a newly generated spec exactly once, before caching or refinement."""
    profile = review["profile"]
    asset["material_prior"] = {"profile": profile, "ranges_low_start_high": ranges(profile),
                               "evidence": review["evidence"], "uncertainty": review["uncertainty"]}
    if profile == "mixed":
        asset["material_prior"]["components"] = review["components"]
        asset["material_prior"]["component_ranges"] = {
            name: ranges(material) for name, material in review["components"].items()
        }
    if profile in LIQUIDS or profile in TEXTILES:
        params = asset["physics"].setdefault("parameters", {})
        params.update({key: interval[1] for key, interval in ranges(profile).items()})
    elif profile in SOLIDS or profile == "mixed":
        for part in asset["parts"]:
            selected = part.get("material_profile", profile)
            allowed = review.get("components", {}).values() if profile == "mixed" else (profile,)
            if selected != "unknown" and selected not in allowed:
                raise ValueError("Select a reviewed material or unknown for each collision part")
            if selected == "unknown":
                continue
            part["material_profile"] = selected
            priors = ranges(selected)
            part["material_prior_ranges"] = priors
            if part.get("density_basis", "solid") == "solid":
                part["density"] = priors["density"][1]
            elif part["density_basis"] != "effective_proxy" or "density" not in part:
                raise ValueError("Supply an effective density for the collision proxy")
            part["friction"] = [priors["sliding_friction"][1], *part.get("friction", [.8, .01, .001])[1:]]
    return asset
