# Household material initialization

Use the multi-view source-material review before generating geometry. Inspect the interacting surface at contact, the silhouette, the free edge or wall, and the release. Name the visible part, camera, frame, observation and uncertainty. Use a broader family when the footage only supports one. Use separate profiles for a composite like a steel pot with a wooden handle. Mark an unresolved component unknown.

The [catalog](../../../../src/r2s_newton/workflows/material_priors.py) supplies the low, starting and high values. Initial generation writes the starting values into the asset spec. The USD carries the source hypothesis and prior intervals. Later adjustments start from the active parameter values. Existing asset caches retain their tuned values.

| Asset | Seeded properties | First observable for calibration |
| --- | --- | --- |
| Wood, glass, ceramic, aluminum, steel, rigid plastics, rubber, cardboard | Density in kg/m³ and effective dry sliding friction | Compare known mass against modeled material volume. Check slip onset against the actual pad or support. |
| Thin cloth, pile cloth, padded textile, elastic sheet | Areal mass in kg/m², Newton VBD stretch, bend and damping | Compare drape, strain during lift and recovery after release with the same rest mesh and time step. |
| Water-like liquid, cooking oil, other visibly viscous liquid | Density in kg/m³ and dynamic viscosity in Pa·s | Compare discharge onset, stream and delivered volume at matched vessel angle and fill. |

For a hollow object, apply bulk density to its walls. A solid proxy filling an empty cavity needs its own effective density. Cardboard bulk density depends on the modeled envelope and corrugation. The rubber profile initializes rigid contact surfaces. Bending and squeezing a thick rubber part require a suitable deformable model. A single liquid viscosity approximates flow in a limited regime. Keep temperature, fill, wall thickness, cloth layers, contact pair and mesh resolution in the calibration record.

Representative density and viscosity values have reference anchors. The exploratory intervals, friction coefficients and textile solver settings are engineering seeds. The pile profile starts from the grey towel trial that retained a two-ply grasp and still exceeded the stretch target. Change one implicated group per trial and retain fit and holdout evidence. [Common substance densities](https://openstax.org/books/university-physics-volume-1/pages/14-1-fluids-density-and-pressure) · [Fluid viscosity](https://openstax.org/books/university-physics-volume-1/pages/14-7-viscosity-and-turbulence) · [Polymer densities, RIVM Table 1](https://open.overheid.nl/documenten/ronl-ddc6858956171e2d8e6024e7bd7855bea2f2626f/pdf)
