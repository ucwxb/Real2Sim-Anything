FROM nvcr.io/nvidia/isaac-sim:6.0.1

USER root
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# OpenUSD 25.11 needs single-threaded physics import for complex Newton scenes.
RUN set -eu; \
    app=/isaac-sim/exts/isaacsim.simulation_app/isaacsim/simulation_app/simulation_app.py; \
    set -- /isaac-sim/extscache/omni.usd.config-*/omni/usd_config/extension.py; \
    test "$#" -eq 1; \
    grep -Fq 'os.environ["PXR_WORK_THREAD_LIMIT"] = str(num_threads)' "$app"; \
    grep -Fq 'os.environ["PXR_WORK_THREAD_LIMIT"] = "16"' "$1"; \
    sed -i 's/os\.environ\["PXR_WORK_THREAD_LIMIT"\] = str(num_threads)/os.environ.setdefault("PXR_WORK_THREAD_LIMIT", str(num_threads))/' "$app"; \
    sed -i 's/os\.environ\["PXR_WORK_THREAD_LIMIT"\] = "16"/os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "16")/' "$1"

ENV NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility \
    OMNI_KIT_ALLOW_ROOT=1 \
    PXR_WORK_THREAD_LIMIT=1 \
    ISAACSIM_VERSION=6.0.1

ENTRYPOINT []

# In Isaac Sim 6.0.1 the stage importer requests MuJoCo attributes even for XPBD.
RUN set -eu; \
    stage=/isaac-sim/exts/isaacsim.physics.newton/isaacsim/physics/newton/impl/newton_stage.py; \
    grep -Fq '[SchemaResolverNewton(), SchemaResolverMjc(), SchemaResolverPhysx()]' "$stage"; \
    sed -i 's/\[SchemaResolverNewton(), SchemaResolverMjc(), SchemaResolverPhysx()\]/[SchemaResolverNewton(), SchemaResolverPhysx()]/' "$stage"
