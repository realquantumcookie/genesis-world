import statistics
import time

import pytest

from ..conftest import lazy_imports

with lazy_imports():
    import genesis as gs

pytestmark = [pytest.mark.benchmarks, pytest.mark.cache(False), pytest.mark.debug(False)]


@pytest.mark.parametrize("n_envs", [1, 64])
def test_raster_segmentation_throughput(n_envs, factory_logger):
    res = (320, 240)
    scene = gs.Scene(
        renderer=gs.renderers.Rasterizer(),
        vis_options=gs.options.VisOptions(split_envs=True, segmentation_level="entity"),
        show_viewer=False,
        show_FPS=False,
    )
    scene.add_entity(gs.morphs.Box(size=(0.5, 0.5, 0.5), fixed=True))
    camera = scene.add_camera(res=res, pos=(1.0, 0.0, 1.0), lookat=(0.0, 0.0, 0.0), GUI=False)
    start = time.perf_counter()
    scene.build(n_envs=n_envs)
    compile_time = time.perf_counter() - start
    try:
        for _ in range(5):
            camera.render(rgb=False, segmentation=True)
        samples = []
        for _ in range(30):
            start = time.perf_counter()
            camera.render(rgb=False, segmentation=True)
            samples.append(time.perf_counter() - start)
    finally:
        scene.destroy()
    median_seconds = statistics.median(samples)
    hparams = {"env": "raster_segmentation", "batch_size": n_envs, "resolution": "320x240"}
    with factory_logger(hparams) as logger:
        logger.write(
            {"compile_time": compile_time, "frame_ms": median_seconds * 1e3, "runtime_fps": n_envs / median_seconds}
        )
