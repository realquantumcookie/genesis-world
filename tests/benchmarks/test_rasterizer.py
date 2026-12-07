import statistics
import time

import numpy as np
import pytest


@pytest.fixture
def backend():
    # Decoding happens on the host even when the rasterizer draws on the GPU.
    return None


@pytest.mark.benchmarks
@pytest.mark.parametrize("n_envs", [1, 64])
def test_rasterizer_segmentation_decode(n_envs):
    from genesis.vis.rasterizer_context import RasterizerContext

    context = RasterizerContext.__new__(RasterizerContext)
    segmentation_rgb = np.random.default_rng(0).integers(0, 256, size=(n_envs, 240, 320, 3), dtype=np.uint8)
    for _ in range(3):
        context.seg_idxc_rgb_arr_to_idxc_arr(segmentation_rgb)
    frame_times = []
    for _ in range(20):
        start = time.perf_counter()
        context.seg_idxc_rgb_arr_to_idxc_arr(segmentation_rgb)
        frame_times.append(time.perf_counter() - start)
    print(
        f"Rasterizer segmentation decode ({n_envs} environments): {statistics.median(frame_times) * 1000:.3f} ms/frame"
    )
