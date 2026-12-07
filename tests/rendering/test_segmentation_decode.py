import numpy as np
import pytest


@pytest.fixture
def backend():
    # This is a NumPy transform, not a simulation or GL context test.
    return None


@pytest.mark.required
@pytest.mark.parametrize("batched", [False, True])
def test_segmentation_rgb_decode(batched):
    from genesis.vis.rasterizer_context import RasterizerContext

    # GL readback can be a flipped view, and background is encoded as all zeros.
    segmentation_rgb = np.array(
        [[[0, 0, 0], [0, 0, 1], [1, 0, 0]], [[0, 1, 0], [0x12, 0x34, 0x56], [255, 255, 255]]], dtype=np.uint8
    )
    expected = np.array([[0, 1, 0x10000], [0x100, 0x123456, 0xFFFFFF]], dtype=np.int64)
    if batched:
        segmentation_rgb = np.stack((segmentation_rgb, segmentation_rgb[:, ::-1]))
        expected = np.stack((expected, expected[:, ::-1]))
    segmentation_rgb = segmentation_rgb[..., ::-1, :, :]
    context = RasterizerContext.__new__(RasterizerContext)
    np.testing.assert_array_equal(
        context.seg_idxc_rgb_arr_to_idxc_arr(segmentation_rgb), expected[..., ::-1, :], strict=True
    )
