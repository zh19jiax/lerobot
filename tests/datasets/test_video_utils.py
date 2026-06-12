#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for frame retrieval in ``lerobot.datasets.video_utils``."""

from pathlib import Path

import pytest
import torch

pytest.importorskip("torchcodec", reason="torchcodec is required (install lerobot[dataset])")

from lerobot.datasets.video_utils import (  # noqa: E402
    FrameTimestampError,
    decode_video_frames_torchcodec,
)

TEST_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "encoded_videos"
CLIP_4_FRAMES = TEST_ARTIFACTS_DIR / "clip_4frames.mp4"  # 4 frames @ 30 fps, valid indices 0..3


def test_decode_torchcodec_clamps_timestamp_past_last_frame():
    """Regression test for #3513.

    With real-capture (wall-clock) timestamps, jitter can make the last queried
    timestamp round to ``num_frames`` (one past the last valid frame index),
    which used to raise ``IndexError`` inside the decoder. The index must be
    clamped so the last frame is returned and the tolerance check arbitrates.
    """
    # 0.12 s * 30 fps rounds to frame index 4; valid indices are 0..3.
    frames = decode_video_frames_torchcodec(CLIP_4_FRAMES, [0.12], tolerance_s=0.05)
    assert frames.shape[0] == 1

    last_frame = decode_video_frames_torchcodec(CLIP_4_FRAMES, [3 / 30], tolerance_s=1e-3)
    assert torch.equal(frames, last_frame)


def test_decode_torchcodec_far_out_of_bounds_timestamp_still_raises():
    """Clamping must not mask genuinely bad timestamps: a query far past the end
    of the video is still rejected by the tolerance check."""
    with pytest.raises(FrameTimestampError):
        decode_video_frames_torchcodec(CLIP_4_FRAMES, [5.0], tolerance_s=0.05)
