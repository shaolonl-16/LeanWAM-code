# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import av
import numpy as np


def _configure_pyav_threads(stream, video_backend_kwargs):
    """Optionally cap FFmpeg decoder threads before the codec is opened.

    Large evaluation fleets can already own thousands of threads.  In that
    situation FFmpeg's automatic thread count may fail with ENOMEM even when
    the host still has plenty of free RAM.  Keep the default behavior unless
    the caller opts in through a backend kwarg or the process environment.
    """
    value = video_backend_kwargs.get("thread_count")
    if value is None:
        value = os.environ.get("STARVLA_PYAV_THREADS")
    if value is None:
        return
    count = int(value)
    if count < 1:
        raise ValueError("PyAV thread_count/STARVLA_PYAV_THREADS must be a positive integer")
    stream.codec_context.thread_count = count


def get_frames_by_timestamps(
    video_path: str,
    timestamps: list[float] | np.ndarray,
    video_backend: str = "pyav",
    video_backend_kwargs: dict = {},
) -> np.ndarray:
    if video_backend != "pyav":
        raise ValueError("LeanWAM uses the PyAV video decoder")
    container = None
    try:
        container = av.open(video_path)
        stream = container.streams.video[0]
        _configure_pyav_threads(stream, video_backend_kwargs)
        time_base = float(stream.time_base)
        fps = float(stream.average_rate) if stream.average_rate else float(stream.guessed_rate)
        duration = float(stream.duration * time_base) if stream.duration else None
        loaded_frames = []
        for target_ts in timestamps:
            target_pts = int(target_ts / time_base)
            container.seek(target_pts, stream=stream, backward=True, any_frame=False)
            closest_frame = None
            closest_ts_diff = float("inf")
            for frame in container.decode(video=0):
                current_ts = float(frame.pts * time_base)
                current_diff = abs(current_ts - target_ts)
                if current_diff < closest_ts_diff:
                    if closest_frame is not None:
                        del closest_frame
                    closest_ts_diff = current_diff
                    closest_frame = frame
                if current_ts > target_ts and current_diff > closest_ts_diff:
                    break
                if current_ts > target_ts + 1.0:
                    break
            if closest_frame is not None:
                frame_data = closest_frame.to_ndarray(format="rgb24")
                loaded_frames.append(frame_data)
                del closest_frame
            else:
                raise ValueError(f"Unable to find frame at timestamp {target_ts}")
        frames = np.array(loaded_frames)
        return frames
    finally:
        if container is not None:
            container.close()
            container = None
