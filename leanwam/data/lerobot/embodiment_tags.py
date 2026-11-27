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

from enum import Enum


class EmbodimentTag(Enum):
    FRANKA = "franka"
    NEW_EMBODIMENT = "new_embodiment"  # Internal mixture container, not a training embodiment.


EMBODIMENT_TAG_MAPPING = {EmbodimentTag.FRANKA.value: 25, EmbodimentTag.NEW_EMBODIMENT.value: 31}
ROBOT_TYPE_TO_EMBODIMENT_TAG = {"libero_franka": EmbodimentTag.FRANKA}
