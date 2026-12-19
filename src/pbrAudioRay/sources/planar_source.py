# Copyright (C) 2025 Malcom3D <malcom3d.gpl@gmail.com>
#
# This file is part of pbrAudio.
#
# pbrAudio is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# pbrAudio is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with pbrAudio.  If not, see <https://www.gnu.org/licenses/>.
# SPDX-License-Identifier: GPL-3.0-or-later

import os
import numpy as np
from typing import Tuple, List
from dataclasses import dataclass, field

from pbrAudioCommon import EntityManager
from pbrAudioCommon import _cartesian_to_spherical

@dataclass
class PlanarSource:
    """
    Planar source with directional orientation
    """
    entity_manager: EntityManager
    idx: int

    def __post_init__(self): 
        config = self.entity_manager.get('config')
        for src_config in config.sources:
            if src_config.idx == self.idx:
                self.src_config = src_config

        # ToDo: load self.src_config.audio_file to pbrAudioStorage

    def get_origins(self, frame_idx: int = 0):
        """Initialize rays origin"""
        config = self.entity_manager.get('config')
        n_rays = config.system.number_of_rays

        positions, rotations = _load_pose(self.src_config)
        position = positions[frame_idx].reshape(-1, 3)
        height, width = self.src_config.size

        points = np.random.uniform(low=[-width/2, -height/2, 0], high=[width/2, height/2, 0], size=(n_rays, 3))

        return points - position

    def get_directions(self, frame_idx: int = 0):
        """Initialize ray directions"""
        config = self.entity_manager.get('config')
        n_rays = config.system.number_of_rays

        positions, rotations = _load_pose(self.src_config)
        position = positions[0].reshape(-1, 3)
        rotation = rotations[1].reshape(-1, 3)
        height, width = self.src_config.size
