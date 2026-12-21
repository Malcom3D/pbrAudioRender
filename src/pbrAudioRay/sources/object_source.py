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
import json
import hashlib
import numpy as np
from typing import Tuple, Optional, Any
from dataclasses import dataclass, field

from objectDispersion import ObjectDispersion

from pbrAudioCommon import EntityManager
from pbrAudioCommon import _cartesian_to_spherical, _load_pose

@dataclass
class ObjectSource:
    """
    Mesh object source with dispersion patterns from pbrAudioDispersion
    """
    entity_manager: EntityManager
    idx: int

    def __post_init__(self):
        config = self.entity_manager.get('config')

        for src_config in config.sources:
            if src_config.idx == self.idx:
                self.src_config = src_config

        # ToDo dispersion_calculator.compute must be lazy in ObjectDispersion
        self.dispersion_calculator = ObjectDispersion(self.entity_manager)

    def get_origins(self, frame_idx: int = 0):
        """Initialize rays origin"""
        config = self.entity_manager.get('config')
        n_rays = config.system.number_of_rays

        self.dispersion_calculator.compute(self.idx, frame_idx)

        return self.dispersion_calculator.get_origins(n_rays)

    def get_directions(self, main_dir: np.ndarray, frame_idx: int = 0):
        """Initialize ray directions using Fibonacci sphere distribution."""
        config = self.entity_manager.get('config')
        n_rays = config.system.number_of_rays

        self.dispersion_calculator.compute(self.idx, frame_idx)

        return self.dispersion_calculator.get_directions(n_rays)

    def get_tracks(self):
        """return tracks from pbrAudioStorage"""
        pass
