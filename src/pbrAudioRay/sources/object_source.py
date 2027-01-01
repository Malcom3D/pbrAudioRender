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

from objectDispersion import RayDispersion

from pbrAudioCommon import EntityManager
from pbrAudioCommon import _cartesian_to_spherical, _load_pose
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix

@dataclass
class ObjectSource:
    """
    Mesh object source with dispersion patterns from pbrAudioDispersion
    """
    entity_manager: EntityManager
    idx: int
    parent_obj_idx: int = None

    def __post_init__(self):
        config = self.entity_manager.get('config')

        set_debug(config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        self.frequency_bands = self.entity_manager.get('frequency_bands')
        self.n_bands = len(self.frequency_bands.get_bands())

        for src_config in config.sources:
            if src_config.idx == self.idx:
                self.src_config = src_config
                break

        for parent_obj_config in config.objects:
            if self.src_config.hash == parent_obj_config.hash:
                self.parent_obj_idx = parent_obj_config.idx
                break

        self.ray_dispersion = RayDispersion(self.entity_manager)

    def write_audio(self, frame_idx: int, bands_idx: int):
        """audio already on the storage"""
        debug_print('Audio already in storage')
        return

    def get_origins(self, listener_position: np.ndarray, frame_idx: int, bands_idx: int):
        """Initialize ray origins using pbrAudioDispersion ObjectDispersion module."""
        config = self.entity_manager.get('config')
        n_rays = config.system.number_of_rays
#        source_origins, _, _ = self.ray_dispersion.get_source_positions_and_rays(self.idx, listener_position, frame_idx, bands_idx, n_rays)
        source_origins, _, _ = self.ray_dispersion.get_source_positions_and_rays(self.parent_obj_idx, listener_position, frame_idx, bands_idx, n_rays)

        return source_origins

    def get_directions(self, listener_position: np.ndarray, frame_idx: int, bands_idx: int):
        """Initialize ray directions using pbrAudioDispersion ObjectDispersion module."""
        config = self.entity_manager.get('config')
        n_rays = config.system.number_of_rays

#        _, directions, _ = self.ray_dispersion.get_source_positions_and_rays(self.idx, listener_position, frame_idx, bands_idx, n_rays)
        _, directions, _ = self.ray_dispersion.get_source_positions_and_rays(self.parent_obj_idx, listener_position, frame_idx, bands_idx, n_rays)

        return directions

    def get_energies(self, listener_position: np.ndarray, frame_idx: int, bands_idx: int):
        """Initialize ray energies using pbrAudioDispersion ObjectDispersion module."""
        config = self.entity_manager.get('config')
        n_rays = config.system.number_of_rays

#        _, _, energies = self.ray_dispersion.get_source_positions_and_rays(self.idx, listener_position, frame_idx, bands_idx, n_rays)
        _, _, energies = self.ray_dispersion.get_source_positions_and_rays(self.parent_obj_idx, listener_position, frame_idx, bands_idx, n_rays)

        debug_print('get_energies:', energies.shape)

        return energies
