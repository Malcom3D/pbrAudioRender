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
import soundfile as sf
from typing import Tuple, Optional, Any
from dataclasses import dataclass, field

from pbrAudioCommon import EntityManager
from pbrAudioCommon import _cartesian_to_spherical, _load_pose
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix

from pbrAudioStorage import StorageEngine

@dataclass
class SphericalSource:
    """
    Spherical source with directional orientation
    """
    entity_manager: EntityManager
    idx: int
    audio_hash: str = None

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

#        hash_input = [src_config.name, src_config.type, src_config.audio_file]
#        hash_str = json.dumps(hash_input, sort_keys=True)
#        self.audio_hash = hashlib.sha256(hash_str.encode()).hexdigest()

    def write_audio(self, frame_idx: int = None, bands_idx: int = None):
        # Load config.audio_file to pbrAudioStorage
        config = self.entity_manager.get('config')
        debug_print('frame_idx', frame_idx, 'config.system.start_frame', config.system.start_frame, 'config.system.current_frame', config.system.current_frame)
        if not (frame_idx == 0 and config.system.start_frame == config.system.current_frame):
            debug_print('Audio already writed')
            return

        storage_engine = StorageEngine(self.entity_manager)
        debug_print("StorageEngine for SphericalSource initialized.")

        # ToDo: use src_config.calibration to write DAG chains for audio signal to acoustic pressure conversion
        audio_data, audio_info = self._read_audio(self.src_config.audio_file, bands_idx)
        for ch_idx in range(audio_data.shape[0]):
            debug_print("write_audio", audio_data.shape, audio_data[ch_idx].shape, audio_data.ndim, audio_data.dtype, np.count_nonzero(audio_data[ch_idx]))
            storage_engine.write(collection=config.acoustic_domain.name, engine="AudioSources", obj_idx=self.src_config.idx, track_name='audio_data', audio_data=audio_data[ch_idx], sample_start=0, metadata={'format': audio_info.format, 'sample_rate': audio_info.samplerate, 'subtype': audio_info.subtype})

    def get_origins(self, listener_position: np.ndarray, frame_idx: int = None, bands_idx: int = None):
        """Initialize rays origin"""
        config = self.entity_manager.get('config')
        n_rays = config.system.number_of_rays

        positions, rotations = _load_pose(self.src_config)
        if self.src_config.static:
            position = positions.reshape(-1, 3)
        else:
            position = positions[frame_idx].reshape(-1, 3)

        return np.full((n_rays, 3), [position], dtype=np.float32)

    def get_directions(self, listener_position: np.ndarray = None, frame_idx: int = None, bands_idx: int = None):
        """Initialize ray directions using Fibonacci sphere distribution."""
        config = self.entity_manager.get('config')
        n_rays = config.system.number_of_rays

        # Fibonacci sphere
        phi = np.pi * (3. - np.sqrt(5.))
        theta = phi * np.arange(n_rays)
        z = np.linspace(1/n_rays - 1, 1 - 1/n_rays, n_rays)
        radius = np.sqrt(1 - z * z)
        y = radius * np.sin(theta)
        x = radius * np.cos(theta)

        directions = np.array(list(zip(x, y, z)), dtype=np.float32)

        positions, rotations = _load_pose(self.src_config)
        if self.src_config.static:
            position = positions.reshape(-1, 3)
        else:
            position = positions[frame_idx].reshape(-1, 3)

        main_dir = listener_position - position
        main_dir_norm = np.linalg.norm(main_dir)
        main_dir_norm = max(main_dir_norm, 1e-16)
        main_dir = main_dir / main_dir_norm

        directions[0] = main_dir

        return directions

    def get_energies(self, listener_position: np.ndarray = None, frame_idx: int = None, bands_idx: int = None):
        # ToDo: use src_config.spatial_freq_response to compute energies
        config = self.entity_manager.get('config')
        n_rays = config.system.number_of_rays
        return np.full((n_rays, 1), 1.0, dtype=np.float32)

    def _read_audio(self, file_path: str, bands_idx: int):
        config = self.entity_manager.get('config')
        try:
            audio_data, sr = sf.read(file_path, dtype=np.float32, always_2d=True)
            audio_info = sf.info(file_path)
            if not audio_info.samplerate == config.system.sample_rate:
                import resampy
                audio_data = resampy.resample(audio_data, audio_info.samplerate, config.system.sample_rate, axis=1)
                audio_info.samplerate = config.system.sample_rate
            return audio_data.T, audio_info
        except sf.LibsndfileError as e:
            print(f"Unsupported or unreadable audio file: {e}")
            return None, None
        except Exception as e:
            print(f"Other error: {e}")
            return None, None
