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

__version__ = "0.1.14"
__author__ = "Malcom3D"
__description__ = "3D rays based acoustic rendering engine"

from .core.acoustic_engine import AcousticEngine
from .engine.wave_propagator import WavePropagator
from .engine.interfaces.scattering import ScatteringInterface
from .engine.interfaces.absorption import AbsorptionInterface
from .engine.interfaces.reflection import ReflectionInterface
from .engine.interfaces.transmission import TransmissionInterface
from .engine.ray_tracer import AcousticRayTracer
from .engine.interface import InterfaceManager
from .sources.spherical_source import SphericalSource
from .sources.planar_source import PlanarSource
from .outputs.base_output import BaseOutput
from .outputs.hypercardioid_output import HypercardioidOutput
from .outputs.omnidirectional_output import OmnidirectionalOutput
from .outputs.ambisonic_output import AmbisonicOutput
from .outputs.cardioid_output import CardioidOutput
from .outputs.figure8_output import Figure8Output
from .renderer.renderer_engine import RendererEngine
from .lib.acoustic_object import AcousticObject
from .lib.ambisonic_to_stereo_hrtf import AmbisonicToStereoHRTF
from .lib.ray_data import RayData
from .lib.output_data import OutputData
from .lib.ambisonic_ir_interpolator import AmbisonicIRInterpolator
from .lib.ambisonic_decoder import AmbisonicDecoder
from .lib.ir_denoiser import IRDenoiser
from .lib.geometry_data import GeometryData
from .lib.material_properties import MaterialProperties
from .lib.ambisonic_convolver import AmbisonicTimeVaryingConvolver
from .lib.ambisonic_convolver import MultibandAmbisonicConvolver
from .lib.medium_properties import MediumProperties

__all__ = [
    'SphericalSource',
    'PlanarSource',
    'WavePropagator',
    'ScatteringInterface',
    'AbsorptionInterface',
    'ReflectionInterface',
    'TransmissionInterface',
    'AcousticRayTracer',
    'InterfaceManager',
    'BaseOutput',
    'HypercardioidOutput',
    'OmnidirectionalOutput',
    'AmbisonicOutput',
    'CardioidOutput',
    'Figure8Output',
    'RendererEngine',
    'AcousticEngine',
    'AcousticObject',
    'AmbisonicToStereoHRTF',
    'RayData',
    'OutputData',
    'AmbisonicIRInterpolator',
    'AmbisonicDecoder',
    'IRDenoiser',
    'GeometryData',
    'MaterialProperties',
    'AmbisonicTimeVaryingConvolver',
    'MultibandAmbisonicConvolver',
    'MediumProperties',
]
