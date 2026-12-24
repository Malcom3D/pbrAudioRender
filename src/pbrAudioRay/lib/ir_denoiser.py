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

import numpy as np
import numba as nb
from numba import prange
from scipy import signal
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field

@dataclass
class IRDenoiser:
    """
    Denoise and reconstruct impulse responses from stochastic ray tracing.
    Uses temporal coherence, frequency-domain smoothing, and energy redistribution.
    """
    
    # Smoothing parameters
    temporal_window: int = 5  # Number of frames for temporal smoothing
    freq_smoothing_bands: int = 3  # Number of adjacent frequency bands to average
    energy_redistribution_radius: int = 3  # Samples for energy redistribution
    
    # Threshold parameters
    min_energy_threshold: float = 1e-6  # Minimum energy to keep
    outlier_std_multiplier: float = 3.0  # Outlier detection threshold
    sparsity_threshold: float = 0.1  # Fraction of empty bins to trigger filling
    
    # Reconstruction parameters
    use_temporal_coherence: bool = True
    use_frequency_smoothing: bool = True
    use_energy_redistribution: bool = True
    use_phase_preservation: bool = True
    
    def __post_init__(self):
        self._filters = {}
        
        
    def denoise_ir_sequence(self, ir_sequence: np.ndarray, frame_indices: Optional[np.ndarray] = None, sample_rate: int = 48000) -> np.ndarray:
        """
        Denoise a sequence of impulse responses.
        
        Args:
            ir_sequence: Shape (n_frames, n_channels, n_samples) or (n_frames, n_samples)
            frame_indices: Optional array of frame indices for temporal coherence
            sample_rate: Audio sample rate
            
        Returns:
            Denoised IR sequence with same shape
        """
        # Ensure 3D array
        if ir_sequence.ndim == 2:
            ir_sequence = ir_sequence[:, np.newaxis, :]
        
        n_frames, n_channels, n_samples = ir_sequence.shape
        
        # Create output array
        denoised = ir_sequence.copy().astype(np.float64)
        
        # Step 1: Remove outliers in energy domain
        if self.use_energy_redistribution:
            denoised = self._remove_outliers(denoised)
        
        # Step 2: Temporal coherence smoothing
        if self.use_temporal_coherence and n_frames > 1:
            denoised = self._temporal_smoothing(denoised, frame_indices)
        
        # Step 3: Frequency-domain smoothing
        if self.use_frequency_smoothing and n_channels > 1:
            denoised = self._frequency_smoothing(denoised)
        
        # Step 4: Energy redistribution for sparse bins
        if self.use_energy_redistribution:
            denoised = self._redistribute_energy(denoised)
        
        # Step 5: Apply minimum energy threshold
        denoised = self._apply_energy_threshold(denoised)
        
        # Step 6: Smooth with exponential decay envelope
        denoised = self._apply_reverberation_envelope(denoised, sample_rate)
        
        return denoised.astype(np.float32)
    
    def denoise_single_ir(self, ir: np.ndarray, sample_rate: int = 48000) -> np.ndarray:
        """
        Denoise a single impulse response.
        
        Args:
            ir: Shape (n_channels, n_samples) or (n_samples,)
            sample_rate: Audio sample rate
            
        Returns:
            Denoised IR
        """
        # Convert to sequence format
        if ir.ndim == 1:
            ir = ir[np.newaxis, :]
        ir_sequence = ir[np.newaxis, :, :]
        
        denoised = self.denoise_ir_sequence(ir_sequence, sample_rate=sample_rate)
        return denoised[0]
    
    def _remove_outliers(self, ir_sequence: np.ndarray) -> np.ndarray:
        """
        Remove outlier samples using statistical methods.
        """
        n_frames, n_channels, n_samples = ir_sequence.shape
        
        for ch in range(n_channels):
            # Compute energy envelope
            energy = np.abs(ir_sequence[:, ch, :]) ** 2
            
            # Find outliers in each frame
            for frame in range(n_frames):
                frame_energy = energy[frame]
                
                # Compute statistics
                mean_energy = np.mean(frame_energy)
                std_energy = np.std(frame_energy)
                
                # Identify outliers
                outlier_mask = frame_energy > (mean_energy + self.outlier_std_multiplier * std_energy)
                
                if np.any(outlier_mask):
                    # Replace outliers with local median
                    for idx in np.where(outlier_mask)[0]:
                        left = max(0, idx - 2)
                        right = min(n_samples, idx + 3)
                        local_median = np.median(frame_energy[left:right])
                        scale = np.sqrt(local_median / (frame_energy[idx] + 1e-10))
                        ir_sequence[frame, ch, idx] *= scale
        
        return ir_sequence
    
    def _temporal_smoothing(self, ir_sequence: np.ndarray, frame_indices: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Apply temporal coherence smoothing across frames.
        Uses weighted average based on frame proximity.
        """
        n_frames, n_channels, n_samples = ir_sequence.shape
        
        if n_frames < 2:
            return ir_sequence
        
        # Create temporal weights (Gaussian)
        half_window = self.temporal_window // 2
        weights = np.exp(-0.5 * (np.arange(-half_window, half_window + 1) ** 2) / (half_window / 2) ** 2)
        weights /= weights.sum()
        
        smoothed = ir_sequence.copy()
        
        for ch in range(n_channels):
            for frame in range(n_frames):
                # Get temporal neighborhood
                left = max(0, frame - half_window)
                right = min(n_frames, frame + half_window + 1)
                
                # Adjust weights for boundary
                valid_weights = weights[half_window - (frame - left): half_window + (right - frame)]
                valid_weights /= valid_weights.sum()
                
                # Apply weighted average
                for sample in range(n_samples):
                    if np.abs(ir_sequence[frame, ch, sample]) > self.min_energy_threshold:
                        neighborhood = ir_sequence[left:right, ch, sample]
                        smoothed[frame, ch, sample] = np.sum(neighborhood * valid_weights)
        
        return smoothed
    
    def _frequency_smoothing(self, ir_sequence: np.ndarray) -> np.ndarray:
        """
        Smooth across frequency bands to reduce spectral spikiness.
        """
        n_frames, n_channels, n_samples = ir_sequencesequence.shape
        
        if n_channels < 2:
            return ir_sequence
        
        # Design smoothing kernel
        half_bands = self.freq_smoothing_bands // 2
        kernel = np.exp(-0.5 * (np.arange(-half_bands, half_bands + 1) ** 2) / (half_bands / 2) ** 2)
        kernel /= kernel.sum()
        
        smoothed = ir_sequence.copy()
        
        # Apply frequency-domain smoothing using convolution
        for frame in range(n_frames):
            for sample in range(n_samples):
                # Get frequency band values
                band_values = ir_sequence[frame, :, sample]
                
                # Apply convolution with kernel
                smoothed[frame, :, sample] = np.convolve(band_values, kernel, mode='same')
        
        return smoothed
    
    def _redistribute_energy(self, ir_sequence: np.ndarray) -> np.ndarray:
        """
        Redistribute energy from sparse bins to fill gaps.
        """
        n_frames, n_channels, n_samples = ir_sequence.shape
        
        for ch in range(n_channels):
            for frame in range(n_frames):
                # Compute energy envelope
                energy = np.abs(ir_sequence[frame, ch, :]) ** 2
                
                # Find sparse regions
                energy_norm = energy / (np.max(energy) + 1e-10)
                sparse_mask = energy_norm < self.min_energy_threshold
                
                # Check sparsity level
                sparsity = np.mean(sparse_mask)
                
                if sparsity > self.sparsity_threshold:
                    # Redistribute energy from nearby samples
                    radius = self.energy_redistribution_radius
                    
                    for idx in range(n_samples):
                        if sparse_mask[idx]:
                            # Collect nearby energy
                            left = max(0, idx - radius)
                            right = min(n_samples, idx + radius + 1)
                            nearby_energy = energy[left:right]
                            nearby_mask = ~sparse_mask[left:right]
                            
                            if np.any(nearby_mask):
                                # Calculate weighted average
                                weights = np.exp(-0.5 * (np.arange(left, right) - idx) ** 2 / (radius / 2) ** 2)
                                weights *= nearby_mask.astype(float)
                                weights /= weights.sum() + 1e-10
                                
                                # Compute smoothed energy
                                smoothed_energy = np.sum(nearby_energy * weights)
                                
                                # Apply to IR with random phase
                                if self.use_phase_preservation:
                                    # Preserve phase from nearest non-sparse sample
                                    nearest = np.where(nearby_mask)[0][0] + left
                                    phase = np.angle(ir_sequence[frame, ch, nearest])
                                else:
                                    phase = np.random.uniform(-np.pi, np.pi)
                                
                                ir_sequence[frame, ch, idx] = np.sqrt(smoothed_energy) * np.exp(1j * phase)
        
        return ir_sequence
    
    def _apply_energy_threshold(self, ir_sequence: np.ndarray) -> np.ndarray:
        """
        Apply minimum energy threshold to remove noise floor.
        """
        for ch in range(ir_sequence.shape[1]):
            for frame in range(ir_sequence.shape[0]):
                energy = np.abs(ir_sequence[frame, ch, :]) ** 2
                max_energy = np.max(energy)
                
                if max_energy > 0:
                    threshold = max_energy * self.min_energy_threshold
                    mask = energy < threshold
                    ir_sequence[frame, ch, mask] = 0.0
        
        return ir_sequence
    
    def _apply_reverberation_envelope(self, 
                                     ir_sequence: np.ndarray,
                                     sample_rate: int) -> np.ndarray:
        """
        Apply smooth exponential decay envelope to enforce physical plausibility.
        """
        n_frames, n_channels, n_samples = ir_sequence.shape
        
        # Estimate reverberation time from energy decay
        for ch in range(n_channels):
            for frame in range(n_frames):
                # Compute energy envelope
                energy = np.abs(ir_sequence[frame, ch, :]) ** 2
                
                # Find peak index
                peak_idx = np.argmax(energy)
                
                if peak_idx < n_samples - 1:
                    # Estimate decay rate from energy after peak
                    post_peak_energy = energy[peak_idx:]
                    
                    # Smooth energy envelope
                    window = int(sample_rate * 0.01)  # 10ms window
                    smoothed_energy = signal.savgol_filter(post_peak_energy, min(window * 2 + 1, len(post_peak_energy) // 2 * 2 + 1), 2)
                    
                    # Fit exponential decay
                    decay_rate = self._estimate_decay_rate(smoothed_energy, sample_rate)
                    
                    # Generate target envelope
                    times = np.arange(n_samples - peak_idx) / sample_rate
                    target_envelope = np.exp(-decay_rate * times)
                    
                    # Apply envelope to ensure smooth decay
                    scale = np.sqrt(target_envelope / (smoothed_energy / (np.max(smoothed_energy) + 1e-10) + 1e-10))
                    scale = np.clip(scale, 0.1, 10.0)  # Limit scaling
                    
                    ir_sequence[frame, ch, peak_idx:] *= scale
        
        return ir_sequence
    
    def _estimate_decay_rate(self, energy_envelope: np.ndarray, sample_rate: int) -> float:
        """
        Estimate exponential decay rate from energy envelope.
        """
        # Convert to dB
        energy_db = 10 * np.log10(energy_envelope + 1e-10)
        
        # Fit linear regression to dB decay
        times = np.arange(len(energy_db)) / sample_rate
        
        # Only use early part of decay (before noise floor)
        early_idx = np.where(energy_db > np.max(energy_db) - 40)[0]
        
        if len(early_idx) > 10:
            # Linear regression
            A = np.vstack([times[early_idx], np.ones(len(early_idx))]).T
            slope, _ = np.linalg.lstsq(A, energy_db[early_idx], rcond=None)[0]
            
            # Convert slope to decay rate (dB/s to 1/s)
            decay_rate = -slope / (10 * np.log10(np.e))
            
            # Clamp to reasonable range
            decay_rate = np.clip(decay_rate, 0.5, 20.0)
        else:
            decay_rate = 5.0  # Default ~200ms RT60
        
        return decay_rate
    
    def reconstruct_from_sparse_data(self, ray_hits: Dict[str, np.ndarray], n_samples: int, sample_rate: int = 48000) -> np.ndarray:
        """
        Reconstruct IR from sparse ray hit data.
        
        Args:
            ray_hits: Dictionary with 'energies', 'phases', 'delays', 'directions'
            n_samples: Number of samples in output IR
            sample_rate: Audio sample rate
            
        Returns:
            Reconstructed IR array (n_channels, n_samples)
        """
        energies = ray_hits['energies']
        phases = ray_hits.get('phases', np.zeros_like(energies))
        delays = ray_hits['delays']
        directions = ray_hits.get('directions', None)
        
        n_hits = len(energies)
        
        # Initialize IR buffer
        ir = np.zeros(n_samples, dtype=np.complex128)
        
        # Place each hit in the IR buffer
        for i in range(n_hits):
            sample_idx = int(np.round(delays[i] * sample_rate))
            
            if sample_idx < n_samples:
                # Add complex amplitude
                amplitude = np.sqrt(energies[i]) * np.exp(1j * phases[i])
                ir[sample_idx] += amplitude
        
        # Apply denoising
        ir_denoised = self.denoise_single_ir(np.abs(ir), sample_rate)
        
        # Reconstruct phase
        if self.use_phase_preservation:
            # Use original phases where available, interpolate elsewhere
            phase_interp = np.interp(np.arange(n_samples), 
                                    np.round(delays * sample_rate).astype(int),
                                    phases)
            ir_final = ir_denoised * np.exp(1j * phase_interp)
        else:
            ir_final = ir_denoised
        
        return ir_final
    
    def compute_smoothed_energy_decay(self, ir: np.ndarray, sample_rate: int = 48000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute smoothed energy decay curve (EDC) for quality assessment.
        
        Returns:
            (time_array, edc_array)
        """
        if ir.ndim > 1:
            ir = np.mean(ir, axis=0)
        
        # Compute energy
        energy = np.abs(ir) ** 2
        
        # Compute Schroeder backward integration
        edc = = np.cumsum(energy[::-1])[::-1]
        edc_db = 10 * np.log10(edc + 1e-10)
        
        # Smooth EDC
        window = int(sample_rate * 0.01)  # 10ms window
        if window > 1:
            edc_db = signal.savgol_filter(edc_db, min(window * 2 + 1, len(edc_db) // 2 * 2 + 1), 2)
        
        times = np.arange(len(edc_db)) / sample_rate
        
        return times, edc_db
    
    def assess_ir_quality(self, ir: np.ndarray, sample_rate: int = 48000) -> Dict[str, float]:
        """
        Assess quality metrics of denoised IR.
        
        Returns:
            Dictionary with quality metrics
        """
        if ir.ndim > 1:
            ir = np.mean(ir, axis=0)
        
        metrics = {}
        
        # Energy distribution uniformity
        energy = np.abs(ir) ** 2
        nonzero_mask = energy > 0
        if np.any(nonzero_mask):
            energy_nonzero = energy[nonzero_mask]
            metrics['energy_uniformity'] = np.std(energy_nonzero) / (np.mean(energy_nonzero) + 1e-10)
        else:
            metrics['energy_uniformity'] = 1.0
        
        # Sparsity measure
        metrics['sparsity'] = np.mean(energy < self.min_energy_threshold * np.max(energy))
        
        # Temporal continuity (smoothness of decay)
        times, edc_db = self.compute_smoothed_energy_decay(ir, sample_rate)
        edc_diff = np.diff(edc_db)
        metrics['temporal_smoothness'] = np.std(edc_diff) / (np.abs(np.mean(edc_diff)) + 1e-10)
        
        # Signal-to-noise ratio estimate
        noise_floor = np.percentile(energy, 10)
        signal_peak = np.max(energy)
        metrics['snr_estimate'] = 10 * np.log10(signal_peak / (noise_floor + 1e-10))
        
        return metrics
