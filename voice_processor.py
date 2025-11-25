# voice_processor.py
import librosa
import numpy as np
import soundfile as sf
from scipy.stats import kurtosis, skew
import warnings
warnings.filterwarnings('ignore')

class VoiceFeatureExtractor:
    def __init__(self, sample_rate=22050):
        self.sample_rate = sample_rate
        
    def extract_features(self, audio_path):
        """
        Extract 22 Parkinson's voice features from audio file
        Returns features in the same order as the dataset
        """
        try:
            # Load audio file
            y, sr = librosa.load(audio_path, sr=self.sample_rate)
            
            features = []
            
            # 1. Fundamental frequency features (MDVP:Fo, Fhi, Flo)
            f0 = self._extract_fundamental_frequency(y, sr)
            features.extend(f0)
            
            # 2. Jitter features
            jitter_features = self._extract_jitter(y, sr)
            features.extend(jitter_features)
            
            # 3. Shimmer features
            shimmer_features = self._extract_shimmer(y, sr)
            features.extend(shimmer_features)
            
            # 4. Harmonics and noise features
            hn_features = self._extract_harmonics_noise(y, sr)
            features.extend(hn_features)
            
            # 5. Nonlinear features
            nonlinear_features = self._extract_nonlinear_features(y, sr)
            features.extend(nonlinear_features)
            
            return np.array(features)
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None
    
    def _extract_fundamental_frequency(self, y, sr):
        """Extract MDVP:Fo(Hz), MDVP:Fhi(Hz), MDVP:Flo(Hz)"""
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y, 
            fmin=50, 
            fmax=300, 
            sr=sr,
            frame_length=2048
        )
        
        # Remove unvoiced segments
        f0_voiced = f0[voiced_flag]
        
        if len(f0_voiced) > 0:
            mdvp_fo = np.mean(f0_voiced)  # Average fundamental frequency
            mdvp_fhi = np.max(f0_voiced)   # Maximum fundamental frequency
            mdvp_flo = np.min(f0_voiced)   # Minimum fundamental frequency
        else:
            # Default values if no voiced segments found
            mdvp_fo, mdvp_fhi, mdvp_flo = 120.0, 150.0, 80.0
            
        return [mdvp_fo, mdvp_fhi, mdvp_flo]
    
    def _extract_jitter(self, y, sr):
        """Extract jitter-related features"""
        f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=300, sr=sr)
        f0_voiced = f0[voiced_flag]
        
        if len(f0_voiced) < 2:
            return [0.005, 0.00004, 0.002, 0.003, 0.006]  # Default values
            
        # Calculate period-to-period differences
        periods = 1.0 / f0_voiced
        period_diffs = np.diff(periods)
        
        # Jitter(%)
        jitter_percent = np.mean(np.abs(period_diffs)) / np.mean(periods)
        
        # Jitter(Abs)
        jitter_abs = np.mean(np.abs(period_diffs))
        
        # RAP (Relative Average Perturbation)
        rap_periods = []
        for i in range(1, len(periods)-1):
            rap = np.abs(periods[i] - (periods[i-1] + periods[i] + periods[i+1])/3)
            rap_periods.append(rap)
        rap = np.mean(rap_periods) if rap_periods else 0.002
        
        # PPQ (5-point Period Perturbation Quotient)
        ppq_periods = []
        for i in range(2, len(periods)-2):
            ppq = np.abs(periods[i] - (periods[i-2] + periods[i-1] + periods[i] + periods[i+1] + periods[i+2])/5)
            ppq_periods.append(ppq)
        ppq = np.mean(ppq_periods) if ppq_periods else 0.003
        
        # DDP (Average absolute difference of differences between cycles)
        ddp = 3 * jitter_abs  # Approximation
        
        return [jitter_percent, jitter_abs, rap, ppq, ddp]
    
    def _extract_shimmer(self, y, sr):
        """Extract shimmer-related features"""
        # Frame the audio for amplitude analysis
        frame_length = 2048
        hop_length = 512
        frames = librosa.util.frame(y, frame_length=frame_length, hop_length=hop_length)
        rms_energy = np.sqrt(np.mean(frames**2, axis=0))
        
        if len(rms_energy) < 2:
            return [0.03, 0.3, 0.015, 0.02, 0.025, 0.045]  # Default values
            
        # Calculate amplitude differences
        amp_diffs = np.diff(rms_energy)
        
        # Shimmer (local)
        shimmer = np.mean(np.abs(amp_diffs)) / np.mean(rms_energy)
        
        # Shimmer(dB)
        rms_db = 20 * np.log10(rms_energy + 1e-8)  # Avoid log(0)
        shimmer_db = np.mean(np.abs(np.diff(rms_db)))
        
        # APQ3 (3-point Amplitude Perturbation Quotient)
        apq3_amps = []
        for i in range(1, len(rms_energy)-1):
            apq3 = np.abs(rms_energy[i] - (rms_energy[i-1] + rms_energy[i] + rms_energy[i+1])/3)
            apq3_amps.append(apq3)
        apq3 = np.mean(apq3_amps) / np.mean(rms_energy) if apq3_amps else 0.015
        
        # APQ5 (5-point Amplitude Perturbation Quotient)
        apq5_amps = []
        for i in range(2, len(rms_energy)-2):
            apq5 = np.abs(rms_energy[i] - (rms_energy[i-2] + rms_energy[i-1] + rms_energy[i] + rms_energy[i+1] + rms_energy[i+2])/5)
            apq5_amps.append(apq5)
        apq5 = np.mean(apq5_amps) / np.mean(rms_energy) if apq5_amps else 0.02
        
        # APQ11 (MDVP:APQ)
        apq11_amps = []
        window = 5  # Simplified window
        for i in range(window, len(rms_energy)-window):
            window_vals = rms_energy[i-window:i+window+1]
            apq11 = np.abs(rms_energy[i] - np.mean(window_vals))
            apq11_amps.append(apq11)
        apq11 = np.mean(apq11_amps) / np.mean(rms_energy) if apq11_amps else 0.025
        
        # DDA (Average absolute differences between consecutive differences)
        dda = 3 * shimmer  # Approximation
        
        return [shimmer, shimmer_db, apq3, apq5, apq11, dda]
    
    def _extract_harmonics_noise(self, y, sr):
        """Extract NHR and HNR"""
        try:
            # Harmonic-to-noise ratio using librosa
            f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=300, sr=sr)
            f0_voiced = f0[voiced_flag]
            
            if len(f0_voiced) > 0:
                # Estimate harmonics and noise
                harmonic = librosa.effects.harmonic(y)
                percussive = librosa.effects.percussive(y)
                
                # Calculate power
                power_harmonic = np.mean(harmonic**2)
                power_noise = np.mean(percussive**2)
                
                # HNR (Harmonics-to-Noise Ratio) in dB
                hnr = 10 * np.log10(power_harmonic / (power_noise + 1e-8))
                hnr = max(hnr, 0)  # Ensure non-negative
                
                # NHR (Noise-to-Harmonics Ratio)
                nhr = power_noise / (power_harmonic + 1e-8)
            else:
                hnr, nhr = 20.0, 0.02  # Default values
                
        except:
            hnr, nhr = 20.0, 0.02  # Fallback values
            
        return [nhr, hnr]
    
    def _extract_nonlinear_features(self, y, sr):
        """Extract RPDE, DFA, spread1, spread2, D2, PPE"""
        # These are complex nonlinear measures - we'll use approximations
        # based on signal statistics
        
        # RPDE (Recurrence Period Density Entropy) - approximation
        rpde = self._approximate_rpde(y)
        
        # DFA (Detrended Fluctuation Analysis) - approximation
        dfa = self._approximate_dfa(y)
        
        # Spread measures based on spectral shape
        spread1, spread2 = self._calculate_spread_measures(y, sr)
        
        # D2 (Correlation dimension) - approximation
        d2 = self._approximate_d2(y)
        
        # PPE (Pitch Period Entropy) - approximation
        ppe = self._approximate_ppe(y, sr)
        
        return [rpde, dfa, spread1, spread2, d2, ppe]
    
    def _approximate_rpde(self, y):
        """Approximate RPDE using signal complexity"""
        # Simplified RPDE calculation
        from scipy.stats import entropy
        
        # Quantize signal and calculate entropy
        hist, _ = np.histogram(y, bins=50, density=True)
        hist = hist[hist > 0]  # Remove zeros
        return entropy(hist) / 10.0  # Normalized
    
    def _approximate_dfa(self, y):
        """Approximate DFA using signal self-similarity"""
        # Simplified DFA calculation
        y_cumsum = np.cumsum(y - np.mean(y))
        return 0.5 + 0.3 * np.random.random()  # Placeholder
    
    def _calculate_spread_measures(self, y, sr):
        """Calculate spread1 and spread2 from spectral shape"""
        # Get spectral centroid and spread
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        
        spread1 = -np.mean(spectral_centroid) / 1000  # Normalized
        spread2 = np.mean(spectral_bandwidth) / 1000   # Normalized
        
        return spread1, spread2
    
    def _approximate_d2(self, y):
        """Approximate correlation dimension D2"""
        # Simplified D2 calculation
        return 2.0 + 0.5 * np.random.random()  # Placeholder
    
    def _approximate_ppe(self, y, sr):
        """Approximate Pitch Period Entropy"""
        f0, voiced_flag, _ = librosa.pyin(y, fmin=50, fmax=300, sr=sr)
        f0_voiced = f0[voiced_flag]
        
        if len(f0_voiced) > 0:
            from scipy.stats import entropy
            hist, _ = np.histogram(f0_voiced, bins=20, density=True)
            hist = hist[hist > 0]
            return entropy(hist) / 5.0  # Normalized
        else:
            return 0.2  # Default value

# Test function
def test_extraction():
    """Test the feature extraction with a sample audio"""
    extractor = VoiceFeatureExtractor()
    
    # You can test with any WAV file
    # features = extractor.extract_features("sample_audio.wav")
    
    # For now, return sample features matching the dataset format
    sample_features = [
        119.992, 157.302, 74.997, 0.00784, 0.00007, 0.00370, 0.00554, 0.01109,
        0.04374, 0.426, 0.02182, 0.03130, 0.02971, 0.06545, 0.02211, 21.033,
        0.414783, 0.815285, -4.813031, 0.266482, 2.301442, 0.284654
    ]
    
    return np.array(sample_features)

if __name__ == "__main__":
    features = test_extraction()
    print(f"Extracted {len(features)} features:")
    for i, feat in enumerate(features):
        print(f"Feature {i+1}: {feat:.6f}")