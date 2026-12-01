import random
import numpy as np
import pyquist as pq
from pyquist.web.theorytab import fetch_theorytab


# ---------------------------------------------------------------------------
# 1. Extract Melody Events from TheoryTab / Hookpad Links via pyquist
# ---------------------------------------------------------------------------

## Get Lucky - daft punk
## https://hookpad.hooktheory.com/?idOfSong=yvmrQ_pyloO

# ---------------------------------------------------------------------------
# 4. Auxiliary function #1: theorytab metadata extractor
# ---------------------------------------------------------------------------

def load_theorytab_melodies(hookpad_urls: list[str]) -> list[list[tuple[float, float]]]:
    """
    Fetches each Hookpad/TheoryTab URL using pyquist and returns sequences
    of (pitch, duration_in_beats) pairs.
    """
    sequences = []
    for url in hookpad_urls:
        _, melody_score, _ = fetch_theorytab(url)
        seq = []
        for event in melody_score:
            # TheoryTab events store pitch and duration in kwargs
            pitch = event.kwargs["pitch"]
            duration = event.kwargs["duration"]
            seq.append((pitch, duration))
        if seq:
            sequences.append(seq)
    return sequences


# ---------------------------------------------------------------------------
# 2. Variable-Order Markov Melody Generator
# ---------------------------------------------------------------------------

def build_markov_table(
    sequences: list[list[tuple[float, float]]], order: int = 1
) -> dict[tuple[tuple[float, float], ...], list[tuple[float, float]]]:
    """Maps a tuple of past (pitch, duration) events to possible next events."""
    table: dict[tuple[tuple[float, float], ...], list[tuple[float, float]]] = {}
    for seq in sequences:
        for i in range(len(seq) - order):
            context = tuple(seq[i : i + order])
            nxt = seq[i + order]
            table.setdefault(context, []).append(nxt)
    return table


def sample_with_temperature(choices: list[tuple[float, float]], temperature: float):
    """Samples an event; lower temperature favors frequent transitions."""
    temp = max(temperature, 0.1)
    counts = {item: choices.count(item) for item in set(choices)}
    unique_items = list(counts.keys())
    weights = [counts[item] ** (1.0 / temp) for item in unique_items]
    return random.choices(unique_items, weights=weights, k=1)[0]


def generate_markov_score(
    sequences: list[list[tuple[float, float]]],
    target_duration_sec: float = 10.0,
    tempo_bpm: float = 110.0,
    order: int = 1,
    temperature: float = 0.85,
) -> pq.Score:
    """Generates a pq.Score of pq.Event objects from TheoryTab data Default: 10 seconds"""
    all_events = [ev for seq in sequences for ev in seq]
    table = build_markov_table(sequences, order=order)
    sec_per_beat = 60.0 / tempo_bpm

    history = [random.choice(all_events)]
    events: list[pq.Event] = []
    current_time = 0.0

    while current_time < target_duration_sec:
        context = tuple(history[-order:])
        if context in table:
            pitch, dur_beats = sample_with_temperature(table[context], temperature)
        else:
            pitch, dur_beats = random.choice(all_events)

        history.append((pitch, dur_beats))

        dur_sec = min(dur_beats * sec_per_beat, target_duration_sec - current_time)
        if dur_sec <= 0.02:
            break

        f_0 = pq.helper.pitch_to_frequency(pitch)
        events.append(pq.Event(time=current_time, kwargs={"f_0": f_0, "T": dur_sec}))
        current_time += dur_sec

    return pq.Score(events)


# ---------------------------------------------------------------------------
# 3. Vocal-Timbre Synthesizer Returning pq.Audio
# ---------------------------------------------------------------------------

def vocal_formant_filter(x: np.ndarray, center_hz: float, q: float, f_s: int) -> np.ndarray:
    """Second-order bandpass resonator for a vocal formant."""
    omega = 2.0 * np.pi * center_hz / f_s
    alpha = np.sin(omega) / (2.0 * max(q, 0.2))
    cos_w = np.cos(omega)

    b0 = alpha / (1.0 + alpha)
    b2 = -b0
    a1 = (-2.0 * cos_w) / (1.0 + alpha)
    a2 = (1.0 - alpha) / (1.0 + alpha)

    y = np.zeros_like(x)
    x1 = x2 = y1 = y2 = 0.0
    for n in range(len(x)):
        x0 = x[n]
        y0 = b0 * x0 + b2 * x2 - a1 * y1 - a2 * y2
        y[n] = y0
        x2, x1 = x1, x0
        y2, y1 = y1, y0
    return y


VOWELS = {
    "a": (750.0, 1200.0, 0.7),   # open "ah"
    "e": (500.0, 1850.0, 0.65),  # mid "eh"
    "i": (300.0, 2350.0, 0.75),  # bright "ee"
    "o": (450.0, 900.0, 0.5),    # rounded "oh"
    "u": (320.0, 800.0, 0.4),    # closed "oo"
}

def make_vocal_instrument(
    timbre_shift: float = 1.0,
    vowels: tuple[str, ...] = ("a", "e", "i", "o", "u"),
):
    def synthesize_vocal_note(f_0: float, T: float, f_s: int = 44100) -> pq.Audio:
        N = int(T * f_s)
        if N <= 0:
            return pq.Audio(np.zeros(1), sample_rate=f_s)

        # Pick a random vowel for this note
        vowel_name = random.choice(vowels)
        base_f1, base_f2, f2_gain = VOWELS[vowel_name]

        # 1. Glottal-like sawtooth buzz source
        phase = (np.arange(N) * f_0 / f_s) % 1.0
        buzz = 2.0 * phase - 1.0

        # 2. Two vowel formants scaled by timbre_shift
        f1 = vocal_formant_filter(buzz, center_hz=base_f1 * timbre_shift, q=5.0, f_s=f_s)
        f2 = vocal_formant_filter(buzz, center_hz=base_f2 * timbre_shift, q=6.0, f_s=f_s)
        voice = f1 + f2_gain * f2

        # 3. Attack/release fade to prevent clicks
        fade = min(int(0.015 * f_s), N // 3)
        if fade > 0:
            env = np.ones(N)
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
            voice *= env

        peak = np.max(np.abs(voice))
        if peak > 1e-8:
            voice = 0.85 * (voice / peak)

        return pq.Audio(voice, sample_rate=f_s)

    return synthesize_vocal_note

def apply_tremolo(
    audio: pq.Audio,
    rate_hz: float = 5.5,
    depth: float = 0.4,
) -> pq.Audio:
    """Apply amplitude tremolo to an existing pq.Audio signal."""
    f_s = audio.sample_rate
    samples = np.asarray(audio.as_mono().samples, dtype=np.float64).squeeze()
    n = len(samples)
    if n == 0:
        return pq.Audio.zeros(0, num_channels=1, sample_rate=f_s)

    depth = float(np.clip(depth, 0.0, 1.0))
    t = np.arange(n, dtype=np.float64) / f_s
    lfo = np.sin(2.0 * np.pi * rate_hz * t)
    gain = 1.0 - depth * 0.5 * (1.0 - lfo)

    out = samples * gain
    return pq.Audio(out, sample_rate=f_s)

# ---------------------------------------------------------------------------
# Granulation (Assignment 7: extract -> overlap-add at synthesis hop)
# ---------------------------------------------------------------------------

def _hann_window(size: int) -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(size) / size)


def _extract_grains(
    source: pq.Audio, grain_length_ms: float = 50.0, grain_hop_ms: float = 25.0
) -> np.ndarray:
    sr = source.sample_rate
    mono_samples = np.asarray(source.as_mono().samples, dtype=np.float32)
    if mono_samples.ndim == 1:
        mono_samples = mono_samples[:, np.newaxis]

    N = max(1, int(round((grain_length_ms / 1000.0) * sr)))
    hop = max(1, int(round((grain_hop_ms / 1000.0) * sr)))
    total_samples = mono_samples.shape[0]
    num_channels = mono_samples.shape[1]

    starts = range(0, total_samples - N + 1, hop)
    frames = [mono_samples[s : s + N] for s in starts]
    if not frames:
        return np.empty((0, N, num_channels), dtype=np.float32)

    win = _hann_window(N)[:, np.newaxis].astype(np.float32)
    grains = np.empty((len(frames), N, num_channels), dtype=np.float32)
    for i, frame in enumerate(frames):
        grains[i] = frame * win
    return grains


def _assemble_grains(
    grains: np.ndarray, grain_hop_ms: float, sample_rate: int
) -> pq.Audio:
    num_grains, num_samples, num_channels = grains.shape
    if num_grains == 0:
        return pq.Audio.zeros(0, num_channels=num_channels, sample_rate=sample_rate)

    hop = max(1, int(round((grain_hop_ms / 1000.0) * sample_rate)))
    total_length = (num_grains - 1) * hop + num_samples
    buffer = pq.Audio.zeros(
        total_length, num_channels=num_channels, sample_rate=sample_rate
    )
    for i in range(num_grains):
        start = i * hop
        buffer.samples[start : start + num_samples] += grains[i]
    return buffer


def apply_granulation(
    audio: pq.Audio,
    speed: float = 1.0,
    grain_length_ms: float = 50.0,
    grain_hop_ms: float = 25.0,
    shuffle: bool = True,
    seed: int = 0,
) -> pq.Audio:
    """Extract Hann-windowed grains, optionally reorder them, and overlap-add."""
    if speed <= 0:
        raise ValueError("speed must be positive.")

    grains = _extract_grains(
        audio, grain_length_ms=grain_length_ms, grain_hop_ms=grain_hop_ms
    )
    if len(grains) > 1 and shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(grains))
        grains = grains[perm]

    synthesis_hop_ms = grain_hop_ms / speed
    return _assemble_grains(
        grains, grain_hop_ms=synthesis_hop_ms, sample_rate=audio.sample_rate
    )


# ---------------------------------------------------------------------------
# Guitar Body (Assignment 8 Task 6: convolve with body IR)
# ---------------------------------------------------------------------------

def apply_bodied_guitar(
    audio: pq.Audio,
    body_path: str = "samples/guitar_tap.wav",
    mix: float = 0.6,
    headroom: float = 0.85,
) -> pq.Audio:
    """Apply a guitar body impulse response using `np.convolve` without clipping."""
    f_s = audio.sample_rate
    src = np.asarray(audio.as_mono().samples, dtype=np.float64).squeeze()
    n_out = len(src)
    if n_out == 0:
        return pq.Audio.zeros(0, num_channels=1, sample_rate=f_s)

    body_audio = pq.Audio.from_file(body_path)
    if body_audio.sample_rate != f_s:
        body_audio = body_audio.resample(f_s)
    body = np.asarray(body_audio.as_mono().samples, dtype=np.float64).squeeze()

    # Normalize body IR so different tap recordings have consistent level
    body_peak = np.max(np.abs(body))
    if body_peak > 1e-12:
        body = body / body_peak

    wet = np.convolve(src, body)[:n_out]
    wet_peak = np.max(np.abs(wet))
    src_peak = np.max(np.abs(src))
    if wet_peak > 1e-12 and src_peak > 1e-12:
        # Match wet RMS/peak roughly to source so convolution doesn't blow up gain
        wet = wet * (src_peak / wet_peak)

    m = float(np.clip(mix, 0.0, 1.0))
    out = (1.0 - m) * src + m * wet

    out_peak = np.max(np.abs(out))
    if out_peak > headroom and out_peak > 1e-12:
        out = out * (headroom / out_peak)

    return pq.Audio(out, sample_rate=f_s)


# ---------------------------------------------------------------------------
#. Auxiliary functions #2: Standardizes a pq.Audio signal to mono at target sample rate
# ---------------------------------------------------------------------------
def _to_mono_30s(
    audio: pq.Audio, target_sr: int = 44100, target_sec: float = 30.0
) -> np.ndarray:
    """Convert audio to mono at target_sr and pad or trim to exact target_sec."""
    if audio.sample_rate != target_sr:
        audio = audio.resample(target_sr)
    arr = np.asarray(audio.as_mono().samples, dtype=np.float64).squeeze()
    n_target = int(round(target_sec * target_sr))
    if len(arr) < n_target:
        out = np.zeros(n_target, dtype=np.float64)
        out[: len(arr)] = arr
        return out
    return arr[:n_target]

# ---------------------------------------------------------------------------
#. Auxiliary functions #3: Sums multiple pq.Audio tracks simultaneously over duration_sec
# ---------------------------------------------------------------------------

def _mix_simultaneous(
    tracks: list[pq.Audio],
    sample_rate: int = 44100,
    duration_sec: float = 30.0,
    headroom: float = 0.85,
) -> pq.Audio:
    """Sum multiple pq.Audio tracks simultaneously over duration_sec with peak headroom."""
    n_target = int(round(duration_sec * sample_rate))
    mixed = np.zeros(n_target, dtype=np.float64)
    for tr in tracks:
        mixed += _to_mono_30s(tr, target_sr=sample_rate, target_sec=duration_sec)
    peak = np.max(np.abs(mixed))
    if peak > headroom and peak > 1e-12:
        mixed = mixed * (headroom / peak)
    return pq.Audio(mixed, sample_rate=sample_rate)

# ---------------------------------------------------------------------------
# 4. Run Pipeline (3 Parameters: order, temperature, timbre_shift)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    HOOKPAD_URLS = [
        "https://hookpad.hooktheory.com/?idOfSong=yvmrQ_pyloO",
    ]

    # Controllable parameters
    CONTEXT_ORDER = 1          # Markov memory depth
    TEMPERATURE = 0.85         # Randomness vs. predictability
    TIMBRE_SHIFT = 1.0         # Shifts vocal formants up (greater than 1) or down (less than 1)
    GUITAR_FILE = "guitar_tap.wav"
    TARGET_DURATION_SEC = 30.0
    TEMPOS_BPM = [30.0, 60.0, 90.0, 120.0]

    melodies = load_theorytab_melodies(HOOKPAD_URLS)
    instrument = make_vocal_instrument(timbre_shift=TIMBRE_SHIFT)

    # 1. Generate 4 original pq.Audio objects (30s each at 30, 60, 90, and 120 BPM)
    originals: list[pq.Audio] = []
    for bpm in TEMPOS_BPM:
        score = generate_markov_score(
            melodies,
            target_duration_sec=TARGET_DURATION_SEC,
            tempo_bpm=bpm,
            order=CONTEXT_ORDER,
            temperature=TEMPERATURE,
        )
        originals.append(score.render(instrument))

    sketch_30, sketch_60, sketch_90, sketch_120 = originals

    # 2. Apply each effect to its corresponding original pq.Audio object
    tremolo_30 = apply_tremolo(sketch_30, rate_hz=5.5, depth=0.4)
    fast_grained_60 = apply_granulation(
        sketch_60,
        speed=1.0,
        grain_length_ms=60.0,
        grain_hop_ms=25.0,
        shuffle=True,
        seed=0,
    )
    slow_grained_90 = apply_granulation(
        sketch_90,
        speed=1.0,
        grain_length_ms=500.0,
        grain_hop_ms=500.0,
        shuffle=True,
        seed=0,
    )
    bodied_120 = apply_bodied_guitar(sketch_120, body_path=GUITAR_FILE, mix=0.6)

    modified: list[pq.Audio] = [
        tremolo_30,
        fast_grained_60,
        slow_grained_90,
        bodied_120,
    ]

    # 3. Mix 0-30s originals simultaneously and 30-60s modified simultaneously
    sr = sketch_30.sample_rate
    first_30s_originals = _mix_simultaneous(
        originals, sample_rate=sr, duration_sec=TARGET_DURATION_SEC
    )
    next_30s_modified = _mix_simultaneous(
        modified, sample_rate=sr, duration_sec=TARGET_DURATION_SEC
    )

    combined_samples = np.concatenate([
        np.asarray(first_30s_originals.samples, dtype=np.float64).squeeze(),
        np.asarray(next_30s_modified.samples, dtype=np.float64).squeeze(),
    ])
    stereo_samples = np.column_stack([combined_samples, combined_samples])  # shape (N, 2)
    final_mix = pq.Audio(stereo_samples, sample_rate=sr)
    final_mix.normalize(peak_dbfs=-1.0)
    # 4. Play and write only the final combined .wav
    print(f"Final mix ready: {final_mix.duration:.2f}s ({final_mix.num_samples} samples)")
    pq.play(final_mix, safe=False)
    final_mix.write("composition.wav")
