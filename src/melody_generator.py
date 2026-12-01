import random
import numpy as np
import pyquist as pq
from pyquist.web.theorytab import fetch_theorytab

VOWELS: dict[str, tuple[float, float, float]] = {
    "a": (750.0, 1200.0, 0.7),   # open "ah"
    "e": (500.0, 1850.0, 0.65),  # mid "eh"
    "i": (300.0, 2350.0, 0.75),  # bright "ee"
    "o": (450.0, 900.0, 0.5),    # rounded "oh"
    "u": (320.0, 800.0, 0.4),    # closed "oo"
}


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
    """Generates a pq.Score of pq.Event objects from TheoryTab data."""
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
# 3. Formant-Based Vocal-Timbre Synthesizer Returning pq.Audio
# ---------------------------------------------------------------------------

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


VOWELS: dict[str, tuple[float, float, float]] = {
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
    """
    Returns an instrument function compatible with score.render(...)
    that accepts (f_0, T, f_s) and returns pq.Audio using random vowel presets.
    """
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


# ---------------------------------------------------------------------------
# 4. Run Pipeline (4 Parameters: melody preset, order, temperature, timbre_shift)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    HOOKPAD_URLS = [
        #CONTROLABLE PARAMETER: melody preset for bias in the markov table
        # default: "get Lucky" by Daft Punk
        "https://hookpad.hooktheory.com/?idOfSong=yvmrQ_pyloO",
    ]

    # CONTROLABLE PARAMETERS:
    CONTEXT_ORDER = 1       # Markov memory depth
    TEMPERATURE = 0.85      # Randomness vs. predictability
    TIMBRE_SHIFT = 1.0      # Shifts vocal formants up (>1) or down (<1)

    melodies = load_theorytab_melodies(HOOKPAD_URLS)
    #CONTROLABLE PARAMETER: length (seconds), tempo (bpm)
    generated_score = generate_markov_score(
        melodies,
        target_duration_sec=10.0,
        tempo_bpm=80.0,
        order=CONTEXT_ORDER,
        temperature=TEMPERATURE,
    )

    instrument = make_vocal_instrument(timbre_shift=TIMBRE_SHIFT)
    sketch = generated_score.render(instrument)

    mono_samples = np.asarray(sketch.as_mono().samples, dtype=np.float64).squeeze()
    stereo_samples = np.column_stack([mono_samples, mono_samples])
    stereo_sketch = pq.Audio(stereo_samples, sample_rate=sketch.sample_rate)
    stereo_sketch.normalize(peak_dbfs=-1.0)
    pq.play(stereo_sketch)
    stereo_sketch.write("assignment9.wav")
    print(f"Rendered {stereo_sketch.duration:.2f}s ({stereo_sketch.num_samples} samples)")