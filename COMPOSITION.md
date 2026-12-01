# Computer Music Composition

## Title

Luck

## Program notes

I based this program in the concept of constrained randomness as a texture. My tool focuses in the use of Markov transitioning tables to generate melodies based in the note transitioning bias of a piece given by the user. This final project generates 4 juxtaposed melodies based on the same song, "Get Lucky" by daft punk, as luck is the centerpiece of the harmony among them, each 30 bmp faster than the other. The project exposes all melodies in the first half, called "exposition". The second half, applies different effects like tremolo, fast and slow granulation, and commuted syntesis with a guitar tap to each melody, resulting in a messy but surprisingly expresive duos between the granulated and ungranulated groups, called "luck".

## Motivation

Algorithmic composition was one of my reasons to come to  the class, so I loved learning about it and applying it in this project. I hoped that my final project could emulate expressiveness through chaos, as opposed to the order and methodic composition I have learned throughout my musical studies.

## Computer music techniques

1. Markov chain melody generation — assigment 9, build_markov_table(), sample_with_temperature(), and generate_markov_score(). Heard across both sections: layered in the first half (0:00–0:30) as four simultaneous melodies at 30, 60, 90, and 120 BPM, and as the underlying source material in the second half (0:30–1:00). A first-order Markov table maps each (pitch, duration) event to observed next events from the fetched Hookpad melody and samples transitions using temperature-scaled weights (count ** (1.0 / temp)).

2. Formant-filtered subtractive vocal synthesis — assigment 9, vocal_formant_filter() and make_vocal_instrument(). Heard throughout 0:00–0:30 across all four tempo layers and in the processed signals from 0:30–1:00. Each note generates a sawtooth wave at f_0 and passes it through two second-order bandpass resonator filters tuned to random vowel formants ("a", "e", "i", "o", "u") scaled by timbre_shift, with linear attack/release fades and peak normalization.

3. Amplitude tremolo — assigment 4, apply_tremolo(). Heard in the second half (0:30–1:00) mixed with the other three processed tracks, derived from the 30 BPM melody. A 5.5 Hz sine LFO modulates amplitude with depth=0.4 via gain = 1.0 - depth * 0.5 * (1.0 - lfo).

4. Granular synthesis with grain shuffling — assigment 7 , _hann_window(), _extract_grains(), _assemble_grains(), and apply_granulation(). Heard in the second half (0:30–1:00): fast granulation (60 ms grains, 25 ms hop, derived from the 60 BPM melody) creates a dense shuffled texture, while slow granulation (500 ms grains, 500 ms hop, derived from the 90 BPM melody) shuffles half-second chunks end-to-end. Hann-windowed grains are extracted at grain_hop_ms, randomly permuted with np.random.default_rng(seed), and overlap-added at grain_hop_ms / speed.

## Creative tool

I used my melody_generator tool on "Get Lucky" by Daft Punk, fetching the melody events from its Hookpad/Hooktheory link and generating four 30-second scores using the same Markov and vocal-synthesis settings (order=1, temperature=0.85, timbre_shift=1.0) while varying tempo across 30, 60, 90, and 120 BPM. The code for the tool was imbedded into the file, since I wanted the user to be able to generate a full collage at once, rather than having to wait to generate 4 different files. I have included the original code for assigment 9 in a different file, but I had to leave the project as I originally used to generate the collage file.

## Mixing

All eight 30-second tracks are kept in memory as pq.Audio objects, converted to mono, and padded or trimmed to an exact 30-second sample count before summing. The first 30 seconds mix all four original melodies simultaneously, and the second 30 seconds mix the four processed tracks (tremolo at 30 BPM, fast shuffled granulation at 60 BPM, slow shuffled granulation at 90 BPM, and bodied guitar convolution at 120 BPM) simultaneously. Each block is limited to a 0.85 headroom ceiling when its peak exceeds 0.85 to prevent clipping during summation, then concatenated into a single 60-second mono output (composition.wav) without separate panning.

## Code execution instructions

It is all in the same file, the only assets that it requires are internet access and the guitar_tap.wav file used for convolution. 

You can just run it using the command: python final_composition.py . 

The dependencies should be the same used throughout the class

```sh
python final_composition.py          # generates the full collage
```

## AI Workflow

I used gemini to create auxiliary functions for to use samples from hook theorytab and for mixing them together. Auxiliary function #1 helps me format the metadata extracted from the hooktheory link into pitch,duration pairs. ALthough it is similar to the fectching function in pyquist, I needed a format more similar to a midi file to be more easily translated and processed into the markov table. Auxiliary function #2 and #3 were needed because the files, mostly those who were granulated, kept getting shorter and longer than expected, desynchronizing the entire project. Auxiliary function #2 helps me cut the sample mixes into stricly 30 seconds and standarize the sample rates, using the functions segment() from numpy to ensure there is no padding (mostly helpful in the granulated samples). Auxiliary function #3 uses a headroom limit which was helfull decrasing the amount of distorsion in the sound, restraining the amplitudes to 0.85 instead of hardclipping at +1.0. 

I also had partial help in the findind the right values for vowels. For the project I wanted to emulate a vocal quality (based on chapter 14.2), so it also helped me come up with preset vocal values for the format resonators, as opposed to having different audio files (since it was taking too long to process the granulated versions). All vowels are based in a buzzing sound, then reshaped into vowels, which improved the efficiency of the program. It also helped me randomize the selection of a new vowel for each new note. 

## Other tools

**A few sentences describing your usage of any tools _besides_ code and AI** that you used to produce `composition.wav` or your visual. Example:

No.

## Citations

- "guitar_tap.wav" extracted from the assets for assigment 8.
- The choir and part of the verse present in the hooktheory extract of Daft Punk - "Get Lucky" via [TheoryTab](https://hookpad.hooktheory.com/?idOfSong=yvmrQ_pyloO)
- Background image of my slide -- "arrows lots direction right left" by geralt in the Pixabay platform. Unsure if it was AI generated. https://pixabay.com/illustrations/arrows-lots-direction-right-left-3776254/

## Additional comments for the instructor or TAs

I apologize for the resubmission, there was a formating problem with the autograder since my /src code was all imbedded in the assigment9.py file. I just created a different file called melody_generator.py which is the original tool, but I would have to keep the original code for the assigment, now renamed final_composition.py. The code for the final composition was kept the same since it would created problems with the logic of the assigment. and updated this to match the execution instructions. The image and composition file are the same.

## Sharing

I give permission for my _composition and visual_ to be posted on the course website after the concert [Y/n]: yes

I would like my composition to be attributed in the concert program to the following name (e.g., your real name, an artist moniker, or "Anonymous"): Andres Perez Rangel
