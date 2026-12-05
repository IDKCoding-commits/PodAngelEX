# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""Toxicity filtering with Detoxify.

Split from the old functions.py. The Detoxify logic itself is untouched:
same model ('original'), same threshold keys and ordering, same cleaning
rules. The heavy ``detoxify``/``torch`` imports are deferred to
:func:`load_detoxify` so importing this module stays cheap and headless.
"""

import re
from collections import namedtuple

WordToMute = namedtuple('WordToMute', ['word', 'start', 'end'])
SegmentToMute = namedtuple('SegmentToMute', ['start', 'end'])

detox_model = None


def load_detoxify(device: str = 'cpu', log=print):
    """Load the Detoxify model (optionally onto ``device``) and cache it.

    Mirrors the old run_program/run_program_gui loader verbatim, including
    the fallbacks when the installed Detoxify does not accept ``device``.
    """
    global detox_model
    from detoxify import Detoxify
    try:
        import inspect
        sig = inspect.signature(Detoxify.__init__)
        if 'device' in sig.parameters:
            detox_model = Detoxify('original', device=device)
            log(f"Loaded Detoxify model on device: {device}")
        else:
            detox_model = Detoxify('original')
            log("Loaded Detoxify model (device parameter not supported, using default)")
    except Exception as e:
        log(f"Warning: Could not specify device for Detoxify model: {e}")
        detox_model = Detoxify('original')
        log("Loaded Detoxify model (fallback to default device)")
    return detox_model


# Cleans text so that segment muting won't be inflated by swear words, staying context based
def clean_text(text: str, words_to_remove: list) -> str:
    cleaned = text
    for word in words_to_remove:
        cleaned = re.sub(rf'\b{re.escape(word)}\b', '', cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


# Takes the file, keywords, and configured thresholds, and outputs the exact times needed to cut at
def audio_cleaner(transcribed_file: dict, bad_words: dict, thresholds: list) -> tuple:
    words_to_mute = []
    segments_to_mute = []
    swear_words = {s.lower() for s in bad_words.get('swears', [])}

    for segment in transcribed_file.get('segments', []):
        for word in segment.get('words', []):
            word_text = word.get('text', '').lower().strip('.,!?')
            if word_text in swear_words:
                words_to_mute.append(WordToMute(
                    word['text'],
                    float(word['start']),
                    float(word['end'])
                ))

    global detox_model
    if detox_model is None:
        print("Warning: detox_model not initialized")
        return words_to_mute, segments_to_mute

    swear_set = {m.word.lower().strip('.,!?') for m in words_to_mute}

    for segment in transcribed_file.get('segments', []):
        cleaned_text = clean_text(segment.get('text', ''), list(swear_set))

        if not cleaned_text.strip():
            continue

        ratings = detox_model.predict(cleaned_text)
        toxic = any([
            ratings.get('toxicity', 0) > thresholds[0],
            ratings.get('severe_toxicity', 0) > thresholds[1],
            ratings.get('obscene', 0) > thresholds[2],
            ratings.get('threat', 0) > thresholds[5],
            ratings.get('insult', 0) > thresholds[4],
            ratings.get('identity_attack', 0) > thresholds[3],
        ])

        if toxic:
            segments_to_mute.append(SegmentToMute(
                float(segment['start']),
                float(segment['end'])
            ))
    return words_to_mute, segments_to_mute
