"""Code copied unchanged from other projects, so the engine runs where those projects are not installed (Kaggle).

canary_lab_detector.py
    Canary Lab's rule checker, `deviation_detector.py`, from the teammate's study in the folder above this repo
    (GitHub Klairmonng/gemini-redteam, commit 48f9ebb, file last changed in 3acf07c on 2026-11-20). Copied
    byte for byte (line endings as committed); `drift_engine.leak_levels` loads a fresh copy per secret and
    re-points it there. A test keeps the copy equal to the original when that folder is present. Never edit
    the copy: take a new one and record the commit here.
"""
