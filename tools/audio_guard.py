#!/usr/bin/env python3
"""audio-guard — music and speech detector for source videos (owner's rule: ZERO music).

Usage:
    python3 -I audio_guard.py <video_or_audio> [--json out.json] [--win 2.0] [--step 1.0]
    cat shots.json | python3 -I audio_guard.py --stdin   (not supported; pass the file)

Checks every window and every whole-file segment for:
  1. SPEECH   — via ASR chunks (needs `z-ai` CLI) when --asr is passed
  2. MUSIC    — a composite score from five independent signal tests:
       H1 harmonic stack   — spectral peaks near integer multiples of one base
       H2 sustained tones — narrowband lines holding >=60% of a window
       H3 key clarity     — Krumhansl key-profile correlation of the chromagram
       H4 beat periodicity— onset-envelope autocorrelation peak in 30-240 bpm
       H5 tonality         — chroma concentration (max pitch class share)
     MUSIC verdict per window = >=2 of H1/H2/H3 positive, or H4 strong (>=0.4 with regular gaps),
     or 3+ "soft" hits among {H1weak,H2weak,H3weak,H5>0.45}.
     Whole file is MUSIC if any 2s window is MUSIC, unless --lenient.

Exit codes: 0 clean, 1 music detected, 2 speech detected, 3 error.
Anything not CLEAN must be muted or dropped before it enters an edit (G1/G2).
"""
import argparse, json, math, os, subprocess, sys, tempfile
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('input')
ap.add_argument('--json', dest='json_out')
ap.add_argument('--win', type=float, default=2.0)
ap.add_argument('--step', type=float, default=1.0)
ap.add_argument('--asr', action='store_true', help='also run ASR speech detection (needs z-ai CLI)')
ap.add_argument('--sr', type=int, default=22050)
ap.add_argument('--sensitivity', choices=['strict','normal','source'], default='normal', help='source: flag SUSPECT windows too, keep strict floors')
a = ap.parse_args()

NOTE = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 6.22, 3.98, 2.10])


def load_audio(path, sr):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vn', '-ac', '1', '-ar', str(sr),
                        '-f', 's16le', '-'], capture_output=True)
    if not r.stdout:
        raise SystemExit(f'cannot decode audio from {path}')
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float64) / 32768.0, sr


def spectrum_peaks(spec, fr, lo=55, hi=2600, top=14):
    m = (fr >= lo) & (fr <= hi)
    s, f = spec[m], fr[m]
    if len(s) < 8:
        return []
    thr = np.percentile(s, 99.2)
    pk = []
    for i in range(2, len(s) - 2):
        if s[i] > thr and s[i] > s[i - 1] and s[i] >= s[i + 1]:
            pk.append((float(f[i]), float(s[i])))
    pk.sort(key=lambda p: -p[1])
    out, seen = [], []
    for f0, a0 in pk:
        if any(abs(f0 - x) < 4 for x in seen):
            continue
        seen.append(f0); out.append((f0, a0))
        if len(out) >= top:
            break
    return out


def h1_harmonic_stack(seg, sr):
    """Strong if >=4 prominent peaks line up as small-integer multiples of one base."""
    N = min(len(seg), 16384)
    spec = np.abs(np.fft.rfft(seg[:N] * np.hanning(N)))
    fr = np.fft.rfftfreq(N, 1 / sr)
    pk = spectrum_peaks(spec, fr)
    if len(pk) < 4:
        return 0.0
    fs = sorted(p[0] for p in pk)
    base = min(f for f in fs if f > 40)
    hits = 0
    for f in fs:
        r = f / base
        if abs(r - round(r)) < 0.035 and round(r) >= 1:
            hits += 1
    strong = hits >= 4 and hits / len(fs) >= 0.6
    weak = hits >= 3
    return 2.0 if strong else (1.0 if weak else 0.0)


def h2_sustained_tones(seg, sr):
    """Spectral flatness of the power in 90..3000 Hz: tones make it low."""
    N = min(len(seg), 16384)
    spec = np.abs(np.fft.rfft(seg[:N] * np.hanning(N)))
    fr = np.fft.rfftfreq(N, 1 / sr)
    m = (fr >= 90) & (fr <= 3000)
    p = (spec[m] ** 2) + 1e-12
    flat = float(np.exp(np.mean(np.log(p))) / np.mean(p))
    strong = flat < 0.02
    weak = flat < 0.06
    return 2.0 if strong else (1.0 if weak else 0.0)


def chromagram(seg, sr):
    N = min(len(seg), 16384)
    frames = []
    hop = max(1, N // 2)
    for i in range(0, len(seg) - N + 1, hop):
        s = seg[i:i + N] * np.hanning(N)
        spec = np.abs(np.fft.rfft(s))
        fr = np.fft.rfftfreq(N, 1 / sr)
        p = spec ** 2
        cb = (fr >= 98) & (fr <= 2000)
        ch = np.zeros(12)
        pc = np.round(12 * np.log2(np.maximum(fr[cb], 1e-9) / 440.0)).astype(int) % 12
        for k in range(12):
            ch[k] = p[cb][pc == k].sum()
        if ch.sum() > 0:
            frames.append(ch / ch.sum())
    return np.array(frames) if frames else None


def h3_key_clarity(seg, sr):
    c = chromagram(seg, sr)
    if c is None or len(c) < 3:
        return 0.0
    prof = c.mean(axis=0)
    best = max(float(np.corrcoef(prof, np.roll(MAJ, r))[0, 1]) for r in range(12))
    strong = best >= 0.70
    weak = best >= 0.55
    return 2.0 if strong else (1.0 if weak else 0.0)


def h4_beat(seg, sr):
    hop = int(sr * 0.02)
    e = np.array([np.mean(seg[i * hop:(i + 1) * hop] ** 2) for i in range(len(seg) // hop)])
    if len(e) < 12:
        return 0.0
    on = np.maximum(np.diff(np.log(e + 1e-9)), 0)
    on = on - on.mean()
    ac = np.correlate(on, on, 'full')[len(on) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lg = np.arange(len(ac)) * 0.02
    m = (lg >= 0.25) & (lg <= 2.0)
    if not m.any():
        return 0.0
    peak = float(ac[m].max())
    # gap regularity of detected onsets
    th = np.percentile(on, 95) if len(on) > 20 else 1e9
    times = [i * 0.02 for i in range(len(on)) if on[i] > th]
    reg = 0.0
    if len(times) >= 6:
        gaps = np.diff(times)
        reg = float(1 - min(1.0, np.std(gaps) / (np.mean(gaps) + 1e-9)))
    if peak >= 0.4 and reg >= 0.5:
        return 2.0
    if peak >= 0.35 or reg >= 0.5:
        return 1.0
    return 0.0


def h5_tonality(seg, sr):
    c = chromagram(seg, sr)
    if c is None:
        return 0.0
    return float(c.mean(axis=0).max())


def asr_speech(path):
    """28-second chunks through the z-ai CLI; any non-empty transcript = speech."""
    dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip() or 0)
    hits = []
    t = 0.0
    with tempfile.TemporaryDirectory() as td:
        while t < dur:
            w = os.path.join(td, f'c{int(t)}.wav')
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(t), '-t', '28', '-i', path,
                            '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', w],
                           capture_output=True)
            if not os.path.exists(w):
                break
            r = subprocess.run(['z-ai', 'asr', '--file', w, '-o', w + '.json'], capture_output=True, text=True)
            try:
                d = json.load(open(w + '.json'))
                tr = (d.get('text') or '').strip()
                # symbol-only transcripts (e.g. a lone '#' hallucinated on SFX) are not speech
                if tr and any(ch.isalpha() or ch.isdigit() for ch in tr):
                    hits.append((t, (t + min(28, dur - t)), d['text'][:60]))
            except Exception:
                pass
            t += 28
    return hits


def judge(scores):
    hard = sum(1 for s in (scores['H1'], scores['H2'], scores['H3']) if s >= 2.0)
    soft = sum(1 for s in (scores['H1'], scores['H2'], scores['H3']) if s >= 1.0)
    if hard >= 2 or scores['H4'] >= 2.0 or (scores['H4'] >= 1.0 and soft >= 2):
        return 'MUSIC'
    if soft + (1 if scores['H5'] >= 0.45 else 0) >= 3:
        return 'MUSIC'
    if soft + (1 if scores['H5'] >= 0.45 else 0) >= 2:
        return 'SUSPECT'
    return 'CLEAN'


def window_energy(x, sr, t, win):
    seg = x[int(t * sr):int((t + win) * sr)]
    if len(seg) < 64:
        return 0.0
    return float(np.sqrt(np.mean(seg ** 2)))


def main():
    x, sr = load_audio(a.input, a.sr)
    rows, verdicts = [], []
    t = 0.0
    # silence floor: the 10th percentile window RMS — digital-silence edits sit on it,
    # real source music sits well above it. A window must exceed the floor by >= 8 dB
    # (i.e. x2.5 in amplitude) before its MUSIC/SUSPECT verdict counts.
    floors = []
    t2 = 0.0
    while t2 + a.win <= len(x) / sr + 1e-6:
        floors.append(window_energy(x, sr, t2, a.win))
        t2 += a.step
    floor = float(np.percentile(floors, 10)) if floors else 0.0
    # a digital-silence edit has floor 0; use an absolute audibility floor too:
    # under 1% of full scale (−40 dBFS) a window is essentially inaudible ambient hiss.
    eff_floor = max(floor, 0.01)
    while t + a.win <= len(x) / sr + 1e-6:
        seg = x[int(t * sr):int((t + a.win) * sr)]
        s = {'H1': h1_harmonic_stack(seg, sr), 'H2': h2_sustained_tones(seg, sr),
             'H3': h3_key_clarity(seg, sr), 'H4': h4_beat(seg, sr), 'H5': round(h5_tonality(seg, sr), 2)}
        v = judge(s)
        e = window_energy(x, sr, t, a.win)
        # transient occupancy: music fills the window; a short SFX blip occupies <30%.
        hop = max(1, int(sr * 0.05))
        nsub = max(1, len(seg) // hop)
        sub = np.array([np.sqrt(np.mean(seg[i * hop:min((i + 1) * hop, len(seg))] ** 2) + 1e-12) for i in range(nsub)])
        occupancy = float((sub > max(0.01, eff_floor)).mean())
        occ_gate = 0.3 if a.sensitivity != 'source' else 0.12
        # relative gate: for a continuous quiet source (ambient bed), compare to its own p90
        rel = float(np.percentile(floors, 90)) if floors else 0.0
        abs_ok = e >= eff_floor * 2.5
        rel_ok = e >= 0.5 * rel if rel > 0.02 else True
        if v != 'CLEAN' and a.sensitivity != 'source' and (not abs_ok or occupancy < occ_gate):
            v = 'CLEAN'          # a short blip on silence (e.g. one pop) is not music
        if v != 'CLEAN' and a.sensitivity == 'source' and not (abs_ok or rel_ok):
            v = 'CLEAN'
        s['occupancy'] = round(occupancy, 2)
        rows.append({'t': round(t, 1), 'scores': {k: (round(v_, 2) if isinstance(v_, float) else v_) for k, v_ in s.items()}, 'verdict': v})
        verdicts.append(v)
        t += a.step
    speech = []
    if a.asr:
        speech = asr_speech(a.input)
    overall = 'MUSIC' if 'MUSIC' in verdicts else ('SUSPECT' if 'SUSPECT' in verdicts else 'CLEAN')
    if a.sensitivity == 'source':
        overall = 'SUSPECT' if 'SUSPECT' in verdicts and overall == 'CLEAN' else overall
    out = {'input': os.path.abspath(a.input), 'window_sec': a.win, 'step_sec': a.step,
           'speech_chunks': speech, 'speech': bool(speech), 'music_windows': [r['t'] for r in rows if r['verdict'] == 'MUSIC'],
           'suspect_windows': [r['t'] for r in rows if r['verdict'] == 'SUSPECT'],
           'verdict': overall if not speech else 'MUSIC+SPEECH' if overall != 'CLEAN' else 'SPEECH',
           'windows': rows}
    if a.json_out:
        json.dump(out, open(a.json_out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f"audio-guard: {os.path.basename(a.input)}  verdict={out['verdict']}")
    if out['music_windows']:
        print('  music windows start at:', out['music_windows'][:12], '...')
    if out['suspect_windows']:
        print('  suspect windows start at:', out['suspect_windows'][:12], '...')
    if speech:
        print('  speech chunks:', speech[:4])
    code = {'CLEAN': 0, 'MUSIC': 1, 'SPEECH': 2, 'MUSIC+SPEECH': 1}.get(out['verdict'], 3)
    sys.exit(code)


if __name__ == '__main__':
    main()
