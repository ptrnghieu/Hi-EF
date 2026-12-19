"""Edits the demo video: stills and clips cropped to 1920x1080, English TTS narration (Piper), burned-in subtitles."""
import json
import os
import re
import subprocess
import wave

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

V = os.path.dirname(os.path.abspath(__file__))
RAW, W = f'{V}/raw', f'{V}/work'
os.makedirs(W, exist_ok=True)
SLIDE_CROP = 'crop=3024:1700:0:166'          # slide area of the screen recordings (16:9)
NB_CROP = 'crop=2200:1237:150:540'           # notebook area in the Safari window (16:9)
FPS = 30


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


# ------------------------------------------------------------------ corrected failure figure (same data and style as the notebook)
EMO = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
plt.rcParams.update({'figure.dpi': 120, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 11})
fig, ax = plt.subplots(figsize=(10, 3.6))
series = [('ViT Baseline', [0.100, 0.135, 0.013, 0.370, 0.154, 0.100, 0.128], '#f47230'),
          ('PartiSet', [0.022, 0.025, 0.003, 0.858, 0.034, 0.032, 0.027], '#257de0')]
x = np.arange(7); wd = 0.4
for i, (lab, p, c) in enumerate(series):
    ax.bar(x + (i - 0.5) * wd, p, wd * 0.95, color=c, label=lab)
ax.set_xticks(x, [e + (' (true)' if i == 5 else '') for i, e in enumerate(EMO)])
ax.get_xticklabels()[5].set_fontweight('bold')
ax.set_ylabel('probability'); ax.set_ylim(0, 1); ax.legend(frameon=False)
ax.set_title('sample01308: both models predict happy; the responder is sad', loc='left')
fig.tight_layout(); fig.savefig(f'{W}/failure_fig.png', dpi=160); plt.close(fig)
run(['ffmpeg', '-y', '-v', 'error', '-i', f'{W}/failure_fig.png', '-vf',
     'scale=1760:-1,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=white', f'{W}/failure_still.png'])

# ------------------------------------------------------------------ segments: (visual, subtitle text, spoken text)
# visual: ('slide', file, t) still from a slide recording | ('clip', file, t0, t1) notebook clip | ('img', path)
SEG = [
    (('slide', '01_intro', 4.0),
     'Hello. In this video I present my scientific project: participant-level visual evidence preservation for multimodal affective forecasting in conversation.',
     'Hello. In this video I present my scientific project: participant level visual evidence preservation, for multimodal affective forecasting in conversation.'),
    (('slide', '01_intro', 20.0),
     'Emotion recognition labels an utterance that has already happened. Forecasting is harder: we must predict how the next speaker will feel before the response exists, and in a multi-party video we do not even know who that speaker will be. Edited videos cut between speakers and listeners, so the most useful cue may be on a listener\'s face.',
     'Emotion recognition labels an utterance that has already happened. Forecasting is harder. We must predict how the next speaker will feel before the response exists, and in a multi party video, we do not even know who that speaker will be. Edited videos cut between speakers and listeners, so the most useful cue may be on a listener\'s face.'),
    (('slide', '01_intro', 35.0),
     'On the Hi-EF dataset, this evidence is spread across people. Almost half of the samples show three or more people, and the future responder is already visible in nearly 88% of them, yet speaker and responder share a frame in less than 1% of the samples.',
     'On the Hi E F dataset, this evidence is spread across people. Almost half of the samples show three or more people, and the future responder is already visible in nearly eighty eight percent of them. Yet speaker and responder share a frame in less than one percent of the samples.'),
    (('slide', '01_intro', 50.0),
     'The project tests one central claim: when the responder is unknown, keeping each participant\'s visual evidence separate until fusion forecasts emotions better than turn-level aggregation. We split it into four research questions: effectiveness, the source of the gain, whose evidence matters, and generality and cost.',
     'The project tests one central claim. When the responder is unknown, keeping each participant\'s visual evidence separate until fusion, forecasts emotions better than turn level aggregation. We split it into four research questions: effectiveness, the source of the gain, whose evidence matters, and generality and cost.'),
    (('slide', '01_intro', 64.8),
     'Our model, PartiSet, groups the faces of the three observed turns into anonymous participants, turns each participant and turn into one token, and reads these tokens together with speech and scene tokens through a small set encoder with only 0.71 million parameters.',
     'Our model, Party Set, groups the faces of the three observed turns into anonymous participants, turns each participant and turn into one token, and reads these tokens together with speech and scene tokens, through a small set encoder with only zero point seven one million parameters.'),
    (('nbstill', '02_scenes', 1.0),
     'Now the demo. This Kaggle notebook retrains the final model with the protocol and seeds of our held-out test run, and reproduces its test result: 25.24% unweighted average recall.',
     'Now the demo. This Kaggle notebook retrains the final model with the protocol and seeds of our held out test run, and reproduces its test result: twenty five point two four percent unweighted average recall.'),
    (('clip', '02_scenes', 16.0, 30.0),
     'Here is a test sample the model has never seen, with the faces detected in each of the three clips. The man, most visible in the last clip, fills slot A. The woman, the second most visible person, becomes the listener slot L. The next speaker will be happy, but this label is hidden from the model.',
     'Here is a test sample the model has never seen, with the faces detected in each of the three clips. The man, most visible in the last clip, fills slot A. The woman, the second most visible person, becomes the listener slot L. The next speaker will be happy, but this label is hidden from the model.'),
    (('clip', '02_scenes', 39.0, 51.0),
     'The clip-level ViT baseline leans towards neutral. PartiSet, which keeps one token per participant and turn, forecasts happy with a probability of 0.87.',
     'The clip level vision transformer baseline leans towards neutral. Party Set, which keeps one token per participant and turn, forecasts happy, with a probability of zero point eight seven.'),
    (('clip', '02_scenes', 59.0, 73.0),
     'What if we change only the listener? Emptying the listener slot lowers the probability of happy from 0.87 to 0.56. With only two people in this scene, using the other participants gives the same result. And with a listener from another conversation, the prediction switches to angry: the model really uses the reactions of the listener in this conversation.',
     'What if we change only the listener? Emptying the listener slot lowers the probability of happy from zero point eight seven, to zero point five six. With only two people in this scene, using the other participants gives the same result. And with a listener from another conversation, the prediction switches to angry. The model really uses the reactions of the listener in this conversation.'),
    (('clip', '02_scenes', 75.6, 76.3),
     'The same changes on the whole test set lower unweighted average recall from 25.2% to between 21.6% and 22.8%.',
     'The same changes on the whole test set lower unweighted average recall from twenty five point two percent, to between twenty one point six and twenty two point eight percent.'),
    (('clip', '02_scenes', 98.0, 107.0),
     'Finally, an honest failure case. In this conversation, the next speaker is sad.',
     'Finally, an honest failure case. In this conversation, the next speaker is sad.'),
    (('img', f'{W}/failure_still.png'),
     'Both models predict happy, PartiSet even with high confidence. Anticipating a change of emotion remains the main open challenge.',
     'Both models predict happy, Party Set even with high confidence. Anticipating a change of emotion remains the main open challenge.'),
    (('slide', '03_outro', 15.0),
     'To conclude: all four hypotheses are supported. When the responder is unknown, preserve each person\'s evidence and let fusion decide which source matters. Stronger participant-level affect recognition is the most promising next step.',
     'To conclude: all four hypotheses are supported. When the responder is unknown, preserve each person\'s evidence, and let fusion decide which source matters. Stronger participant level affect recognition is the most promising next step.'),
    (('slide', '03_outro', 34.0),
     'Thank you for watching.',
     'Thank you for watching.'),
]

PIPER = ['/usr/bin/python3', '-m', 'piper', '-m', f'{V}/tts/en_US-ryan-high.onnx', '--length-scale', '1.05', '--sentence-silence', '0.25']
LEAD, TAIL = 0.35, 0.65          # silence before and after each narration chunk


def still(name, t, crop, out):
    # the screen recordings have a variable frame rate (a frame only when the screen changes): resample to 10 fps first
    run(['ffmpeg', '-y', '-v', 'error', '-i', f'{RAW}/{name}.mov', '-vf', f"fps=10,select='eq(n\\,{int(round(t * 10))})',{crop}", '-frames:v', '1', out])


def wav_len(p):
    with wave.open(p) as w:
        return w.getnframes() / w.getframerate()


segs, t = [], 0.0
for i, (vis, sub, say) in enumerate(SEG):
    wavp = f'{W}/n{i:02d}.wav'
    subprocess.run(PIPER + ['-f', wavp], input=say.encode(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    a = wav_len(wavp)
    D = round(LEAD + a + TAIL, 2)
    # ---- video of the segment, 1920x1080, D seconds
    out = f'{W}/v{i:02d}.mp4'
    vf_tail = f'scale=1920:1080:flags=lanczos,fps={FPS},format=yuv420p'
    if vis[0] == 'slide':
        still(vis[1], vis[2], SLIDE_CROP, f'{W}/s{i:02d}.png')
        run(['ffmpeg', '-y', '-v', 'error', '-loop', '1', '-i', f'{W}/s{i:02d}.png', '-t', str(D), '-vf', vf_tail, '-c:v', 'libx264', '-crf', '18', out])
    elif vis[0] == 'nbstill':
        still(vis[1], vis[2], NB_CROP, f'{W}/s{i:02d}.png')
        run(['ffmpeg', '-y', '-v', 'error', '-loop', '1', '-i', f'{W}/s{i:02d}.png', '-t', str(D), '-vf', vf_tail, '-c:v', 'libx264', '-crf', '18', out])
    elif vis[0] == 'img':
        run(['ffmpeg', '-y', '-v', 'error', '-loop', '1', '-i', vis[1], '-t', str(D), '-vf', vf_tail, '-c:v', 'libx264', '-crf', '18', out])
    else:
        t0, t1 = vis[2], vis[3]
        run(['ffmpeg', '-y', '-v', 'error', '-ss', str(t0), '-t', str(min(t1 - t0, D)), '-i', f'{RAW}/{vis[1]}.mov',
             '-vf', f'{NB_CROP},{vf_tail},tpad=stop_mode=clone:stop_duration={D}', '-t', str(D), '-an', '-c:v', 'libx264', '-crf', '18', out])
    # ---- audio of the segment: lead silence + narration + tail silence
    run(['ffmpeg', '-y', '-v', 'error', '-i', wavp, '-af', f'adelay={int(LEAD * 1000)}:all=1,apad', '-t', str(D), '-ar', '48000', '-ac', '2', f'{W}/a{i:02d}.wav'])
    segs.append(dict(i=i, start=t, dur=D, audio=a, sub=sub))
    t += D
    print(f'segment {i:2d}: {D:5.1f}s')

# ------------------------------------------------------------------ concatenate
with open(f'{W}/v.txt', 'w') as f:
    f.writelines(f"file 'v{s['i']:02d}.mp4'\n" for s in segs)
with open(f'{W}/a.txt', 'w') as f:
    f.writelines(f"file 'a{s['i']:02d}.wav'\n" for s in segs)
run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', f'{W}/v.txt', '-c', 'copy', f'{W}/video_noaudio.mp4'])
run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-safe', '0', '-i', f'{W}/a.txt', '-c:a', 'pcm_s16le', f'{W}/narration.wav'])

# ------------------------------------------------------------------ subtitles: split each chunk into lines of <= ~80 characters, timed by length


def chunks(text, maxc=72):
    words, out, cur = text.split(), [], ''
    for w in words:
        if cur and len(cur) + 1 + len(w) > maxc:
            out.append(cur); cur = w
        else:
            cur = (cur + ' ' + w).strip()
        if re.search(r'[.:?!]$', w) and len(cur) > 30:
            out.append(cur); cur = ''
    if cur:
        out.append(cur)
    return out


def ts(x):
    h, m, s = int(x // 3600), int(x % 3600 // 60), x % 60
    return f'{h:02d}:{m:02d}:{s:06.3f}'.replace('.', ',')


lines, k = [], 1
for s in segs:
    parts = chunks(s['sub'])
    total = sum(len(p) for p in parts)
    t0 = s['start'] + LEAD
    for p in parts:
        d = s['audio'] * len(p) / total
        lines.append(f'{k}\n{ts(t0)} --> {ts(t0 + d - 0.05)}\n{p}\n')
        k += 1; t0 += d
open(f'{V}/PartiSet_demo.srt', 'w').write('\n'.join(lines))

STYLE = ('FontName=DejaVu Sans,FontSize=11,PrimaryColour=&H00FFFFFF,OutlineColour=&H80000000,BackColour=&H99000000,'
         'BorderStyle=3,Outline=6,Shadow=0,MarginV=14,Alignment=2')
total = sum(s['dur'] for s in segs)
run(['ffmpeg', '-y', '-v', 'error', '-i', f'{W}/video_noaudio.mp4', '-i', f'{W}/narration.wav',
     '-vf', f"subtitles={V}/PartiSet_demo.srt:force_style='{STYLE}',fade=t=in:st=0:d=0.6,fade=t=out:st={total - 0.8:.2f}:d=0.8",
     '-af', f'afade=t=in:st=0:d=0.3,afade=t=out:st={total - 0.8:.2f}:d=0.8,loudnorm=I=-16:TP=-1.5',
     '-c:v', 'libx264', '-crf', '20', '-preset', 'medium', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart',
     f'{V}/PartiSet_demo.mp4'])
json.dump(segs, open(f'{W}/segments.json', 'w'), indent=1)
print(f'total {total:.1f}s ->', f'{V}/PartiSet_demo.mp4')
