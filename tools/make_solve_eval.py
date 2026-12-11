"""Cut known-state windows from data/mydata/solve clips: start (scramble state) and end (solved)."""
import cv2, glob, json, os, sys
sys.path.insert(0, 'src')
from rubikcv.cube.model import SOLVED, apply_moves
src, out = 'data/mydata/solve', 'data/mydata/solve-eval'
START = (0.0, 0.7); END = (-1.0, -0.3)
os.makedirs(out, exist_ok=True)
man = {'start': [], 'end': []}
for f in sorted(glob.glob(f'{src}/*.mp4')):
    cid = os.path.basename(f)[:-4]
    lines = open(f'{src}/{cid}.txt', encoding='utf-8').read().split('\n')
    scr = lines[lines.index('scramble') + 1].strip()
    c = cv2.VideoCapture(f); fps = c.get(5); n = int(c.get(7)); w, h = int(c.get(3)), int(c.get(4))
    for kind, (a, b), state in (('start', START, apply_moves(SOLVED, scr)), ('end', END, SOLVED)):
        i0 = int(a * fps) if a >= 0 else n + int(a * fps); i1 = int(b * fps) if b > 0 else n + int(b * fps)
        name = f'{cid}_{kind}.mp4'
        wr = cv2.VideoWriter(f'{out}/{name}', cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        c.set(1, i0)
        for _ in range(i1 - i0):
            ok, im = c.read()
            if not ok: break
            wr.write(im)
        wr.release()
        man[kind].append({'clip': name, 'state': state, 'moves': scr if kind == 'start' else '', 'from_solved': True})
for k, v in man.items():
    json.dump(v, open(f'{out}/manifest-{k}.json', 'w'), indent=1)
json.dump(man['start'] + man['end'], open(f'{out}/manifest.json', 'w'), indent=1)
print({k: len(v) for k, v in man.items()})
