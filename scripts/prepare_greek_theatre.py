"""Prepare map-only Greek Theatre reference comparisons without altering baseline assets."""
import copy
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from qingming.config import load_config, sha256
from qingming.story import build_story
from qingming.layout import build_control

OUT = ROOT / 'out/greek-theatre-v1'
# Reviewed polygons retain the theatre and exclude surrounding campus/trees.
POLYGONS = {
    'aerial': [(79,254),(104,219),(145,203),(167,184),(230,185),(244,171),(286,168),(318,175),(335,190),(365,183),(379,201),(414,217),(441,250),(468,277),(454,309),(413,333),(353,353),(277,361),(207,353),(147,333),(104,305)],
    'interior': [(1,181),(118,175),(118,156),(201,156),(207,181),(291,180),(299,192),(417,191),(426,202),(575,201),(586,215),(809,215),(811,353),(855,387),(911,237),(1364,235),(1364,658),(1291,689),(1163,711),(952,701),(722,670),(446,616),(241,552),(2,524)],
}
config, paths = load_config(ROOT / 'configs/baseline.json')
story = build_story(paths['story'], **config['layout'])
baseline = np.array(Image.open(paths['control']).convert('RGB'))
Image.fromarray(baseline).save(OUT / 'control-baseline.png')
metadata = {'segments': [2,3,4], 'conditions': ['baseline','map_aerial','map_interior'], 'polygons': POLYGONS, 'target_height_pixels': 92, 'review_box': [12250,200,13050,500], 'sources': {}}
items = [('Baseline control', Image.fromarray(baseline).crop(metadata['review_box']))]
for name, polygon in POLYGONS.items():
    source = OUT / 'references' / ('aerial.jpeg' if name == 'aerial' else 'interior.webp')
    photo = Image.open(source).convert('RGB')
    mask = Image.new('L', photo.size, 0)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    cut = photo.convert('RGBA')
    cut.putalpha(mask)
    cut.save(OUT / f'{name}-cutout.png')
    mask.save(OUT / f'{name}-mask.png')
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp)
        for p in paths['landmarks_clean'].glob('*.png'):
            if p.stem != 'greek_theatre':
                (clean / p.name).symlink_to(p)
        cut.save(clean / 'greek_theatre.png')
        control = build_control(story, dict(paths, landmarks_clean=clean))
    target = OUT / f'control-map_{name}.png'
    Image.fromarray(control).save(target)
    ys, xs = np.nonzero(np.any(control != baseline, axis=2))
    assert xs.min() > 12288 and xs.max() < 13312
    metadata['sources'][name] = {'sha256': sha256(source), 'resolution': list(photo.size), 'control_sha256': sha256(target), 'changed_box': [int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]}
    white = Image.alpha_composite(Image.new('RGBA', cut.size, 'white'), cut).convert('RGB')
    items.extend([(name+' reference',photo),(name+' masked',white),(name+' control',Image.fromarray(control).crop(metadata['review_box']))])
revs = json.loads((ROOT / 'out/prompting-round1/model-revisions.json').read_text())
source_story = json.loads(paths['story'].read_text())
for name in metadata['conditions']:
    cfg = copy.deepcopy(config)
    cfg['paths']['workspace'] = str(ROOT)
    cfg['paths']['story'] = name+'-story.json'
    for key in ['base','vae','controlnet']:
        cfg['models'][key+'_revision'] = revs[cfg['models'][key]]
    (OUT / (name+'.json')).write_text(json.dumps(cfg,indent=2)+'\n')
    (OUT / (name+'-story.json')).write_text(json.dumps(source_story,indent=2)+'\n')
sheet = Image.new('RGB',(1600,900),'white')
d = ImageDraw.Draw(sheet)
for i,(label,im) in enumerate(items):
    x,y=(i%4)*400,(i//4)*450
    d.text((x+8,y+8),label,fill='black')
    thumb=ImageOps.contain(im,(390,410))
    sheet.paste(thumb,(x+(400-thumb.width)//2,y+35+(410-thumb.height)//2))
sheet.save(OUT/'input-comparison.png')
(OUT/'preparation.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(json.dumps(metadata,indent=2))
