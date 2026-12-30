# Usage

All commands are run from the repository root. On Windows, use `python -X utf8 …` so that Turkish console
output prints correctly. Scripts expect the folder layout below (created automatically where possible).

```
data/raw_videos/<id>.mp4               input highlight videos
data/frames/<video>/<frame>.jpg        selected frames            (kare_cikar.py)
data/labels/noktalar/<video>/*.json    keypoint labels            (etiketle.py)
data/labels/kutular/<video>/*.json     box labels                 (kutu_etiketle.py)
data/synthetic/                        synthetic dataset          (sentetik.py)
data/real_kp_<name>/                   training sets              (veri_hazirla.py)
models/*.pt                            trained weights
```

## 1. Build the dataset

```bash
# select frames from every video in data/raw_videos (max 25 per match by default)
python -X utf8 src/kare_cikar.py

# assign matches to train / val / test  → data/bolme.json
python -X utf8 src/bolme.py

# label pitch keypoints
python -X utf8 src/etiketle.py                      # continue from the first unlabelled frame
python -X utf8 src/etiketle.py --her-mactan 8       # 8 evenly spread frames per match
python -X utf8 src/etiketle.py --kareler 01:t00186 10:t00258   # only specific frames
python -X utf8 src/etiketle.py --ozet               # print progress only

# automatic label QA
python -X utf8 src/etiket_kontrol.py
```

Labelling tool: left click on empty space, type the keypoint ID (0–34, see `src/pitch.py`) and press
Enter to add a point (Esc cancels); drag an existing point to move it; wheel = zoom, right drag = pan,
`R` = reset view, `H` = geometric suggestion, `A` = accept suggestions, `D` = delete the point under the
cursor, `Z` = undo, `N` / `P` = next / previous (auto-saves), `X` = skip frame, `Q` = quit.
Red points marked `?` deviate > 1.5 m from the homography of all points (usually a wrong ID; on very wide
or lens-distorted shots correct points can also turn red).
Test matches are shown **without** model suggestions by default (add `--test-oneri` to override — not recommended).

## 2. Synthetic data

```bash
python -X utf8 src/sentetik.py --ornek 12             # a few samples + preview image
python -X utf8 src/sentetik.py --train 6000 --val 600 # full synthetic dataset
```

## 3. Training

```bash
# own U-Net: pre-train on synthetic data
python -X utf8 src/unet_keypoint.py --veri data/synthetic --ad sentetik_v1 --epoch 12

# build a real training set mixed with 1500 synthetic images, real frames oversampled 3×
python -X utf8 src/veri_hazirla.py --ad v2 --sentetik 1500 --cogalt 3

# fine-tune from the synthetic model
python -X utf8 src/unet_keypoint.py --veri data/real_kp_v2 --ad v2 --epoch 12 --lr 3e-4 \
    --baslangic models/unet_kp_sentetik_v1.pt --isci 2

# YOLO-pose baseline
python -X utf8 src/egit_keypoint.py --veri data/synthetic/saha_sentetik.yaml --ad sentetik_v2
```

Learning-curve subsets: `veri_hazirla.py --sinir K` keeps at most K real frames per training match.
On a 15 GB RAM machine keep data-loader workers ≤ 2 and never run two trainings in parallel.

## 4. Evaluation

```bash
python -X utf8 src/deney_degerlendir.py models/unet_kp_gercek_v1.pt models/unet_kp_v2.pt
python -X utf8 src/deney_degerlendir.py --tablo     # print the table from results/deneyler.json
python -X utf8 src/guven_araligi.py                 # bootstrap CIs → results/guven_araligi.json
python -X utf8 src/ogrenme_egrisi_ciz.py            # results/learning_curve.png (--dil tr: Turkish version)
python -X utf8 src/ayak_analizi.py                  # foot point vs. box centre
python -X utf8 src/keypoint_tahmin.py --model models/unet_kp_gercek_v1.pt --gorsel 15   # visual panel
```

`deney_degerlendir.py` evaluates each model on three groups: `val` (02, 10, 19), `test_04`
(labelled with suggestions) and `test_onerisiz` (11 + 12, suggestion-free — the headline numbers).

## 5. Running the system

```bash
# web interface → http://127.0.0.1:7860
python -X utf8 src/arayuz.py

# images
python -X utf8 src/sistem.py --model models/unet_kp_gercek_v1.pt --goruntu a.jpg b.jpg

# video: 120 s starting at 0 s, 12 processed frames per second, map only
python -X utf8 src/sistem.py --model models/unet_kp_gercek_v1.pt --video match.mp4 \
    --bas 0 --sure 120 --fps 12 --sadece-harita
```

```bash
# match report: report.html, positions.csv, summary.json → results/rapor/<video>_<start>s/
python -X utf8 src/analiz.py --video match.mp4 [--bas 60 --sure 300 --baslik "Home vs. Away"]
```

Video options: `--kirpma` keeps frames without a visible pitch (default: they are cut out),
`--top-goster` draws the ball on the map, `--yumusatma-yok` disables the homography filter, tracking-based
smoothing and trails (each frame independent), `--tek-gecis` disables the shot-level refinement (one pass, past frames only), `--kesme-esigi` scene-cut threshold (0–1), `--yolo yolov8m.pt` for the larger detector.
Smoothing parameters are set in `src/takip.py`. Stability measurement: `python -X utf8 src/video_titreme.py`
(test clips) or `--val` (validation clips, used for parameter selection).

### Web interface

The demo (English UI, minimal light theme) has three tabs:

* **Video**: choose a match (matches never seen in training are listed first) or upload a video, and set
  the start and duration (≤ 300 s). Off-pitch shots are always cut and the ball is not drawn. Layout (side
  by side or map only), models, processed frames per second and smoothing are under *More options*.
* **Report**: heat maps, team shape and moments to watch for a match or an upload (duration 0 = whole video). The report
  and the positions (CSV) can be saved. Uploaded files are deleted after about a day while the interface runs.
* **Frame**: pick a hand-annotated frame from a validation/test match (the calibration error in metres
  is shown) or upload any image; models and the confidence threshold are under *More options*.

The command-line options above remain available for experiments (e.g. `--top-goster`, `--kirpma`).

### Team-colour accuracy

```bash
python -X utf8 src/takim_dogruluk.py                 # test matches + match 20
python -X utf8 src/takim_dogruluk.py --gelistirme    # train + validation matches (parameters were chosen here)
```

Compares the team colours drawn by the video pipeline with labelled teams, for the previous and the current
method on identical detections and tracks. Needs the videos and `data/labels/takimlar.json` (not published).

### Continuity of the map (colour changes, disappearing players)

```bash
python -X utf8 src/cekim_olc.py                 # test matches + match 20
python -X utf8 src/cekim_olc.py --gelistirme    # train + validation matches (parameters were chosen here)
```

### Match report and simple baselines

```bash
python -X utf8 src/analiz_dogruluk.py [--gelistirme]   # team centre, width and length against annotations
python -X utf8 src/basit_taban.py                      # methods without neural networks on the same frames
```

### README figure

```bash
python -X utf8 src/readme_gorsel.py                      # match 20, window chosen automatically
python -X utf8 src/readme_gorsel.py --bas 62 --sure 8    # fixed window
```

Writes `docs/images/demo.gif`, `demo.png` and `demo.json` (match, window, models). Match 20 is the
independent test match that was added after development and never used for training or tuning. If no
start is given, the clip is scanned at 2 fps. Among windows with no scene cut, the one with the highest
share of frames with a homography is used (90 % and above count as equal); among those, the widest shot wins (largest pitch area seen by the
camera), so a wide view of open play is preferred over a close-up of the penalty box. The choice depends
only on what the camera shows, not on measured accuracy. By default only the bird's-eye map is written, because broadcast frames are not
redistributed. `--yan-yana` adds the broadcast frame, for your own use only.

## 6. Tests

```bash
pip install -r requirements-test.txt     # CPU only, no PyTorch needed
pytest
```

| File | What is checked |
|---|---|
| `tests/test_pitch.py` | landmark template, horizontal-flip mapping, map rendering, referees hidden |
| `tests/test_homography.py` | exact recovery of random broadcast cameras, RANSAC against wrong landmark ids, degenerate (collinear) sets, homography sign |
| `tests/test_video_filters.py` | frame-rate scaling of all temporal parameters, homography filter (start-up, jump rejection, real pans, hold time), speed-adaptive smoothing, referee role voting, feet cut off by the image border |
| `tests/test_team_colours.py` | team colour flicker in a simulated crowd with dropped and re-created track identities (viewer-side metric), identity handover rules |
| `tests/test_jersey_model.py` | team separation with multi-coloured kits, correction after an identity swap, covered jerseys, a whole team mistaken for referees, masking of players in front |
| `tests/test_shot_refinement.py` | one colour per player after an identity swap, short drop-outs filled and marked, no links between opponents or over long gaps, no smoothing lag, no doubled players in fast pans, memory released after each shot |
| `tests/test_match_report.py` | kits matched across shots, change of ends, heat map independent of the camera, minimum number of players, report files |
| `tests/test_virtual_camera.py` | rendered virtual camera agrees with the homography it reports; alignment error measure |
| `tests/test_pipeline.py` | scene-cut detection and the whole video pipeline on a synthetic clip, with the two networks replaced by stand-ins; README-figure window selection, visible pitch area and GIF writing |

The same suite runs on every push (GitHub Actions, `.github/workflows/tests.yml`).

## Glossary of Turkish identifiers

| Turkish | English | | Turkish | English |
|---|---|---|---|---|
| saha | pitch | | oyuncu | player |
| nokta / noktalar | point(s) | | takım | team |
| etiket / etiketle | label / to label | | hakem / kaleci / top | referee / goalkeeper / ball |
| kare | frame | | kutu | bounding box |
| öneri | suggestion | | ayak noktası | foot point |
| homografi | homography | | kuş bakışı | bird's-eye |
| eğit / eğitim | train / training | | sentetik | synthetic |
| değerlendir | evaluate | | bölme / küme | split / subset |
| tahmin | prediction | | hata | error |
| güven / eşik | confidence / threshold | | sonuç | result |
| görüntü | image | | yumuşatma | smoothing |
| önerisiz | suggestion-free | | sahne kesmesi | scene cut |
