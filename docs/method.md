# Method

## 1. Why a homography is enough

A broadcast camera is a pinhole camera: `p ~ K R (X − C)`. All pitch points lie on the ground plane
(`z = 0`), so the projection collapses to a 3×3 homography `H = K [r1  r2  −RC]` between image pixels and
pitch metres. No full 3D calibration is needed **as long as the projected point is on the ground** —
which is why the system maps each player's **foot point** (bottom-centre of the bounding box), not the box
centre. The box centre is ~0.9 m above the grass; with a camera tilted 10–15° this shifts the player by
0.9 / tan(12°) ≈ 4 m on the map (measured median: 4.2 m, see [results, §5](results.md#5-foot-point-vs-box-centre)).
The ball in the air violates the assumption and is a known limitation.

## 2. Pitch template (`src/pitch.py`)

* FIFA dimensions 105 × 68 m, origin at the top-left corner (matches image conventions).
* **35 keypoints**: pitch corners, penalty box and goal area corners, penalty arc ends **and arc tops**,
  penalty spots, half-way line points and centre circle points.
* Design decisions driven by failure cases:
  * the half-way line points are collinear → the left/right extremes of the centre circle were added;
  * in close-ups of the penalty area, points 8-10-11 stayed collinear → the top of the penalty arc was added.
* A left↔right correspondence table (`flip_idx`) allows horizontal-flip augmentation.

## 3. Dataset (own work)

### 3.1 Sources
19 publicly available highlight videos (2–20 min, mostly 1920×1080, one 4K), 7 competitions, 8 broadcasters.
Full list with links: `data/raw_videos/kaynaklar.csv`.

### 3.2 Automatic frame selection (`src/kare_cikar.py`)
One frame per second is inspected (10,390 frames, ~173 min) and filtered:

| Filter | Rule | Rejected |
|---|---|---|
| Is there a pitch? | HSV green ratio ≥ 0.40 in the lower 2/3 (hue 25–90) | 25.5 % |
| Wide shot? | YOLO: ≥ 4 people and median person height < 20 % of image height | 14.9 % |
| New content? | dHash Hamming distance ≥ 40/256 to the previous kept frame | 4.1 % |
| Sharp? | Variance of Laplacian ≥ 60 | 0.2 % |
| **Candidates** | | **55.3 %** (5,743) |
| Balance | at most 25 frames per match, evenly spread in time | **475 selected** |

Lessons: the green ratio alone could not reject close-ups (green goalkeeper shirts, feet on grass) → the
person-size filter raised the usable ratio from ~50 % to ~85 %. One summer match had yellowish grass
(hue ≈ 32) → hue range widened.

### 3.3 Split (`src/bolme.py`, `data/bolme.json`)
Split **by match**, not by frame (frames of the same match are near-duplicates → leakage):
13 train / 3 val (02, 10, 19) / 3 test (04, 11, 12) matches. Compilation videos are kept with their matches,
the same stadium never appears in two splits, non-105×68 pitches go to train, the test set spans three
competitions and deliberately includes a hard case.

### 3.4 Labelling (`src/etiketle.py`, protocol in [annotation_protocol.md](annotation_protocol.md))
A custom OpenCV tool with zoom/pan, live homography error and per-point outlier highlighting.

| Mode | Frames | Points | Where |
|---|---|---|---|
| Model-assisted (model suggestion → human corrects) | 156 | 1,596 | train 01–07, val 02, 10, test 04 |
| **Suggestion-free** (human + geometric suggestion only) | 41 | 397 | **test 11, 12** |
| Automatic pre-label + human review | 65 | 664 | val 19, train 08, 09, 13–18 (8 frames/match) |

70 further frames were opened but skipped as unusable (close-ups, replay graphics, behind-the-goal angles).

**Confirmation bias was measured, not assumed.** In test match 04 (labelled with suggestions) 66 % of the
final labels were identical to the suggestion, which inflates the score of the model that produced them.
Therefore matches 11 and 12 were labelled **without** model suggestions: the tool hides them, the labeller
places 4–5 points, and further points are suggested only geometrically from the homography (points whose
Monte-Carlo uncertainty exceeds 3 px are not suggested). **11 + 12 is the headline test set.**

Automatic pre-labels: model suggestion → only RANSAC inliers with < 1 m error kept → visual check → human
review (`etiketle.py --kontrol`); the human added 33 missing points in 19 of 91 reviewed frames.
This procedure is reported transparently and is never used for test matches.

Automatic QA (`src/etiket_kontrol.py`): every label set is checked for homography consistency; points with
> 1.5 m reprojection error are flagged for review (typically a wrong keypoint ID).

## 4. Synthetic data (`src/sentetik.py`)

A virtual broadcast camera is placed 15–45 m behind the near touchline at 10–30 m height with a 10°–60°
field of view, looking at a rendered 3D pitch: grass texture (colour, mowing stripes, lighting), worn lines,
3D advertising boards, player figures, plus degradations (blur, noise, JPEG artefacts, score graphics).
Labels follow exactly from the camera model. 6,000 train + 600 val images.

![Synthetic samples](../results/sentetik_onizleme.jpg)

## 5. Models

### 5.1 Own model: ResNet-18 + U-Net heatmaps (`src/unet_keypoint.py`)
* Encoder: ImageNet-pretrained ResNet-18; decoder: U-Net style upsampling with skip connections.
* Output: 35 heatmaps at 1/4 input resolution, Gaussian targets with σ = 2.
* Loss: weighted MSE `(t − h)² · (1 + 20·h)` — up-weights the few foreground pixels.
* Sub-pixel decoding: log-parabola fit around the peak (unit-tested: 0.0 px bias; an earlier
  half-pixel shift and a clipped weighted average had 5.5 px and 2.4 px bias).
* AdamW + OneCycle, mixed precision.
* Training recipe used for the final model: pre-train on synthetic data, then fine-tune on a mix of
  real frames (oversampled) and 1,500 synthetic images.

### 5.2 Baseline: YOLO-pose (`src/egit_keypoint.py`)
"Object = pitch, joints = 35 keypoints" with YOLOv8s-pose; mosaic off, horizontal flip with `flip_idx`.
It is a two-stage design: the pitch *box* must be detected before any keypoint is produced. On real images
that box confidence collapsed, so the synthetic-only model produced no keypoints at all; fine-tuning on
real data helped but its keypoints stay coarse (box-relative regression at 640 px vs. full-resolution heatmaps).

### 5.3 Players and teams (`src/oyuncu.py`)
Foot point = bottom centre of the box. For boxes touching the bottom image border (feet not visible) the
height is taken from the three fully visible persons with the nearest top edge (perspective: same distance,
same apparent height); evaluated by simulation in results §8.3. A check for systematic foot-point bias of the
detector found none (results §8.3).

YOLOv8m at 1536 px input (selected over 1280 px and goalkeeper oversampling on validation matches),
fine-tuned from COCO on our box annotations with four role classes — player,
goalkeeper, referee, ball (`src/kutu_veri_hazirla.py`, `src/egit_tespit.py`; protocol in
[annotation_protocol.md](annotation_protocol.md), Part B). Referees (including assistant referees) are
detected but not drawn on the bird's-eye map. The COCO model (`person`, `sports ball`) remains available as a
baseline. Team assignment applies to the player class only: torso region of each box, grass pixels masked
out in HSV, median colour, K-means (k = 2) in Lab space; the map shows each team in its real jersey colour.
This applies to single images; the video pipeline uses the jersey model of §7.

## 6. Homography estimation (`src/homografi.py`, `src/keypoint_tahmin.py`)

* RANSAC over predicted keypoints; at least 5 inliers and a non-degeneracy (non-collinearity) check on the inliers.
* Error is reported on inliers only (an early version averaged outliers in and showed 9.7 m for a 0.20 m calibration).
* Sign normalisation of `H` so that projected points have positive depth (frames showing the horizon
  previously produced NaN).

## 7. Video pipeline (`src/sistem.py`)

* Frames are sampled at a target rate (default 12 fps; every 5th frame of a 60 fps video).
* **Scene cuts**: Bhattacharyya distance between HSV (hue × saturation) histograms of consecutive sampled
  frames > 0.35 resets the temporal state. Measured on three videos: within a shot ≤ 0.26, real cuts ≥ 0.46.
  (dHash was tried first and found 25 false cuts in 10 s of continuous play — uniform grass makes it unstable.)
* **Homography filter** (`src/takip.py`, `HomografiFiltresi`). A fixed grid of 6 × 4 image points
  (lower 65 % of the frame) is projected to the pitch with each new `H`.
  * *Jump rejection*: if the median displacement of the grid relative to the current estimate exceeds
    3 m, the new `H` is discarded; if 3 consecutive rejected estimates agree with each other, they are
    accepted as genuine camera motion.
  * *Smoothing in point space*: the projected grid positions are averaged exponentially (α = 0.5) and `H`
    is re-estimated from the averaged correspondences (followed by sign normalisation, see results §8.2). This replaces the earlier element-wise averaging of
    `H` matrices (α = 0.3), which has no geometric meaning and proved unstable on one validation clip (§8 of
    the results).
  * *Plausibility*: a homography is discarded if fewer than 75 % of the grid points project to sensible pitch
    coordinates or if the grid centre lies more than 10 m outside the pitch (a broadcast camera looks at the pitch).
  * *Start*: after a scene cut the filter starts only once two consecutive homographies agree (the first
    homography of a shot was found to be unreliable). Whenever the filter (re)starts or accepts a jump,
    player position smoothing is reset, so players are not dragged from outdated positions.
  * If no homography is found, the previous one is reused for up to 6 sampled frames; otherwise the frame is
    rendered with a greyed-out map and the label "saha görünmüyor" (pitch not visible).
* **Player tracking** (`oyunculari_takip_et`, ByteTrack via Ultralytics). Detections are associated over time
  with a Kalman-filter motion model and two-stage matching (high- then low-confidence boxes), giving each
  player a persistent identity. The tracker is reset at scene cuts. With the optional Faster R-CNN detector (`rcnn.py`) an
  own ByteTrack implementation is used (`izleyici.py`), so that this path does not need Ultralytics (results §8.10).
* **Position smoothing** (`OyuncuTakipci`). Per identity, pitch positions are averaged exponentially with a
  speed-adaptive factor β_eff = β + (1 − β)·min(1, d / 1 m), β = 0.4, where d is the distance between the new
  measurement and the current estimate (as in the One-Euro filter: strong smoothing for standing players,
  little lag for running players; no smoothing for the ball). A single-frame jump > 4 m is ignored as an association or detection
  error; tracks unseen for up to 6 frames are held at their last position; the last ~1.5 s are drawn as a trail.
* **Jersey colour** (`forma_rengi`): torso region of the box; grass pixels are removed by comparison with the
  *local* grass colour (median Lab colour of the ground around the player, distance > 18) instead of a fixed
  green hue range, which failed on yellowish grass (hue ≈ 32) and contaminated far-away players' colours.
* **Track-level role and team assignment** (`TakimAtayici`). Decisions are made per track, not per frame:
  * *Asymmetric role rule*: on validation frames the detector calls 74 % of referees "referee" but only
    6 % of players; it tends to miss roles rather than invent them. A track is a referee (or goalkeeper) if at
    least 25 % (and ≥ 3) of its predictions in the last 60 frames (~5 s) say so; otherwise a player. The window
    lets a track recover after an identity switch between a referee and a player. A majority vote would turn
    referees recognised in only 20–45 % of frames into players.
  * *Goalkeeper vs. referee*: (a) a "goalkeeper" farther than 25 m from both goal lines is treated as a
    referee;
    (b) a referee jersey colour is learnt from confidently recognised referees, and a "goalkeeper" whose
    colour lies within 15 Lab units of it becomes a referee; (c) at most one goalkeeper per half — the one
    closest to the goal line.
  * *Teams* (`FormaModeli`, current method). Each jersey is described by its colour **distribution**, not one
    colour: a soft Lab histogram (6 × 10 × 10 bins) of the torso and, with half weight, the shorts
    (`forma_tanimi`). Grass pixels and pixels inside the boxes of players nearer to the camera are left out.
    Square roots of the histograms are compared (Hellinger distance).
    - *Learning*: unobstructed players of the current shot are pooled and split by K-means (k = 2); the two
      centres are refined as the shot goes on. If a refinement moves a centre by more than 30 % of the
      distance between teams, evidence collected so far is discarded.
    - *Evidence*: per frame, l = (distance to B − distance to A) / (half the distance between the centres),
      clipped to [−1, 1]. A clear, unobstructed measurement (|l| ≥ 0.6, ≥ 60 % of the torso visible) that
      contradicts the current team flips it **at once**, because the usual cause is that the tracker has swapped
      two crossing players and the old votes belong to the other one. Weak measurements accumulate slowly;
      ambiguous or covered ones change nothing.
    - *Other*: a track whose mean distance to both centres exceeds 1.9 × the typical within-team distance.
    - *Referee count*: the detector takes some kits (yellow shirts in match 10) for referees. If more than three
      people on the pitch are called referee, those whose jersey fits one of the teams are treated as players.
  * *Previous team rule* (still used when no jersey descriptor is available, `TakimAtayici(forma=False)`): one
    median colour per player; two colour centres are initialised by K-means at the start of each shot (only once the two
    clusters are separated by at least twice the within-team spread and each has ≥ 3 players, otherwise the
    next frame is used) and updated slowly (rate 0.05). Colours measured while a box overlaps another box by
    more than 20 % of its area are not counted. A colour farther than 3.5 × the within-team spread from both
    centres is labelled *other*. Keeping the centres across shots was tried and rejected: lighting changes
    between cameras turned one team into *other*.
    *Hysteresis*: a displayed team label changes only when the new candidate leads the current one by 4 votes.
  * Referees are not drawn on the map. *Other* and not yet assigned players are drawn as small faint grey
    points: they are mostly players, so hiding them would lose players, and a team colour would be wrong.
* **Identity handover** (`KimlikEsleyici`, **off by default**: it did not reduce visible colour changes on real
  clips, see results §8.1; enable with `VideoHatti(kimlik_esle=True)`). In crowds ByteTrack drops a player and
  re-creates the track under a new identity a few frames later, which then has no team votes. With this option,
  a new identity that appears within 1 m of where an identity was lost (plus 7 m/s times the frames it was
  missing, at most 2.5 m, at most 6 frames ago) continues that identity, with its votes, smoothing and trail.
  Matching is greedy and one-to-one, nearest pair first. Lost positions are forgotten when the homography is
  rebuilt, and everything is reset at a scene cut. The option also delays the team colour of a new track until
  it has 3 votes from frames without overlap (≈ 0.25 s); until then it is drawn as a faint, unassigned point.
* **Shot-level refinement** (`src/cekim.py`, default for video output; `--tek-gecis` turns it off). The steps above
  see only the past. Since the video is recorded, it is analysed completely first and drawn in a second pass:
  0. *Steadying the scene*: in fast pans the calibration jitters and all players jump together. The median step of all
     players is accumulated; its fast part (Gaussian, 0.4 s) is jitter and is subtracted where it exceeds 0.3–0.6 m.
  1. *Evidence*: the jersey evidence of every detection is recomputed with the final team model of the shot.
  2. *Splitting*: a track is cut where the most likely team sequence changes (Viterbi, each change costs 0.9) and
     where it moves faster than a person can run (> 0.6 m + 8 m/s, relative to the median
     shift of all players in that frame, because calibration slips move everybody at once). A player cannot change team or teleport, so
     at these points the tracker has jumped to another person. A team change shorter than 0.75 s with nobody else within
     3 m cannot be an identity swap and does not cut the track.
  3. *Linking*: a part that ends is linked one-to-one to a part that starts within 2 s and within reach
     (2 m + 6 m/s, at most 8 m), cheapest pair first. Teams and roles are compared over the whole chain, so an
     unreadable part cannot bridge two opponents. Chains that overlap in time within 4 m but are never detected in
     the same frame are one player split by calibration jitter and are merged. A chain is one player and has one colour.
  4. *Filling*: gaps inside a chain are interpolated linearly in pitch coordinates. **These points are estimates,
     not measurements** (`dolgu` in the output); they are drawn like the others. A player who does not come back is
     held for 0.75 s, unless the same track continues elsewhere. Single detections are dropped, and so are
     chains of fewer than 5 detections whose track continues elsewhere.
  5. *Smoothing*: the speed-adaptive average is applied forwards and backwards, which cancels its lag.
     No dot may move faster than 12 m/s.
  This needs future frames and is not usable for live video. Each shot is finished at its cut, so memory depends on
  the longest shot and not on the length of the video.
* **Match report** (`src/analiz.py`). Turns the refined points into team figures:
  1. *Kits across shots*: the names A and B are arbitrary in every shot. Shots are matched by the two kit colours
     (Lab, half weight on lightness); a shot that fits both ways almost equally well is left out of the totals.
  2. *Direction*: the team whose players are on average closer to the left goal defends it. Over the whole video the
     direction may change once (half-time); the best such sequence is chosen, so one counter-attack cannot flip it.
     Both teams are then shown attacking left to right. Extra time is not handled.
  3. *Heat map*: players per 5 x 4.9 m cell divided by the number of frames in which the camera saw that cell. Cells seen
     for less than 5 s stay blank.
  4. *Block*: centre, width and length of the outfield players in view, only with at least 7 of them. Moments to watch
     are the extremes held for about 1 s, using detected players only.
  The report warns when it rests on little play or looks like highlights (< 25 % of the players in the middle third).
  Speed and distance are not reported, because there is no ground truth to check them.
* **Scene cropping** (default): frames without a homography are removed from the output video, and mapped
  segments shorter than 1 s are dropped, so the result plays as a continuous bird's-eye video
  (`--kirpma` restores full-length output with a "pitch not visible" panel).
* Output is piped to `ffmpeg` (H.264, yuv420p, faststart) so it plays directly in the browser.
* Throughput on an RTX 4070 Laptop: ~0.15 s per processed frame → a 1-minute highlight takes ~1.5–2 min.
