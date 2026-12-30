# From project to product

This page answers six questions about the project as a product. Figures marked with a results file are measured by scripts
in this repository. External claims carry a source. Where we have no evidence, the text says so.

**Scope.** The software and its measurements are real. The company is hypothetical: this is a product case for a course.
No customers were interviewed and none will be within the course; steps that need them describe what a real company would do.

## 1. What is it, and who is it for?

**It turns ordinary football video, filmed by one main camera, into player positions on a pitch map and a match report.**
There is no camera to install and nothing for players to wear. The video is processed on the user's own computer.

**First user:** the analyst or assistant coach of a professional or semi-professional club below the top division, who
prepares for the next *opponent* from recordings that already exist.

**Not the user, for now:**
* Sunday-league and youth teams. Their opponents' matches are often not filmed at all, so there is nothing to process.
* Top-division clubs. They already buy tracking data that is better than ours.

**What the user gets** (`src/analiz.py`, *Report* tab): a heat map for each team, the share of time in each third, block
width and length, a list of moments worth watching with their video time, the bird's-eye video, and all positions as CSV.

## 2. Is the pain real?

| Question | Evidence | How strong is it? |
|---|---|---|
| Do coaches want analysis? | In a survey of 200 Danish UEFA A and Pro coaches, all wanted a dedicated performance analyst [1] | Peer-reviewed; one country |
| What stops them? | The same survey names **cost and time** as barriers [1]. Among 144 Irish Gaelic-games coaches, 49 % used no formal analysis; resources and knowledge were the key barriers [2] | Peer-reviewed; [2] is another sport |
| Does opponent video matter? | The Pro-licence coaches rated video for studying the opposition more highly than the A-licence coaches did [1] | Peer-reviewed |
| How much work is it by hand? | Tagging the events of one match is estimated at **6–8 hours** for about 2,000 events [3] | An estimate stated in a paper, not a measurement; events, not positions |

We read the abstracts of [1] and [2], not the full papers.

**How they cope today**
* Watch the video and take notes, or tag it by hand.
* Buy a camera system. Veo lists its camera at $1,299 plus a plan from $999 a year; heat maps and a 2D radar are part of
  its Analytics 2 [4]. This suits a club's own matches. As far as we found, it is built around the vendor's own camera.
* Buy tracking data made from broadcasts, such as SkillCorner's [5]. We found no public price.
* Go without.

**What is missing:** we have not interviewed a single coach or analyst. The surveys show that analysis is wanted and that
cost and time get in the way. They do not show that anyone would pay for *this*. That is the largest open risk (§6, Q1).

## 3. Why this problem, why this team, why a neural network?

**Why this problem.** The output can be checked in metres, so a wrong answer cannot hide behind a nice picture. It also
needs the full chain, from own data to a working tool.

**Why this team.** This is a student course project, not a company, so the case rests on what has been shown, not on
credentials.

| What the problem needs | What we can show | What we lack, and how to get it |
|---|---|---|
| Data nobody hands you | An own annotated dataset with a match-level split | Full matches: a partner club |
| A model that generalises | Our network against a YOLO baseline on unseen matches, repeated on a match added later | Small grounds and low cameras: the same club |
| Knowing when it is wrong | Errors in metres, negative results reported (results §8.1, §8.4, §8.5), two figures that were too good corrected (§8.7) | Speed checked against GPS |
| A usable tool | Web interface, report, CSV, automated tests | Feedback from anyone outside the project |
| Knowing the customer | **Nothing yet** | An analyst as adviser before any more engineering |

The strongest point is that we measure our own errors and publish them; a coach has to know when not to trust a figure.
The weakest is that nobody here has worked inside a club or sold software. An investor should treat that as a reason to
fund the ten conversations described below, not a company.

**Why not something simpler?** We measured simpler methods on the same frames (`src/basit_taban.py`,
`results/basit_taban.json`):

| Task | Simple method | Result on tests (11 + 12 / match 20) | Neural network |
|---|---|---|---|
| Camera calibration, median error | One typical camera position for all frames | 32.3 / 31.7 m | **0.23 / 0.25 m** |
| | Camera of the most similar training frame | 36.3 / 46.5 m | |
| Calibration within 1 m | Either of the two | 0 % / 0 % of frames | **83 / 94 %** |
| Finding people, F1 | Everything on the pitch that is not grass-green | 0.53 / 0.64 | **0.88 / 0.92** |

The camera pans and zooms all the time, so no fixed position fits; colour alone loses players who overlap, stand in shadow
or wear green. (83 % counts all 41 test frames; the README's 86.8 % uses the frames of its own protocol.) Where a simple
method is enough we use it: RANSAC, colour clustering, a Viterbi pass and medians are not neural networks. A classical
line-matching calibration was not tested; it would be a stronger opponent than the two above.

## 4. What has been done

* **Data:** 19 matches plus one added after development; 262 annotated frames with 2,657 pitch points, 1,680 role
  boxes, 6,600 synthetic images. The split is by match.
* **Baselines:** YOLO-pose (landmarks), COCO YOLOv8m (people), one-pass tracking, and the simple methods above.

| Result on matches never used for training | Baseline | Ours |
|---|---|---|
| Pitch landmarks within 10 px | 15.6 % | **80.6 %** (match 20: 90.9 %) |
| Player position on the map, median error (match 20) | 0.59 m, plain smoothing | **0.41 m** |
| Team colour correct, after the second pass | 93.1 % | **99.7 %** |
| Dots that vanish while in view, per 100 | 2.44 | **0.34** |
| Jumps of a dot in one frame (39 clips) | 384 | **0** (a dot may not exceed 12 m/s) |
| Spurious dots | 12.1 % | **8.7 %** |

**New for the product: is the report right?** The team figures were compared with hand-annotated frames of the held-out
matches (`src/analiz_dogruluk.py`, 22 frames, 35 team views). The team labels behind this check, and behind the team-colour figure above, were made by an AI assistant from image crops.

| Figure in the report | Typical (median) error | Error exceeded in 1 of 10 cases |
|---|---|---|
| Team centre | 0.9 m | 2.6 m |
| Width of the visible block | 0.3 m | 7.8 m |
| Length of the visible block | 0.4 m | 8.8 m |

The large errors come from a missed player or one given to the wrong team. Five measures less sensitive to outliers were
tried on the development matches and did not remove them. The report therefore shows medians over many seconds.

## 5. What is challenging, and what we do about it

| Area | Problem | Done | Still open |
|---|---|---|---|
| **Data** | Only highlights were available: 156 s of a 328 s video could be mapped, much of it set pieces | The report warns below 60 s of usable play, and when few players are seen in the middle third | Validate on full matches filmed by a partner club |
| | The camera does not look everywhere equally, so a plain heat map shows the camera | Every cell is divided by the time it was in view; rarely seen cells stay blank | |
| | 20 videos, all of professional or international matches | Match-level split, independent match 20 | Small grounds, low cameras, poor light; one 4-minute clip from a university ground so far (results §8.11) |
| **Model** | Team names change from shot to shot and teams change ends at half-time | Kits are matched across shots; the attacking direction may change once. In match 20 the detected change falls between 44:46 and 50:21 on the match clock | Checked on one match only |
| | Players outside the picture are unknown | The report says "visible block" and needs 7 players in view | Cannot be solved with one moving camera |
| | About 9 % of the players in view are missed; no names or shirt numbers | Estimated positions are flagged in the CSV | Numbers only where legible |
| **Evaluation** | One metric missed that a player could be drawn two to four times during fast pans | Found by eye, reduced, metric extended, old figures corrected | Two copies half a metre apart still occur; more human checking of whole clips |
| | Speed and distance cannot be verified without GPS | **Not reported** | Compare with GPS vests at a partner club |
| **Ethics and law** | Broadcast footage is protected by copyright | No footage in the repository or in the report; users bring video they may use | Legal advice before any sale |
| | Player data can be personal data | No faces, names or identities; processing stays on the user's computer; uploads are deleted after about a day while the interface runs | Consent process, especially for minors; data protection review |
| | Figures could be used to judge a player | Team figures only, no player ranking | |
| **Time and cost** | Processing takes about 1.3 times the length of the video | The report skips drawing; memory now depends on the longest shot, not on the whole match. A 90-minute load test finished in 1 h 53 min with a peak of 1.7 GB | A smaller detector; a real full match |
| **Licence** | The detector uses Ultralytics YOLO: AGPL-3.0, or an Enterprise licence for a closed product [6] | A replacement was built and measured: Faster R-CNN from torchvision (BSD-3) with an own tracker is about as accurate on the map, but the report takes about 1.6 times as long (results §8.10) | Legal review: most boxes were first proposed by a YOLO model, and the COCO weights have terms of their own |

## 6. Hard questions an investor would ask

**Q1. Who has said they will pay for this?**
Nobody yet. We have survey evidence of the barrier and no evidence of demand. A real company would, before building more, show the report
to ten analysts at clubs below the top division, each with one of their own opponents. It would continue if at least three ask
for a second report without being prompted, and one agrees to a paid trial. If not, it should stop or change the user.

**Q2. Veo and SkillCorner exist. Why would you win?**
Against them on their own ground, we would not: Veo films a club's own matches, and SkillCorner is established in
broadcast tracking. The open space is opponent footage that already exists, at a club that cannot pay for a data
contract. That space may turn out to be small, and either company could enter it.

**Q3. What stops someone from copying this in a month?**
The code, nothing: open-source projects cover much of the pipeline. Harder to copy are an annotated dataset with a
measured error and, later, corrections from real users. Today the dataset is small. This is a head start, not a moat.

**Q4. The demo runs on Premier League highlights. Does it work on what your customer has?**
Only a first sign that it might. All 20 videos are highlights of professional or international matches. On 4 minutes of a university match, seen through a
virtual panning camera, the pitch was aligned with a median error of 0.67 m and 2987 of 2988 frames were mapped (results §8.11).
Player positions were not checked there, and it was not real broadcast footage. A lower camera or faint lines will reduce the share of the match that
can be mapped. The tool leaves out what it cannot calibrate instead of guessing. The first pilot must measure this.

**Q5. Can a coach base a decision on it?**
On patterns over minutes, as a guide to what to watch: yes, with the errors in §4. On a single frame: no, since one in ten
width figures is off by about 8 m or more. That is why the report lists moments with their video time, so that the coach
checks the video.

**Q6. What does one match cost to process?**
No cloud service is needed. Measured on a laptop with an RTX 4070: 442 s for a report on a 328 s video,
with 2.0 GB of memory. A 90-minute load test took 1 h 53 min with a peak of 1.7 GB: acceptable overnight, not at half-time.
The load test repeats the match 20 highlights until they fill 90 minutes (974 shots), so it checks time, memory and
stability, not accuracy. Width and length came out within 0.3 m of the single run. The half-time change repeats with
every loop, which the report cannot follow; it warned that the attacking direction was uncertain, as it should.
We have not processed a real full match yet; public recordings exist (SoccerTrack v2). A match with more main-camera play may take longer.

## If this became a company: next steps, in order

1. Ten conversations with analysts (Q1). This decides whether the rest is worth doing.
2. One partner club: full matches it owns, with consent, and GPS data if available.
3. Measure coverage and error on that footage with both detectors, then have the licences of code, weights and labels reviewed.

## Sources

1. Andersen, Francis & Bateman (2022). *Danish association football coaches' perception of performance analysis.*
   International Journal of Performance Analysis in Sport 22(1), 149–173. [doi:10.1080/24748668.2021.2012040](https://doi.org/10.1080/24748668.2021.2012040) (abstract)
2. Martin, Swanton, McGrath & Bradley (2017). *The use, integration and value of performance analysis to GAA coaches.*
   Journal of Human Sport and Exercise. [Article page](https://www.jhse.ua.es/article/view/11223) (abstract)
3. Barra et al. (2021). *FootApp: an AI-Powered System for Football Match Annotation*, p. 2. [arXiv:2103.02938](https://arxiv.org/abs/2103.02938)
4. Veo. [Veo vs. XbotGo](https://www.veo.com/en-us/veo-vs-xbotgo) (vendor page, read December 2026; US prices without tax)
5. SkillCorner. [Open data](https://github.com/SkillCorner/opendata)
6. Ultralytics. [Licence page](https://www.ultralytics.com/license)
