# Results

All numbers on this page are on the **validation set** (2,324 images), unless
stated otherwise. The test set has not been used yet, and will be used once, at
the end, for the final model(s).

## Comparison table

| Model | Params | Size (MB) | Acc. (12 classes) | Macro F1 | Bin acc. (4 bins) | Class errors | Bin errors | CPU, 2 threads (ms) | CPU, 1 thread (ms) | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 23.5M | 94.4 | **0.973** | **0.966** | **0.994** | 64 | 14 | 34.0 | 93.9 | 10.7 min |
| ResNet-18 | 11.2M | 44.8 | 0.956 | 0.947 | 0.990 | 102 | 24 | 14.1 | 43.4 | 4.2 min |
| EfficientNet-B0 | 4.0M | **16.4** | 0.968 | 0.960 | 0.991 | 74 | 20 | 11.7 | 28.8 | 6.7 min |
| MobileNetV3-L | 4.2M | 17.1 | 0.966 | 0.957 | 0.991 | 79 | 22 | **6.2** | **9.9** | 4.6 min |

Runs: `resnet50_20261130_193321`, `resnet18_20261130_192859`, `efficientnet_b0_20261130_192206`,
`mobilenet_v3_large_20261130_185054`.

- Same training protocol for all models, see README section 5. GPU: RTX 4070 Laptop.
- Accuracy numbers come from `src/scripts/evaluate.py`, which runs in full precision. The training
  log shows slightly different values because validation during training uses reduced precision
  (bfloat16). For the report, use the `evaluate.py` values.
- Size: file size of `best.pt` in MB (10⁶ bytes). The checkpoint contains only the weights in
  float32 (no optimizer state) plus a few bytes of metadata, so this is the size of the model
  itself. Half precision (fp16) or int8 quantization would make it about 2× or 4× smaller.
- CPU latency: Intel Core Ultra 9 185H, batch size 1, 224×224, median of 100–200 runs after
  warm-up, only the model's forward pass (`src/scripts/benchmark_cpu.py`). Raw data:
  `runs/latency_cpu_*threads.csv`.
- **More threads is not faster.** All models are fastest with 2 threads. With all 16 threads,
  MobileNetV3 takes 21.9 ms instead of 6.2 ms, because coordinating the threads costs more than it
  saves for such a small model. The demo should set `torch.set_num_threads(2)`.
- The 1-thread column is a **rough stand-in** for a weak embedded CPU (e.g. a Raspberry Pi). It is not
  a measurement on such a device.

To reproduce:

```bash
python src/scripts/train.py --arch mobilenet_v3_large
python src/scripts/evaluate.py runs/<run_dir>
python src/scripts/benchmark_cpu.py --threads 2
python src/scripts/summarize_runs.py
```

### Repeated runs: is the difference real?

The table above shows one training run per model (seed 42). To check whether the gap between the
candidates is real or just luck, we trained MobileNetV3-L, EfficientNet-B0 and ResNet-50 two more
times, with seeds 1 and 2. The seed changes the starting weights of the new last layer, the order of the
training images, and the augmentation. The data split stays the same.

| Model | Seeds | Acc. (12 classes) | Macro F1 | Bin acc. | Bin errors (of 2,324) | Batteries sent to a normal bin (of 142) |
|---|---:|---:|---:|---:|---:|---:|
| MobileNetV3-L | 3 | 0.967 ± 0.002 | 0.960 ± 0.004 | 0.9908 ± 0.0005 | 21.3 ± 1.2 | 3 / 4 / 5 |
| EfficientNet-B0 | 3 | 0.970 ± 0.003 | 0.961 ± 0.002 | 0.9915 ± 0.0011 | 19.7 ± 2.5 | 4 / 4 / 4 |
| MobileNetV3-S | 3 | 0.952 ± 0.002 | 0.938 ± 0.000 | 0.9884 ± 0.0015 | 27.0 ± 3.5 | 8 / 8 / 8 |
| ResNet-50 | 3 | 0.974 ± 0.002 | 0.969 ± 0.003 | 0.9937 ± 0.0009 | 14.7 ± 2.1 | 5 / 3 / 3 |

Mean ± standard deviation over the seeds 42, 1 and 2. All runs: `runs/summary_runs.csv`.

- **The gap is real, but small.** ResNet-50 is better in every one of its 3 runs. Its worst run
  (0.9725 accuracy, 0.9927 bin accuracy) is better than MobileNetV3's best (0.9694 / 0.9914). On
  average the difference is +0.7 points accuracy and +0.3 points bin accuracy, about 7 fewer images
  in the wrong bin out of 2,324.
- **EfficientNet-B0 vs MobileNetV3-L: no clear winner on accuracy.** On average EfficientNet is
  +0.2 points accuracy, +0.1 points macro F1 and +0.07 points bin accuracy (about 1.7 fewer images in
  the wrong bin out of 2,324). But the seeds overlap: MobileNetV3's best run (0.9694 accuracy) is
  better than two of EfficientNet's three runs (0.9682 each), and only one EfficientNet seed (seed 2,
  0.9729, 17 bin errors) clearly stands out. Given the speed difference (2–3× slower, see above),
  this small gain does not change the choice of MobileNetV3.
- **Between seeds, results vary by about ±0.2–0.3 points.** So for ResNet-18, which was trained only
  once, differences smaller than that should not be over-interpreted.
- **The battery problem is the same for all three models** (on average 4.0 for MobileNetV3, 4.0 for
  EfficientNet-B0 and 3.7 for ResNet-50, of 142). A bigger model does not solve it.

Runs for EfficientNet-B0 seeds 1 and 2: `efficientnet_b0_20261201_181302`, `efficientnet_b0_20261201_181954`.

### MobileNetV3-Small: a candidate for a microcontroller

The bin may later run on a microcontroller, where memory and compute are much tighter than on a
laptop. So we also trained MobileNetV3-Small (same protocol, seeds 42, 1, 2). Runs:
`mobilenet_v3_small_20261201_183532`, `..._183834`, `..._184135`.

| | MobileNetV3-L | MobileNetV3-S |
|---|---:|---:|
| Params | 4.2M | 1.5M |
| Size, float32 (`best.pt`) | 17.1 MB | 6.2 MB |
| Size, int8 (estimate) | ~4.2 MB | ~1.5 MB |
| Compute per image (multiply-adds) | 215M | 55M |
| CPU latency, 2 threads* | 11.1 ms | 5.4–7.1 ms |
| CPU latency, 1 thread* | 14.1 ms | 5.5 ms |
| Acc. (mean of 3 seeds) | 0.967 | 0.952 |
| Bin acc. (mean of 3 seeds) | 0.9908 | 0.9884 |
| Bin errors (of 2,324) | 21.3 | 27.0 |
| Batteries sent to a normal bin (of 142) | 3 / 4 / 5 | **8 / 8 / 8** |

\*Measured on Dec 1 in the same session for both models. All models were slower in that session than
in the main table (e.g. MobileNetV3-L 14.1 ms instead of 9.9 ms on 1 thread), probably because of the
laptop's power or thermal state, so only compare the numbers within this table.

- **About 3× smaller and 4× less compute, about 2.5× faster on 1 thread.**
- **It costs 1.5 points of class accuracy, but only 0.24 points of bin accuracy** (about 6 more
  images in the wrong bin out of 2,324). Most extra errors stay inside the same bin.
- **But the battery problem doubles: 8 of 142 batteries (5.6%) go to a normal bin, in all three
  seeds**, instead of 3–5 for MobileNetV3-L. Most of them are predicted as *metal* (3–5 per seed),
  the rest as plastic, paper, biological, white-glass or clothes. This is the most dangerous error
  for the use case, so it weighs more than the small drop in bin accuracy.
- Whether MobileNetV3-L is too big depends on the board. With int8 quantization it needs about
  4.2 MB for weights, which fits e.g. an ESP32-S3 with 8 MB PSRAM, but not an MCU with 1–2 MB of
  flash. The accuracy after int8 quantization still has to be measured for both models.

### What the comparison shows

- **All four models are close.** Class accuracy is between 95.6% and 97.3%, and bin accuracy between
  99.0% and 99.4%. Transfer learning makes this dataset easy for every architecture.
- **ResNet-50 is the most accurate, but also the slowest.** Compared to MobileNetV3 it makes 15 fewer
  class errors and 8 fewer bin errors on 2,324 images (+0.7 points accuracy, +0.3 points bin
  accuracy), but it takes 5.5× longer per image on 2 threads and 9.5× longer on 1 thread.
- **ResNet-18 is the worst choice.** It has 2.7× more parameters than MobileNetV3 and EfficientNet-B0,
  but it is less accurate *and* slower than both. More parameters do not automatically mean a better model.
- **Fewer parameters don't always mean faster.** EfficientNet-B0 has slightly fewer parameters than
  MobileNetV3 (4.0M vs 4.2M) but is 2–3× slower. MobileNetV3 was designed for speed on phone CPUs,
  while EfficientNet-B0 does more computation per image.
- **The most dangerous error doesn't improve with bigger models.** Batteries sent to a normal bin:
  MobileNetV3 3, ResNet-18 4, EfficientNet-B0 4, ResNet-50 5 (out of 142). The numbers are too small to
  rank the models, but none of them solves this problem.
- **Caution with small differences.** In this table each model was trained only once (seed 42).
  The repeated runs below show that results vary by about ±0.2 points between seeds. The differences
  in speed, on the other hand, are large and reliable.

### Choice of the final model

**Decision (updated Dec 9): MobileNetV3-Small**, seed-2 run `runs/mobilenet_v3_small_20261201_184135`.
The team wants to run the classifier on embedded hardware later, and Small is about 3× smaller,
needs 4× less compute and is about 2.7× faster on one thread than MobileNetV3-L (3.3 ms vs 8.8 ms,
see the next section). It costs 0.24 points of bin accuracy and twice as many batteries in a normal
bin. All numbers for this model are in the section
[Final model: MobileNetV3-Small](#final-model-mobilenetv3-small-seed-2) below.

The earlier decision (Dec 1) was MobileNetV3-Large. Its reasoning and analysis are kept below,
because it is still the fallback if the target board has enough memory.

**Earlier decision: MobileNetV3-Large** (team decision, Dec 1). Model file:
`runs/mobilenet_v3_large_20261130_200646/best.pt` (not in git, shared via Drive).
Confidence threshold for "no estoy seguro": **0.75** to start with.

- Accuracy is nearly the same as the best model: −0.7 points class accuracy and −0.3 points bin
  accuracy, consistently across 3 seeds.
- As the final model we use the seed-2 run `mobilenet_v3_large_20261130_200646`, which is the best
  of the 3 seeds on val (0.969 accuracy, 0.991 bin accuracy). Because we picked it as the best on
  val, its val numbers are slightly optimistic. Its unbiased result will come from the test set and
  the real photos.
- It is by far the fastest: 6 ms per image on the laptop and about 10 ms on a single thread, so there is
  plenty of headroom for the camera loop and for a future embedded version of the bin.
- The difference to ResNet-50 on Kaggle images is small compared to the expected drop on our own camera
  images. That drop is the bigger problem to work on.

On the laptop, all four models would be fast enough for the demo. Even ResNet-50 needs 34 ms, and we
only classify when an object is stable. The speed difference becomes decisive for embedded hardware.

---

## Final model: MobileNetV3-Small (seed 2)

Run: `runs/mobilenet_v3_small_20261201_184135`, best epoch 14, 1.53M parameters, 3.0 min training.
All numbers on val (2,324 images), from `src/scripts/evaluate.py` (full precision).

| Acc. (12 classes) | Macro F1 | Bin acc. | Class errors | Bin errors |
|---:|---:|---:|---:|---:|
| 0.951 | 0.939 | 0.989 | 115 | 25 |

Why seed 2: seeds 42 and 2 have the fewest bin errors (25 each, seed 1 has 31), and seed 2 is the
run whose confusion matrix is in the presentation. The three seeds differ by less than 0.3 points,
so the choice hardly matters.

Note: the training log reports slightly higher numbers for the same runs (e.g. seed 1: 0.954
accuracy, 0.941 macro F1, 0.988 bin accuracy) because validation during training uses bfloat16. Use
the `evaluate.py` values above.

### CPU latency, all models measured in one session (Dec 9)

1 thread, batch size 1, 224×224, median of 200 runs, Intel Core Ultra 9 185H. Raw data:
`runs/latency_cpu_1threads_dec9.csv` (`runs/latency_cpu_1threads.csv` is the Nov 30 measurement).

| Model | ResNet-50 | ResNet-18 | EfficientNet-B0 | MobileNetV3-L | MobileNetV3-S |
|---|---:|---:|---:|---:|---:|
| ms per image | 78.0 | 36.0 | 23.6 | 8.8 | **3.3** |

The absolute times are lower than on Nov 30 (laptop power state), but the ranking and ratios are the
same. ResNet-50 is about 24× slower than MobileNetV3-S.

### Where the 25 bin errors go

| True bin → predicted bin | Count | How bad? |
|---|---:|---|
| **peligro → blanco** | **7** | **Worst case: a battery in the recycling bin** |
| peligro → verde | 1 | A battery in the organic bin |
| blanco → verde | 6 | Recyclable material is lost in organic waste |
| verde → blanco | 4 | Contaminates the recyclables |
| blanco → negro | 3 | Recyclable material is lost |
| blanco → peligro | 3 | Harmless, just a false alarm |
| negro → blanco | 1 | Contaminates the recyclables |

**Batteries: 8 of 142 (5.6%) go to a normal bin**, in each of the 3 seeds. Predicted as
metal 4, and paper, clothes, biological, plastic 1 each. MobileNetV3-L had 3–5.

### Confidence threshold, recalculated for MobileNetV3-Small

| Threshold | Correct predictions marked "not sure" | Bin errors caught | Batteries in a normal bin caught |
|---:|---:|---:|---:|
| 0.50 | 6 (0.3%) | 7 of 25 | 1 of 8 |
| 0.60 | 18 (0.8%) | 9 of 25 | 2 of 8 |
| **0.75** | **59 (2.5%)** | **15 of 25** | **5 of 8** |
| 0.90 | 128 (5.5%) | 20 of 25 | 7 of 8 |

Percentages are of all 2,324 val images.

- With **0.75**, 60% of the bin errors and 5 of the 8 dangerous battery errors are caught, at the
  cost of 2.5% of correct predictions marked "not sure". Small is less confident than Large, so the
  same threshold catches more errors but also flags more correct predictions (Large: 50% / 1.8%).
- Not caught even at 0.75: `battery781.jpg` (rusty batteries → metal, 95%) and
  `paper842.jpg` (burger flyer → biological, 96%).

### Grad-CAM

`python src/scripts/gradcam.py runs/mobilenet_v3_small_20261201_184135 battery/battery117.jpg battery/battery781.jpg paper/paper842.jpg`

![Grad-CAM, MobileNetV3-Small](../report/figures/gradcam.png)

- **Correct battery (`battery117.jpg`, 100%):** the heat is on the battery itself, its terminals and
  label. The model looks at the object.
- **Rusty batteries → metal (`battery781.jpg`, 95%):** the heat is on the shiny, worn top of the
  large cell. Without a label, that looks exactly like a small metal can. The model looks at the
  right object, but the visible surface really is metal.
- **Burger flyer → biological (`paper842.jpg`, 96%):** the heat is on the printed burgers, not on the
  paper. The model recognises *what is shown* instead of *what the material is*.

### Real-world photos (33 own photos, 11 classes, no batteries)

`python preprocessing/evaluate_real.py`. Results: `test_images/results_mobilenet_v3_small/`, details in
`test_images/CAPTURE_PROTOCOL.md`.

| | MobileNetV3-S (final) | MobileNetV3-L (earlier) |
|---|---:|---:|
| Acc. (12 classes) | 45.5% (15/33) | 51.5% (17/33) |
| Bin acc., direct | 75.8% (25/33) | 87.9% (29/33) |
| Contamination errors, direct | 7 | 4 |
| Bin acc., safe fallback (< 0.75 → negro) | 72.7% (24/33) | 63.6% (21/33) |
| Contamination errors, safe fallback | 2 | 2 |

- **The drop from Kaggle to our photos is large** (bin accuracy 98.9% → 75.8%), and bigger for
  Small than for Large. With 33 photos one photo is 3 points, so the gap between the two models
  (4 photos) is a hint, not a firm result.
- **With the safe fallback both models end at 2 contamination errors.** For Small the fallback costs
  almost no bin accuracy (75.8% → 72.7%), so it should stay on.

---

## Earlier final model: MobileNetV3-Large (seed 2)

Run: `runs/mobilenet_v3_large_20261130_200646`, best epoch 10. All numbers on val.

| Acc. (12 classes) | Macro F1 | Bin acc. | Class errors | Bin errors |
|---:|---:|---:|---:|---:|
| 0.969 | 0.965 | 0.991 | 71 | 20 |

### Training curve

| Epoch | Train loss | Train acc | Val loss | Val acc | Val macro F1 | Val bin acc |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.563 | 0.874 | 0.191 | 0.949 | 0.932 | 0.986 |
| 3 | 0.127 | 0.967 | 0.142 | 0.961 | 0.951 | 0.989 |
| 6 | 0.047 | 0.985 | 0.123 | 0.965 | 0.957 | 0.991 |
| **10 (best)** | 0.022 | 0.992 | 0.123 | 0.969 | 0.965 | 0.991 |
| 12 | 0.019 | 0.993 | 0.122 | 0.967 | 0.961 | 0.993 |
| 15 | 0.015 | 0.994 | 0.119 | 0.968 | 0.961 | 0.992 |

Full history: `runs/mobilenet_v3_large_20261130_200646/history.csv`

- **Transfer learning works very quickly.** After a single epoch, the model already reaches 95% val
  accuracy. The pretrained ImageNet features are already well suited to this task.
- **No harmful overfitting.** Train accuracy keeps rising to 99.4%, while val stays at about 96.5–97%
  from epoch 6 on, and val loss does **not** go back up. The model has learned what it can from this
  data. More epochs would not help.
- **Epochs 8–15 are practically the same** (macro F1 0.959–0.965), so choosing the best epoch on val
  doesn't make the result look much better than it is.

### Per class

| Class | Precision | Recall | F1 | Val images |
|---|---:|---:|---:|---:|
| battery | 0.979 | 0.965 | 0.972 | 142 |
| biological | 0.967 | 0.980 | 0.973 | 148 |
| brown-glass | 0.989 | 0.956 | 0.972 | 91 |
| cardboard | 0.956 | 0.970 | 0.963 | 134 |
| clothes | 0.995 | 0.975 | 0.985 | 799 |
| green-glass | 0.979 | 1.000 | 0.989 | 92 |
| metal | 0.906 | 1.000 | 0.950 | 115 |
| paper | 0.968 | 0.949 | 0.958 | 157 |
| plastic | 0.983 | 0.915 | 0.948 | 129 |
| shoes | 0.947 | 0.970 | 0.958 | 296 |
| trash | 0.981 | 0.981 | 0.981 | 105 |
| white-glass | 0.895 | 0.957 | **0.925** | 116 |

- **The class weights work.** The small classes (brown-glass, green-glass, trash) all have F1 ≥ 0.97.
  The model does **not** simply favour the large class `clothes`.
- **The weakest class is white-glass,** together with plastic and metal. These three are often
  confused with each other: clear glass, clear plastic and shiny metal look similar in a photo.
- **Metal has a recall of 1.000 but the lowest precision (0.906).** Every metal object is found, but 12
  other objects are also called *metal*, including 3 batteries and 3 brown glass bottles.

![Confusion matrix, 12 classes](../runs/mobilenet_v3_large_20261130_200646/eval_val/confusion_classes.png)

The most frequent confusions:

| True → predicted | Count | Same bin? |
|---|---:|---|
| clothes → shoes | 14 | yes (blanco) |
| plastic → white-glass | 6 | yes (blanco) |
| brown-glass → metal | 3 | yes (blanco) |
| paper → cardboard | 3 | yes (blanco) |
| **battery → metal** | **3** | **no (peligro → blanco)** |
| shoes → clothes | 3 | yes (blanco) |

**Comparison with the seed-42 run:** the error patterns are similar, but not identical. Seed 42
mostly confused white-glass → plastic (12 times), and seed 2 the other way round, plastic →
white-glass (6 times). Only 12 of the 20 bin errors here are also bin errors in the seed-42 run. So
the individual errors partly depend on chance in training. The general patterns (clear materials,
clothes ↔ shoes, batteries) are stable.

### Class errors vs. bin errors

This is the key result for the use case:

- **71** of 2,324 images get the wrong class (3.1%).
- Only **20** of them go to the wrong bin (0.9%). The other 51 errors stay inside the same bin. For
  example, a plastic bottle predicted as white glass still goes to the white bin, so for the user it is
  not an error.
- The most frequent confusions (clothes ↔ shoes, plastic ↔ white-glass) therefore have **no effect**
  on the bin decision.

![Confusion matrix, 4 bins](../runs/mobilenet_v3_large_20261130_200646/eval_val/confusion_bins.png)

Where the 20 bin errors go:

| True bin → predicted bin | Count | How bad? |
|---|---:|---|
| **peligro → blanco** | **5** | **Worst case: a battery in the recycling bin** |
| blanco → verde | 5 | Recyclable material is lost in organic waste |
| verde → blanco | 3 | Contaminates the recyclables |
| blanco → peligro | 3 | Harmless, just a false alarm |
| blanco → negro | 2 | Recyclable material is lost |
| negro → blanco | 2 | Contaminates the recyclables |

All 20 cases with image paths and confidence: `runs/mobilenet_v3_large_20261130_200646/eval_val/bin_errors.csv`.
All predictions: `.../eval_val/predictions.csv`.

### Observations from the errors

- **Batteries are the biggest problem: 5 of 142 (3.5%) are sent to the white bin.** Three of them are
  predicted as *metal*. For example, `battery781.jpg` shows old, rusty batteries without labels,
  which really do look like small metal cans. This matters for the real-world test, since used
  batteries on campus are often worn in exactly this way.
- **The model sometimes recognises what is in a picture rather than the material.**
  `paper842.jpg` is a restaurant flyer showing burgers. The model says *biological* with 99.9%
  confidence. It sees food, not paper. Both MobileNetV3 runs we analyzed (seeds 42 and 2) make this
  mistake. It is a good example to show in the report together with Grad-CAM.
- **Color and texture lead the model astray.** `biological20.jpg` shows two pieces of cheese on a wooden
  table, predicted as *cardboard* (98%). They are beige, flat and have sharp edges.
- **Some "errors" are problems in the dataset itself.** `paper309.jpg` is not a photo of paper at all,
  but a digital infographic. Many images are stock photos with watermarks (e.g. *iStock* in
  `battery781.jpg`). The dataset is web-scraped, which is another reason why the real-world test matters.
- **The model is unstable on unusual images.** `shoes1458.jpg` (old canvas shoes) was predicted as
  *biological* with 99.8% confidence by the seed-42 model. The seed-2 model gets it right, but with
  only 54% confidence.

### Confidence threshold ("no estoy seguro")

If the confidence is below a threshold, the interface can show "no estoy seguro" instead of a bin.
How many images would be affected on val:

| Threshold | Correct predictions marked "not sure" | Bin errors caught |
|---:|---:|---:|
| 0.50 | 4 (0.2%) | 3 of 20 |
| 0.60 | 22 (1.0%) | 6 of 20 |
| 0.75 | 40 (1.8%) | 10 of 20 |
| 0.90 | 87 (3.9%) | 16 of 20 |

- With **0.75**, half of the bin errors are caught, and only 1.8% of the correct predictions are
  wrongly marked as "not sure".
- With **0.90**, 16 of 20 bin errors are caught, at the cost of about 4% of the correct predictions.
- Even a high threshold cannot catch everything. The flyer (99.9%) and `shoes1787.jpg` (99.0%) are
  wrong with very high confidence.
- **Suggestion: 0.75 to start with**, and adjust it after the real-world test. On our own camera, the
  model will probably be less confident overall.

### Limitations

- These are numbers on the Kaggle data, where photos come from the internet with very different
  backgrounds. With our own camera, the accuracy will probably be lower. The test with real
  objects from campus is what really shows how well the system works.
- Clothes and shoes are mapped to *blanco* (team decision). That decision doesn't change the
  12-class metrics, but it does change the bin accuracy.

## Next steps

- [x] Train EfficientNet-B0, ResNet-18 and ResNet-50 with the same protocol and fill in the table
- [x] Measure CPU latency for all 4 models
- [x] Confirm the final model with the team
- [x] Train MobileNetV3 and ResNet-50 with 2 more seeds, to check whether the accuracy gap is real
- [x] Train EfficientNet-B0 with 2 more seeds, to compare it fairly with MobileNetV3
- [x] Train MobileNetV3-Small with 3 seeds, as a candidate for a microcontroller
- [ ] Choose the target board, then test int8 quantization (and lower input resolution) on
  MobileNetV3-L and -S
- [ ] Fix the latency table: its "2 threads" column contains the values of `runs/latency_cpu_4threads.csv`.
  The real 2-thread values are slower (MobileNetV3-L 9.0 ms, ResNet-50 52.1 ms), so the fastest setting
  is 4 threads, not 2. Update the text and `torch.set_num_threads(2)` in `app.py`
- [x] Run the real-world test with the final model (MobileNetV3-Small): `test_images/results_mobilenet_v3_small/`
- [x] Error analysis of the final model (seed 2)
- [x] Grad-CAM for MobileNetV3-Small: `battery117.jpg`, `battery781.jpg`, `paper842.jpg` (`src/scripts/gradcam.py`)
- [ ] Confirm the confidence threshold (suggestion: 0.75) and adjust it after the real-world test
