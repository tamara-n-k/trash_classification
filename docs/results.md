# Results

All numbers on this page are on the **validation set** (2,324 images), unless
stated otherwise. The test set has not been used yet, and will be used once, at
the end, for the final model(s).

## Comparison table

| Model | Params | Acc. (12 classes) | Macro F1 | Bin acc. (4 bins) | Class errors | Bin errors | CPU, 2 threads (ms) | CPU, 1 thread (ms) | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 23.5M | **0.973** | **0.966** | **0.994** | 64 | 14 | 34.0 | 93.9 | 10.7 min |
| ResNet-18 | 11.2M | 0.956 | 0.947 | 0.990 | 102 | 24 | 14.1 | 43.4 | 4.2 min |
| EfficientNet-B0 | 4.0M | 0.968 | 0.960 | 0.991 | 74 | 20 | 11.7 | 28.8 | 6.7 min |
| MobileNetV3-L | 4.2M | 0.966 | 0.957 | 0.991 | 79 | 22 | **6.2** | **9.9** | 4.6 min |

Runs: `resnet50_20261130_193321`, `resnet18_20261130_192859`, `efficientnet_b0_20261130_192206`,
`mobilenet_v3_large_20261130_185054`.

- Same training protocol for all models, see README section 5. GPU: RTX 4070 Laptop.
- Accuracy numbers come from `src/scripts/evaluate.py`, which runs in full precision. The training
  log shows slightly different values because validation during training uses reduced precision
  (bfloat16). For the report, use the `evaluate.py` values.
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
two top candidates is real or just luck, we trained MobileNetV3-L and ResNet-50 two more times,
with seeds 1 and 2. The seed changes the starting weights of the new last layer, the order of the
training images, and the augmentation. The data split stays the same.

| Model | Seeds | Acc. (12 classes) | Macro F1 | Bin acc. | Bin errors (of 2,324) | Batteries sent to a normal bin (of 142) |
|---|---:|---:|---:|---:|---:|---:|
| MobileNetV3-L | 3 | 0.967 ± 0.002 | 0.960 ± 0.004 | 0.9908 ± 0.0005 | 21.3 ± 1.2 | 3 / 4 / 5 |
| ResNet-50 | 3 | 0.974 ± 0.002 | 0.969 ± 0.003 | 0.9937 ± 0.0009 | 14.7 ± 2.1 | 5 / 3 / 3 |

Mean ± standard deviation over the seeds 42, 1 and 2. All runs: `runs/summary_runs.csv`.

- **The gap is real, but small.** ResNet-50 is better in every one of its 3 runs. Its worst run
  (0.9725 accuracy, 0.9927 bin accuracy) is better than MobileNetV3's best (0.9694 / 0.9914). On
  average the difference is +0.7 points accuracy and +0.3 points bin accuracy, about 7 fewer images
  in the wrong bin out of 2,324.
- **Between seeds, results vary by about ±0.2 points.** So for EfficientNet-B0 and ResNet-18, which
  were trained only once, differences smaller than that should not be over-interpreted.
- **The battery problem is the same for both models** (on average 4.0 vs 3.7 of 142). A bigger model
  does not solve it.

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

**Recommendation: MobileNetV3-Large** (to confirm with the team).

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

## MobileNetV3-Large

### Training curve

| Epoch | Train loss | Train acc | Val loss | Val acc | Val macro F1 | Val bin acc |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.580 | 0.872 | 0.202 | 0.942 | 0.925 | 0.983 |
| 3 | 0.125 | 0.967 | 0.154 | 0.956 | 0.942 | 0.989 |
| 5 | 0.061 | 0.983 | 0.140 | 0.958 | 0.947 | 0.988 |
| 7 | 0.040 | 0.986 | 0.131 | 0.965 | 0.958 | 0.991 |
| **9 (best)** | 0.030 | 0.990 | 0.116 | 0.967 | 0.959 | 0.991 |
| 12 | 0.020 | 0.993 | 0.115 | 0.966 | 0.956 | 0.991 |
| 15 | 0.013 | 0.995 | 0.113 | 0.966 | 0.956 | 0.991 |

Full history: `runs/mobilenet_v3_large_20261130_185054/history.csv`

- **Transfer learning works very quickly.** After a single epoch, the model already reaches 94% val accuracy.
  The pretrained ImageNet features are already well suited to this task.
- **No harmful overfitting.** Train accuracy keeps rising to 99.5%, while val stays at
  about 96.6% from epoch 7 on, and val loss does **not** go back up. The gap between train and val is about 3
  points. The model has learned what it can from this data. More epochs would not help.
- **Epochs 9–15 are practically the same** (macro F1 0.956–0.959). Picking "the best epoch" doesn't
  matter much here, so the selection on val doesn't make the result look better than it is.

### Per class

| Class | Precision | Recall | F1 | Val images |
|---|---:|---:|---:|---:|
| battery | 0.986 | 0.979 | 0.982 | 142 |
| biological | 0.948 | 0.986 | 0.967 | 148 |
| brown-glass | 0.926 | 0.967 | 0.946 | 91 |
| cardboard | 0.978 | 0.978 | 0.978 | 134 |
| clothes | 0.995 | 0.977 | 0.986 | 799 |
| green-glass | 0.978 | 0.978 | 0.978 | 92 |
| metal | 0.926 | 0.974 | 0.949 | 115 |
| paper | 0.980 | 0.949 | 0.964 | 157 |
| plastic | 0.877 | 0.938 | **0.906** | 129 |
| shoes | 0.950 | 0.970 | 0.960 | 296 |
| trash | 0.954 | 0.981 | 0.967 | 105 |
| white-glass | 0.961 | 0.845 | **0.899** | 116 |

- **The class weights work.** The small classes (brown-glass, green-glass, trash) all have F1 ≥ 0.95.
  The model does **not** simply favour the large class `clothes`.
- **The weakest classes are white-glass and plastic.** 12 of the 116 white-glass images are predicted as
  plastic. Clear glass and clear plastic bottles look very similar in a photo.

![Confusion matrix, 12 classes](../runs/mobilenet_v3_large_20261130_185054/eval_val/confusion_classes.png)

The most frequent confusions:

| True → predicted | Count | Same bin? |
|---|---:|---|
| white-glass → plastic | 12 | yes (blanco) |
| clothes → shoes | 12 | yes (blanco) |
| shoes → biological | 4 | **no** (blanco → verde) |
| brown-glass → metal | 2 | yes |
| paper → clothes, paper → plastic, plastic → trash, plastic → white-glass | 2 each | mostly yes |

### Class errors vs. bin errors

This is the key result for the use case:

- **79** of 2,324 images get the wrong class (3.4%).
- Only **22** of them go to the wrong bin (0.9%). The other 57 errors stay inside the same bin. For
  example, a clear glass bottle predicted as plastic still goes to the white bin, so for the user it is
  not an error.
- So the two biggest confusions (white-glass ↔ plastic and clothes ↔ shoes) have **no effect** on
  the bin decision.

![Confusion matrix, 4 bins](../runs/mobilenet_v3_large_20261130_185054/eval_val/confusion_bins.png)

Where the 22 bin errors go:

| True bin → predicted bin | Count | How bad? |
|---|---:|---|
| blanco → verde | 8 | Recyclable material is lost in organic waste |
| blanco → negro | 5 | Recyclable material is lost |
| **peligro → blanco** | **3** | **Worst case: a battery in the recycling bin** |
| blanco → peligro | 2 | Harmless, just a false alarm |
| verde → blanco | 2 | Contaminates the recyclables |
| negro → blanco | 2 | Contaminates the recyclables |

All 22 cases with image paths and confidence: `runs/.../eval_val/bin_errors.csv`

### Observations from the errors

- **3 of 142 batteries (2.1%) are sent to the white bin**, predicted as shoes, metal or plastic. The
  model is quite confident in these (0.84–0.87). This is the most dangerous kind of error.
- **The model sometimes recognises what is in a picture rather than the material.**
  `paper842.jpg` is a restaurant flyer showing burgers. The model says *biological* with 99%
  confidence. It sees food, not paper. This is a good example to show in the report together with Grad-CAM.
- **Some errors are very confident.** For example, `shoes1458.jpg` is a clearly visible pair of
  old canvas shoes, predicted as biological with 99.8% confidence. So a confidence threshold
  ("no estoy seguro") would not catch all errors. Still, 10 of the 22 bin errors have a
  confidence below 0.75, so a threshold would catch almost half of them. The right
  threshold has to be chosen on val (Person B).

### Limitations

- These are numbers on the Kaggle data, where photos come from the internet with very different
  backgrounds. With our own camera, the accuracy will probably be lower. The test with real
  objects from campus is what really shows how well the system works.
- Clothes and shoes are mapped to *blanco* (to confirm with the team). That decision doesn't change the
  12-class metrics, but it does change the bin accuracy.

## Next steps

- [x] Train EfficientNet-B0, ResNet-18 and ResNet-50 with the same protocol and fill in the table
- [x] Measure CPU latency for all 4 models
- [ ] Confirm the final model with the team
- [x] Train MobileNetV3 and ResNet-50 with 2 more seeds, to check whether the accuracy gap is real
- [ ] Grad-CAM for `paper842.jpg`, `shoes1458.jpg` and the 3 battery errors
- [ ] Choose the confidence threshold on val
