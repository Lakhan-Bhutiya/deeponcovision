# DeepOncoVision

> One model looks at the tissue. One model reads the chart. A third model listens to both and makes the call.
> It's basically a tumour board, except two of the members are matrices.

DeepOncoVision is a multimodal binary classifier for cancer detection. A ResNet18 looks at histopathology patches, a BERT reads clinical notes, and a small MLP fuses what they each saw into one prediction: **Normal** or **Cancer**.

It was built in Jupyter notebooks on a Lightning AI studio with a single T4. That GPU has seen things. It has also spent most of its life waiting for the CPU, but we'll get to that.

If you're here for a production-ready diagnostic tool: wrong repo, sorry. If you're here for a multimodal fusion pipeline, a couple of honest mistakes, and one very expensive slash: pull up a chair.

![Single prediction dashboard](prediction_result.png)

*One validation sample going through all three models. CNN says normal, BERT says normal, fusion says very normal. Everyone agrees, which is nice for once.*

---

## The 30-second version

```mermaid
flowchart LR
    A["Tissue patch<br/>96x96 .tif"] --> B["ResNet18<br/>(frozen backbone)"]
    C["Discharge summary<br/>(MIMIC-III)"] --> D["BERT<br/>[CLS] token"]
    B -- "512-d" --> E["concat<br/>1280-d"]
    D -- "768-d" --> E
    E --> F["Fusion MLP<br/>1280 → 512 → 128 → 2"]
    F --> G{"Normal / Cancer"}
```

| | Image branch | Text branch | Fusion |
|---|---|---|---|
| Input | 96x96 RGB patch | Clinical note | Both feature vectors |
| Model | ResNet18, ImageNet weights | `bert-base-uncased` | 3-layer MLP |
| Hands over | 512-d avgpool features | 768-d `[CLS]` embedding | 2 logits |
| Reported val acc | 86% | 93% | 90% |

![Model comparison](assets/model_comparison.svg)

Yes, fusion scores lower than BERT on its own. Yes, that's weird. No, it's not the main problem. The main problem is in [The fine print](#the-fine-print), and you should read it before putting any of these numbers on a slide.

---

## What's in the box

```
.
├── Books/
│   ├── CNN_MODEL.ipynb          # 1. split the data, train the image model
│   ├── TRY_BERT_CUSTOM.ipynb    # 2. the synthetic-notes saga (kept for history)
│   ├── FINAL_BERT.ipynb         # 3. BERT on real MIMIC-III notes
│   ├── TRY_BERT_CUSTOM2.ipynb   # 4. late-fusion attempt (also history)
│   └── FUSION_MODEL.ipynb       # 5. the actual fusion model
├── Models/                      # ~1.7 GB of weights, see "Loading the checkpoints"
├── OUTPUT_FINAL_BOOK1.ipynb     # 6. play with it: pick an image, write a note, get a verdict
├── assets/model_comparison.svg
├── prediction_result.png
└── grid_results.png
```

The data isn't in the repo. It's big, and some of it is legally not allowed to wander around. The folder is called `Books/` because "notebooks" was one syllable too many at 2 a.m.

---

## The data

**Images: Kaggle Histopathologic Cancer Detection.** 220,025 labelled 96x96 tissue patches, derived from PCam. A patch is labelled `1` if its centre 32x32 region has tumour tissue in it. Clean, binary, plentiful. Every ML engineer's dream dataset. To a human they all look like a purple smoothie. To a ResNet, apparently, they don't.

**Notes: MIMIC-III v1.4.** Real, de-identified ICU records from Beth Israel Deaconess. We use `NOTEEVENTS.csv` (3.8 GB of notes, filtered down to discharge summaries) and `DIAGNOSES_ICD.csv` (651,047 rows). You need credentialed PhysioNet access, and you agree to a data use agreement. So don't commit notes, don't paste them into issues, and don't feed them to random web services. Fun fact: the dates in MIMIC are shifted for privacy, so you'll see patients discharged in the year 2151. They're not time travellers. Probably.

**How a note gets its label:** an admission (`HADM_ID`) is `1` if any of its ICD-9 codes falls in 140–239, skipping V/E codes. Small confession: 140–239 is the whole neoplasm chapter, so it includes benign tumours (210–229) and "we're not sure yet" (235–239). Strictly speaking this is a neoplasm detector wearing a cancer detector's name tag.

**Splits:** `CNN_MODEL.ipynb` does a stratified 80/20 split with `random_state=42`, giving `train_split.csv` (176,020 rows) and `val_split.csv` (44,005 rows). Every later notebook reuses the same two files, so the image split stays the same everywhere.

<details>
<summary>Extra derived files in <code>cancer_data/</code></summary>

| File | Rows | Columns | What it's for |
|---|---|---|---|
| `paired_notes.csv` | 220,025 | `id, label, clinical_note` | One note per image id, ~500 chars max |
| `bert_notes.csv` | 2,000 | `subject_id, label, clinical_note` | Note pool for `TRY_BERT_CUSTOM2` |
| `sample_submission.csv` | 57,458 | `id, label` | Kaggle test-set template |

</details>

---

## How it was built (a story in six notebooks)

Run them in this order. Each notebook saves its checkpoint to the current directory, so move the `.pth` files into `Models/` before you get to inference.

### 1. `CNN_MODEL.ipynb`: teaching ResNet to squint at tissue

We take an ImageNet ResNet18, freeze the whole backbone, and train only a fresh head: `Linear(512,256) → ReLU → Dropout(0.4) → Linear(256,2)`. A network that learned to tell golden retrievers from labradors turns out to be decent at histology, which says something about either transfer learning or labradors.

Augmentation is random flips, ±15° rotation, a bit of brightness jitter, and ImageNet normalisation. Training is 5 epochs of Adam at lr 1e-3, `StepLR(3, 0.5)`, mixed precision, batch 256, 4 workers with pinned memory. Output: `best_model.pth`.

Heads up: the cells aren't in execution order. Cell 3 uses `CancerDataset` and the transforms before cells 5 and 7 define them. Run 5 and 7 first, or enjoy your `NameError`. Jupyter lets you run cells in any order, and we took that personally.

Why freeze the backbone? Because a T4 and patience are both finite resources, and we were running low on one of them.

### 2. `TRY_BERT_CUSTOM.ipynb`: the time BERT cheated

The plan was the open MIMIC-III demo. We downloaded it (6 minutes 41 seconds, we timed it), opened `NOTEEVENTS.csv`, and found exactly zero rows. Zero. The demo has no notes. It's a cookbook with the recipes torn out.

So we wrote a template generator for synthetic notes: age, smoking history, symptoms, family history, labs, biopsy line. Cancer notes and normal notes drew from different pools. BERT trained on these and hit **100% validation accuracy**.

Champagne was not opened. Cancer ages were 45–84 and normal ages were 20–64, every field had its own giveaway phrases, and BERT had simply learned to read the template. If the note said "routine pre-employment screening", it was normal. If it said "40-pack-year history", it was cancer. Very smart, very useless. 110 million parameters, and it was basically doing `if "smoker" in note`.

Lesson learned: when your model gets 100%, the bug is not in the model. This notebook stays in the repo as a cautionary tale.

### 3. `FINAL_BERT.ipynb`: BERT reads real notes

Back to the full MIMIC-III. We keep discharge summaries only, join them to the admission labels, and deduplicate per admission. The model is `emilyalsentzer/Bio_ClinicalBERT` (pretrained on MIMIC, so it already knows that "SOB" isn't an insult), with a `[CLS] → Dropout → 768→256 → ReLU → Dropout → 256→2` head and a full fine-tune.

512 tokens, batch 8 (the T4 has opinions), AdamW at 2e-5, 3 epochs, mixed precision. Output: `clinical_bert_cancer.pth`.

The original notebook has `print('hello')` before and after the imports. We don't know why. We left it in. It feels load-bearing.

### 4. `TRY_BERT_CUSTOM2.ipynb`: the 234-parameter disappointment

First attempt at fusion: take each model's softmax output (4 numbers total) and train a tiny MLP (`4 → 16 → 8 → 2`) to decide whom to trust.

It decided to trust nobody and predicted NORMAL for everything. Technically about 60% accurate. Practically, a very optimistic doctor.

The fix was to replace the learning with `0.8 * cnn + 0.2 * bert`. Sometimes the best neural network is a multiplication. The docstring says 85/15 and the code says 80/20, which is the most honest representation of how this decision was made. The combiner's weights are still in `best_combined_model.pth`, all 4 KB of them, as a souvenir.

### 5. `FUSION_MODEL.ipynb`: fusion, the real one

Now we fuse features instead of probabilities. The CNN returns its 512-d avgpool output, BERT returns its 768-d `[CLS]` embedding, and both stay frozen. Concatenate to 1280-d, then `1280 → 512 → 128 → 2` with dropout 0.3 and 0.2.

The trick that made this bearable: **run both heavy models over the whole dataset once and cache the features in RAM.** After that, fusion training is an MLP chewing on a `TensorDataset`, with no disk reads, no tokenizer and no BERT forward passes. GPU utilisation went from 9% (the GPU was mostly waiting on the CPU, like a chef waiting for someone to finish chopping onions) to actually earning its keep.

10 epochs of Adam at 1e-3 with `ReduceLROnPlateau`, batch 256. Notes are cut to 512 characters and tokenised to 256. Output: `best_fusion_model.pth`.

### 6. `OUTPUT_FINAL_BOOK1.ipynb`: the fun one

Load everything, pick any validation image, optionally write your own clinical note, and see what each model thinks:

```python
IMAGE_INDEX   = 424                       # anything from 0 to 44004
CLINICAL_NOTE = "67-year-old male, 40 pack-year smoker, 2.3cm spiculated nodule..."

result = predict(IMAGE_INDEX, CLINICAL_NOTE)
result["index"] = IMAGE_INDEX
show_result(result)                       # image + three confidence bars + the note
```

That's the dashboard at the top of this page. Write a note that contradicts the image and watch the models argue. It's like a family WhatsApp group, but with softmax. Then there's the grid view:

![3x3 grid of validation predictions](grid_results.png)

*Nine random validation patches. Green means fusion got it right. Everything is green. Suspiciously green. Bottom-right patch is mostly blue background with no tissue, and the model said "normal, 100% confident". Fair enough, honestly. Keep reading.*

---

## The fine print

This is the section that matters. Every project has one. Most hide it. In rough order of "how much should this bother you":

**1. Images and notes come from different people.** The Kaggle patches and the MIMIC admissions have nothing in common, so we pair them by label: a cancer image gets a random cancer note, a normal image gets a random normal note. That means the text branch is handed the answer. The fusion score mostly measures how well an MLP can read the label off a note embedding. It does not show image and text working together. For real multimodal results you need real (patient, image, note) triplets.

**2. The demo does it too.** In `OUTPUT_FINAL_BOOK1.ipynb`, if you don't pass a note, `predict()` picks a default note *based on the image's true label*. That's why the grid above is all green. It's not skill. It's an open-book exam.

**3. Fusion uses the wrong BERT.** `FUSION_MODEL` and `OUTPUT_FINAL_BOOK1` load `best_bert_model.pth`, which is `bert-base-uncased` with a stored `val_acc` of 1.0. The honest model trained on real notes, `clinical_bert_cancer.pth` from notebook 3, isn't used by anything downstream. No notebook in this repo produces `best_bert_model.pth`, and a perfect 100% has the fingerprints of the synthetic-notes run all over it. To fix it: switch the class to `Bio_ClinicalBERT`, load `clinical_bert_cancer.pth`, and re-extract the fusion features.

**4. The headline numbers aren't reproducible from the notebooks.** Training logs weren't saved, and the comparison plot hard-codes `accs = [86.0, 93.0, best_acc]`. Two of the three bars in that chart are, technically, vibes. Re-run before you cite.

**5. Accuracy is the only metric.** About 40% of the images are positive, and in cancer screening a missed tumour costs a lot more than a false alarm. Add AUROC, sensitivity and specificity before drawing conclusions.

**6. Token lengths don't match.** BERT trained on 512 tokens, fusion and inference use 256, and the combiner used 128. On top of that, notes are cut to 512 *characters* before tokenising. Discharge summaries can run past 50,000 characters, so the model reads the first paragraph and skips the rest. Like everyone does with terms and conditions.

**7. These are histology patches, not scans.** The original plan was LIDC-IDRI CT scans. That meant 125–150 GB of 3D DICOM for 1,018 cases, which didn't fit on the box and needed a whole preprocessing pipeline before epoch one. 220k clean 2D patches won. It wasn't a hard decision.

---

## Bug hall of fame

Every bug here was real. Every fix was earned.

| Symptom | What was actually going on | Fix | Time lost |
|---|---|---|---|
| `FileNotFoundError: cancer-detection/train7882da...tif` | `IMG_DIR + id` with no `/` in between | Added one `/` | 3 days |
| BERT hits 100% validation accuracy | Synthetic notes had a different template per class, so BERT learned the template | Switched to real MIMIC-III notes | 1 day of pride, then 1 day of fixing |
| Combiner predicts NORMAL for everything | 234 parameters found the laziest local minimum available | Replaced it with a weighted average | Afternoon |
| GPU at 9% utilisation | Data loading on the CPU was the bottleneck | batch 256, `num_workers=4`, `pin_memory=True`, then feature caching | Several coffees |
| MIMIC demo notes table is empty | It just is. 0 rows. | Cried, then used the full MIMIC-III | 6 min 41 s download + denial |
| `UNEXPECTED` keys wall when loading BERT | The MLM pretraining head that nobody asked for | Ignore it, like a smoke alarm with a low battery | 10 minutes of panic |

---

## FAQ nobody asked

**Does it detect cancer?**
It detects whether a 96x96 patch looks like the tumour patches it was trained on. That's not the same thing, and the difference is roughly what medical school is for.

**Why is fusion worse than BERT alone?**
Because BERT alone is reading notes that were picked by label. Fusion has to also listen to the CNN, which occasionally disagrees and is occasionally wrong. Giving a cheater a teammate makes their score go down.

**Can I use my own clinical note?**
Yes, set `CLINICAL_NOTE` in the inference notebook. Write "45 pack-year smoker, spiculated nodule" and watch BERT panic. Write "routine checkup, non-smoker" and watch it relax. It's very suggestible.

**Is "Bio_ClinicalBERT" a real model or did you make it up?**
Real. `emilyalsentzer/Bio_ClinicalBERT` on Hugging Face. We are not that creative with names. See: `TRY_BERT_CUSTOM2.ipynb`.

**Why is the BERT checkpoint 1.3 GB?**
It packed the optimizer state for the trip. Adam keeps two extra tensors per weight, so your model brought three suitcases.

---

## Running it yourself

```bash
pip install torch torchvision transformers scikit-learn pandas matplotlib pillow tqdm kaggle
```

The notebooks expect this layout, relative to wherever you run them:

```
cancer_data/train/<id>.tif
cancer_data/train_labels.csv
train_split.csv, val_split.csv
NOTEEVENTS.csv, DIAGNOSES_ICD.csv
Models/*.pth                      # only the inference notebook looks here
```

Three things will bite you:

- **Old paths.** Some cells still point at `/home/zeus/content/...` from a previous machine. `grep -rn zeus Books/` and fix them.
- **Slashes.** This project once lost three days to a missing `/` between `IMG_DIR` and the file id. Check your trailing slashes. Then check them again. Then use `os.path.join` like a civilised person.
- **Kaggle credentials.** Bring your own (`~/.kaggle/kaggle.json` or the `KAGGLE_*` env vars). Any key you find in the notebooks is a placeholder or dead. Don't commit yours.

**Time budget on a T4:** the CNN takes a few hours. BERT at 512 tokens and batch 8 is the long one, so plan a meal around it. Maybe two meals. Fusion training is quick once features are cached. The caching pass is not, so start it and go for a walk. Do not watch the progress bar. A watched tqdm never finishes.

<details>
<summary>Loading the checkpoints (the formats are... varied)</summary>

| File | Size | Format | Load with |
|---|---|---|---|
| `best_model.pth` | 44 MB | ResNet `state_dict` | `cnn.model.load_state_dict(torch.load(p))` (the inner resnet, not the wrapper) |
| `best_bert_model.pth` | 1.3 GB | `{model_state, optimizer, epoch, val_acc}` | `bert.load_state_dict(torch.load(p)["model_state"])` on `bert-base-uncased` |
| `clinical_bert_cancer.pth` | 415 MB | `state_dict` | `bert.load_state_dict(torch.load(p))` on `Bio_ClinicalBERT` |
| `best_fusion_model.pth` | 2.8 MB | `state_dict` | `fusion.load_state_dict(torch.load(p))` |
| `best_combined_model.pth` | 4 KB | `{epoch, combiner, val_acc}` | `combiner.load_state_dict(torch.load(p)["combiner"])` |

`best_bert_model.pth` is 1.3 GB because it carries the full Adam state. If you only need inference, re-save `ckpt["model_state"]` on its own and it drops to about 420 MB.

</details>

<details>
<summary>Library version gotchas</summary>

- `resnet18(pretrained=True)` is deprecated since torchvision 0.13. Use `weights=ResNet18_Weights.IMAGENET1K_V1`.
- `torch.cuda.amp.autocast` / `GradScaler` are deprecated in favour of `torch.amp`. Both still work, and both will complain about it every epoch.
- Loading `bert-base-uncased` prints a wall of `UNEXPECTED` keys (the `cls.predictions.*` pretraining head). That's fine. Nobody asked for it.

</details>

---

## If we had another month

- **Real paired data.** MIMIC-CXR has chest X-rays plus radiology reports from the same patient, which is exactly what fusion wants.
- **Use the honest BERT.** Plug `clinical_bert_cancer.pth` into fusion and see what the real number is.
- **Unfreeze more of the CNN.** Fine-tune `layer4` instead of only the head.
- **Explainability.** Grad-CAM for the images, attention or integrated gradients for the notes. Both are in the design doc, neither is in the code yet.
- **Leave the notebooks.** A small package, one config file for paths, and nobody ever spends three days on a slash again.
- **Save the training logs.** So the next README can show real curves instead of hard-coded numbers and good intentions.

---

## Acknowledgements

- Kaggle and the PCam authors, for 220k patches that are clean, labelled and the same size. A rare gift.
- PhysioNet and the MIMIC-III team, for real clinical data and a data use agreement that kept us honest.
- Emily Alsentzer and co-authors, for Bio_ClinicalBERT.
- The T4, which never complained. Out loud.
- The `/` character. We respect you now.

---

## Disclaimer

Research and education only. Not a medical device, not clinically validated, and please don't use it on anyone you like. If a model ever tells you something about your own health, ask a doctor. Doctors went to school for that. This model went to Kaggle.

We did not cure cancer. We did, however, get very good at reading PyTorch stack traces.
