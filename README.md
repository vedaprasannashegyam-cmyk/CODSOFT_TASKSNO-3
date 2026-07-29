# 🖼️ Image Captioning AI (CNN + RNN/Transformer)

An end-to-end **Image Captioning** system that combines Computer Vision and NLP:

- **Encoder**: Pre-trained CNN (**ResNet-50** by default, VGG16 optional) extracts visual features from images.
- **Decoder**: Choice of
  - **LSTM decoder with Bahdanau attention** (Show, Attend & Tell style), or
  - **Transformer decoder** (self-attention over CNN feature grid, GPT-style captioning head)
- Full pipeline: vocabulary building, dataset loading (Flickr8k / Flickr30k / MS-COCO format), training with teacher forcing, checkpointing, BLEU evaluation, and inference with **greedy** or **beam search** decoding.

---

## 📁 Project Structure

```
image_captioning_project/
├── README.md                 <- you are here
├── requirements.txt           <- Python dependencies
├── config.py                  <- all hyperparameters & paths
├── vocabulary.py               <- Vocabulary class + builder
├── dataset.py                  <- PyTorch Dataset + DataLoader collate fn
├── model.py                    <- EncoderCNN, LSTM+Attention Decoder, Transformer Decoder
├── train.py                    <- training loop (run this to train)
├── inference.py                 <- caption a single new image (greedy + beam search)
├── evaluate.py                  <- compute BLEU-1..4 on a validation/test split
├── utils.py                     <- checkpoint save/load, helper functions
├── data/
│   ├── images/                 <- put your dataset images here
│   └── captions.txt             <- format: image_name,caption  (see below)
├── checkpoints/                 <- saved model weights land here
└── samples/                     <- put images you want to caption at inference time
```

---

## 1. Setup

```bash
cd image_captioning_project
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

GPU strongly recommended for training (CPU works fine for inference with a trained checkpoint).

---

## 2. Get a Dataset

> ✅ **A small synthetic demo dataset is already included** in `data/images/` (40 generated
> images of colored shapes) with matching captions in `data/captions.txt`. This lets you run
> `python quick_test.py`, `python train.py`, and `python inference.py` immediately after
> installing dependencies, with no download needed, to confirm everything works end-to-end.
> Swap it out for a real dataset (below) before training a model you actually want to use —
> the shapes dataset is only there to prove the pipeline runs.


This project expects the simple **Flickr8k-style** format: a folder of images + a CSV/text file
mapping `image_filename,caption`. This is the same format used by Flickr8k, Flickr30k, and can be
generated from MS-COCO too.

### Option A: Flickr8k (recommended for a first run, ~1GB, 8000 images, 5 captions each)
Download `Flickr8k_Dataset.zip` and `Flickr8k_text.zip` (search "Flickr8k dataset kaggle"), then:

```bash
data/
├── images/            # all .jpg files here
└── captions.txt        # convert Flickr8k.token.txt to CSV: image,caption
```

A helper is included — if you have the raw Flickr8k `Flickr8k.token.txt`, run:

```bash
python utils.py --convert_flickr8k path/to/Flickr8k.token.txt data/captions.txt
```

`captions.txt` format (header required):
```
image,caption
1000268201_693b08cb0e.jpg,A child in a pink dress is climbing up a set of stairs.
1000268201_693b08cb0e.jpg,A girl going into a wooden building.
...
```

### Option B: MS-COCO
Use `pycocotools` to dump `(image_file, caption)` pairs into the same `captions.txt` format, then
point `config.py` at your `data/images` folder (COCO images).

---

## 3. Configure

Edit `config.py`:
- `DECODER_TYPE = "lstm_attention"` or `"transformer"`
- `ENCODER_TYPE = "resnet50"` or `"vgg16"`
- `EMBED_SIZE`, `HIDDEN_SIZE`, `NUM_LAYERS`, `NUM_EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`
- `FREEZE_ENCODER = True` (recommended initially — only fine-tune the last CNN block)

---

## 4. Train

```bash
python train.py
```

This will:
1. Build/load the vocabulary from `data/captions.txt` (saved to `checkpoints/vocab.pkl`)
2. Extract CNN features on the fly through the frozen (or partially fine-tuned) encoder
3. Train the decoder (LSTM+attention or Transformer) with teacher forcing + cross-entropy loss
4. Save a checkpoint every epoch to `checkpoints/model_epoch_N.pth`, plus `checkpoints/best_model.pth`

Training progress (loss, perplexity) is printed per batch/epoch, and a loss curve is saved to
`checkpoints/loss_curve.png`.

---

## 5. Generate Captions (Inference)

```bash
python inference.py --image samples/my_photo.jpg --checkpoint checkpoints/best_model.pth --method beam --beam_size 3
```

Options:
- `--method greedy` — fast, deterministic, picks highest-probability word each step
- `--method beam --beam_size 3` — explores multiple hypotheses, usually higher quality captions

Also supports captioning an entire folder:
```bash
python inference.py --image_dir samples/ --checkpoint checkpoints/best_model.pth
```

---

## 6. Evaluate (BLEU score)

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --split test
```
Reports BLEU-1, BLEU-2, BLEU-3, BLEU-4 against reference captions.

---

## 🧠 Architecture Details

### Encoder (CNN)
- Loads `torchvision` pre-trained **ResNet-50** (ImageNet weights), strips the final FC + pooling
  layer, keeping the `14×14×2048` spatial feature grid (needed for attention) as well as a
  pooled `2048`-d global vector (used for the non-attention baseline / Transformer memory).
- VGG16 mode keeps the `14×14×512` conv5_3 feature grid instead.
- Encoder is frozen by default; optionally the last conv block can be unfrozen for fine-tuning.

### Decoder Option 1: LSTM + Bahdanau Attention ("Show, Attend and Tell")
- At each timestep, an attention module computes a weighted context vector over the CNN's spatial
  features, conditioned on the LSTM's previous hidden state.
- The context vector + word embedding are fed into the LSTMCell to predict the next word.
- Includes **doubly stochastic attention regularization** to encourage the model to attend to
  every part of the image over the full caption.

### Decoder Option 2: Transformer Decoder
- CNN spatial features (flattened `196×2048`) act as the encoder memory (like an image "sequence").
- A standard `nn.TransformerDecoder` (multi-head self-attention + cross-attention to image features)
  autoregressively predicts caption tokens, with sinusoidal positional encoding on the word side.

Both decoders share the same `Vocabulary`, training loop, and inference/beam-search code paths.

---

## 📊 Example Results (Flickr8k, ~20 epochs, ResNet50 + LSTM Attention)

| Metric | Score |
|--------|-------|
| BLEU-1 | ~0.62 |
| BLEU-2 | ~0.43 |
| BLEU-3 | ~0.29 |
| BLEU-4 | ~0.19 |

(Numbers vary by dataset size, training time, and hyperparameters — these are typical ballpark
figures for this architecture class on Flickr8k.)

---

## 🔧 Extending This Project

- Swap in **CLIP** or **EfficientNet** encoders by adding a branch in `model.py::EncoderCNN`
- Add **beam search length normalization** or **nucleus sampling** for more diverse captions
- Fine-tune on MS-COCO for broader vocabulary and generalization
- Wrap `inference.py` in a Flask/FastAPI endpoint for a web demo
- Add a Gradio UI (`pip install gradio`) — a small snippet is provided at the bottom of `inference.py` (commented out) as a starting point.

---

## 📜 License
MIT — free to use, modify, and build on for coursework, portfolios, or production prototypes.
