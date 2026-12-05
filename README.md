# visual_vit_sat — Unified Discrete Visual-Word ViT (EuroSAT → UC Merced / RESISC45 / AID)

Built on **lucidrains/vit-pytorch** (baseline `ViT` + `vit_pytorch.vit.Transformer`). Put the contents of this folder at the root of
your GitHub repo (`visual_vit/` next to `run_kaggle.ipynb`).

## Contribution → code → experiment
| # | claim | implementation | experiment |
|---|---|---|---|
| 1 | **Unified discrete ViT framework**: any tokenizer behind one interface, backbone untouched | `tokenizers.py` (`ids, w = tok(x)`), `models.py` (`VisualViT`, shared `Encoder`) | S1, S10 |
| 2 | **Metaheuristic-optimised codebooks** | `codebooks.py`: PSO, GWO, ACO_R (+ K-means refinement), `quality()` (SSE, Davies-Bouldin, perplexity) | S10, S11, `codebook_table`, `compare(bio, kmeans)` |
| 3a | **Data-efficient supervised** learning | S8 low-data curves, centroid-initialised embeddings (L2-normalised, isometric projection) | S8, S5 |
| 3b | **Self-supervised Masked Visual Word Modelling** (cross-entropy on word ids) vs masked-pixel regression | `pretrain.py`, `VWNet.mlm`, `PixelViT.mae`; `Runner.run(init_from=…, probe=…)` | `ssl_plan()` |
| 4 | **Interpretability** (which words, not just where) + **cross-modal** shared vocabulary | `interpret.py` (rollout, occlusion per word, class-word statistics), `SharedVocabViT` | notebook last cells, S13 |

Tokenizer families: classical (`pixel hog stats color hybrid sift sift_color` × `kmeans kmeanspp`), bio-inspired (same descriptors × `pso gwo aco`),
neural (`vqvae` EMA-VQ + straight-through estimator + dead-code restart; `dvae` Gumbel-softmax), **end-to-end** (`vqvit`, vocabulary learned with
the classifier), continuous residual branch (`fuse="add"` / `vqvit residual`), 2-D sin-cos positions (`pos="sincos2d"`).

## Honest notes (read before writing the paper)
* **Not yet run on real data by the author of this code.** Only dataset discovery, preprocessing, dedup and the SIFT/HOG index logic were
  verified here (no GPU/PyTorch in the build environment). Run `tests/test_smoke_torch.py` first.
* Metaheuristics search around a shared K-means++ solution (centroid indices of independent solutions are not comparable). Whether they
  beat K-means is an empirical question — compare `tok_sse`, `tok_db`, `tok_fit_time` **and** downstream F1 over ≥5 seeds before claiming it.
* "Relative positional bias" is not implemented (requires modifying vit_pytorch attention); learned and 2-D sin-cos positions are.
* Local transformer (`transformer="own"`) is needed for attention rollout; occlusion importance works with any model.
* MVWM pre-trains on the unlabeled source train split; `data="src+ext"` adds unlabeled external images (domain adaptation, not a clean external test).
* EuroSAT neighbouring patches can leak between train/test; class-aware dedup only removes near-identical ones.
