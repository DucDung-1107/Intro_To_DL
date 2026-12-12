# OSCAR inference API

The API serves the validation-selected gated model for seed 42. It expects one processed CSV/TSV row per modality with the training feature names. The service blends with RSF when the forest is available.

From the repository root, install the inference extra and point the app to trusted artifacts from the official notebook:

```sh
python -m pip install -e '.[inference]'
export OSCAR_ARTIFACTS=/absolute/path/to/mosaic_encoder_ablation
export OSCAR_DATA=/absolute/path/to/multisurv_paper_compatible/full_dataset
python -m uvicorn app:app --app-dir services/inference --port 8123
```

`OSCAR_ARTIFACTS` needs `resource_cache/` and `full/gated_fusion/gated/seed_42/best.pt`. Include `full/gated_rsf_stack/seed_42/rsf.joblib` and `full/rsf_blend_selected_weight_by_seed.csv` to serve the blend. Match the scikit-survival version used to export the forest and load joblib files only from trusted sources. The processed data directory supplies Parquet feature schemas.

For an existing Kaggle run, retrieve the three resources (`mrna_edge_index.pt`, `gene_to_pathway.pt`, and `cnv_gene_metadata.csv`) from `/kaggle/working/mosaic_encoder_ablation/resource_cache/`. The historical `full.zip` contains the contents of `full/`, so extract it into the `full/` subdirectory of `OSCAR_ARTIFACTS`. The generated notebook adds `inference_seed_42.zip` when the validated fusion is `gated`. Extract that bundle directly into `OSCAR_ARTIFACTS`.

Build the image from the repository root and mount both folders:

```sh
docker build -f services/inference/Dockerfile -t oscar-inference .
docker run --rm -p 8123:8000 \
  -v "$OSCAR_ARTIFACTS:/models:ro" -v "$OSCAR_DATA:/data:ro" \
  -e OSCAR_ARTIFACTS=/models -e OSCAR_DATA=/data oscar-inference
```

- `GET /health` reports loaded modality dimensions.
- `GET /schema/{modality}` reports the expected feature order for clinical, mrna, mirna, or cnv.
- `POST /predict` accepts multipart files named `clinical`, `mrna`, `mirna`, and `cnv`. It returns annual survival probabilities and the gated model's modality weights.
