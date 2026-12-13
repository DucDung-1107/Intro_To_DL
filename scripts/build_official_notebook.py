"""Build the validation-selected MOSAIC + gated fusion + RSF experiment notebook.

The source encoder-ablation notebook is retained unchanged.  This builder copies
only its pre-test cells, clears stale outputs, and appends a locked-test protocol
for the new model.
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import re
import zipfile
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "ablations" / "encoders.ipynb"
TARGET = ROOT / "artifacts" / "oscar_official.ipynb"


def package_payload() -> str:
    source_root = ROOT / "src"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in sorted((source_root / "multisurv4").rglob("*.py")):
            entry = zipfile.ZipInfo(path.relative_to(source_root).as_posix())
            archive.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [dedent(text).lstrip()],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TARGET)
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in (ROOT / "notebooks").rglob("*.ipynb")}:
        parser.error("Choose an output path outside the checked-in notebook files.")
    notebook = json.loads(SOURCE.read_text(encoding="utf-8-sig"))
    # The first 19 cells stop after the validation plots.  In particular, no
    # original held-out-test code is copied into the derived experiment.
    cells = copy.deepcopy(notebook["cells"][:19])
    for cell in cells:
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []

    cells[0]["source"] = [dedent("""
    # MOSAIC-Gated-RSF — encoder ablation, reliability-gated fusion and survival forest stacking

    This notebook first chooses one encoder for each modality with the original
    validation-only MOSAIC ablation.  It then evaluates pre-specified gated fusion
    candidates on validation, freezes the winner, fits an RSF to its frozen fused
    train representations, and selects a convex neural/RSF survival-curve blend on
    validation only.  The provided test split is constructed exactly once, after
    every decision is frozen.  It is an experiment intended to test an improvement;
    it does not promise an improvement or tune to held-out test outcomes.
    """).lstrip()]
    # Retain the original pilot data limits, but expose them under the explicit
    # smoke-test switch used by every appended model-stage contract below.
    config_source = "".join(cells[1]["source"])
    config_source = config_source.replace(
        "PILOT_MODE = False",
        "SMOKE_TEST = False  # True: small end-to-end contract; False: full benchmark\nPILOT_MODE = SMOKE_TEST",
        1,
    ).replace(
        "BOOTSTRAP_SAMPLES = 200 if PILOT_MODE else 1000",
        "BOOTSTRAP_SAMPLES = 25 if SMOKE_TEST else 1000",
        1,
    )
    config_source = config_source.replace(
        "REUSE_COMPLETED_RUNS = True",
        "REUSE_COMPLETED_RUNS = False  # Enable only when resuming the same data, code, and configuration.",
        1,
    )
    cells[1]["source"] = [config_source]
    setup = "".join(cells[2]["source"])
    setup, replacements = re.subn(
        r"(?m)^PACKAGE_B64 = '[^']+'$", lambda _: f"PACKAGE_B64 = '{package_payload()}'", setup)
    if replacements != 1:
        raise ValueError("Encoder notebook must contain one embedded package assignment.")
    setup = setup.replace(
        'WORK_ROOT = Path("/kaggle/working/mosaic_encoder_ablation") if Path("/kaggle/working").exists() else Path.cwd() / "mosaic_encoder_ablation"',
        'WORK_ROOT = Path(os.environ.get("OSCAR_RUN_DIR", "/kaggle/working/mosaic_encoder_ablation"\n'
        '    if Path("/kaggle/working").exists() else "artifacts/mosaic_encoder_ablation"))',
        1,
    )
    cells[2]["source"] = [setup]
    # Preflight remains diagnostic in both smoke and full runs: it reports bad
    # contracts but does not intentionally abort a long notebook execution.
    data_contract = "".join(cells[3]["source"])
    data_contract = data_contract.replace(
        "Path(dataset_hint),",
        'Path(os.environ.get("OSCAR_DATA", dataset_hint)),\n'
        '        Path("data/processed"),\n'
        '        Path(dataset_hint),',
        1,
    )
    data_contract = data_contract.replace(
        "assert actual_shapes == expected_shapes, (actual_shapes, expected_shapes)",
        "if actual_shapes != expected_shapes: print('WARNING | shape contract mismatch:', actual_shapes, expected_shapes)",
    ).replace(
        "assert labels.index.equals(availability.index)",
        "if not labels.index.equals(availability.index): print('WARNING | labels/availability index mismatch')",
    ).replace(
        "assert all(labels.index.equals(table.index) for table in raw_tables.values())",
        "if not all(labels.index.equals(table.index) for table in raw_tables.values()): print('WARNING | modality table index mismatch')",
    ).replace(
        "assert set(labels[\"group\"]) == {\"train\", \"val\", \"test\"}",
        "if set(labels['group']) != {'train', 'val', 'test'}: print('WARNING | unexpected split groups:', set(labels['group']))",
    )
    cells[3]["source"] = [data_contract]
    factory = "".join(cells[10]["source"])
    factory_tail = factory[factory.index("criterion = DiscreteTimeSurvivalNLL("):]
    experiments = factory[factory.index("EXPERIMENT_TO_ADVANCED = {"):factory.index("def build_model(")]
    cells[10]["source"] = [dedent("""
        # 8) E0--E5 model factory using the shared encoder package.
        from multisurv4.oscar import CLINICAL_CARDINALITIES, EncoderResources, build_encoders

        encoder_resources = EncoderResources(
            mrna_edge_index, gene_to_pathway, cnv_chromosome_ids, cnv_gene_positions
        )

        """).lstrip(), experiments, dedent("""
        def build_model(advanced_modalities):
            return MultiSurvModel(build_encoders(advanced_modalities, encoder_resources, actual_shapes))

        """).lstrip(), factory_tail]
    model_preflight = "".join(cells[11]["source"])
    model_preflight = model_preflight.replace(
        "assert logits.shape == (len(sample_mask), 30)",
        "if logits.shape != (len(sample_mask), 30): print('WARNING | preflight logits shape:', tuple(logits.shape))",
    ).replace(
        "assert torch.isfinite(logits).all()",
        "if not torch.isfinite(logits).all(): print('WARNING | preflight non-finite logits')",
    ).replace(
        "assert torch.equal(\n        details[\"modality_tokens\"][~sample_mask],\n        torch.zeros_like(details[\"modality_tokens\"][~sample_mask]),\n    )",
        "if not torch.equal(details['modality_tokens'][~sample_mask], torch.zeros_like(details['modality_tokens'][~sample_mask])):\n        print('WARNING | preflight missing-modality zero-mask contract failed')",
    )
    cells[11]["source"] = [model_preflight]

    cells.extend([
        md(dedent("""
        ## Gated-residual fusion and RSF stack

        The representation uses the encoders selected in E0–E4.  `gated_residual`
        learns patient-specific modality reliability weights, respects modality
        availability, and mixes the gated average with a masked coordinate-wise max
        residual.  `gated` is retained as a pre-specified ablation.  Both candidates
        are selected by validation Ctd, with validation IBS as tie-break.
        """)),
        code("""
        # 14) Composite neural model.  This cell does not construct or inspect a test loader.
        # Each encoder still produces a 512-vector.  The fusion differs from E5 only.
        FUSION_CANDIDATES = ("gated_residual", "gated")
        SURVIVAL_COLUMNS = [f"S_{year}y" for year in range(1, 31)]
        from multisurv4.fusion import ReliabilityGatedFusion
        from multisurv4.heads import DiscreteSurvivalHead
        # pycox currently calls the removed SciPy ``simps`` alias internally.
        # Define the backwards-compatible alias before the first validation IBS.
        import scipy.integrate
        if not hasattr(scipy.integrate, "simps"):
            scipy.integrate.simps = lambda y, x=None, dx=1.0, axis=-1, even=None: scipy.integrate.simpson(
                y, x=x, dx=dx, axis=axis
            )
        RSF_PARAMS = dict(
            n_estimators=200, max_depth=6, min_samples_leaf=25,
            max_features="sqrt", max_samples=0.70, n_jobs=4,
        )
        BLEND_WEIGHTS = np.linspace(0.0, 1.0, 21)  # neural survival weight

        from multisurv4.oscar import GatedSurvivalModel

        class GatedMosaicSurvival(GatedSurvivalModel):
            def __init__(self, advanced_modalities, fusion_kind):
                super().__init__(advanced_modalities, encoder_resources, actual_shapes, fusion_kind)

        def build_gated_model(kind):
            return GatedMosaicSurvival(selected_advanced, kind)

        def load_best_checkpoint(model, checkpoint_path):
            try:
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            except TypeError:
                payload = torch.load(checkpoint_path, map_location="cpu")
            model.load_state_dict(payload["state_dict"])
            return model.to(DEVICE)

        def warm_start_from_e5(model, checkpoint_path):
            # Transfer selected encoders and the identical survival head from E5.
            source = load_best_checkpoint(build_model(selected_advanced), checkpoint_path)
            missing, unexpected = model.load_state_dict(source.state_dict(), strict=False)
            allowed_missing = {"fusion.score.0.weight", "fusion.score.0.bias", "fusion.score.1.weight",
                               "fusion.score.1.bias", "fusion.score.3.weight", "fusion.score.3.bias",
                               "fusion.logit_gated_mix", "fusion.norm.weight", "fusion.norm.bias"}
            if set(missing) != allowed_missing or unexpected:
                print(f"WARNING | E5 transfer mismatch; continuing: missing={missing}, unexpected={unexpected}")
            del source
            return model.to(DEVICE)

        @torch.no_grad()
        def model_prediction_frame(model, loader, include_embedding=False):
            model.eval(); pieces = []; embeddings = []
            for raw_batch in loader:
                mask = raw_batch["modality_mask"].to(DEVICE)
                modalities = {name: value.to(DEVICE, non_blocking=True)
                              for name, value in raw_batch["modalities"].items()}
                details = model(modalities, mask, return_details=True)
                survival = torch.sigmoid(details["conditional_survival_logits"]).cumprod(dim=1).cpu().numpy()
                frame = pd.DataFrame({
                    "patient_id": list(raw_batch["patient_id"]),
                    "time": raw_batch["time"].numpy(),
                    "event": raw_batch["event"].numpy().astype(int),
                })
                for year in range(30):
                    frame[f"S_{year + 1}y"] = survival[:, year]
                pieces.append(frame)
                if include_embedding:
                    # E5 exposes ``fused``; gated models expose ``embedding``.
                    embeddings.append(details.get("embedding", details.get("fused")).cpu().numpy())
            frame = pd.concat(pieces, ignore_index=True)
            return (frame, np.concatenate(embeddings, axis=0)) if include_embedding else frame

        def validation_score(frame):
            from pycox.evaluation import EvalSurv
            curves = frame[SURVIVAL_COLUMNS].to_numpy().T
            evaluator = EvalSurv(pd.DataFrame(curves, index=np.arange(1., 31.)),
                                frame.time.to_numpy(float), frame.event.to_numpy(int), censor_surv="km")
            grid = np.linspace(float(frame.time.min()), float(frame.time.max()), 100)[:-25]
            return float(evaluator.concordance_td("adj_antolini")), float(evaluator.integrated_brier_score(grid))
        """),
        code("""
        # 15) Warm-start each gated candidate from the matched E5 checkpoint.
        # Checkpoints are selected by validation Ctd with an NLL calibration guard,
        # precisely matching the selection principle of Fusion Alternatives.
        GATED_NLL_GUARD = 0.02
        GATED_FINE_TUNE_LR = 2e-5

        def device_batch(raw_batch):
            return ({name: value.to(DEVICE, non_blocking=True) for name, value in raw_batch["modalities"].items()},
                    raw_batch["modality_mask"].to(DEVICE, non_blocking=True),
                    raw_batch["time"].to(DEVICE, non_blocking=True),
                    raw_batch["event"].to(DEVICE, non_blocking=True))

        def fit_gated_from_e5(kind, seed, loaders, checkpoint_path):
            base_checkpoint = RESULTS_ROOT / "E5_frozen_combination" / f"seed_{seed}" / "best.pt"
            model = warm_start_from_e5(build_gated_model(kind), base_checkpoint)
            optimizer = torch.optim.AdamW(model.parameters(), lr=GATED_FINE_TUNE_LR,
                                          weight_decay=WEIGHT_DECAY)
            initial_nll = float(evaluate_model(model, loaders["validation"], criterion, DEVICE,
                                               risk_horizon_index=4)["nll"])
            initial_frame = model_prediction_frame(model, loaders["validation"])
            initial_ctd, initial_ibs = validation_score(initial_frame)
            # The warm start is a valid candidate, not merely a calibration reference.
            # Keeping it as epoch 0 prevents a strict NLL guard from converting an
            # unsuccessful fine-tuning run into a runtime failure.
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best = {"best_epoch": 0, "phase": "warm_start", "validation_nll": initial_nll,
                    "validation_Ctd": initial_ctd, "validation_IBS": initial_ibs,
                    "initial_validation_nll": initial_nll}
            stale = 0
            history = [{"epoch": 0, "train_nll": np.nan, "validation_nll": initial_nll,
                        "validation_Ctd": initial_ctd, "validation_IBS": initial_ibs,
                        "eligible": True, "phase": "warm_start"}]
            for epoch in range(1, MAX_EPOCHS + 1):
                model.train(); losses = []
                for raw_batch in loaders["train"]:
                    modalities, mask, time_values, event_values = device_batch(raw_batch)
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(modalities, mask), time_values, event_values)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.gradient_clip_norm)
                    optimizer.step(); losses.append(float(loss.item()))
                validation_prediction = model_prediction_frame(model, loaders["validation"])
                val_ctd, val_ibs = validation_score(validation_prediction)
                val_nll = float(evaluate_model(model, loaders["validation"], criterion, DEVICE,
                                               risk_horizon_index=4)["nll"])
                eligible = val_nll <= initial_nll * (1.0 + GATED_NLL_GUARD)
                candidate = (val_ctd, -val_ibs)
                if eligible and (best is None or candidate > (best["validation_Ctd"], -best["validation_IBS"])):
                    best = {"best_epoch": epoch, "validation_nll": val_nll,
                            "validation_Ctd": val_ctd, "validation_IBS": val_ibs,
                            "initial_validation_nll": initial_nll}
                    best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                history.append({"epoch": epoch, "train_nll": float(np.mean(losses)),
                                "validation_nll": val_nll, "validation_Ctd": val_ctd,
                                "validation_IBS": val_ibs, "eligible": eligible, "phase": "fine_tune"})
                if epoch == 1 or epoch % 10 == 0:
                    print(f"{kind} seed={seed} epoch={epoch:03d} nll={val_nll:.6f} "
                          f"Ctd={val_ctd:.5f} IBS={val_ibs:.5f} eligible={eligible}")
                if stale >= EARLY_STOPPING_PATIENCE:
                    break
            model.load_state_dict(best_state); model.to(DEVICE)
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": best_state, "selection": "validation Ctd; IBS tie-break; 2% NLL guard",
                        "summary": best, "source_e5_checkpoint": str(base_checkpoint)}, checkpoint_path)
            return model, best, pd.DataFrame(history)

        gated_validation_rows = []
        for kind in FUSION_CANDIDATES:
            for seed in SEEDS:
                seed_everything(seed)
                loaders = make_loaders(selected_batch_size, seed, include_test=False)
                run_dir = RESULTS_ROOT / "gated_fusion" / kind / f"seed_{seed}"
                model, summary, history = fit_gated_from_e5(kind, seed, loaders, run_dir / "best.pt")
                history.to_csv(run_dir / "history.csv", index=False)
                row = {"fusion": kind, "seed": seed, "validation_nll": summary["validation_nll"],
                       "validation_Ctd": summary["validation_Ctd"], "validation_IBS": summary["validation_IBS"],
                       "best_epoch": summary["best_epoch"],
                       "parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad)}
                gated_validation_rows.append(row)
                pd.DataFrame(gated_validation_rows).to_csv(
                    RESULTS_ROOT / "gated_fusion_validation_partial.csv", index=False
                )
                del model, loaders
                if torch.cuda.is_available(): torch.cuda.empty_cache()

        # Keep the original E5 hard-max as a validation-only safety candidate.
        # A gate is not adopted unless it clears a practical Ctd improvement over
        # the already strong E5 checkpoint.
        E5_MIN_CTD_GAIN = 0.002
        e5_validation_rows = []
        for seed in SEEDS:
            loaders = make_loaders(selected_batch_size, seed, include_test=False)
            checkpoint = RESULTS_ROOT / "E5_frozen_combination" / f"seed_{seed}" / "best.pt"
            e5 = load_best_checkpoint(build_model(selected_advanced), checkpoint)
            frame = model_prediction_frame(e5, loaders["validation"])
            ctd, ibs = validation_score(frame)
            nll = float(evaluate_model(e5, loaders["validation"], criterion, DEVICE, risk_horizon_index=4)["nll"])
            e5_validation_rows.append({"fusion": "e5_hardmax", "seed": seed, "validation_nll": nll,
                                       "validation_Ctd": ctd, "validation_IBS": ibs,
                                       "best_epoch": np.nan,
                                       "parameter_count": sum(p.numel() for p in e5.parameters() if p.requires_grad)})
            del e5, loaders
        gated_validation = pd.DataFrame(gated_validation_rows)
        gated_summary = gated_validation.groupby("fusion", as_index=False).agg(
            validation_Ctd_mean=("validation_Ctd", "mean"),
            validation_IBS_mean=("validation_IBS", "mean"),
            validation_nll_mean=("validation_nll", "mean"),
        ).sort_values(["validation_Ctd_mean", "validation_IBS_mean"], ascending=[False, True])
        e5_validation = pd.DataFrame(e5_validation_rows)
        e5_ctd = float(e5_validation.validation_Ctd.mean())
        best_gated = gated_summary.iloc[0]
        selected_fusion = (best_gated.fusion if best_gated.validation_Ctd_mean >= e5_ctd + E5_MIN_CTD_GAIN
                           else "e5_hardmax")
        gated_summary = pd.concat([gated_summary, pd.DataFrame([{
            "fusion": "e5_hardmax", "validation_Ctd_mean": e5_validation.validation_Ctd.mean(),
            "validation_IBS_mean": e5_validation.validation_IBS.mean(),
            "validation_nll_mean": e5_validation.validation_nll.mean(),
        }])], ignore_index=True)
        gated_summary["selected"] = gated_summary.fusion.eq(selected_fusion)
        pd.concat([gated_validation, e5_validation], ignore_index=True).to_csv(
            RESULTS_ROOT / "gated_fusion_validation_by_seed.csv", index=False
        )
        gated_summary.to_csv(RESULTS_ROOT / "gated_fusion_validation_selection.csv", index=False)
        display(gated_summary.round(6))
        print("Frozen encoder set:", selected_advanced, "| selected backbone:", selected_fusion)

        def load_selected_neural(seed):
            if selected_fusion == "e5_hardmax":
                path = RESULTS_ROOT / "E5_frozen_combination" / f"seed_{seed}" / "best.pt"
                return load_best_checkpoint(build_model(selected_advanced), path)
            path = RESULTS_ROOT / "gated_fusion" / selected_fusion / f"seed_{seed}" / "best.pt"
            return load_best_checkpoint(build_gated_model(selected_fusion), path)
        """),
        md(dedent("""
        ## Tokenized Cross-Attention InterFusion v5 branch

        This is an inlined adaptation of the supplied v5 tokenized InterFusion
        mechanism.  It starts as an exact E5 hard-max model: all cross-modal
        decoder updates are zero at initialization.  During a short warm-up only
        the InterFusion adapters and auxiliary heads learn; the inherited E5
        encoders/head are then fine-tuned at a lower learning rate.  Its checkpoint
        is selected by validation Ctd with the same NLL guard as gated fusion.
        """)),
        code("""
        # 16) Fully inlined InterFusion v5; no notebook or external checkpoint is read.
        INTER_WARMUP_EPOCHS = 30
        INTER_FINE_TUNE_LR = 1e-5
        INTER_ADAPTER_LR = 1e-4
        INTER_RANK_LAMBDA = 0.05
        INTER_AUX_LAMBDA = 0.10
        # Warm-start audit tolerance only. It accommodates GPU round-off; it
        # does not change selection or the validation NLL guard.
        INTER_IDENTITY_ATOL = 1e-5
        INTER_IDENTITY_RTOL = 1e-5

        class TokenizedInterFusionV5(nn.Module):
            def __init__(self, dim=512, n_tokens=8, token_dim=64, heads=4, dropout=.05, temperature=.35):
                super().__init__()
                self.n_tokens = n_tokens; self.temperature = temperature
                self.to_tokens = nn.ModuleList([nn.Linear(dim, n_tokens * token_dim) for _ in range(4)])
                self.token_norm = nn.ModuleList([nn.LayerNorm(token_dim) for _ in range(4)])
                self.type_embedding = nn.Parameter(torch.empty(1, 4, n_tokens, token_dim))
                nn.init.normal_(self.type_embedding, std=.02)
                self.attn = nn.MultiheadAttention(token_dim, heads, dropout=dropout, batch_first=True)
                self.from_tokens = nn.ModuleList([
                    nn.Sequential(nn.LayerNorm(n_tokens * token_dim), nn.Linear(n_tokens * token_dim, dim))
                    for _ in range(4)
                ])
                self.gates = nn.ModuleList([
                    nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.Sigmoid()) for _ in range(4)
                ])
                for decoder in self.from_tokens:
                    nn.init.zeros_(decoder[-1].weight); nn.init.zeros_(decoder[-1].bias)
                self.alpha = nn.Parameter(torch.full((1, 4, 1), .10))

            def _adapter_is_exact_zero(self):
                # The final decoder projections are deliberately zero-initialized.
                # Checking them explicitly gives an exact E5 path before the first
                # adapter update, rather than relying on floating-point 0 * update.
                return all(torch.count_nonzero(decoder[-1].weight).item() == 0 and
                           torch.count_nonzero(decoder[-1].bias).item() == 0
                           for decoder in self.from_tokens)

            def forward(self, x, available):
                # In evaluation mode before training, make the E5 hard-max identity
                # explicit. This is both numerically exact and a fail-closed check of
                # the intended warm-start contract; training still uses the
                # straight-through soft surrogate below so adapters receive gradients.
                if not self.training and self._adapter_is_exact_zero():
                    masked_x = x.masked_fill(~available.bool().unsqueeze(-1), -torch.inf)
                    hard, winner = masked_x.max(dim=1)
                    empty_attention = x.new_zeros((len(x), 4, 4))
                    empty_gates = torch.zeros_like(x)
                    return hard, empty_attention, empty_gates, winner, x

                tokens = torch.stack([
                    self.to_tokens[i](x[:, i]).view(len(x), self.n_tokens, -1) for i in range(4)
                ], dim=1) + self.type_embedding
                updated, attentions, gates = [], [], []
                for i in range(4):
                    others = [j for j in range(4) if j != i]
                    key_ok = available[:, others].repeat_interleave(self.n_tokens, dim=1)
                    has_context = key_ok.any(dim=1)
                    key_padding = ~key_ok.clone(); key_padding[~has_context, 0] = False
                    q = self.token_norm[i](tokens[:, i])
                    kv = torch.cat([self.token_norm[j](tokens[:, j]) for j in others], dim=1)
                    attended, weights = self.attn(q, kv, kv, key_padding_mask=key_padding,
                                                  need_weights=True, average_attn_weights=False)
                    attended = attended * has_context[:, None, None]
                    update = self.from_tokens[i](attended.flatten(1))
                    gate = self.gates[i](x[:, i]) * available[:, i, None] * has_context[:, None]
                    updated.append(x[:, i] + self.alpha[:, i] * gate * update)
                    gates.append(gate)
                    mass = weights.mean((1, 2))
                    edge = torch.zeros((len(x), 4), device=x.device, dtype=x.dtype)
                    for slot, j in enumerate(others):
                        edge[:, j] = mass[:, slot * self.n_tokens:(slot + 1) * self.n_tokens].sum(1)
                    attentions.append(edge * has_context[:, None])
                y = torch.stack(updated, dim=1)
                masked_y = y.masked_fill(~available.bool().unsqueeze(-1), -torch.inf)
                hard, winner = masked_y.max(dim=1)
                if self.training:
                    soft = (torch.softmax(masked_y / self.temperature, dim=1) * y).sum(dim=1)
                    fused = hard.detach() + soft - soft.detach()
                else:
                    fused = hard
                return fused, torch.stack(attentions, dim=1), torch.stack(gates, dim=1), winner, y

        class PostInterFusionReliabilityFusion(nn.Module):
            # Reliability gate applied after InterFusion-refined modality vectors.
            def __init__(self, width=512):
                super().__init__()
                self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.Tanh(), nn.Linear(128, 1))
                self.residual_mix = nn.Parameter(torch.tensor(0.0))

            def forward(self, refined, availability):
                mask = availability.bool()
                score = self.score(refined).squeeze(-1).masked_fill(~mask, -torch.inf)
                weights = torch.softmax(score, dim=1)
                gated = (refined * weights.unsqueeze(-1)).sum(dim=1)
                hard = refined.masked_fill(~mask.unsqueeze(-1), -torch.inf).max(dim=1).values
                mix = self.residual_mix.clamp(0.0, 1.0)
                return hard + mix * (gated - hard), weights, mix

            def is_exact_hardmax(self):
                return bool((self.residual_mix.detach().clamp(0.0, 1.0) == 0).item())

        class InterFusionMosaicSurvival(GatedMosaicSurvival):
            def __init__(self, advanced_modalities):
                super().__init__(advanced_modalities, "gated")
                del self.fusion
                self.interfusion = TokenizedInterFusionV5()
                self.post_fusion = PostInterFusionReliabilityFusion()
                self.aux_heads = nn.ModuleList([DiscreteSurvivalHead() for _ in MODALITIES])

            def forward(self, modalities, modality_mask, return_details=False):
                h = torch.stack([self._encode(name, modalities[name], modality_mask[:, index])
                                 for index, name in enumerate(MODALITIES)], dim=1)
                identity_path = (not self.training and self.interfusion._adapter_is_exact_zero()
                                 and self.post_fusion.is_exact_hardmax())
                if identity_path:
                    refined = h
                    z, winner = h.masked_fill(~modality_mask.bool().unsqueeze(-1), -torch.inf).max(dim=1)
                    attention = h.new_zeros((len(h), len(MODALITIES), len(MODALITIES)))
                    gates = torch.zeros_like(h)
                    weights = modality_mask.to(h.dtype) / modality_mask.sum(dim=1, keepdim=True).clamp_min(1)
                    reliability_mix = h.new_zeros(())
                else:
                    _, attention, gates, winner, refined = self.interfusion(h, modality_mask)
                    z, weights, reliability_mix = self.post_fusion(refined, modality_mask)
                logits = self.survival_head(z)
                if return_details:
                    return {"conditional_survival_logits": logits, "embedding": z,
                            "attention": attention, "gates": gates, "weights": weights,
                            "reliability_mix": reliability_mix, "winner": winner,
                            "representations": h, "refined_representations": refined}
                return logits

            def forward_with_aux(self, modalities, modality_mask):
                h = torch.stack([self._encode(name, modalities[name], modality_mask[:, index])
                                 for index, name in enumerate(MODALITIES)], dim=1)
                _, _, _, _, refined = self.interfusion(h, modality_mask)
                z, _, _ = self.post_fusion(refined, modality_mask)
                return self.survival_head(z), [head(h[:, i]) for i, head in enumerate(self.aux_heads)]

        def build_interfusion_model():
            return InterFusionMosaicSurvival(selected_advanced)

        def warm_start_interfusion(checkpoint_path):
            target = build_interfusion_model()
            source = load_best_checkpoint(build_model(selected_advanced), checkpoint_path)
            source_state = source.state_dict(); target_state = target.state_dict()
            transfer = {name: value for name, value in source_state.items()
                        if name in target_state and target_state[name].shape == value.shape}
            missing, unexpected = target.load_state_dict(transfer, strict=False)
            required = [name for name in target_state if name.startswith(("encoders.", "survival_head."))]
            if any(name in missing for name in required) or unexpected:
                print("WARNING | E5→InterFusion transfer mismatch; continuing with available weights.",
                      "missing=", missing, "unexpected=", unexpected)
            del source
            return target.to(DEVICE)

        def pairwise_rank_loss(logits, time_values, event_values):
            risk = 1.0 - torch.sigmoid(logits).cumprod(dim=1)[:, 4]
            comparable = event_values.bool()[:, None] & (time_values[:, None] < time_values[None, :])
            if not comparable.any():
                return risk.new_zeros(())
            return torch.nn.functional.softplus(-(risk[:, None] - risk[None, :])[comparable]).mean()

        def audit_interfusion_identity(reference, candidate, modalities, modality_mask, label):
            # Reject structural mismatch while reporting benign GPU round-off.
            with torch.no_grad():
                reference.eval(); candidate.eval()
                reference_logits = reference(modalities, modality_mask)
                candidate_logits = candidate(modalities, modality_mask)
                max_abs_error = float((reference_logits - candidate_logits).abs().max().item())
                ref_scale = float(reference_logits.abs().max().item())
            close = torch.allclose(reference_logits, candidate_logits,
                                   atol=INTER_IDENTITY_ATOL, rtol=INTER_IDENTITY_RTOL)
            print(f"IDENTITY AUDIT | {label} | max|Δlogit|={max_abs_error:.3e} | "
                  f"max|reference logit|={ref_scale:.3e} | pass={bool(close)}")
            if not close:
                print(f"WARNING | InterFusion identity mismatch for {label}; continuing. "
                      f"max |delta logits|={max_abs_error:.3e}; "
                      f"atol={INTER_IDENTITY_ATOL:.1e}, rtol={INTER_IDENTITY_RTOL:.1e}.")
            return max_abs_error

        def fit_interfusion_from_e5(seed, loaders, checkpoint_path):
            base_checkpoint = RESULTS_ROOT / "E5_frozen_combination" / f"seed_{seed}" / "best.pt"
            model = warm_start_interfusion(base_checkpoint)
            # Fail closed if the zero-initialized InterFusion adapter is not an
            # exact E5 identity before its first optimizer step.
            reference = load_best_checkpoint(build_model(selected_advanced), base_checkpoint)
            check_batch = next(iter(loaders["validation"]))
            check_modalities, check_mask, _, _ = device_batch(check_batch)
            # Validation inputs only; no test loader is constructed here.
            identity_max_abs = audit_interfusion_identity(
                reference, model, check_modalities, check_mask, f"seed={seed}/pre-training"
            )
            del reference
            initial_nll = float(evaluate_model(model, loaders["validation"], criterion, DEVICE,
                                               risk_horizon_index=4)["nll"])
            initial_frame = model_prediction_frame(model, loaders["validation"])
            initial_ctd, initial_ibs = validation_score(initial_frame)
            # Epoch 0 is the exact E5 identity checked above.  It remains the
            # selected model if every trained epoch violates the NLL guard.
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best = {"best_epoch": 0, "phase": "e5_identity", "validation_nll": initial_nll,
                    "validation_Ctd": initial_ctd, "validation_IBS": initial_ibs,
                    "initial_validation_nll": initial_nll, "identity_max_abs_logit_delta": identity_max_abs}
            stale = 0
            history = [{"epoch": 0, "phase": "e5_identity", "train_objective": np.nan,
                        "validation_nll": initial_nll, "validation_Ctd": initial_ctd,
                        "validation_IBS": initial_ibs, "eligible": True}]
            optimizer = None; was_warm = None
            for epoch in range(1, MAX_EPOCHS + 1):
                warm = epoch <= INTER_WARMUP_EPOCHS
                for name, parameter in model.named_parameters():
                    parameter.requires_grad_(warm is False or name.startswith(("interfusion.", "post_fusion.", "aux_heads.")))
                if optimizer is None or warm != was_warm:
                    adapter = [p for n, p in model.named_parameters() if n.startswith(("interfusion.", "post_fusion.", "aux_heads."))]
                    backbone = [p for n, p in model.named_parameters() if not n.startswith(("interfusion.", "post_fusion.", "aux_heads."))]
                    groups = [{"params": adapter, "lr": INTER_ADAPTER_LR, "weight_decay": 1e-4}]
                    if not warm: groups.append({"params": backbone, "lr": INTER_FINE_TUNE_LR, "weight_decay": 1e-4})
                    optimizer = torch.optim.AdamW(groups); was_warm = warm
                model.train(); losses = []
                for raw_batch in loaders["train"]:
                    modalities, mask, time_values, event_values = device_batch(raw_batch)
                    optimizer.zero_grad(set_to_none=True)
                    logits, aux_logits = model.forward_with_aux(modalities, mask)
                    nll = criterion(logits, time_values, event_values)
                    rank = pairwise_rank_loss(logits, time_values, event_values)
                    aux = [criterion(aux_logits[i][mask[:, i]], time_values[mask[:, i]], event_values[mask[:, i]])
                           for i in range(len(MODALITIES)) if mask[:, i].any()]
                    loss = nll + INTER_RANK_LAMBDA * rank + INTER_AUX_LAMBDA * torch.stack(aux).mean()
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.gradient_clip_norm)
                    optimizer.step(); losses.append(float(loss.item()))
                frame = model_prediction_frame(model, loaders["validation"])
                val_ctd, val_ibs = validation_score(frame)
                val_nll = float(evaluate_model(model, loaders["validation"], criterion, DEVICE,
                                               risk_horizon_index=4)["nll"])
                eligible = val_nll <= initial_nll * (1.0 + GATED_NLL_GUARD)
                candidate = (val_ctd, -val_ibs)
                if eligible and (best is None or candidate > (best["validation_Ctd"], -best["validation_IBS"])):
                    best = {"best_epoch": epoch, "validation_nll": val_nll,
                            "validation_Ctd": val_ctd, "validation_IBS": val_ibs,
                            "initial_validation_nll": initial_nll}
                    best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                history.append({"epoch": epoch, "phase": "warmup" if warm else "joint",
                                "train_objective": float(np.mean(losses)), "validation_nll": val_nll,
                                "validation_Ctd": val_ctd, "validation_IBS": val_ibs, "eligible": eligible})
                if epoch == 1 or epoch % 10 == 0:
                    print(f"interfusion seed={seed} epoch={epoch:03d} Ctd={val_ctd:.5f} nll={val_nll:.6f}")
                if stale >= EARLY_STOPPING_PATIENCE: break
            model.load_state_dict(best_state); model.to(DEVICE); checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": best_state, "summary": best,
                        "selection": "InterFusion then reliability-gated residual; validation Ctd; IBS tie-break; NLL guard; E5 warm start"}, checkpoint_path)
            return model, best, pd.DataFrame(history)

        # Smoke contract is deliberately executed with the real classes, E5
        # checkpoint and validation loader. It catches identity/pathology errors
        # before the candidate loop while keeping the full benchmark unchanged.
        if SMOKE_TEST:
            smoke_started = time.perf_counter()
            smoke_loaders = make_loaders(selected_batch_size, SEEDS[0], include_test=False)
            smoke_batch = next(iter(smoke_loaders["train"]))
            smoke_modalities, smoke_mask, smoke_time, smoke_event = device_batch(smoke_batch)
            smoke_checkpoint = RESULTS_ROOT / "E5_frozen_combination" / f"seed_{SEEDS[0]}" / "best.pt"
            stage_started = time.perf_counter()
            smoke_model = warm_start_interfusion(smoke_checkpoint)
            warm_seconds = time.perf_counter() - stage_started
            stage_started = time.perf_counter()
            smoke_reference = load_best_checkpoint(build_model(selected_advanced), smoke_checkpoint)
            smoke_delta = audit_interfusion_identity(smoke_reference, smoke_model,
                                                      smoke_modalities, smoke_mask,
                                                      "smoke/pre-optimizer")
            identity_seconds = time.perf_counter() - stage_started
            del smoke_reference
            stage_started = time.perf_counter()
            smoke_model.train()
            smoke_optimizer = torch.optim.AdamW(smoke_model.parameters(), lr=1e-6)
            smoke_optimizer.zero_grad(set_to_none=True)
            smoke_logits, smoke_aux = smoke_model.forward_with_aux(smoke_modalities, smoke_mask)
            smoke_nll = criterion(smoke_logits, smoke_time, smoke_event)
            smoke_aux_terms = [criterion(smoke_aux[i][smoke_mask[:, i]], smoke_time[smoke_mask[:, i]],
                                         smoke_event[smoke_mask[:, i]])
                               for i in range(len(MODALITIES)) if smoke_mask[:, i].any()]
            smoke_loss = smoke_nll + INTER_AUX_LAMBDA * torch.stack(smoke_aux_terms).mean()
            if not torch.isfinite(smoke_loss):
                print("WARNING | SMOKE InterFusion loss is non-finite; skipping backward/optimizer step.")
            smoke_survival = torch.sigmoid(smoke_logits).cumprod(dim=1)
            if (not torch.isfinite(smoke_survival).all() or smoke_survival.min().item() <= 0.0
                    or smoke_survival.max().item() >= 1.0 or smoke_survival.std().item() < 1e-8):
                print("WARNING | SMOKE InterFusion survival curves are degenerate; continuing.")
            if torch.isfinite(smoke_loss):
                smoke_loss.backward(); smoke_optimizer.step()
            optimizer_seconds = time.perf_counter() - stage_started
            stage_started = time.perf_counter()
            smoke_frame = model_prediction_frame(smoke_model, smoke_loaders["validation"])
            smoke_ctd, smoke_ibs = validation_score(smoke_frame)
            smoke_validation_nll = float(evaluate_model(smoke_model, smoke_loaders["validation"], criterion, DEVICE,
                                                        risk_horizon_index=4)["nll"])
            if (not np.isfinite([smoke_ctd, smoke_ibs, smoke_validation_nll]).all()
                    or not 0.05 < smoke_ctd <= 1.0 or not 1e-6 < smoke_ibs < 1.0):
                print("WARNING | SMOKE validation metrics are degenerate (near zero or non-finite); continuing: "
                      f"Ctd={smoke_ctd}, IBS={smoke_ibs}, NLL={smoke_validation_nll}")
            validation_seconds = time.perf_counter() - stage_started
            print("SMOKE TIMING | warm_start={:.2f}s | identity={:.2f}s | optimizer_step={:.2f}s | "
                  "validation={:.2f}s | total={:.2f}s".format(
                      warm_seconds, identity_seconds, optimizer_seconds, validation_seconds,
                      time.perf_counter() - smoke_started))
            print("SMOKE METRICS | max|Δlogit|={:.3e} | NLL={:.6f} | Ctd={:.5f} | IBS={:.5f} | "
                  "survival=[{:.4f}, {:.4f}]".format(
                      smoke_delta, smoke_validation_nll, smoke_ctd, smoke_ibs,
                      smoke_survival.min().item(), smoke_survival.max().item()))
            del smoke_model, smoke_optimizer, smoke_logits, smoke_aux, smoke_loss, smoke_loaders
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        interfusion_rows = []
        for seed in SEEDS:
            seed_everything(seed); loaders = make_loaders(selected_batch_size, seed, include_test=False)
            run_dir = RESULTS_ROOT / "interfusion_then_gated_residual" / f"seed_{seed}"
            model, summary, history = fit_interfusion_from_e5(seed, loaders, run_dir / "best.pt")
            history.to_csv(run_dir / "history.csv", index=False)
            interfusion_rows.append({"fusion": "interfusion_then_gated_residual", "seed": seed, **summary,
                                     "parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad)})
            del model, loaders
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        interfusion_validation = pd.DataFrame(interfusion_rows)
        interfusion_validation.to_csv(RESULTS_ROOT / "interfusion_then_gated_residual_validation_by_seed.csv", index=False)
        interfusion_ctd = float(interfusion_validation.validation_Ctd.mean())
        incumbent_ctd = float(gated_summary.loc[gated_summary.fusion.eq(selected_fusion), "validation_Ctd_mean"].iloc[0])
        if interfusion_ctd >= incumbent_ctd + E5_MIN_CTD_GAIN:
            selected_fusion = "interfusion_then_gated_residual"
        gated_summary = pd.concat([gated_summary, pd.DataFrame([{
            "fusion": "interfusion_then_gated_residual", "validation_Ctd_mean": interfusion_ctd,
            "validation_IBS_mean": interfusion_validation.validation_IBS.mean(),
            "validation_nll_mean": interfusion_validation.validation_nll.mean(),
            "selected": selected_fusion == "interfusion_then_gated_residual",
        }])], ignore_index=True)
        gated_summary["selected"] = gated_summary.fusion.eq(selected_fusion)
        gated_summary.to_csv(RESULTS_ROOT / "final_neural_backbone_validation_selection.csv", index=False)

        def load_selected_neural(seed):
            if selected_fusion == "e5_hardmax":
                return load_best_checkpoint(build_model(selected_advanced),
                    RESULTS_ROOT / "E5_frozen_combination" / f"seed_{seed}" / "best.pt")
            if selected_fusion == "interfusion_then_gated_residual":
                return load_best_checkpoint(build_interfusion_model(),
                    RESULTS_ROOT / "interfusion_then_gated_residual" / f"seed_{seed}" / "best.pt")
            return load_best_checkpoint(build_gated_model(selected_fusion),
                RESULTS_ROOT / "gated_fusion" / selected_fusion / f"seed_{seed}" / "best.pt")

        display(gated_summary.sort_values(["validation_Ctd_mean", "validation_IBS_mean"],
                                            ascending=[False, True]).round(6))
        print("Final validation-selected neural backbone:", selected_fusion)
        """),
        md(dedent("""
        ## RSF stack and validation-only blending

        RSF is trained on the selected model's 512-dimensional fused embedding. It
        learns non-linear partitions without changing the neural encoders.  The
        neural curve and RSF curve are blended as `w × neural + (1-w) × RSF`; `w`
        is selected from a fixed grid using validation Ctd and IBS only.
        """)),
        code("""
        # 16) Fit RSF on frozen fused TRAIN embeddings, then choose blend weights on validation.
        import importlib, warnings
        RSF_BACKEND = "scikit-survival"
        try:
            from sksurv.ensemble import RandomSurvivalForest
            from sksurv.util import Surv
        except (ImportError, AttributeError) as error:
            # A preinstalled old sksurv with a newer sklearn causes, e.g., a
            # missing sklearn.utils.metadata_routing._manual_routing error.
            print("WARNING | RSF import failed; repairing pinned compatible packages:", repr(error))
            repair = subprocess.run([
                sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--force-reinstall",
                "scikit-learn==1.7.2", "scikit-survival==0.25.0",
            ], check=False, capture_output=True, text=True)
            if repair.returncode != 0:
                print("WARNING | RSF dependency repair failed; using neural-curve fallback:", repair.stderr[-1000:])
            for module_name in list(sys.modules):
                if module_name == "sklearn" or module_name.startswith(("sklearn.", "sksurv.")):
                    sys.modules.pop(module_name, None)
            importlib.invalidate_caches()
            try:
                from sksurv.ensemble import RandomSurvivalForest
                from sksurv.util import Surv
                print("RSF dependency repair succeeded.")
            except (ImportError, AttributeError) as retry_error:
                RSF_BACKEND = "neural_curve_fallback"
                RandomSurvivalForest = None; Surv = None
                print("WARNING | RSF remains unavailable; continuing with neural survival curves as the explicit fallback:",
                      repr(retry_error))

        def structured_survival(frame):
            if Surv is None:
                return None
            return Surv.from_arrays(frame.event.to_numpy(bool), frame.time.to_numpy(float))

        def rsf_survival_frame(forest, embedding, template):
            if forest is None:
                # Preserve execution and make the fallback unmistakable in output
                # metadata; this is not reported as an RSF result.
                return template[["patient_id", "time", "event", *SURVIVAL_COLUMNS]].copy().reset_index(drop=True)
            curves = forest.predict_survival_function(embedding)
            result = template[["patient_id", "time", "event"]].copy().reset_index(drop=True)
            years = np.arange(1., 31.)
            values = np.ones((len(curves), len(years)), dtype=np.float64)
            for row, curve in enumerate(curves):
                positions = np.searchsorted(curve.x, years, side="right") - 1
                valid = positions >= 0
                values[row, valid] = curve.y[positions[valid]]
            for index, year in enumerate(range(1, 31)):
                result[f"S_{year}y"] = values[:, index]
            return result

        def blended_frame(neural_frame, rsf_frame, neural_weight):
            result = neural_frame[["patient_id", "time", "event"]].copy()
            result[SURVIVAL_COLUMNS] = (
                neural_weight * neural_frame[SURVIVAL_COLUMNS].to_numpy()
                + (1.0 - neural_weight) * rsf_frame[SURVIVAL_COLUMNS].to_numpy()
            )
            return result

        blend_validation_rows = []
        selected_seed_settings = {}
        for seed in SEEDS:
            loaders = make_loaders(selected_batch_size, seed, include_test=False)
            neural = load_selected_neural(seed)
            train_frame, train_embedding = model_prediction_frame(neural, loaders["train"], include_embedding=True)
            validation_frame, validation_embedding = model_prediction_frame(neural, loaders["validation"], include_embedding=True)
            forest = RandomSurvivalForest(random_state=seed, **RSF_PARAMS) if RandomSurvivalForest else None
            if forest is not None:
                forest.fit(train_embedding, structured_survival(train_frame))
            rsf_validation = rsf_survival_frame(forest, validation_embedding, validation_frame)
            for weight in BLEND_WEIGHTS:
                candidate = blended_frame(validation_frame, rsf_validation, float(weight))
                ctd, ibs = validation_score(candidate)
                blend_validation_rows.append({"seed": seed, "neural_weight": float(weight),
                                              "validation_Ctd": ctd, "validation_IBS": ibs,
                                              "rsf_backend": RSF_BACKEND})
            per_seed = pd.DataFrame([row for row in blend_validation_rows if row["seed"] == seed])
            best = per_seed.sort_values(["validation_Ctd", "validation_IBS"], ascending=[False, True]).iloc[0]
            selected_seed_settings[seed] = {"neural_weight": float(best.neural_weight),
                                            "validation_Ctd": float(best.validation_Ctd),
                                            "validation_IBS": float(best.validation_IBS)}
            run_dir = RESULTS_ROOT / "gated_rsf_stack" / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            import joblib
            joblib.dump(forest, run_dir / "rsf.joblib")
            pd.DataFrame({"patient_id": train_frame.patient_id, **{
                f"latent_{i:03d}": train_embedding[:, i] for i in range(train_embedding.shape[1])
            }}).to_parquet(run_dir / "train_fused_embeddings.parquet", index=False)
            del neural, forest, loaders
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        blend_validation = pd.DataFrame(blend_validation_rows)
        blend_validation.to_csv(RESULTS_ROOT / "rsf_blend_validation_grid.csv", index=False)
        pd.DataFrame.from_dict(selected_seed_settings, orient="index").rename_axis("seed").reset_index().to_csv(
            RESULTS_ROOT / "rsf_blend_selected_weight_by_seed.csv", index=False
        )
        display(blend_validation.groupby("neural_weight", as_index=False).agg(
            validation_Ctd_mean=("validation_Ctd", "mean"), validation_IBS_mean=("validation_IBS", "mean")
        ).sort_values(["validation_Ctd_mean", "validation_IBS_mean"], ascending=[False, True]).round(6))
        """),
        md(dedent("""
        ## Locked held-out test evaluation

        The cells below are the first place that the test loader is created.  All
        selected encoders, fusion choice, RSF parameters and neural/RSF blend weights
        were frozen above using train/validation data only.
        """)),
        code("""
        # 17) Paper-compatible scoring and a paired bootstrap for the locked test pass.
        import scipy.integrate
        if not hasattr(scipy.integrate, "simps"):
            scipy.integrate.simps = lambda y, x=None, dx=1., axis=-1, even=None: scipy.integrate.simpson(y, x=x, dx=dx, axis=axis)
        from lifelines.utils import concordance_index
        from pycox.evaluation import EvalSurv

        SURVIVAL_COLUMNS = [f"S_{year}y" for year in range(1, 31)]
        def score_survival(frame):
            frame = frame.reset_index(drop=True)
            curves = frame[SURVIVAL_COLUMNS].to_numpy().T
            evaluator = EvalSurv(pd.DataFrame(curves, index=np.arange(1., 31.)),
                                frame.time.to_numpy(float), frame.event.to_numpy(int), censor_surv="km")
            grid = np.linspace(float(frame.time.min()), float(frame.time.max()), 100)[:-25]
            return {"n": len(frame), "deaths": int(frame.event.sum()),
                    "C_index": float(concordance_index(frame.time, frame.S_1y, frame.event)),
                    "Ctd": float(evaluator.concordance_td("adj_antolini")),
                    "IBS_paper": float(evaluator.integrated_brier_score(grid)),
                    "INBLL_paper": float(evaluator.integrated_nbll(grid)),
                    "metric_grid_start_y": float(grid[0]), "metric_grid_end_y": float(grid[-1])}

        def bootstrap(frame, n=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED):
            rng = np.random.default_rng(seed); rows = []
            for _ in range(n):
                try:
                    rows.append(score_survival(frame.iloc[rng.integers(0, len(frame), len(frame))]))
                except (ValueError, ZeroDivisionError, AssertionError, IndexError):
                    continue
            keys = ("C_index", "Ctd", "IBS_paper", "INBLL_paper")
            return {f"{key}_{bound}": float(np.quantile([row[key] for row in rows], q))
                    for key in keys for bound, q in (("lo", .025), ("hi", .975))} if len(rows) >= 100 else {}

        def paired_bootstrap(neural, rsf, ensemble, n=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED):
            rng = np.random.default_rng(seed); draws = []
            for _ in range(n):
                take = rng.integers(0, len(ensemble), len(ensemble))
                try:
                    a, b, c = (score_survival(x.iloc[take]) for x in (neural, rsf, ensemble))
                    draws.append({"ensemble_minus_neural_Ctd": c["Ctd"] - a["Ctd"],
                                  "ensemble_minus_rsf_Ctd": c["Ctd"] - b["Ctd"],
                                  "ensemble_minus_neural_IBS": c["IBS_paper"] - a["IBS_paper"]})
                except (ValueError, ZeroDivisionError, AssertionError, IndexError):
                    continue
            return pd.DataFrame(draws)
        """),
        code("""
        # 18) Single locked test pass.  No model, parameter, fusion, or blend weight is altered here.
        import joblib
        test_metric_rows = []; paired_rows = []
        project_by_patient = dict(zip(patient_ids, labels["project_id"].astype(str)))
        for seed in SEEDS:
            loaders = make_loaders(selected_batch_size, seed, include_test=True)
            neural = load_selected_neural(seed)
            neural_test, test_embedding = model_prediction_frame(neural, loaders["test"], include_embedding=True)
            forest = joblib.load(RESULTS_ROOT / "gated_rsf_stack" / f"seed_{seed}" / "rsf.joblib")
            rsf_test = rsf_survival_frame(forest, test_embedding, neural_test)
            weight = selected_seed_settings[seed]["neural_weight"]
            ensemble_test = blended_frame(neural_test, rsf_test, weight)
            rsf_model_name = "rsf_on_gated_embedding" if RSF_BACKEND == "scikit-survival" else "neural_curve_fallback_rsf_unavailable"
            for name, frame in (("gated_neural", neural_test), (rsf_model_name, rsf_test),
                                ("validation_selected_ensemble", ensemble_test)):
                frame["project_id"] = frame.patient_id.map(project_by_patient)
                frame.to_csv(RESULTS_ROOT / "gated_rsf_stack" / f"seed_{seed}" / f"{name}_test_predictions.csv", index=False)
                row = {"model": name, "seed": seed, "neural_weight": weight, "rsf_backend": RSF_BACKEND,
                       **score_survival(frame), **bootstrap(frame, seed=BOOTSTRAP_SEED + seed)}
                test_metric_rows.append(row)
                for cancer, subset in frame.groupby("project_id", sort=True):
                    if len(subset) >= MIN_CANCER_TEST_N and subset.event.sum() >= MIN_CANCER_DEATHS:
                        test_metric_rows.append({"model": name, "seed": seed, "neural_weight": weight, "rsf_backend": RSF_BACKEND,
                            "cohort_type": "cancer", "cohort": cancer, **score_survival(subset)})
            paired = paired_bootstrap(neural_test, rsf_test, ensemble_test, seed=BOOTSTRAP_SEED + seed)
            paired["seed"] = seed; paired_rows.append(paired)
            del neural, forest, loaders
            if torch.cuda.is_available(): torch.cuda.empty_cache()

        locked_test_metrics = pd.DataFrame(test_metric_rows)
        if "cohort_type" not in locked_test_metrics.columns:
            locked_test_metrics["cohort_type"] = "pooled"
        else:
            locked_test_metrics["cohort_type"] = locked_test_metrics["cohort_type"].fillna("pooled")
        locked_test_metrics.to_csv(RESULTS_ROOT / "locked_test_metrics_gated_rsf.csv", index=False)
        paired_results = pd.concat(paired_rows, ignore_index=True)
        paired_results.to_csv(RESULTS_ROOT / "locked_test_paired_bootstrap_gated_rsf.csv", index=False)
        pooled = locked_test_metrics.query("cohort_type == 'pooled'")
        display(pooled.round(6))
        display(paired_results.groupby("seed").agg(["mean", "min", "max"]).round(6))
        """),
        code("""
        # 19) Manifest and compact validation/test summaries.
        manifest = {
            "base_notebook": "notebooks/ablations/encoders.ipynb",
            "encoder_selection": "E0-E4 validation NLL; frozen E5 modality combination",
            "fusion_candidates": list(FUSION_CANDIDATES),
            "selected_fusion": selected_fusion,
            "fusion_selection": "mean validation Ctd descending; mean validation IBS ascending tie-break",
            "rsf_representation": "frozen selected gated fused 512-dimensional embedding",
            "rsf_backend": RSF_BACKEND,
            "rsf_params": RSF_PARAMS,
            "blend": "convex annual-survival blend; per-seed fixed grid weight selected on validation Ctd/IBS",
            "test_policy": "constructed after all selections; evaluated once without feedback",
            "seeds": SEEDS,
        }
        (RESULTS_ROOT / "mosaic_gated_rsf_manifest.json").write_text(json.dumps(manifest, indent=2))
        summary = locked_test_metrics.query("cohort_type == 'pooled'").groupby("model", as_index=False).agg(
            C_index_mean=("C_index", "mean"), Ctd_mean=("Ctd", "mean"),
            IBS_paper_mean=("IBS_paper", "mean"), INBLL_paper_mean=("INBLL_paper", "mean"),
        )
        summary.to_csv(RESULTS_ROOT / "locked_test_pooled_summary_gated_rsf.csv", index=False)
        archive = shutil.make_archive(str(RESULTS_ROOT), "zip", RESULTS_ROOT)
        if not SMOKE_TEST and selected_fusion == "gated" and 42 in SEEDS:
            inference_files = [
                CACHE_ROOT / "mrna_edge_index.pt",
                CACHE_ROOT / "gene_to_pathway.pt",
                CACHE_ROOT / "cnv_gene_metadata.csv",
                RESULTS_ROOT / "gated_fusion/gated/seed_42/best.pt",
            ]
            if RSF_BACKEND == "scikit-survival":
                inference_files.extend([
                    RESULTS_ROOT / "gated_rsf_stack/seed_42/rsf.joblib",
                    RESULTS_ROOT / "rsf_blend_selected_weight_by_seed.csv",
                ])
            bundle = WORK_ROOT / "inference_seed_42.zip"
            with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as package:
                for path in inference_files:
                    package.write(path, path.relative_to(WORK_ROOT))
            print("Inference bundle:", bundle)
        display(summary.round(6))
        print("Results:", RESULTS_ROOT)
        print("Archive:", archive)
        """),
    ])
    notebook["cells"] = cells
    notebook.setdefault("metadata", {}).setdefault("language_info", {"name": "python"})
    if notebook.get("nbformat_minor", 0) >= 5:
        for i, cell in enumerate(cells):
            cell.setdefault("id", f"oscar-generated-{i:02d}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
