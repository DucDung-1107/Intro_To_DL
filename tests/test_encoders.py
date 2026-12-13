"""Contract tests for the shared MultiSurv encoder foundation."""

import pytest
import torch
from torch import nn

import multisurv4.encoders.base as encoder_module
from multisurv4.encoders import (
    ClinicalFTTransformer,
    CNVChromosomeTransformer,
    VanillaMLPEncoder,
    miRNALatentTransformer,
)


def test_output_shape_nonnegative_and_exact_zero_mask() -> None:
    torch.manual_seed(7)
    encoder = VanillaMLPEncoder(10, hidden_dims=(32, 16), dropout=0.0).eval()
    x = torch.randn(5, 10)
    mask = torch.tensor([True, False, True, False, True])

    output = encoder(x, mask)

    assert output.shape == (5, 512)
    assert torch.all(output >= 0)
    assert torch.equal(output[~mask], torch.zeros_like(output[~mask]))


def test_missing_rows_do_not_affect_available_outputs() -> None:
    torch.manual_seed(11)
    encoder = VanillaMLPEncoder(4, hidden_dims=(12,), dropout=0.0).eval()
    available = torch.randn(2, 4)
    missing_a = torch.full((2, 4), -1_000.0)
    missing_b = torch.full((2, 4), 1_000.0)
    mask = torch.tensor([True, False, True, False])

    output_a = encoder(torch.stack([available[0], missing_a[0], available[1], missing_a[1]]), mask)
    output_b = encoder(torch.stack([available[0], missing_b[0], available[1], missing_b[1]]), mask)

    torch.testing.assert_close(output_a[mask], output_b[mask], rtol=0.0, atol=0.0)


def test_gradients_are_zero_for_missing_input_rows() -> None:
    torch.manual_seed(13)
    encoder = VanillaMLPEncoder(6, hidden_dims=(10,), dropout=0.0).eval()
    x = torch.randn(4, 6, requires_grad=True)
    mask = torch.tensor([True, False, True, False])

    encoder(x, mask).sum().backward()

    assert x.grad is not None
    assert torch.equal(x.grad[~mask], torch.zeros_like(x.grad[~mask]))
    assert torch.count_nonzero(x.grad[mask]) > 0


def test_all_missing_returns_exact_zeros_and_allows_backward() -> None:
    encoder = VanillaMLPEncoder(3, hidden_dims=(8,), dropout=0.0).train()
    x = torch.full((4, 3), float("nan"))
    output = encoder(x, torch.zeros(4, dtype=torch.bool))

    assert output.shape == (4, 512)
    assert torch.equal(output, torch.zeros_like(output))
    output.sum().backward()
    assert encoder.terminal_adapter[0].weight.grad is not None


def test_single_available_patient_is_valid_in_training_mode() -> None:
    encoder = VanillaMLPEncoder(5, hidden_dims=(9,), dropout=0.0).train()
    output = encoder(torch.randn(3, 5), torch.tensor([False, True, False]))

    assert output.shape == (3, 512)
    assert torch.isfinite(output).all()
    assert torch.equal(output[[0, 2]], torch.zeros_like(output[[0, 2]]))


def test_column_mask_is_accepted() -> None:
    encoder = VanillaMLPEncoder(2, hidden_dims=(), dropout=0.0).eval()
    output = encoder(torch.randn(3, 2), torch.tensor([[1], [0], [1]]))
    assert output.shape == (3, 512)
    assert torch.count_nonzero(output[1]) == 0


@pytest.mark.parametrize(
    "mask",
    [
        torch.ones(2, 2, dtype=torch.bool),
        torch.tensor([1.0, 0.5]),
        torch.tensor([], dtype=torch.bool),
    ],
)
def test_invalid_masks_raise(mask: torch.Tensor) -> None:
    encoder = VanillaMLPEncoder(3).eval()
    with pytest.raises(ValueError):
        encoder(torch.randn(max(mask.shape[0], 1), 3), mask)


def test_wrong_input_shape_raises() -> None:
    encoder = VanillaMLPEncoder(3).eval()
    with pytest.raises(ValueError, match="expects shape"):
        encoder(torch.randn(2, 4), torch.ones(2, dtype=torch.bool))


def test_four_branch_stack_matches_interfusion_contract() -> None:
    batch_size = 6
    input_dims = (10, 1_000, 1_881, 2_000)
    encoders = [VanillaMLPEncoder(dim, hidden_dims=(16,), dropout=0.0).eval() for dim in input_dims]
    inputs = [torch.randn(batch_size, dim) for dim in input_dims]
    mmask = torch.tensor(
        [
            [1, 1, 1, 1],
            [1, 1, 0, 1],
            [1, 0, 1, 1],
            [1, 0, 0, 1],
            [1, 1, 1, 0],
            [1, 1, 0, 0],
        ],
        dtype=torch.bool,
    )

    tokens = torch.stack(
        [encoder(x, mmask[:, i]) for i, (encoder, x) in enumerate(zip(encoders, inputs))],
        dim=1,
    )
    fused = tokens.max(dim=1).values

    assert tokens.shape == (batch_size, 4, 512)
    assert fused.shape == (batch_size, 512)
    assert torch.equal(tokens[~mmask], torch.zeros_like(tokens[~mmask]))


def _clinical_batch(batch_size: int = 5) -> torch.Tensor:
    continuous = torch.linspace(-1.0, 1.0, batch_size).unsqueeze(1)
    categorical = torch.stack(
        [torch.arange(batch_size) % cardinality for cardinality in (2, 3, 4, 2, 3, 4, 2, 3, 4)],
        dim=1,
    ).float()
    return torch.cat((continuous, categorical), dim=1)


def test_clinical_transformer_shape_and_exact_zero_mask() -> None:
    torch.manual_seed(17)
    encoder = ClinicalFTTransformer(
        (2, 3, 4, 2, 3, 4, 2, 3, 4),
        d_token=16,
        n_heads=4,
        n_layers=1,
        ff_dim=32,
        dropout=0.0,
    ).eval()
    mask = torch.tensor([True, False, True, False, True])

    output = encoder(_clinical_batch(), mask)

    assert output.shape == (5, 512)
    assert torch.isfinite(output).all()
    assert torch.equal(output[~mask], torch.zeros_like(output[~mask]))


def test_clinical_transformer_ignores_nan_rows_when_missing() -> None:
    encoder = ClinicalFTTransformer(
        (2, 3, 4, 2, 3, 4, 2, 3, 4),
        d_token=16,
        n_heads=4,
        n_layers=1,
        ff_dim=32,
        dropout=0.0,
    ).eval()
    x = _clinical_batch(3)
    x[1] = float("nan")

    output = encoder(x, torch.tensor([True, False, True]))

    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[1]) == 0


def test_clinical_transformer_rejects_out_of_range_category() -> None:
    encoder = ClinicalFTTransformer(
        (2, 3, 4, 2, 3, 4, 2, 3, 4),
        d_token=16,
        n_heads=4,
        n_layers=1,
        ff_dim=32,
    ).eval()
    x = _clinical_batch(2)
    x[0, 1] = 2

    with pytest.raises(ValueError, match="zero-based"):
        encoder(x, torch.ones(2, dtype=torch.bool))


class _FakeGATConv(nn.Module):
    """Shape-compatible test double; real message passing belongs to PyG's tests."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        heads: int,
        concat: bool,
        **_: object,
    ) -> None:
        super().__init__()
        width = out_channels * heads if concat else out_channels
        self.projection = nn.Linear(in_channels, width)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        assert edge_index.shape[0] == 2
        return self.projection(x)


def test_mrna_pathway_gat_contract_without_requiring_pyg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(encoder_module, "GATConv", _FakeGATConv)
    edge_index = torch.stack(
        (
            torch.arange(encoder_module.mRNAPathwayGAT.NUM_GENES - 1),
            torch.arange(1, encoder_module.mRNAPathwayGAT.NUM_GENES),
        )
    )
    gene_to_pathway = torch.zeros(encoder_module.mRNAPathwayGAT.NUM_GENES, 4)
    gene_to_pathway[
        torch.arange(encoder_module.mRNAPathwayGAT.NUM_GENES), torch.arange(1_000) % 4
    ] = 1
    encoder = encoder_module.mRNAPathwayGAT(
        edge_index,
        gene_to_pathway,
        node_dim=4,
        gat_hidden_dim=3,
        gat_out_dim=8,
        heads=2,
        attention_hidden_dim=4,
        dropout=0.0,
    ).eval()
    x = torch.randn(3, 1_000)
    x[1] = float("nan")
    mask = torch.tensor([True, False, True])

    output = encoder(x, mask)

    assert output.shape == (3, 512)
    assert torch.isfinite(output).all()
    assert torch.equal(output[~mask], torch.zeros_like(output[~mask]))
    assert encoder.pathway_pooling_weights.is_sparse

    gene_embeddings = torch.randn(2, 1_000, 8)
    normalized_membership = gene_to_pathway / gene_to_pathway.sum(dim=0, keepdim=True)
    expected = torch.einsum("gp,bgd->bpd", normalized_membership, gene_embeddings)
    actual = encoder._pool_pathways(gene_embeddings)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_mirna_latent_transformer_shape_mask_and_gradient_contract() -> None:
    torch.manual_seed(23)
    encoder = miRNALatentTransformer(
        d_token=8,
        num_latents=4,
        n_heads=2,
        n_self_layers=1,
        ff_dim=16,
        dropout=0.0,
    ).eval()
    x = torch.randn(3, miRNALatentTransformer.NUM_FEATURES, requires_grad=True)
    mask = torch.tensor([True, False, True])

    output = encoder(x, mask)
    output.sum().backward()

    assert output.shape == (3, 512)
    assert torch.isfinite(output).all()
    assert torch.equal(output[~mask], torch.zeros_like(output[~mask]))
    assert x.grad is not None
    assert torch.equal(x.grad[~mask], torch.zeros_like(x.grad[~mask]))
    assert torch.count_nonzero(x.grad[mask]) > 0


def _cnv_metadata() -> tuple[torch.Tensor, torch.Tensor]:
    chromosome_ids = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2, 23, 23, 23, 23])
    gene_positions = torch.tensor(
        [10, 20, 30, 40, 5, 15, 25, 35, 100, 200, 300, 400],
        dtype=torch.float32,
    )
    return chromosome_ids, gene_positions


def test_cnv_chromosome_transformer_shape_metadata_and_exact_zero_mask() -> None:
    torch.manual_seed(29)
    chromosome_ids, gene_positions = _cnv_metadata()
    encoder = CNVChromosomeTransformer(
        num_genes=12,
        chromosome_ids=chromosome_ids,
        gene_positions=gene_positions,
        d_token=8,
        n_heads=2,
        n_layers=1,
        ff_dim=16,
        dropout=0.0,
    ).eval()
    x = torch.tensor(
        [
            [-2, -1, 0, 1, 2, 0, 0, 1, -1, 0, 1, 2],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [2, 1, 0, -1, -2, 1, 0, -1, 2, 1, 0, -1],
        ],
        dtype=torch.float32,
    )
    x[1] = float("nan")
    mask = torch.tensor([True, False, True])

    output = encoder(x, mask)

    assert output.shape == (3, 512)
    assert torch.isfinite(output).all()
    assert torch.equal(output[~mask], torch.zeros_like(output[~mask]))
    assert encoder.chromosome_labels.tolist() == [1, 2, 23]
    assert encoder.normalized_gene_positions.min().item() == pytest.approx(-1.0)
    assert encoder.normalized_gene_positions.max().item() == pytest.approx(1.0)


def test_cnv_chromosome_transformer_rejects_unknown_copy_state() -> None:
    chromosome_ids, gene_positions = _cnv_metadata()
    encoder = CNVChromosomeTransformer(
        num_genes=12,
        chromosome_ids=chromosome_ids,
        gene_positions=gene_positions,
        d_token=8,
        n_heads=2,
        n_layers=1,
        ff_dim=16,
    ).eval()
    x = torch.zeros(2, 12)
    x[0, 3] = 3

    with pytest.raises(ValueError, match=r"\[-2, 2\]"):
        encoder(x, torch.ones(2, dtype=torch.bool))


def test_cnv_chromosome_pooled_attention_is_masked_and_differentiable() -> None:
    torch.manual_seed(31)
    chromosome_ids, gene_positions = _cnv_metadata()
    encoder = CNVChromosomeTransformer(
        num_genes=12,
        chromosome_ids=chromosome_ids,
        gene_positions=gene_positions,
        d_token=8,
        n_heads=2,
        n_layers=1,
        ff_dim=16,
        dropout=0.0,
        attention_scope="chromosome",
    ).eval()
    x = torch.zeros(3, 12)
    mask = torch.tensor([True, False, True])

    output = encoder(x, mask)
    output.sum().backward()

    assert output.shape == (3, 512)
    assert torch.equal(output[~mask], torch.zeros_like(output[~mask]))
    assert encoder.copy_state_embedding.weight.grad is not None
    assert torch.count_nonzero(encoder.copy_state_embedding.weight.grad) > 0
    assert encoder.num_chromosomes == 3
