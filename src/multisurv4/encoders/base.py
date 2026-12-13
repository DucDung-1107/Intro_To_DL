"""Shared encoder abstractions for the four-modality MultiSurv model.

Every encoder emits a non-negative tensor of shape ``[batch_size, 512]``.
Rows whose modality is unavailable are guaranteed to be exactly zero before
they reach TokenizedInterFusion or the final element-wise hard-max fusion.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    from torch_geometric.nn import GATConv
except ModuleNotFoundError:  # Optional dependency; required only by mRNAPathwayGAT.
    GATConv = None  # type: ignore[assignment,misc]


class _SingleSampleBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d that remains defined for one available sample.

    A minibatch can contain many patients but only one patient with a given
    modality. Standard ``BatchNorm1d`` raises in that case during training.
    Falling back to stored running statistics is deterministic and prevents a
    rare availability pattern from crashing an otherwise valid training run.
    For two or more samples this class is identical to ``nn.BatchNorm1d``.
    """

    def forward(self, x: Tensor) -> Tensor:
        if self.training and x.ndim == 2 and x.shape[0] == 1:
            return F.batch_norm(
                x,
                self.running_mean,
                self.running_var,
                self.weight,
                self.bias,
                training=False,
                momentum=0.0,
                eps=self.eps,
            )
        return super().forward(x)


class BaseEncoder(nn.Module, ABC):
    """Base class for a modality-specific encoder.

    Child classes implement :meth:`encode` and return one hidden vector per
    *available* patient. This class owns the common terminal adapter and all
    missing-modality handling.

    Parameters
    ----------
    hidden_dim:
        Width returned by the child encoder before the common adapter.

    Notes
    -----
    ``availability_mask`` must have shape ``[B]`` or ``[B, 1]``. For the
    notebook's multimodal mask ``mmask`` of shape ``[B, 4]``, call each branch
    with its own column, for example ``encoder(x, mmask[:, modality_index])``.

    The default input selector supports tensors whose first dimension is the
    patient batch. A future graph encoder with a custom batched object can
    override :meth:`select_available_inputs` without changing the masking or
    terminal-adapter contract.
    """

    OUTPUT_DIM = 512

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        if not isinstance(hidden_dim, int) or isinstance(hidden_dim, bool) or hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be a positive integer, got {hidden_dim!r}.")

        self.hidden_dim = hidden_dim
        self.terminal_adapter = nn.Sequential(
            nn.Linear(hidden_dim, self.OUTPUT_DIM),
            _SingleSampleBatchNorm1d(self.OUTPUT_DIM),
            nn.ReLU(),
        )

    @abstractmethod
    def encode(self, x: Tensor) -> Tensor:
        """Return hidden representations with shape ``[B_available, hidden_dim]``."""

    def select_available_inputs(
        self,
        x: Tensor,
        available_indices: Tensor,
        batch_size: int,
    ) -> Tensor:
        """Select available patients from a tensor input.

        Override this hook for a non-tensor graph container. Static graph
        topology should remain an attribute of the child encoder rather than
        being duplicated in every patient input.
        """

        if not isinstance(x, Tensor):
            raise TypeError(
                "The default BaseEncoder selector expects a torch.Tensor. "
                "Override select_available_inputs() for a custom graph batch."
            )
        if x.ndim == 0 or x.shape[0] != batch_size:
            actual = tuple(x.shape) if x.ndim > 0 else ()
            raise ValueError(
                f"x must have batch size {batch_size} in dimension 0; got shape {actual}."
            )
        if x.device != available_indices.device:
            raise RuntimeError(
                "Input and encoder must be on the same device; "
                f"x is on {x.device}, encoder is on {available_indices.device}."
            )
        return x.index_select(0, available_indices)

    @staticmethod
    def _normalize_mask(availability_mask: Tensor, device: torch.device) -> Tensor:
        mask = torch.as_tensor(availability_mask, device=device)
        if mask.ndim == 2 and mask.shape[1] == 1:
            mask = mask[:, 0]
        if mask.ndim != 1:
            raise ValueError(
                "availability_mask must have shape [batch_size] or [batch_size, 1]; "
                f"got {tuple(mask.shape)}."
            )
        if mask.numel() == 0:
            raise ValueError("availability_mask cannot describe an empty batch.")
        if mask.dtype != torch.bool:
            is_binary = torch.logical_or(mask == 0, mask == 1).all()
            if not bool(is_binary.item()):
                raise ValueError("availability_mask may contain only boolean or binary 0/1 values.")
            mask = mask.to(dtype=torch.bool)
        return mask

    def _zero_output(self, batch_size: int) -> Tensor:
        # Keep an all-missing branch connected to the graph with a zero
        # derivative, so a full multimodal loss can still call backward().
        weight = self.terminal_adapter[0].weight
        return weight.new_zeros((batch_size, self.OUTPUT_DIM)) + weight.sum() * 0.0

    def forward(self, x: Tensor, availability_mask: Tensor) -> Tensor:
        """Encode one modality and enforce the exact-zero missingness contract.

        Only available patients enter the child backbone or BatchNorm layers.
        The adapted representations are then scattered back into a full batch.
        A final ``masked_fill`` provides a second, explicit guarantee that a
        missing row cannot leak bias into downstream hard-max fusion.
        """

        parameter_device = self.terminal_adapter[0].weight.device
        mask = self._normalize_mask(availability_mask, parameter_device)
        batch_size = mask.shape[0]
        available_indices = mask.nonzero(as_tuple=False).flatten()

        if available_indices.numel() == 0:
            return self._zero_output(batch_size)

        available_x = self.select_available_inputs(x, available_indices, batch_size)
        hidden = self.encode(available_x)

        if not isinstance(hidden, Tensor):
            raise TypeError(f"encode() must return a torch.Tensor, got {type(hidden).__name__}.")
        expected_shape = (available_indices.numel(), self.hidden_dim)
        if hidden.ndim != 2 or tuple(hidden.shape) != expected_shape:
            raise ValueError(
                "encode() returned an invalid shape: expected "
                f"{expected_shape}, got {tuple(hidden.shape)}."
            )
        if not hidden.is_floating_point():
            raise TypeError("encode() must return a floating-point tensor.")

        adapted = self.terminal_adapter(hidden)
        output = adapted.new_zeros((batch_size, self.OUTPUT_DIM))
        output = output.index_copy(0, available_indices, adapted)
        output = output.masked_fill(~mask[:, None], 0.0)

        if output.shape != (batch_size, self.OUTPUT_DIM):  # defensive invariant
            raise RuntimeError(f"Unexpected encoder output shape {tuple(output.shape)}.")
        return output


class VanillaMLPEncoder(BaseEncoder):
    """E0 control encoder for continuous or pre-embedded tabular features.

    The backbone follows ``Linear -> BatchNorm -> ReLU -> Dropout`` for every
    hidden layer. The inherited terminal adapter then maps the final hidden
    width to the mandatory 512-dimensional MultiSurv representation.

    Parameters
    ----------
    input_dim:
        Number of scalar input features.
    hidden_dims:
        Width of each MLP block. An empty sequence uses the input vector as the
        hidden representation and applies only the terminal adapter.
    dropout:
        Dropout probability used after every hidden activation.

    Important
    ---------
    Categorical clinical variables and categorical CNV states should be
    embedded before this class, or handled by a modality-specific child class.
    This E0 implementation intentionally assumes a floating-point matrix
    ``[batch_size, input_dim]``.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (512, 512),
        dropout: float = 0.2,
    ) -> None:
        if not isinstance(input_dim, int) or isinstance(input_dim, bool) or input_dim <= 0:
            raise ValueError(f"input_dim must be a positive integer, got {input_dim!r}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}.")

        widths = tuple(hidden_dims)
        if any(
            not isinstance(width, int) or isinstance(width, bool) or width <= 0 for width in widths
        ):
            raise ValueError(f"All hidden_dims must be positive integers, got {widths!r}.")

        final_hidden_dim = widths[-1] if widths else input_dim
        super().__init__(hidden_dim=final_hidden_dim)
        self.input_dim = input_dim
        self.hidden_dims = widths
        self.dropout_probability = float(dropout)

        layers: list[nn.Module] = []
        in_features = input_dim
        for out_features in widths:
            layers.extend(
                [
                    nn.Linear(in_features, out_features),
                    _SingleSampleBatchNorm1d(out_features),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_features = out_features
        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()

    def encode(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"VanillaMLPEncoder expects shape [B, {self.input_dim}], got {tuple(x.shape)}."
            )
        if not x.is_floating_point():
            raise TypeError(
                "VanillaMLPEncoder expects floating-point features; embed or cast categorical "
                f"inputs first (received dtype={x.dtype})."
            )
        return self.backbone(x)


class ClinicalFTTransformer(BaseEncoder):
    """FT-Transformer-style encoder for one continuous and nine categorical fields.

    Expected input
    --------------
    ``x`` is a floating-point tensor of shape ``[B, 10]``. Column 0 is the
    normalized continuous feature. Columns 1--9 contain zero-based integer
    category IDs. ``availability_mask`` is ``[B]`` or ``[B, 1]``. The public
    :meth:`forward` method always returns ``[B, 512]``.

    Parameters
    ----------
    categorical_cardinalities:
        Number of valid categories for each of the nine categorical columns.
        Unknown/missing values should be assigned an explicit category during
        preprocessing and included in the corresponding cardinality.
    d_token:
        Token width and hidden width consumed by the common terminal adapter.
    n_heads, n_layers, ff_dim, dropout:
        TransformerEncoder configuration.
    """

    NUM_CONTINUOUS = 1
    NUM_CATEGORICAL = 9
    NUM_FEATURES = NUM_CONTINUOUS + NUM_CATEGORICAL

    def __init__(
        self,
        categorical_cardinalities: Sequence[int],
        *,
        d_token: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        cardinalities = tuple(categorical_cardinalities)
        if len(cardinalities) != self.NUM_CATEGORICAL:
            raise ValueError(
                f"Expected {self.NUM_CATEGORICAL} categorical cardinalities, "
                f"got {len(cardinalities)}."
            )
        if any(
            not isinstance(cardinality, int) or isinstance(cardinality, bool) or cardinality <= 0
            for cardinality in cardinalities
        ):
            raise ValueError(
                f"categorical_cardinalities must contain positive integers; got {cardinalities!r}."
            )
        for name, value in {
            "d_token": d_token,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "ff_dim": ff_dim,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if d_token % n_heads != 0:
            raise ValueError(f"d_token ({d_token}) must be divisible by n_heads ({n_heads}).")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}.")

        super().__init__(hidden_dim=d_token)
        self.categorical_cardinalities = cardinalities
        self.d_token = d_token

        offsets = torch.tensor((0, *cardinalities[:-1]), dtype=torch.long).cumsum(0)
        self.register_buffer("category_offsets", offsets, persistent=True)
        self.category_embeddings = nn.Embedding(sum(cardinalities), d_token)

        # A feature-specific affine tokenizer for the continuous value.
        self.continuous_weight = nn.Parameter(torch.empty(self.NUM_CONTINUOUS, d_token))
        self.continuous_bias = nn.Parameter(torch.empty(self.NUM_CONTINUOUS, d_token))
        self.continuous_column_embedding = nn.Parameter(torch.empty(self.NUM_CONTINUOUS, d_token))
        self.categorical_column_embedding = nn.Parameter(torch.empty(self.NUM_CATEGORICAL, d_token))
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))

        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_token),
            enable_nested_tensor=False,
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.category_embeddings.weight, std=0.02)
        nn.init.normal_(self.continuous_weight, std=0.02)
        nn.init.zeros_(self.continuous_bias)
        nn.init.normal_(self.continuous_column_embedding, std=0.02)
        nn.init.normal_(self.categorical_column_embedding, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        # TransformerEncoder clones its seed layer; explicitly break identical
        # initialization across layers, as recommended by PyTorch.
        for parameter in self.transformer.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def encode(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.NUM_FEATURES:
            raise ValueError(
                f"ClinicalFTTransformer expects shape [B, {self.NUM_FEATURES}], "
                f"got {tuple(x.shape)}."
            )
        if not x.is_floating_point():
            raise TypeError(
                "ClinicalFTTransformer expects a floating-point matrix; categorical "
                "columns must still contain zero-based integer IDs."
            )
        if not bool(torch.isfinite(x).all().item()):
            raise ValueError("Available clinical rows must contain only finite values.")

        continuous = x[:, : self.NUM_CONTINUOUS]
        categorical = x[:, self.NUM_CONTINUOUS :]
        if not bool((categorical == categorical.round()).all().item()):
            raise ValueError("Categorical clinical columns must contain integer-valued IDs.")
        categorical_ids = categorical.to(dtype=torch.long)

        lower_ok = categorical_ids >= 0
        upper_bounds = torch.tensor(
            self.categorical_cardinalities,
            device=categorical_ids.device,
            dtype=categorical_ids.dtype,
        )
        upper_ok = categorical_ids < upper_bounds
        if not bool((lower_ok & upper_ok).all().item()):
            raise ValueError(
                "Categorical IDs must be zero-based and smaller than their configured "
                "cardinality. Encode unknown values as a dedicated category."
            )

        continuous_tokens = (
            continuous.unsqueeze(-1) * self.continuous_weight.unsqueeze(0)
            + self.continuous_bias.unsqueeze(0)
            + self.continuous_column_embedding.unsqueeze(0)
        )
        global_category_ids = categorical_ids + self.category_offsets.unsqueeze(0)
        categorical_tokens = self.category_embeddings(
            global_category_ids
        ) + self.categorical_column_embedding.unsqueeze(0)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat((cls, continuous_tokens, categorical_tokens), dim=1)
        return self.transformer(tokens)[:, 0]


class mRNAPathwayGAT(BaseEncoder):
    """Pathway-aware GAT encoder for a fixed 1,000-gene mRNA panel.

    Expected input
    --------------
    ``x`` is a floating-point expression matrix ``[B, 1000]`` whose columns
    follow exactly the same gene order used to create ``edge_index`` and
    ``gene_to_pathway``. ``availability_mask`` is ``[B]`` or ``[B, 1]``. The
    public :meth:`forward` method always returns ``[B, 512]``.

    Graph and pathway priors
    ------------------------
    ``edge_index`` has shape ``[2, E]`` with zero-based gene IDs, using the
    PyTorch Geometric convention. ``gene_to_pathway`` is a non-negative dense
    matrix ``[1000, P]``; binary membership and confidence-weighted membership
    are both supported. Each pathway column must contain at least one gene.

    A shared biological graph is expanded into a disconnected batched graph.
    Gene-specific affine tokenization preserves gene identity, two GAT layers
    exchange information through the PPI/regulatory prior, normalized pathway
    pooling produces ``[B, P, D]``, and learned pathway attention reduces this
    to the hidden vector consumed by :class:`BaseEncoder`.

    Notes
    -----
    This class requires the optional ``torch-geometric`` dependency. Importing
    this module and using the other encoders does not require PyG.
    """

    NUM_GENES = 1_000

    def __init__(
        self,
        edge_index: Tensor,
        gene_to_pathway: Tensor,
        *,
        node_dim: int = 32,
        gat_hidden_dim: int = 32,
        gat_out_dim: int = 64,
        heads: int = 4,
        attention_hidden_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        if GATConv is None:
            raise ImportError(
                "mRNAPathwayGAT requires torch-geometric. Install the project with "
                "its graph extra, for example: pip install -e '.[graph]'"
            )
        for name, value in {
            "node_dim": node_dim,
            "gat_hidden_dim": gat_hidden_dim,
            "gat_out_dim": gat_out_dim,
            "heads": heads,
            "attention_hidden_dim": attention_hidden_dim,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}.")

        edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}.")
        if edge_index.shape[1] == 0:
            raise ValueError("edge_index must contain at least one edge.")
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= self.NUM_GENES:
            raise ValueError(f"edge_index gene IDs must be in [0, {self.NUM_GENES - 1}].")

        gene_to_pathway = torch.as_tensor(gene_to_pathway, dtype=torch.float32)
        if gene_to_pathway.ndim != 2 or gene_to_pathway.shape[0] != self.NUM_GENES:
            raise ValueError(
                "gene_to_pathway must have shape "
                f"[{self.NUM_GENES}, P], got {tuple(gene_to_pathway.shape)}."
            )
        if gene_to_pathway.shape[1] == 0:
            raise ValueError("gene_to_pathway must define at least one pathway.")
        if not bool(torch.isfinite(gene_to_pathway).all().item()):
            raise ValueError("gene_to_pathway must contain only finite values.")
        if bool((gene_to_pathway < 0).any().item()):
            raise ValueError("gene_to_pathway cannot contain negative memberships.")
        pathway_mass = gene_to_pathway.sum(dim=0)
        if bool((pathway_mass <= 0).any().item()):
            raise ValueError("Every pathway must contain at least one gene.")

        super().__init__(hidden_dim=gat_out_dim)
        self.node_dim = node_dim
        self.gat_out_dim = gat_out_dim
        self.num_pathways = int(gene_to_pathway.shape[1])
        self.dropout_probability = float(dropout)
        self.register_buffer("edge_index", edge_index.contiguous(), persistent=True)
        normalized_membership = gene_to_pathway / pathway_mass.unsqueeze(0)
        self.register_buffer(
            "pathway_pooling_weights",
            normalized_membership.to_sparse_coo().coalesce(),
            persistent=True,
        )

        self.gene_expression_weight = nn.Parameter(torch.empty(self.NUM_GENES, node_dim))
        self.gene_embedding = nn.Parameter(torch.empty(self.NUM_GENES, node_dim))
        self.gat_input = GATConv(
            node_dim,
            gat_hidden_dim,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
        )
        self.gat_output = GATConv(
            gat_hidden_dim * heads,
            gat_out_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.node_residual = nn.Linear(node_dim, gat_out_dim, bias=False)
        self.node_norm = nn.LayerNorm(gat_out_dim)
        self.pathway_embedding = nn.Parameter(torch.empty(self.num_pathways, gat_out_dim))
        self.pathway_attention = nn.Sequential(
            nn.Linear(gat_out_dim, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1, bias=False),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.gene_expression_weight, std=0.02)
        nn.init.normal_(self.gene_embedding, std=0.02)
        nn.init.normal_(self.pathway_embedding, std=0.02)

    def _batched_edge_index(self, batch_size: int) -> Tensor:
        num_edges = self.edge_index.shape[1]
        offsets = (
            torch.arange(batch_size, device=self.edge_index.device, dtype=self.edge_index.dtype)
            * self.NUM_GENES
        )
        batched = self.edge_index.unsqueeze(0) + offsets[:, None, None]
        return batched.permute(1, 0, 2).reshape(2, batch_size * num_edges)

    def _pool_pathways(self, gene_embeddings: Tensor) -> Tensor:
        """Sparse Reactome mean pooling from [B,G,D] to [B,P,D]."""

        batch_size, _, embedding_dim = gene_embeddings.shape
        gene_major = gene_embeddings.permute(1, 0, 2).reshape(
            self.NUM_GENES, batch_size * embedding_dim
        )
        pooled = torch.sparse.mm(
            self.pathway_pooling_weights.transpose(0, 1), gene_major
        )
        return pooled.reshape(self.num_pathways, batch_size, embedding_dim).permute(
            1, 0, 2
        )

    def encode(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.NUM_GENES:
            raise ValueError(
                f"mRNAPathwayGAT expects shape [B, {self.NUM_GENES}], got {tuple(x.shape)}."
            )
        if not x.is_floating_point():
            raise TypeError("mRNAPathwayGAT expects floating-point expression values.")
        if not bool(torch.isfinite(x).all().item()):
            raise ValueError("Available mRNA rows must contain only finite values.")

        batch_size = x.shape[0]
        node_tokens = x.unsqueeze(-1) * self.gene_expression_weight.unsqueeze(
            0
        ) + self.gene_embedding.unsqueeze(0)
        flat_nodes = node_tokens.reshape(batch_size * self.NUM_GENES, self.node_dim)
        batched_edges = self._batched_edge_index(batch_size)

        hidden = self.gat_input(flat_nodes, batched_edges)
        hidden = F.elu(hidden)
        hidden = F.dropout(hidden, p=self.dropout_probability, training=self.training)
        hidden = self.gat_output(hidden, batched_edges)
        hidden = hidden + self.node_residual(flat_nodes)
        hidden = self.node_norm(hidden)
        gene_embeddings = hidden.reshape(batch_size, self.NUM_GENES, self.gat_out_dim)

        pathway_embeddings = self._pool_pathways(gene_embeddings)
        pathway_embeddings = pathway_embeddings + self.pathway_embedding.unsqueeze(0)
        attention_logits = self.pathway_attention(pathway_embeddings).squeeze(-1)
        attention_weights = torch.softmax(attention_logits, dim=1)
        return torch.sum(pathway_embeddings * attention_weights.unsqueeze(-1), dim=1)


class _CrossAttentionBlock(nn.Module):
    """Pre-normalized cross-attention followed by a residual feed-forward block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ff_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(d_model)
        self.context_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            d_model,
            n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, latents: Tensor, context: Tensor) -> Tensor:
        queries = self.query_norm(latents)
        keys_and_values = self.context_norm(context)
        attended, _ = self.attention(
            queries,
            keys_and_values,
            keys_and_values,
            need_weights=False,
        )
        latents = latents + self.attention_dropout(attended)
        return latents + self.feed_forward(self.ff_norm(latents))


class miRNALatentTransformer(BaseEncoder):
    """Latent cross-attention encoder for the 1,881-feature miRNA modality.

    Expected input
    --------------
    ``x`` is a finite floating-point tensor with shape ``[B, 1881]`` and
    ``availability_mask`` has shape ``[B]`` or ``[B, 1]``. Feature column order
    must remain fixed across preprocessing, training, and inference. The public
    :meth:`forward` method returns a strictly masked tensor ``[B, 512]``.

    Architecture
    ------------
    Each scalar is converted to a token using a feature-specific value
    projection plus a learned miRNA-identity embedding. A small learned latent
    array queries all 1,881 tokens once. Transformer self-attention is then
    restricted to those latents, reducing the dominant attention interaction
    from quadratic ``O(F^2)`` to cross-attention ``O(F * L)`` plus latent
    self-attention ``O(L^2)``, where ``F=1881`` and ``L=num_latents``.

    The normalized latent mean is passed to the inherited terminal adapter.
    Missing rows are removed before tokenization by :class:`BaseEncoder`, so
    even NaN-filled missing inputs cannot contaminate attention or normalization.
    """

    NUM_FEATURES = 1_881

    def __init__(
        self,
        *,
        d_token: int = 64,
        num_latents: int = 32,
        n_heads: int = 4,
        n_self_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        for name, value in {
            "d_token": d_token,
            "num_latents": num_latents,
            "n_heads": n_heads,
            "n_self_layers": n_self_layers,
            "ff_dim": ff_dim,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if d_token % n_heads != 0:
            raise ValueError(f"d_token ({d_token}) must be divisible by n_heads ({n_heads}).")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}.")

        super().__init__(hidden_dim=d_token)
        self.d_token = d_token
        self.num_latents = num_latents

        # The scalar value and biological feature identity are represented
        # separately. This assumes a canonical, versioned miRNA column order.
        self.feature_value_weight = nn.Parameter(torch.empty(self.NUM_FEATURES, d_token))
        self.feature_identity_embedding = nn.Parameter(torch.empty(self.NUM_FEATURES, d_token))
        self.latent_queries = nn.Parameter(torch.empty(num_latents, d_token))
        self.cross_attention = _CrossAttentionBlock(d_token, n_heads, ff_dim, dropout)

        latent_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.latent_transformer = nn.TransformerEncoder(
            latent_layer,
            num_layers=n_self_layers,
            norm=nn.LayerNorm(d_token),
            enable_nested_tensor=False,
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.feature_value_weight, std=0.02)
        nn.init.normal_(self.feature_identity_embedding, std=0.02)
        nn.init.normal_(self.latent_queries, std=0.02)
        # TransformerEncoder clones the seed layer. Reinitializing each matrix
        # independently avoids identical initial weights across latent layers.
        for parameter in self.latent_transformer.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def encode(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.NUM_FEATURES:
            raise ValueError(
                f"miRNALatentTransformer expects shape [B, {self.NUM_FEATURES}], "
                f"got {tuple(x.shape)}."
            )
        if not x.is_floating_point():
            raise TypeError("miRNALatentTransformer expects floating-point miRNA values.")
        if not bool(torch.isfinite(x).all().item()):
            raise ValueError("Available miRNA rows must contain only finite values.")

        feature_tokens = x.unsqueeze(-1) * self.feature_value_weight.unsqueeze(
            0
        ) + self.feature_identity_embedding.unsqueeze(0)
        latents = self.latent_queries.unsqueeze(0).expand(x.shape[0], -1, -1)
        latents = self.cross_attention(latents, feature_tokens)
        latents = self.latent_transformer(latents)
        return latents.mean(dim=1)


class CNVChromosomeTransformer(BaseEncoder):
    """Chromosome-aware Transformer encoder for discrete gene-level CNV states.

    Expected input
    --------------
    ``x`` has shape ``[B, num_genes]`` and contains integer-valued copy-number
    states. With the defaults, valid states are ``{-2, -1, 0, 1, 2}``.
    Floating-point tensors are accepted only when every available value is an
    exact integer. ``availability_mask`` is ``[B]`` or ``[B, 1]``. The public
    :meth:`forward` method always returns a strictly masked ``[B, 512]`` tensor.

    Injecting chromosome metadata
    -----------------------------
    At initialization, pass ``chromosome_ids[g]`` and genomic
    ``gene_positions[g]`` for every gene in the exact same order as the CNV
    matrix columns. Chromosome labels may be any non-negative integers (for
    example 1--22, 23=X, 24=Y); they are remapped internally to contiguous
    embedding IDs. Positions may be base-pair coordinates or stable within-
    chromosome ranks and are normalized separately within each chromosome.

    Each gene token is the sum of four terms: copy-state embedding, gene-
    identity embedding, chromosome embedding, and an MLP projection of the
    normalized within-chromosome position. A learned ``[CLS]`` token is
    prepended, TransformerEncoder blocks process the sequence, and the final
    ``[CLS]`` representation enters the common terminal adapter. With
    ``attention_scope="chromosome"``, learned attention first pools the gene
    tokens into one token per chromosome before global self-attention. This
    preserves gene/state/position information while reducing the quadratic
    sequence from roughly 2,000 genes to roughly 25 chromosome tokens.

    Notes
    -----
    Full attention is quadratic in ``num_genes`` and is retained for small-panel
    compatibility. For approximately 2,000 genes, use
    ``attention_scope="chromosome"`` for the scalable biological hierarchy.
    """

    def __init__(
        self,
        num_genes: int,
        chromosome_ids: Tensor,
        gene_positions: Tensor,
        *,
        num_copy_states: int = 5,
        copy_state_min: int = -2,
        d_token: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.1,
        attention_scope: str = "full",
    ) -> None:
        for name, value in {
            "num_genes": num_genes,
            "num_copy_states": num_copy_states,
            "d_token": d_token,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "ff_dim": ff_dim,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if not isinstance(copy_state_min, int) or isinstance(copy_state_min, bool):
            raise ValueError(f"copy_state_min must be an integer, got {copy_state_min!r}.")
        if d_token % n_heads != 0:
            raise ValueError(f"d_token ({d_token}) must be divisible by n_heads ({n_heads}).")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout!r}.")
        if attention_scope not in {"full", "chromosome"}:
            raise ValueError(
                "attention_scope must be either 'full' or 'chromosome', "
                f"got {attention_scope!r}."
            )

        chromosome_ids = torch.as_tensor(chromosome_ids)
        if chromosome_ids.ndim != 1 or chromosome_ids.numel() != num_genes:
            raise ValueError(
                f"chromosome_ids must have shape [{num_genes}], got {tuple(chromosome_ids.shape)}."
            )
        if chromosome_ids.is_floating_point():
            if not bool(torch.isfinite(chromosome_ids).all().item()):
                raise ValueError("chromosome_ids must contain only finite values.")
            if not bool((chromosome_ids == chromosome_ids.round()).all().item()):
                raise ValueError("chromosome_ids must contain integer-valued labels.")
        chromosome_ids = chromosome_ids.to(dtype=torch.long)
        if bool((chromosome_ids < 0).any().item()):
            raise ValueError("chromosome_ids cannot contain negative labels.")
        chromosome_labels, encoded_chromosomes = torch.unique(
            chromosome_ids,
            sorted=True,
            return_inverse=True,
        )

        gene_positions = torch.as_tensor(gene_positions, dtype=torch.float32)
        if gene_positions.ndim != 1 or gene_positions.numel() != num_genes:
            raise ValueError(
                f"gene_positions must have shape [{num_genes}], got {tuple(gene_positions.shape)}."
            )
        if not bool(torch.isfinite(gene_positions).all().item()):
            raise ValueError("gene_positions must contain only finite values.")
        normalized_positions = self._normalize_positions(
            gene_positions,
            encoded_chromosomes,
            int(chromosome_labels.numel()),
        )

        super().__init__(hidden_dim=d_token)
        self.num_genes = num_genes
        self.num_copy_states = num_copy_states
        self.copy_state_min = copy_state_min
        self.d_token = d_token
        self.attention_scope = attention_scope
        self.num_chromosomes = int(chromosome_labels.numel())
        self.register_buffer("chromosome_ids", encoded_chromosomes, persistent=True)
        self.register_buffer("chromosome_labels", chromosome_labels, persistent=True)
        self.register_buffer(
            "normalized_gene_positions",
            normalized_positions,
            persistent=True,
        )

        self.copy_state_embedding = nn.Embedding(num_copy_states, d_token)
        self.gene_identity_embedding = nn.Embedding(num_genes, d_token)
        self.chromosome_embedding = nn.Embedding(int(chromosome_labels.numel()), d_token)
        self.position_projection = nn.Sequential(
            nn.Linear(1, d_token),
            nn.GELU(),
            nn.Linear(d_token, d_token),
        )
        self.token_norm = nn.LayerNorm(d_token)
        self.token_dropout = nn.Dropout(dropout)
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        self.chromosome_summary_embedding = nn.Parameter(
            torch.empty(self.num_chromosomes, d_token)
        )
        self.chromosome_pool_score = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.Linear(d_token, 1, bias=False),
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_token),
            enable_nested_tensor=False,
        )
        self._reset_parameters()

    @staticmethod
    def _normalize_positions(
        positions: Tensor,
        chromosome_ids: Tensor,
        num_chromosomes: int,
    ) -> Tensor:
        """Map coordinates to [-1, 1] independently for each chromosome."""

        normalized = torch.zeros_like(positions)
        for chromosome_id in range(num_chromosomes):
            mask = chromosome_ids == chromosome_id
            chromosome_positions = positions[mask]
            minimum = chromosome_positions.min()
            span = chromosome_positions.max() - minimum
            if bool((span > 0).item()):
                normalized[mask] = 2.0 * (chromosome_positions - minimum) / span - 1.0
            else:
                normalized[mask] = 0.0
        return normalized.unsqueeze(-1)

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.copy_state_embedding.weight, std=0.02)
        nn.init.normal_(self.gene_identity_embedding.weight, std=0.02)
        nn.init.normal_(self.chromosome_embedding.weight, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.chromosome_summary_embedding, std=0.02)
        nn.init.xavier_uniform_(self.chromosome_pool_score[1].weight)
        for parameter in self.transformer.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def encode(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.num_genes:
            raise ValueError(
                f"CNVChromosomeTransformer expects shape [B, {self.num_genes}], "
                f"got {tuple(x.shape)}."
            )
        if x.is_floating_point():
            if not bool(torch.isfinite(x).all().item()):
                raise ValueError("Available CNV rows must contain only finite values.")
            if not bool((x == x.round()).all().item()):
                raise ValueError("CNV copy-number states must be integer-valued.")
        elif x.dtype == torch.bool:
            raise TypeError("CNV copy-number states cannot use boolean dtype.")

        copy_state_ids = x.to(dtype=torch.long) - self.copy_state_min
        if bool(((copy_state_ids < 0) | (copy_state_ids >= self.num_copy_states)).any().item()):
            maximum = self.copy_state_min + self.num_copy_states - 1
            raise ValueError(f"CNV states must be in [{self.copy_state_min}, {maximum}].")

        gene_ids = torch.arange(self.num_genes, device=x.device)
        static_tokens = (
            self.gene_identity_embedding(gene_ids)
            + self.chromosome_embedding(self.chromosome_ids)
            + self.position_projection(self.normalized_gene_positions)
        )
        tokens = self.copy_state_embedding(copy_state_ids) + static_tokens.unsqueeze(0)
        tokens = self.token_dropout(self.token_norm(tokens))
        if self.attention_scope == "chromosome":
            pool_logits = self.chromosome_pool_score(tokens).squeeze(-1)
            chromosome_tokens = []
            for chromosome_id in range(self.num_chromosomes):
                chromosome_mask = self.chromosome_ids == chromosome_id
                weights = torch.softmax(pool_logits[:, chromosome_mask], dim=1)
                pooled = torch.sum(
                    tokens[:, chromosome_mask] * weights.unsqueeze(-1), dim=1
                )
                chromosome_tokens.append(pooled)
            tokens = torch.stack(chromosome_tokens, dim=1)
            tokens = tokens + self.chromosome_summary_embedding.unsqueeze(0)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        return self.transformer(tokens)[:, 0]
