"""
The library size of each cell: the one place where it is chosen and checked.

The mesor ``a_0`` of a gene is a log fraction of the WHOLE transcriptome, so the library
size has to be the genome wide one. The sum over a few modelled genes is about 1000 times
smaller and changes with the phase. Nothing crashes when it is used by mistake: the results
look plausible and are wrong. Every function that needs a library size therefore calls
:func:`library_size`, which refuses that sum.
"""

import numpy as np

# Below this an AnnData is a panel or a gene subset, not a transcriptome (the smallest
# genome wide dataset of the paper, Drosophila, has 5639 genes).
MIN_GENOME_GENES = 5000
# Largest share of the library the modelled genes can hold. Published fits: at most 0.05 in
# mouse and 0.16 in Drosophila. The sum over the modelled genes themselves has share 1.
MAX_MODELLED_SHARE = 0.5
# Largest ratio between the library sizes given to a fitted model and those of its fit.
MAX_SCALE_RATIO = 3.0

_HELP = (
    "Pass the genome wide library size of each cell (counts=... or library_size_vec=...); "
    "for a simulation that is np.full(n_cells, seq_depth)."
)


def library_size(adata, given=None, *, layer=None, genes=None, fitted=None, context=""):
    """
    Genome wide library size per cell, from the first of these that is available:

    1. ``given``, what the caller passed;
    2. ``fitted``, the one the model was fitted with, if it has one value per cell of
       ``adata``;
    3. the sum of ``layer`` over all genes of ``adata``, only if those are a whole genome
       (at least ``MIN_GENOME_GENES``).

    Args:
        adata: The cells.
        given: One value per cell, or None.
        layer: Layer with the counts. None is ``adata.X``.
        genes: The modelled genes, to check their share of the library.
        fitted: ``model.counts`` of a fitted model, or None.
        context: Name of the calling function, for the messages.

    Returns:
        1D array, one value per cell.

    Raises:
        ValueError: if the library size is missing, or cannot be the genome wide one.
    """
    where = f"{context}: " if context else ""
    if fitted is not None:
        if hasattr(fitted, "detach"):
            fitted = fitted.detach().cpu().numpy()
        fitted = np.asarray(fitted).reshape(-1)

    if given is not None:
        lib = np.asarray(given).reshape(-1)
        if len(lib) != adata.n_obs:
            raise ValueError(
                f"{where}{len(lib)} library sizes for {adata.n_obs} cells."
            )
        if not np.all(np.isfinite(lib)) or np.any(lib < 0):
            raise ValueError(f"{where}library sizes must be finite and not negative.")
        if fitted is not None and len(fitted) == len(lib):
            _check_scale(lib, fitted, where)
    elif fitted is not None and len(fitted) == adata.n_obs:
        lib = fitted
    else:
        lib = layer_sum(adata, layer)
        if adata.n_vars < MIN_GENOME_GENES:
            raise ValueError(
                f"{where}no library size was given, and adata has only {adata.n_vars} "
                f"genes (fewer than {MIN_GENOME_GENES}), so their sum (median "
                f"{np.median(lib):.0f}) is not the genome wide library size. {_HELP}"
            )

    if genes is not None:
        _check_share(adata, lib, layer, genes, where)
    return lib


def layer_sum(adata, layer=None, genes=None):
    """Counts per cell in ``layer`` (None: ``adata.X``), over all genes or ``genes``."""
    if genes is not None:
        adata = adata[:, list(genes)]
    raw = adata.X if layer is None else adata.layers[layer]
    return np.asarray(raw.sum(axis=1)).reshape(-1)


def _check_share(adata, lib, layer, genes, where):
    genes = [g for g in genes if g in adata.var_names]
    modelled, total = float(layer_sum(adata, layer, genes).sum()), float(lib.sum())
    if modelled > MAX_MODELLED_SHARE * total:
        raise ValueError(
            f"{where}the {len(genes)} modelled genes hold {modelled / max(total, 1e-12):.0%}"
            " of the library size, so this is the sum over a gene panel and not the genome "
            f"wide library size. {_HELP}"
        )


def _check_scale(lib, fitted, where):
    new, old = float(np.median(lib)), float(np.median(fitted))
    if min(new, old) > 0 and max(new / old, old / new) > MAX_SCALE_RATIO:
        raise ValueError(
            f"{where}the library sizes given (median {new:.0f}) are on another scale than "
            f"those the model was fitted with (median {old:.0f}). The data and its twin "
            "must use the same ones."
        )


def check_library_size_fallback(
    adata, layer=None, min_genes=None, min_median_counts=None, context=""
):
    """Old name of :func:`library_size` without a given one. The thresholds are ignored."""
    return library_size(adata, layer=layer, context=context)
