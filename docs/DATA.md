# Data and provenance

The reproduction starts from the exact processed datasets consumed by the final experiments. It does not fetch mutable web datasets or regenerate train/test splits. Sixteen gzip-compressed CSVs are included under `data/processed`. Their decompressed SHA-256 hashes, sizes in rows and column names are recorded in `configs/experiment.json`. `python -m thesis_repro.pipeline prepare` checks the compressed and decompressed hashes.

| Files | Content |
| --- | --- |
| `allostery`, `mcsa`, `aav`, `meltome` | Final target datasets and recorded partitions |
| `meltome_scaling` | Meltome with nested 20% and 50% training subsets of `mixed` |
| `ss3_excluding_*` | Four target-specific SS3 donor datasets |
| `meltome_excluding_aav` | Meltome donor dataset for AAV |
| `shuffled_*` | Six exact donor-label permutations used by the final controls |

The filenames are English aliases. The decompressed file contents are unchanged. Input columns retained by the original data processing remain present, but only the splits enumerated by the executable manifest are scheduled. `seed` in result tables denotes a subset draw; it is not the training seed.

The collection includes all final processed inputs. Some upstream FASTA files for SS3 and a raw Meltome split CSV were not present in the experiment archive. Accordingly, reproducing preprocessing from raw public data is outside this release's boundary. It is not needed to rerun the final experiments from these exact processed inputs.

## Sources and attribution

- Allostery: [AlloBench](https://github.com/djmaity/allobench), Dibyajyoti Maity and collaborators. The repository's MIT notice is included in `licenses/AlloBench-MIT.txt`.
- Catalytic residues: the [M-CSA API](https://www.ebi.ac.uk/thornton-srv/m-csa/download/) and UniProt sequences. M-CSA distributes its data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- AAV: the [FLIP AAV splits](https://github.com/J-SNACKKB/FLIP/blob/main/splits/aav/README.md), derived from Bryant et al., *Deep diversification of an AAV capsid protein by machine learning*, Nature Biotechnology (2021), DOI [10.1038/s41587-020-00793-4](https://doi.org/10.1038/s41587-020-00793-4).
- Meltome: the [FLIP Meltome splits](https://github.com/J-SNACKKB/FLIP/blob/main/splits/meltome/README.md), derived from Jarzab et al., *Meltome atlas—thermal proteome stability across the tree of life*, Nature Methods (2020), DOI [10.1038/s41592-020-0801-4](https://doi.org/10.1038/s41592-020-0801-4).
- SS3: the [FLIP secondary-structure data](https://github.com/J-SNACKKB/FLIP/blob/main/splits/secondary_structure/README.md), with the original NetSurfP-2.0, ProtTrans and CASP sources cited there.

FLIP identifies its modified AAV, Meltome and secondary-structure datasets as AFL-3.0. The license is included in `licenses/AFL-3.0.txt`. This release contains processed derivatives: filtering, target/donor deduplication, window metadata where applicable, frozen partition assignments and explicitly named shuffled-label copies. Original dataset attribution and licenses apply to those derivatives; the software license does not replace them.

## Reference values

`data/reference` contains only the final main results, shuffled sentinels, SSE probes and summary tables used for validation. English column values replace Italian task names; original numerical precision is retained. The reference manifest contains both release hashes and source-CSV hashes. `data/provenance.json` identifies the source commit and hashes of the selected run metadata.

Checkpoint weights and embeddings are generated artifacts. They are not included in Git. The full pipeline creates them from the packaged datasets and the pinned pretrained model.
