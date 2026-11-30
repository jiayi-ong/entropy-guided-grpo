# zoo.data provenance

Dataset: UCI Machine Learning Repository, *Zoo* (Forsyth, 1990), DOI 10.24432/C5R59V,
licensed CC BY 4.0. https://archive.ics.uci.edu/dataset/111/zoo

**Important:** the UCI site was not reachable from the environment that built this repo.
This `zoo.data` was reconstructed in the original UCI format (name, 16 attributes, class
1-7) from the copy of the same dataset bundled with the R package `mlbench` (`Zoo.rda`,
github.com/cran/mlbench). Duplicate R row names `frog.1`/`frog.2` were restored to `frog`.

SHA-256 of this file: cddc71c26ab9bc82795b8f4ff114cade41885d92720c6af29ffb69bcf73f0315

TODO(personA): download the official `zoo.data` from UCI, `diff` it against this file,
replace it if anything differs, rerun `notebooks/01_data.ipynb`, and update the hash.
Every manifest row records the dataset hash, so a change is detectable downstream.
