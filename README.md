[![INFORMS Journal on Computing](https://INFORMSJoC.github.io/logos/INFORMS_Journal_on_Computing_Header.jpg)](https://pubsonline.informs.org/journal/ijoc)

# Quantum Ranking and Selection under Stochastic Constraints

The software in this [INFORMS Journal on Computing](https://pubsonline.informs.org/journal/ijoc) archive is available under the [MIT License](LICENSE).

This repository contains Python implementations of [QSEAL and SEAL](src/qseal/selection.py) from [Quantum Ranking and Selection under Stochastic Constraints](https://doi.org/10.1287/ijoc.2025.1859) by [Mingjie Hu, Jian-Qiang Hu, and Tianxiang Wang](AUTHORS).

## Cite

Please cite both the paper and the code archive using their respective DOIs.

[https://doi.org/10.1287/ijoc.2025.1859](https://doi.org/10.1287/ijoc.2025.1859)

[https://doi.org/10.1287/ijoc.2025.1859.cd](https://doi.org/10.1287/ijoc.2025.1859.cd)

BibTeX entry for the code archive

```bibtex
@misc{HuHuWang2026Code,
  author =    {Hu, Mingjie and Hu, Jian-Qiang and Wang, Tianxiang},
  publisher = {INFORMS Journal on Computing},
  title =     {{Quantum Ranking and Selection under Stochastic Constraints}},
  year =      {2026},
  doi =       {10.1287/ijoc.2025.1859.cd},
  url =       {https://github.com/INFORMSJoC/2025.1859},
  note =      {Available for download at https://github.com/INFORMSJoC/2025.1859},
}
```

## Setup

Run from the repository root with Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Replication

The following commands run the Bernoulli experiments.

```sh
python -m scripts.bernoulli
python -m scripts.scaling
python -m scripts.risk_optimality
```

Numerical results may vary slightly depending on how samplers handle random seeds.
