# An explicit logarithmic-seed pseudorandom generator for ordered width-three branching programs

*Unknown orders, finite groups and Fourier growth*

Qian Peng and Peiwei Wu · 27 December 2026  
Correspondence to Qian Peng <qianpeng@student.unimelb.edu.au>  
[Zenodo concept DOI](https://doi.org/10.5281/zenodo.25684495) · [Paper](main.pdf) · [LaTeX](main.tex) · [Verification](verify.py) · [Citation](CITATION.cff)

## Results

Write $L=\lceil\log_2(2n)\rceil$ and $\ell=\max(1,\lceil\log_2 L\rceil)$. In the unknown-order model the test fixes its order before sampling. The generator receives neither the order nor the transition maps. The reference distribution uses independent fair input bits.

| Part | Scope |
| --- | --- |
| I–II | Ordered and unknown-order constructions. The full transformation on three states has total variation error at most $2^{-t}$ with $O(Lt/\ell)$ seed bits for $\ell\le t\le L^{1/16}$ at sufficiently large lengths. This gives $O_a(L)$ seed bits for error $L^{-a}$ at fixed $a>0$. |
| III–IV | At error $L^{-a}$ the one-start permutation bound is $O_a(Lw\log^2(2w))$. The full permutation has a separate bound. Logarithmic seed suffices for regular programs through width five and for the finite monoids specified in Part IV. |
| V | Hidden-order width-three hitting sets through density $2^{-n}$ and fooling for pathwise read-once adaptive prime registers. Hitting requires one successful seed. |
| VI | The maximum level-$k$ Fourier mass at width four is $(\Theta(\log^2(2n/k)))^k$ for every $1\le k\le n$. |
| VII–VIII | Hidden disjoint tables over a fixed group up to arity $\lfloor L^{\beta_G}\rfloor$ or $C\ell$, and over the full three-state transformation monoid at fixed arity. |
| IX–X | Powering, iterated restrictions, signed conversion and obstructions for specified sources, supports or repair models. |

The results leave open logarithmic seed for arbitrary unknown-order width three at inverse-polynomial error and arbitrary width four at fixed small error.

## Reproduction

Run from this directory with Tectonic and Python 3.10 or later, with assertions enabled.

```sh
/opt/homebrew/bin/tectonic -X compile main.tex
OMP_NUM_THREADS=1 python3 -I -B verify.py
```

On other installations use the local path to the Tectonic executable. The script needs only the Python standard library. Its ten deterministic suites cover small branching programs, finite-group calculations, interval decompositions, terminal merging, exact Walsh transforms, hidden tables, parameter grids and signed measures. Some cases use scaled parameters or fixed pseudorandom test data. A successful run ends with `PASS: all ten finite suites completed.`

The general proofs, uniform constructions and complexity bounds are analytic. Part III uses the Cameron–Solomon–Turull bound on subgroup chains for the sharper width dependence. The finite checks do not constitute a formal proof or a full implementation of every generator at its asymptotic parameters.
