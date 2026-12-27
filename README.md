# An explicit logarithmic-seed pseudorandom generator for ordered width-three branching programs

Qian Peng and Peiwei Wu  
December 27, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py) · [Citation metadata](CITATION.cff)

## Result

For every length $n$, one uniform polynomial-time sampler fools every ordered read-once branching program of width at most three with additive error at most $1/4$. Its seed length is $O(\log(2n))$. The lower bound of $\lceil\log_2(n+1)\rceil$ bits follows from width-two parity tests. A supplied variable order can be handled by routing the output coordinates accordingly. A single logarithmic-seed sampler for hidden orders remains open.

The proof uses one restriction. Minimal intervals witnessing a merger control the effect of discarding a prefix. Gaps between consecutive resets determine which parts of the suffix require permutation products. Clean regions act by affine parities.

Theorem 5 bounds the largest level-$k$ Fourier mass above and below by $(C\log(2n/k))^k$ with different absolute constants. Theorem 7 gives a width-four obstruction for guarantees based solely on small bias and mask inclusion probabilities. Its adverse assignment is existential and does not establish failure of the specific field sampler.

## Reproducing the checks

Run the following commands in this directory with Python 3.8 or later and a TeX installation that includes pdfLaTeX. The script uses the standard library. Keep assertions enabled.

~~~sh
python3 -B verify.py
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
~~~

A successful script run ends with **PASS**. The exact calculations include the following checks.

| Check | Reproduced value |
| --- | --- |
| Ordered transition pairs at widths three and four | 729 and 65,536 |
| Selected programs, affine systems, markers | 156, 1,394, 606 |
| Programs with a nonzero sixth factorial moment | 37 |
| Tight fixed-label witness | $q_I/16=1/16$ |
| Two constant labels at a singleton, fixed label and union | $1/2$ and $1$ |
| Maximum terminal total variation in 96 finite-branch cases | $149/2048$ |
| Maximum at length 31 over twelve cases with $2^{25}$ seeds each | $205/65536$ |

The interval tests enumerate every input of each selected program. They check each feasible fixed endpoint-label tuple separately from the union over labels. The finite-branch tests compare the entire terminal distribution with uniform-input counts from a dynamic program. These maxima refer only to the tested programs.

The main branch has very large constants. The script computes exact output laws with reduced parameters at lengths 3, 8 and 11. At lengths 64, 257, 1024 and 4096 it checks a finite-size bound for the stated parameters and runs the uniform-input dynamic program. The all-length guarantee, the all-level Fourier bound and the limiting obstruction are proved analytically in the paper.

## Sampler interface

The function **lengths(n)** returns the elementary and main seed lengths, in that order. **generator(n, seed)** uses the smaller one and chooses the elementary branch on ties. Seeds are nonnegative integers smaller than two raised to the chosen length. Output coordinate one is the least significant bit of the returned integer. The elementary branch allows direct experiments at small lengths.
