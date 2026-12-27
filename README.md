# Explicit logarithmic-seed pseudorandom generators for unknown-order width-three and finite-group branching programs

Qian Peng and Peiwei Wu  
December 27, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Paper](main.pdf) · [LaTeX source](main.tex) · [Verification script](verify.py) · [Citation metadata](CITATION.cff)

## Results

Write $L=\lceil\log_2(2n)\rceil$. The test fixes the variable order before sampling. The generators receive neither the order nor the transition maps. Both use uniform seeds and admit polynomial-time implementations with logarithmic working space.

| Theorem | Test | Guarantee |
| --- | --- | --- |
| A | All width-at-most-three read-once branching programs | For each fixed $\varepsilon>0$, one generator with $O_\varepsilon(L)$ seed bits achieves acceptance error at most $\varepsilon$ in every order. |
| B | Read-once products in any fixed finite group $G$ | For each fixed $a\ge1$, $O_{G,a}(L)$ seed bits give total variation distance at most $L^{-a}$ from the full product law on fair bits. Taking $G=S_w$ covers permutation programs of every fixed width $w$. |
| C | A width-three modular counter | An explicit small-bias assignment gives an exact formula for the error after fair resampling. With a fixed polynomial bias exponent and vanishing mask marginals, this error eventually exceeds every fixed inverse power of $n$. |
| D | A width-four read-once OR of ANDs of ORs | At infinitely many lengths an explicit logarithmic-seed small-bias assignment makes even adaptive repair fail with probability tending to one under the stated independent-mask inclusion bound. |

For error below $1/2$, width-two parity tests force at least $\lceil\log_2(n+1)\rceil$ seed bits. A prime-order subgroup gives the same lower bound in B for every nontrivial group. Theorems C and D concern guarantees based only on bias and mask probabilities. They leave unrestricted generators and the particular unmodified field assignment outside their conclusions.

## Guide to the construction

Sections 2–5 prove B. A short list of positions still generates a subgroup after all other positions have been fixed. Independent thinning preserves many such lists in a long product. The proof compares one round followed by a fair completion, then uses the same estimate after each possible earlier history.

Sections 6–11 prove A. A single outer restriction reduces the three possible suffix answers to one tuple of permutation products and parities. Controlling that tuple preserves the probability that the answers disagree. This permits a hidden order and any fixed positive error.

Sections 12–13 retain the supplied-order construction at error $1/4$, including the exact shorter-seed rule. Section 14 gives the level-by-level Fourier bounds. Sections 15–17 prove the obstructions. Section 18 describes the finite checks.

## Reproduction

Use Python 3.8 or later with assertions enabled and a TeX installation with pdfLaTeX. The script uses only the standard library.

~~~sh
python3 -B verify.py
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
~~~

A successful run ends with **PASS**. The tests use integer counts and rational arithmetic. Sampled examples use fixed seeds.

| Check | Scope |
| --- | --- |
| Ordered construction | 156 selected programs, 1,394 affine systems and 606 markers. Exhaustive seed counts in 96 finite-branch cases. |
| Subgroup generation | 24,004 exhaustive words and 120 sampled words in symmetric groups of degrees two through five. All 115,910 unmarked fixings in this corpus. |
| Group products | 294,912 leaf recompositions and 4,608 inputs to overlapping permutation and parity registers. |
| Hidden order | All 720 orders on 15 six-bit width-three programs and one six-bit $S_4$ word. The largest observed terminal distance is $64260524579025/2251799813685248$. The largest full-product distance is $7221470249/68719476736$. |
| Sampling tables | A scaled greedy table with 32 rows and eight columns, a separate four-by-four search and 48 Walsh moment comparisons. |
| Obstructions | 1,364 modular resampling masks, 30 product-thinning cases, seven scaled interpolation laws, two negative controls, 2,048 coupling grid points and 12,544 adaptive mask examples. |

The functions **lengths(n)** and **generator(n, seed)** implement the supplied-order rule. The first returns the elementary and recursive seed lengths. The second uses the shorter seed, choosing the elementary branch on ties. The seed is a nonnegative integer below two raised to the chosen length. The first output coordinate is the least significant bit.

The unknown-order experiments use reduced parameters. Exact count propagation represents $2^{69}$ inner and $2^{93}$ combined seed tuples. The script does not instantiate the very large asymptotic parameter choices. The all-length results, workspace bounds, Fourier bounds and limiting obstructions are proved analytically.
