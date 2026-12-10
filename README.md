# Explicit Finite-Field Matrix Rigidity Beyond the Untouched-Submatrix Barrier

Qian Peng and Peiwei Wu · December 10, 2026  
[Read the paper](explicit_finite_field_matrix_rigidity_log_squared.pdf) · [Cite the preprint on Zenodo](https://doi.org/10.5281/zenodo.25050725)

For a fixed finite field $\mathbb F_q$, let $R_A^q(r)$ be the fewest entries of $A$ that must change to bring its rank down to $r$. Given $N$ and $C_q\log^2 N\le r=o(N)$, the paper constructs an $N\times N$ matrix in deterministic polynomial time satisfying

$$
R_A^q(r)=\Omega_q\!\left(\frac{N^2}{r}\log^2\frac{N}{r}\right).
$$

A sparse column combination retains a small additive-character correlation after errors. A Johnson bound limits how many such probes can share a low-rank output. A balanced encoder and a parity check provide the required separation. A Paley construction gives a second proof below square-root rank, including a binary example with an explicit constant.

The full sublinear bound allows the matrix to depend on the target rank. For any fixed $0<\varepsilon<1$, one matrix works simultaneously through $N^{1-\varepsilon}$. A block construction also includes a prescribed quasilinear target. The tensor-power Welch bound determines the order of the largest error budget certified by the uniform-coherence argument.

## Source and finite checks

The [LaTeX source](manuscript/explicit_finite_field_matrix_rigidity_log_squared.tex) contains the complete proofs. Build it with Tectonic from the repository root.

~~~sh
tectonic --outdir . manuscript/explicit_finite_field_matrix_rigidity_log_squared.tex
~~~

The [companion script](verify.py) runs with Python 3.8 or later and uses only the standard library.

~~~sh
python3 verify.py
~~~

It checks finite probe distributions, complex Johnson lists, extension-field character fibres for $q=4,8,9$, Paley character sums, small code constructions and exact binomial tails. The parameter examples include floating-point comparisons with analytic bounds. The proofs in the paper establish the asymptotic statements.

## Release integrity

Download the PDF, source archive and checksum file into one directory. To check both downloads, run

~~~sh
shasum -a 256 -c SHA256SUMS.txt
~~~

The archive contains the paper, its editable source, the verification script and citation metadata. The release is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
