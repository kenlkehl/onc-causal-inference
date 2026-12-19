# How much of a hidden interaction can a new study recover?

[Clinical interpretation and example](pfn_estimator_geometry_2026-12-18.md)

These are finite-sample calculations for specified probability laws. The upper bounds average over a distribution of studies. A number near one in an upper bound is inconclusive. A number near zero in a lower bound is also inconclusive. The derivations below explain how to reproduce and check both kinds of claim.

## What varies between studies

Each patient has $p$ independent fair signs $W$ and an independent $d$-dimensional standard normal vector $Z$. A study draws a uniform subset $S$ of $s$ of the signs, a uniform orthonormal frame $(u_1,\ldots,u_r)$ in $\mathbb{R}^d$, and an independent fair sign $c$. Let

$$
 f(X)=c\prod_{j\in S}W_j\prod_{i=1}^r \operatorname{sign}(u_i^\top Z),
 \qquad X=(W,Z),\qquad 1\le s+r\le 3.
$$

The frame is the same for all patients in a given study. Assignment $A$ is an independent fair coin. The binary outcome satisfies

$$
 P(Y=1\mid X,A=a,f)=1/2+(a-1/2)\delta f(X),\quad 0<\delta<1.
$$

Thus the two conditional risks differ by $\delta f(X)$. We use $H=(2A-1)(2Y-1)$. Its conditional mean is $\delta f(X)$, and given $X,f$ it is independent of $A$. The observed pairs $(A,Y)$ give the same information about $f$ as $H$.

Write $\langle\cdot,\cdot\rangle$ for integration against a fresh patient's covariate law and $\|\cdot\|$ for its $L^2$ norm. The gain of predicting $\delta g$ is $1-E\|f-g\|^2$. The expectation averages study, sample and any internal randomization. This normalization asks how much squared error the predictor removes compared with the correct zero population mean. It is not the fraction of patients whose benefit sign was predicted correctly.

## An upper bound that allows arbitrary algorithms

Use the experiment with $\delta=0$ as reference, denoting its expectation by $E_0$. Average over possible studies using $E_f$. For $n$ independent observed patients define

$$
 L_f=\prod_{i=1}^n (1+\delta H_i f(X_i)),\quad
 M_0=E_f L_f,\quad M_1=E_f [L_f f],\quad m=M_1/M_0.
$$

Here $M_0$ is a density ratio and $m$ is the conditional mean function of $f$ given the sample. The conditional expectation minimizes squared error. Its gain $G=E_0[M_0\|m\|^2]$ upper bounds every procedure, even one given this whole distribution. Set

$$
 a=E_0\|M_1\|^2,\quad b=E_0(M_0-1)^2,\quad h=E_0\|m\|^2.
$$

Since $0\le\|m\|^2\le1$, applying Cauchy–Schwarz with weights $\|m\|^2$ and $1-\|m\|^2$ respectively gives

$$
 G^2\le ah,\qquad (1-G)^2\le(1+b-a)(1-h).
$$

Eliminate $h$ and solve the resulting quadratic. With the trivial cap of one, this gives

$$
 G\le\frac{a+\sqrt{ab(1+b-a)}}{1+b}.
$$

For $a<1$ the upper root is nondecreasing in both $a$ and $b$. For example implicit differentiation of $(1+b)G^2-2aG+a(a-b)=0$ gives numerators $2(G-a)+b$ and $a-G^2$, both nonnegative at the upper root. If $a$ is large we can fall back to $G\le\min(1,\sqrt a)$.

For a test of no effect of size $\alpha$, the average power is at most $\alpha+\sqrt{\alpha(1-\alpha)b}$ by centering the test and using Cauchy–Schwarz. For tests of size at most $\alpha$ we can randomize up to that size.

### Evaluating the moments

Draw two independent study functions $f,g$ and put $\rho=\langle f,g\rangle$. Independence of patients gives $E_0 L_f L_g=(1+\delta^2\rho)^n$. Consequently

$$
 a=E[\rho(1+\delta^2\rho)^n],\qquad b=E[(1+\delta^2\rho)^n]-1.
$$

Odd moments vanish. In the binomial expansion, $a$ uses odd powers $k$ with moment $E\rho^{k+1}$, and $b$ uses even powers $k\ge2$ with moment $E\rho^k$. All retained terms are nonnegative.

There is a useful way to bound the moments without sampling rare alignments. Draw a uniform orthogonal decomposition into $r$ subspaces, with dimensions $d_i$ as equal as possible. Draw each $u_i$ uniformly in its subspace. This has the original frame law by rotational invariance. For an integer $j>0$,

$$
 E\rho^{2j}=\|E f^{\otimes 2j}\|^2
 \le E_D\|E[f^{\otimes 2j}\mid D]\|^2.
$$

The right side uses two independent frames conditional on a *shared* decomposition $D$. The sign sets must coincide to give a nonzero inner product. When they do, independent Gaussian projections onto orthogonal subspaces let us factor the inner product. The angle of two directions in a plane gives their sign disagreement probability, hence sign correlation $(2/\pi)\arcsin(u^\top v)$. We obtain

$$
 E\rho^{2j}\le \binom ps^{-1}
 \prod_{i=1}^r E\left[\left(\tfrac{2}{\pi}\arcsin\sqrt{B_i}\right)^{2j}\right],
 \qquad B_i\sim\operatorname{Beta}(1/2,(d_i-1)/2).
$$

A one-dimensional subspace contributes one. An empty product equals one. For a uniform direction, the beta law follows by representing it as a standard Gaussian divided by its length.

### A sharper bound for the second moment

Consider the covariance operator $K=E_f[f\otimes f]$. Its trace is one and $E\rho^2=\operatorname{tr}K^2$. Suppress the orthogonal sign-set factor for a moment. With $r>0$, our functions depend only on the direction $\theta=Z/\|Z\|$. Averaging over rotations gives equal eigenvalues within each spherical harmonic degree. This uses orthogonality and irreducibility of the spherical harmonic spaces under rotations, as developed in [Dai and Xu, *Spherical Harmonics*, sections 1 and 7](https://arxiv.org/abs/1304.2585). The dimensions are

$$
 D_\ell=\binom{d+\ell-1}{\ell}-\binom{d+\ell-3}{\ell-2},
$$

with the second term zero below degree two. Reflecting any of the first $r$ coordinates in an aligned basis reverses the function. The only possible degrees are $r,r+2,\ldots$. At degree $r$ only the harmonic polynomial $\prod_{i=1}^r\theta_i$ has the required parities. Its squared projection weight is

$$
 w_r=\frac{(E\prod_{i=1}^r|\theta_i|)^2}{E\prod_{i=1}^r\theta_i^2}
 =\pi^{-r}\left(\frac{\Gamma(d/2)}{\Gamma((d+r)/2)}\right)^2
 \prod_{i=0}^{r-1}(d+2i).
$$

The identity follows from the Dirichlet distribution of squared spherical coordinates. Every higher admissible space has dimension at least $D_{r+2}$ for $d\ge3$. Restore the sign-set factor, which replicates the spectrum across $\binom ps$ orthogonal spaces and divides eigenvalues by the same number. Thus

$$
 E\rho^2\le\binom ps^{-1}\left(\frac{w_r^2}{D_r}+\frac{(1-w_r)^2}{D_{r+2}}\right),\qquad
 \lambda_{\max}(K)\le\binom ps^{-1}\max\left(\frac{w_r}{D_r},\frac{1-w_r}{D_{r+2}}\right).
$$

When $r=0$, both quantities are exactly $1/\binom ps$.

## A separate ceiling for algorithms linear in the response scores

Permit coefficients depending arbitrarily on all covariates, including the query, and let the estimate be affine in the $H_i$. Conditional on the covariates, $H$ has mean zero and covariance $C=(1-\delta^2)I+\delta^2 K_n$, where $(K_n)_{ij}=K(X_i,X_j)$. The optimal linear prediction of $f(x)$ is $\delta K(x,X)C^{-1}H$. Its gain is bounded by

$$
 \delta^2\operatorname{tr}\left(C^{-1}\int K(X,x)K(x,X)dP(x)\right)
 \le \delta^2\lambda_{\max}(K)\operatorname{tr}(C^{-1}K_n)
 \le n\delta^2\lambda_{\max}(K).
$$

The first inequality follows by expanding in eigenfunctions. The second follows by concavity of $t/(1-\delta^2+\delta^2 t)$ and the unit diagonal of $K_n$. The bound allows a fixed nonlinear feature map or an unsupervised kernel. Outcome-dependent selection or fine-tuning can exceed it.

## What can be achieved if the axes are available

Now supply $p$ independent balanced signs, with a single true product of unknown order one, two or three. Include every such product as a candidate. For product $j$, form $S_j=\sum_i H_i f_j(X_i)$ and $K_j=(n+S_j)/2$. Choose the largest absolute score if it passes a two-sided binomial cutoff with Bonferroni level 0.01 over $M$ products. Otherwise predict zero. For a selected term predict $S_j f_j/n$ in risk-difference units. The search needs no knowledge of $\delta$.

For the true term, orient signs for analysis so that $K_*\sim\operatorname{Bin}(n,(1+\delta)/2)$. Every false term is individually fair because the product of two different sign products has mean zero, so its count follows $\operatorname{Bin}(n,1/2)$. No joint independence is needed. Write $T$ for the event of passing the two-sided cutoff. A lower bound on expected gain is

$$
 P_*(T)-\frac{1-\delta^2}{n\delta^2}-
 (M-1)E_{\mathrm{fair}}\!\left[1_T\left(1+\frac{(2K/n-1)^2}{\delta^2}\right)\right].
$$

The first term credits a successful true screen. Charge the true coefficient's squared error on every draw, including draws where it is unused. For every false screen charge both a lost true selection and the spurious predicted variance. This overcharges mistakes and is therefore conservative. A negative bound is reported as zero for the better achievable guarantee including the always-zero estimator. It does not assert the search itself is harmless below its detection threshold.

## Numbers and replication

Run `python -m scripts.estimator_lab.limits /tmp/interaction-bounds`. The CSV files separate upper bounds, achievable gains and consequences of independent sign errors. The angular calculation rounds upward on 8,192 equal angular bins via survival probabilities. After term $K$, the omitted positive binomial terms are bounded by $(n\delta^2)^{K+1}/(K+1)!$ times $1/(1-n\delta^2/(K+2))$. The program uses floating-point special functions, without formal interval arithmetic.

For $d=32,r=3,s=0,n=20{,}000,\delta=.05$, $D_3=5{,}952$, $D_5=371{,}008$ and $w_3=0.29456$. We get $G\le0.04436$, power at size 5% at most 0.11759, and a linear gain ceiling of 0.002475. The visible-axis construction at $p=32$ uses 5,488 candidates, an upper count cutoff of 10,338 and a gain floor of 0.95448. At $p=500$ there are 20,833,750 candidates, cutoff 10,441 and floor 0.76273.

These conclusions concern a fresh unknown orientation that cannot be identified from unlabeled covariates. An external corpus can change that assumption. For example, if two text views have independent noise conditional on patient traits, the covariance between views isolates shared variation. It can reveal a subspace, while recovery of axes within the subspace requires further structure. Repeated writing style, repeated identifiers, and recurring noncausal facts can also be shared. This is why the research comparison measures conditional outcomes and treatment effects after representation learning.
