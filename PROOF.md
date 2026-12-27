# Rigorous Proof of the Universal Quantum Backflow Upper Bound $c_{\mathrm{BM}} \le \text{0.038450567}$

## 1. Physical Reduction

Let $H = P^2/2$ ($\hbar = m = 1$) act on $L^2(\mathbb{R})$. For any normalized state $\psi \in L^2(\mathbb{R})$ with nonnegative momentum support $\operatorname{supp}(\hat\psi) \subseteq [0, \infty)$ and any time interval $[0, T]$ with $T > 0$, the probability transferred into the left half-line $(-\infty, 0)$ is
$$\Delta P(\psi) = \langle \psi, (\Theta(X) - \Theta(X + TP)) \psi \rangle, \qquad c_{\mathrm{BM}} = \sup_{\|\psi\|_2 = 1,\,\operatorname{supp}(\hat\psi) \subseteq [0,\infty)} \Delta P(\psi).$$
No finite-energy, momentum-cutoff, or finite-dimensional hypothesis is imposed.

Applying the canonical transformation $X' = -\sqrt{T}\,P$, $P' = (X + TP)/\sqrt{T}$ ($[X', P'] = i$) maps the observable to $\Theta(X' + P') - \Theta(P')$ on states with $X' \le 0$. Its positive part lies in $X' \ge 0$ (whose Wigner pairing vanishes identically on states supported in $X' \le 0$). Applying the area-preserving shear $(q, p) = (P', -X' - P')$ sends the remaining negative wedge to the positive quadrant $\{q > 0, p > 0\}$ and sends $X' \le 0$ to $q + p \ge 0$. Defining the orthogonal projection $Q = \mathbf{1}_{X + P \ge 0}$ and the bounded self-adjoint Weyl operator
$$A = \mathrm{Op}^W\!\bigl(\mathbf{1}_{q > 0,\,p > 0}\bigr),$$
we obtain the exact variational identity
$$c_{\mathrm{BM}} = -\inf_{\phi \in \operatorname{ran}(Q),\,\|\phi\|_2 = 1} \langle \phi, A\phi \rangle.$$

---

## 2. Zero-Compression Auxiliary Operator Family (Including $P_{1/2}$)

Define the dense subspace $\mathcal{D}_+ = \{ f \in \mathcal{S}(\mathbb{R}) : \widehat{e^{iX^2/2} f} \in C_c^\infty((0, \infty)) \} \subset \operatorname{ran}(Q)$. Because $e^{-iX^2/2}(X+P)e^{iX^2/2} = P$, every pair $f, g \in \mathcal{D}_+$ has cross-Wigner function $W_{f,g}(q, p)$ vanishing identically on $\{q + p \le 0\}$. Consequently, any bounded operator $\mathrm{Op}^W(a)$ with $\operatorname{supp}(a) \subseteq \{q + p \le 0\}$ satisfies $Q\,\mathrm{Op}^W(a)\,Q = 0$.

We use the shared Mellin unitary representation on $L^2(\mathbb{R}_+) \oplus L^2(\mathbb{R}_+)$:
$$(V_\pm f)(\eta) = \frac{1}{\sqrt{4\pi}} \int_0^\infty x^{-1/2 - i\eta/2} f(\pm x)\,dx, \qquad \eta \in \mathbb{R}.$$
In this basis, each operator below acts pointwise in $\eta \in \mathbb{R}$ as a $2 \times 2$ Hermitian fiber matrix.

### 2.1 Hyperbolic-region and exponential-mixture operators ($B_0$, $C_\theta$)

For $k \ge 0$, let $B_k = \mathrm{Op}^W(\mathbf{1}_{q<0,p<0,qp\ge k})$. Since $\{q<0,p<0,qp\ge k\} \subset \{q+p<0\}$, we have $Q B_k Q = 0$. Its Mellin fiber is
$$M_{B_k}(\eta) = \begin{pmatrix} 0 & z_k(\eta) \\ \overline{z_k(\eta)} & d_k(\eta) \end{pmatrix},$$
with $M_A(\eta) = \begin{pmatrix} d_0(\eta) & \overline{z_0(\eta)} \\ z_0(\eta) & 0 \end{pmatrix}$ and, for $k=0$:
$$d_0(\eta) = \frac{1}{1 + e^{-\pi\eta}}, \qquad z_0(\eta) = \frac{1}{2\pi i}\int_0^\infty \frac{e^{i\eta t}}{\cosh t}\,dt = \frac{1}{4\pi i}\!\left[\psi\!\left(\frac{3-i\eta}{4}\right) - \psi\!\left(\frac{1-i\eta}{4}\right)\right],$$
and for $k > 0$:
$$d_k(\eta) - d_0(\eta) = \frac{1}{\pi}\operatorname{Im}\int_0^\infty e^{i\eta t}\frac{e^{-2ik\tanh t} - 1}{\sinh t}\,dt, \qquad z_k(\eta) - z_0(\eta) = \frac{1}{2\pi i}\int_0^\infty e^{i\eta t}\frac{e^{-2ik\coth t} - 1}{\cosh t}\,dt.$$
Moreover, every $B_k$ ($k \ge 0$) satisfies the exact reflection identity
$$\operatorname{Im} z_k(\eta) = -\frac{1}{2} d_k(\eta) e^{-\pi\eta/2}.$$
(For $k=0$, $d_0(0)=1/2$, $z_0(0)=-i/4$, and $\operatorname{Im} z_0(\eta) = -\frac{1}{2\pi}\int_0^\infty \frac{\cos(\eta t)}{\cosh t}\,dt = -\frac{1}{4\cosh(\pi\eta/2)} = -\frac{1}{2} d_0(\eta) e^{-\pi\eta/2}$.)

For any $\theta \in (0, \pi/2)$, set $\mu_\theta = 2\cot\theta > 0$ and define the exponential-mixture operator
$$C_\theta = \int_0^\infty \mu_\theta e^{-\mu_\theta k} B_k\,dk = \mathrm{Op}^W\!\bigl(\mathbf{1}_{q<0,p<0}(1 - e^{-2qp\cot\theta})\bigr).$$
Since $0 \le 1 - e^{-2qp\cot\theta} \le 1$ is supported in $\{q+p<0\}$, $C_\theta$ is bounded, self-adjoint, and satisfies $Q C_\theta Q = 0$. Averaging the $B_k$ kernel formulas over $k \in (0,\infty)$ with $a = \tan\theta = 2/\mu_\theta$ gives:
$$\int_0^\infty \frac{2}{a} e^{-2k/a} (e^{-2ik\tanh t} - 1)\,dk = \frac{-ia\tanh t}{1 + ia\tanh t}, \qquad \int_0^\infty \frac{2}{a} e^{-2k/a} (e^{-2ik\coth t} - 1)\,dk = \frac{-ia\cosh t}{\sinh t + ia\cosh t}.$$
Therefore:
$$d_\theta(\eta) - d_0(\eta) = -\frac{\sin\theta}{\pi}\operatorname{Re}\int_0^\infty \frac{e^{i\eta t}}{\cosh(t + i\theta)}\,dt = -\frac{\sin\theta\,e^{\eta\theta}}{2\cosh(\pi\eta/2)},$$
(evaluated by closing the even integral $\frac{1}{2}\int_{-\infty}^\infty \frac{e^{i\eta t}}{\cosh(t+i\theta)}\,dt$ over the poles $t = i(\pi/2 - \theta + n\pi)$ in the upper half-plane for $\eta > 0$, and symmetrically for $\eta \le 0$), and
$$z_\theta(\eta) - z_0(\eta) = -\frac{\sin\theta}{2\pi}\int_0^\infty \frac{e^{i\eta t}}{\sinh(t + i\theta)}\,dt.$$
Because $\theta \in (0, \pi/2)$, $\sinh(i\theta) = i\sin\theta \ne 0$, so the integrand is smooth at $t = 0$ and decays exponentially as $\operatorname{Re} t \to +\infty$. By Cauchy's theorem, for $\sigma = +1$ ($\eta \ge 0$) or $\sigma = -1$ ($\eta < 0$), we may rotate the contour to the ray $t = (1 + i\sigma)x$, $x \ge 0$, obtaining
$$z_\theta(\eta) - z_0(\eta) = -\frac{\sin\theta\,(1 + i\sigma)}{2\pi}\int_0^\infty \frac{e^{i\eta(1+i\sigma)x}}{\sinh((1+i\sigma)x + i\theta)}\,dx.$$
By linearity of the Laplace average, $\operatorname{Im}(z_\theta(\eta) - z_0(\eta)) = -\frac{1}{2}(d_\theta(\eta) - d_0(\eta))e^{-\pi\eta/2} = \frac{\sin\theta\,e^{(\theta-\pi/2)\eta}}{4\cosh(\pi\eta/2)}$.
Note that as $\theta \to 0^+$, $C_\theta \to B_0$; as $\theta \to \pi/2^-$, $C_\theta \to 0$.

### 2.2 Parity operator ($\Pi$)

$(\Pi\psi)(x) = \psi(-x)$ satisfies $\Pi(X+P)\Pi = -(X+P)$. Because $X+P$ is unitarily equivalent to $P$ and has no spectral atom at $0$, $\Pi Q \Pi = I - Q$ and thus $Q\Pi Q = 0$. In the shared Mellin basis $V_\pm$, parity swaps the two half-lines: $M_\Pi(\eta) = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$.

### 2.3 Singular power-law operator ($P_{1/2}$, new in this work)

Analyzing the optimal continuous measure $d\nu(\theta)$ of $C_\theta - B_0$ reveals a singular endpoint density $d\nu(\theta) \sim -C(\pi\theta)^{-1/2}\,d\theta$ as $\theta \to 0^+$, producing an $O(s^{-1/2})$ tail in the off-diagonal symbol as $s = -\eta \to +\infty$. Purely discrete $C_\theta$ mixtures therefore require exponentially small angles and leave a residual plateau (e.g. $0.038450897$). We remove this entire leading singularity in closed form by introducing
$$P_{1/2} = \mathrm{Op}^W\!\bigl((qp)^{-1/2}\mathbf{1}_{q<0,\,p<0}\bigr) = \frac{1}{\sqrt{\pi}}\int_0^\infty \mu^{-1/2}\bigl(B_0 - C_{\theta(\mu)}\bigr)\,d\mu, \qquad \theta(\mu) = \operatorname{arccot}(\mu/2).$$

**Theorem 1 (Boundedness, closed-form Mellin fiber, and $Q P_{1/2} Q = 0$).**
$P_{1/2}$ is a bounded self-adjoint operator on $L^2(\mathbb{R})$ satisfying $Q P_{1/2} Q = 0$, with Mellin fiber $M_{P_{1/2}}(\eta) = \begin{pmatrix} 0 & z^{(1/2)}(\eta) \\ \overline{z^{(1/2)}(\eta)} & d^{(1/2)}(\eta) \end{pmatrix}$ given in closed form by
$$z^{(1/2)}(\eta) = \frac{1-i}{4}\,\frac{\Gamma\!\left(\frac{1-i\eta}{4}\right)}{\Gamma\!\left(\frac{3-i\eta}{4}\right)}, \qquad d^{(1/2)}(\eta) = 2\operatorname{Re} z^{(1/2)}(\eta) > 0,$$
and obeying the exact reflection identity $\operatorname{Im} z^{(1/2)}(\eta) = -\frac{1}{2} d^{(1/2)}(\eta)\,e^{-\pi\eta/2}$.

*Proof.* Substituting $\mu = 2\cot\theta$ ($d\mu = -2\csc^2\theta\,d\theta$, $\theta \in (0,\pi/2)$) into the truncated operators $P_{1/2}^{(\epsilon, R)} = \pi^{-1/2}\int_\epsilon^R \mu^{-1/2}(B_0 - C_{\theta(\mu)})\,d\mu$ yields fibers
$$d_{\epsilon,R}^{(1/2)}(\eta) = \frac{1}{\sqrt{2\pi}\cosh(\pi\eta/2)}\int_{\theta(R)}^{\theta(\epsilon)} \frac{e^{\eta\theta}}{\sqrt{\sin\theta\cos\theta}}\,d\theta,$$
$$z_{\epsilon,R}^{(1/2)}(\eta) = \frac{1}{\sqrt{2}\,\pi^{3/2}}\int_{\theta(R)}^{\theta(\epsilon)} \frac{1}{\sqrt{\sin\theta\cos\theta}}\!\left(\int_0^\infty \frac{e^{i\eta t}}{\sinh(t+i\theta)}\,dt\right) d\theta.$$
Notice $\int_0^\infty \frac{dt}{\sqrt{\sinh^2 t + \sin^2\theta}} \le C_0(1 + |\ln\sin\theta|)$, so $\int_0^{\pi/2} \frac{1+|\ln\sin\theta|}{\sqrt{\sin\theta\cos\theta}}\,d\theta < \infty$ uniformly in $\eta \in \mathbb{R}$. By Fubini's theorem and the Dominated Convergence Theorem, as $\epsilon \to 0^+$ and $R \to \infty$, the truncated fibers are uniformly bounded in $(\epsilon, R, \eta)$ and converge pointwise to
$$z^{(1/2)}(\eta) = \frac{1}{\sqrt{2}\,\pi^{3/2}}\int_0^\infty e^{i\eta t}\!\left(\int_0^{\pi/2} \frac{d\theta}{\sqrt{\sin\theta\cos\theta}\,\sinh(t+i\theta)}\right) dt.$$
Setting $u = \tan\theta \in (0,\infty)$ cancels all three $(1+u^2)^{-1/2}$ factors, leaving
$$\int_0^\infty \frac{du}{\sqrt{u}\,(\sinh t + iu\cosh t)} \stackrel{u = v^2\tanh t}{=} \frac{2\sqrt{2}}{\sqrt{\sinh(2t)}}\int_0^\infty \frac{dv}{1 + iv^2} = \frac{\pi\sqrt{2}\,e^{-i\pi/4}}{\sqrt{\sinh(2t)}}.$$
Hence
$$z^{(1/2)}(\eta) = \frac{e^{-i\pi/4}}{\sqrt{\pi}}\int_0^\infty \frac{e^{i\eta t}}{\sqrt{\sinh(2t)}}\,dt.$$
Substituting $y = e^{-4t} \in (0,1)$ ($\sinh(2t) = \frac{1-y}{2y^{1/2}}$, $dt = -\frac{dy}{4y}$) gives the Euler Beta integral:
$$z^{(1/2)}(\eta) = \frac{1-i}{4\sqrt{\pi}}\int_0^1 y^{\frac{1-i\eta}{4}-1}(1-y)^{\frac{1}{2}-1}\,dy = \frac{1-i}{4\sqrt{\pi}}\,B\!\left(\frac{1-i\eta}{4},\,\frac{1}{2}\right) = \frac{1-i}{4}\,\frac{\Gamma\!\left(\frac{1-i\eta}{4}\right)}{\Gamma\!\left(\frac{3-i\eta}{4}\right)}.$$
Shifting the $t$-contour across the strip $[-i\pi/2, 0]$ (where the segment $t = -iy$, $y \in [0, \pi/2]$ gives $\frac{e^{-i\pi/4}}{\sqrt{-i\sin(2y)}}(-i\,dy) = \frac{-i\,dy}{\sqrt{\sin(2y)}}$, purely imaginary, and $\sinh(2(t-i\pi/2)) = -\sinh(2t)$) gives $\operatorname{Re} z^{(1/2)}(\eta) = -e^{\pi\eta/2}\operatorname{Im} z^{(1/2)}(\eta)$, hence $\operatorname{Im} z^{(1/2)}(\eta) = -\frac{1}{2} d^{(1/2)}(\eta)e^{-\pi\eta/2}$ and $d^{(1/2)}(\eta) = 2\operatorname{Re} z^{(1/2)}(\eta) > 0$ (positivity is immediate from the $\theta$-integral). Since $|z^{(1/2)}(\eta)| \le |z^{(1/2)}(0)| = \frac{\Gamma(1/4)}{2\sqrt{2}\,\Gamma(3/4)} < \infty$ uniformly in $\eta \in \mathbb{R}$, $P_{1/2}$ is bounded and self-adjoint on $L^2(\mathbb{R})$. Finally, each $B_0 - C_{\theta(\mu)}$ has bounded Weyl symbol supported in $\{q+p<0\}$, so $\langle f, P_{1/2}^{(\epsilon, R)} g \rangle = 0$ for all $f, g \in \mathcal{D}_+$; dominated convergence yields $\langle f, P_{1/2} g \rangle = 0$, and density of $\mathcal{D}_+$ in $\operatorname{ran}(Q)$ plus boundedness give $Q P_{1/2} Q = 0$. $\square$

---

## 3. Master Operator Inequality and Sylvester Criterion

Given exact rational witness parameters $\gamma \ge 0$, $c_0 \in \mathbb{R}$, $w \in \mathbb{R}$, and $\{(\theta_j, c_j)\}_{j=1}^K$ with $\theta_j \in (0, \pi/2)$, set $b_0 = c_0 - \sum_{j=1}^K c_j/\sin\theta_j$ and consider
$$H = A + b_0 B_0 + w P_{1/2} + \sum_{j=1}^K \frac{c_j}{\sin\theta_j} C_{\theta_j} + \gamma\Pi = A + c_0 B_0 + w P_{1/2} + \sum_{j=1}^K \frac{c_j}{\sin\theta_j}(C_{\theta_j} - B_0) + \gamma\Pi.$$
Since $Q B_0 Q = Q P_{1/2} Q = Q C_{\theta_j} Q = Q \Pi Q = 0$, we have $Q H Q = Q A Q$. Therefore, proving $M(\eta) + U I \succ 0$ for every $\eta \in \mathbb{R}$ implies $H + U I \ge 0$, hence $Q A Q \ge -U Q$, hence $c_{\mathrm{BM}} \le U$.

The fiber matrix entries are:
$$M_{11}(\eta) = d_0(\eta), \qquad M_{22}(\eta) = D(\eta) = c_0 d_0(\eta) + w d^{(1/2)}(\eta) - \sum_{j=1}^K c_j \frac{e^{\eta\theta_j}}{2\cosh(\pi\eta/2)},$$
$$M_{21}(\eta) = Z(\eta) = \gamma + z_0(\eta) + c_0 \overline{z_0(\eta)} + w \overline{z^{(1/2)}(\eta)} + \sum_{j=1}^K \frac{c_j}{\sin\theta_j}\overline{\bigl(z_{\theta_j}(\eta) - z_0(\eta)\bigr)}.$$
Writing $\eta = \sigma s$ with $\sigma \in \{-1, +1\}$ and $s \ge 0$, and multiplying by the strictly positive scale factor $N(s) = 1 + e^{-\pi s}$ gives $N(s) d_0(+s) = 1$ and $N(s) d_0(-s) = e^{-\pi s}$. By Sylvester's criterion for $2\times 2$ Hermitian matrices, $M(\sigma s) + U I \succ 0$ holds if and only if:
1. $F_\sigma(s) = N(s)(d_0(\sigma s) + U) > 0$, and
2. $\Delta_\sigma(s) = N(s)^2\bigl[(d_0(\sigma s) + U)(D(\sigma s) + U) - |Z(\sigma s)|^2\bigr] > 0$.

All witness parameters are parsed from exact decimal strings via `fractions.Fraction` (or exact IEEE-754 dyadic ratios via `float.as_integer_ratio()`), rejecting bracketed Arb strings, NaN/Inf, duplicates, or $\theta_j \notin (0,\pi/2)$. Every inequality is decided strictly outward using `python-flint` Arb balls.

---

## 4. Finite-Domain Interval Proof ($s \in [0, E]$, $E = 2^{\text{limit}} - 1$)

The interval $[0, 2^{\text{limit}} - 1]$ is partitioned with zero gaps into levels $\ell = 0, \dots, \text{limit}-1$ covering $[2^\ell - 1, 2^{\ell+1} - 1]$, each split into `panels` uniform subintervals $[s_{\mathrm{mid}} - h, s_{\mathrm{mid}} + h]$ with $h = 2^\ell / (2\cdot\text{panels})$ and $s_{\mathrm{mid}} = (2\cdot\text{panels} + 1 + 2j)h - 1$.

### 4.1 Rotated-ray Gauss–Legendre quadrature for $z_0$ and $z_{\theta_j} - z_0$

For $x \ge 0$ and $\theta \in (0, \pi/2)$:
- $|\cosh((1+i\sigma)x)|^2 = \sinh^2 x + \cos^2 x \ge 1$ (since $\frac{d}{dx}(\sinh^2 x + \cos^2 x) = \sinh 2x - \sin 2x \ge 0$).
- $|\sinh((1+i\sigma)x + i\theta)| \ge \sin\theta / \sqrt{2}$. Indeed, for $\sigma = -1$: if $x \le \theta$, $\sin\theta \le \sin x + \sin(\theta - x) \le \sinh x + \sin(\theta - x)$, so Cauchy–Schwarz gives $\sinh^2 x + \sin^2(\theta-x) \ge \frac{1}{2}\sin^2\theta$; if $x > \theta$, $\sinh x > \sin\theta$. For $\sigma = +1$: the same bound applies on $x + \theta \in [\pi/2, \pi]$ via $\sin(x+\theta)=\sin(\pi-x-\theta)$, while $\sin(x+\theta)\ge\sin\theta$ on $[0,\pi/2-\theta]$ and $\sinh x > \sinh(\pi/2) > 1 \ge \sin\theta$ for $x+\theta > \pi$.

Thus the combined integrand is bounded pointwise by $\frac{1}{\pi}(1 + |c_0| + \sum_j |c_j|/\sin\theta_j) < L_c = \frac{\sqrt{2}}{\pi}(1 + |c_0| + \sum_j |c_j|/\sin\theta_j)$. Splitting $[0,\infty) = [0, 2^{-\text{tip\_pow}}] \cup \bigcup_m [a_m, b_m] \cup [x_{\max}, \infty)$ with $b_m \le \frac{3}{2}a_m$:
- **Tip error:** $\le L_c \cdot 2^{-\text{tip\_pow}}$.
- **Tail error:** for $x \ge x_{\max} \ge 2$, $|\sinh((1+i\sigma)x+i\theta)| \ge \sinh x \ge \frac{1}{4}e^x$ and $|\cosh((1+i\sigma)x)| \ge \frac{1}{4}e^x$, giving tail $\le 2 L_c e^{-x_{\max}}$.
- **Bernstein-ellipse Gauss–Legendre error:** on each panel $[a_m, b_m]$ with midpoint $m_p$, half-width $h_p$, ratio $r = 2 h_p / m_p \le 2/5$, and Bernstein parameter $\rho = 1/r$, every $w \in E_\rho$ satisfies $|\operatorname{Re} w| \le (\rho+r)/2$ and $|\operatorname{Im} w| \le (\rho-r)/2$, so $z = m_p + h_p w$ obeys the exact inequality
  $$\operatorname{Re}((1+i\sigma)z) \ge m_p - \frac{h_p}{2}(\rho+r) - \frac{h_p}{2}(\rho-r) = m_p - h_p\rho = \frac{m_p}{2}.$$
  Since $|\sinh(u+iv)| \ge \sinh|u|$ and $|\cosh(u+iv)| \ge \sinh|u|$ for all real $u, v$, the integrand is uniformly bounded on $E_\rho$ by $M_{\mathrm{ell}} = (1 + |c_0| + \sum_j |c_j|)/(\sqrt{2}\pi\sinh(m_p/2))$. Standard Gauss–Legendre error (Trefethen Theorem 19.3) gives
  $$|I - I_n| \le 4 h_p M_{\mathrm{ell}} \frac{r^{2n}}{1 - r^2}.$$

### 4.2 Taylor enclosures, suffix truncation, and adaptive exact splitting

On each subinterval $[s_{\mathrm{mid}}-h, s_{\mathrm{mid}}+h]$ parameterized by $t \in [-1, 1]$:
- Nodes are sorted by $x_i.\mathrm{mid}()$ with precomputed lower bounds $x_{\mathrm{lo}}[i] = \min_{j\ge i} x_j.\mathrm{lower}()$ and suffix sums $S[i] = \sum_{j\ge i} |\text{coeff}_j|$. Whenever $(s_{\mathrm{mid}}-h)x_{\mathrm{lo}}[i] > x_{\max}$, the entire remaining sum satisfies $\sum_{j\ge i} |\text{coeff}_j| e^{-s x_j} \le S[i] e^{-(s_{\mathrm{mid}}-h)x_{\mathrm{lo}}[i]}$.
- Truncating $\exp((-1+i\sigma)(s_{\mathrm{mid}}+ht)x)$ at degree $d$ leaves complex remainder $\le e^{-(s_{\mathrm{mid}}-h)x}(\sqrt{2}\,x h)^d / d!$.
- Truncating $\exp(-r(s_{\mathrm{mid}}+ht))$ ($r > 0$) at degree $d$ leaves remainder $\le e^{-r(s_{\mathrm{mid}}-h)}(rh)^d / d!$.
- **Primary verifier (`verify_exact_final.py`)** expands $z^{(1/2)}(\eta_{\mathrm{mid}} + \sigma h t)$ via Cauchy's integral formula on $|z - \eta_{\mathrm{mid}}| = R_{\mathrm{eval}} = 0.4\sqrt{\eta_{\mathrm{mid}}^2+1}$ with uniform maximum bound $M_{\max}$ rigorously enclosed over $n_{\mathrm{arc}}$ covering arcs of $|z - \eta_{\mathrm{mid}}| = R_{\mathrm{bd}} = 0.8\sqrt{\eta_{\mathrm{mid}}^2+1}$ (note all poles of $\Gamma((1-iz)/4)$ lie at $\operatorname{Im} z = -1, -5, -9, \dots$, strictly outside $|z - \eta_{\mathrm{mid}}| \le R_{\mathrm{bd}}$ since $R_{\mathrm{bd}} < \sqrt{\eta_{\mathrm{mid}}^2+1}$). The $m$-point discrete Fourier aliasing error is bounded by $M_{\max}(R_{\mathrm{eval}}/R_{\mathrm{bd}})^m / (1 - (R_{\mathrm{eval}}/R_{\mathrm{bd}})^m)$ and the degree-$d$ Taylor tail by $M_{\max}(h/R_{\mathrm{bd}})^d / (1 - h/R_{\mathrm{bd}})$.
- **Independent non-Gamma, non-Cauchy verifier (`verify_independent_ray_final.py`)** evaluates $z^{(1/2)}(\eta)$ directly from its rotated-ray integral via $t = u^2$:
  $$z^{(1/2)}(\eta) = \frac{2 e^{-i\pi/4}(1+i\sigma)}{\sqrt{\pi}}\int_0^\infty \frac{u\,e^{i\eta(1+i\sigma)u^2}}{\sqrt{\sinh(2(1+i\sigma)u^2)}}\,du,$$
  with tip $[0, 2^{-\text{tip\_pow}_h}]$, geometric panels $b_m \le \frac{5}{4}a_m$ (where exact Bernstein-ellipse box enclosures guarantee $u_{\min} = x_{\min}^2 - r_y^2 - 2 x_{\min} r_y > 0$, hence $\operatorname{Re}((1+i\sigma)z^2) \ge u_{\min} > 0$), branch-cut-safe representation $\sqrt{2}e^{-w/2}/\sqrt{1-e^{-2w}}$ for $t \ge 1/2$, and tail error $\le |\text{pref}|e^{-u_{\max}^2}$.
- Both $F_\sigma(t) > 0$ and $\Delta_\sigma(t) > 0$ are certified on $t \in [-1, 1]$ by recursive Arb interval bisection (up to depth 28). If a subinterval's Taylor remainder ball straddles $0$ around a strictly positive center, the verifier performs exact adaptive re-expansion on $[s_{\mathrm{mid}}-h, s_{\mathrm{mid}}]$ and $[s_{\mathrm{mid}}, s_{\mathrm{mid}}+h]$ (up to `split_depth = 6`), aborting immediately if any center is negative or any ball fails to separate from $0$.

---

## 5. Exact Infinite-Tail Theorems ($s \ge E$)

Let $s_\theta = \sum_{j=1}^K |c_j|$, $\theta_{\min} = \min_j \theta_j > 0$, $b_0 = c_0 - \sum_j c_j/\sin\theta_j$, $A_1 = (1 + b_0)/(2\pi)$, and $A_2 = \sum_j c_j\cos\theta_j / (2\pi\sin^2\theta_j)$.

### 5.1 Asymptotics of $z^{(1/2)}(\pm s)$ and $d^{(1/2)}(\pm s)$

- **Negative tail bound on $d^{(1/2)}(-s)$:** From the $\theta$-integral, $0 < d^{(1/2)}(-s) \le \frac{\sqrt{2}}{\sqrt{\pi}} e^{-\pi s/2} \int_0^{\pi/2} (\sin\theta\cos\theta)^{-1/2}\,d\theta = \frac{\Gamma(1/4)^2}{\sqrt{2}\,\pi}\,e^{-\pi s/2} \approx 2.9587\,e^{-\pi s/2} < 4 e^{-\pi s/2}$, and thus $0 < \operatorname{Re} z^{(1/2)}(-s) < 2 e^{-\pi s/2}$.
- **Large-$s$ expansion of $z^{(1/2)}(\pm s)$:** Rotating $t = (1+i\sigma)x$ and subtracting $(2(1+i\sigma)x)^{-1/2}$ (which integrates exactly to $-i/\sqrt{2s}$ for $\sigma=-1$ and $+1/\sqrt{2s}$ for $\sigma=+1$) gives
  $$\bigl|z^{(1/2)}(\sigma s) - c_\sigma/\sqrt{2s}\bigr| \le \frac{\sqrt{2}}{\sqrt{\pi}}\int_0^\infty e^{-sx}\left|\frac{1}{\sqrt{\sinh(2(1+i\sigma)x)}} - \frac{1}{\sqrt{2(1+i\sigma)x}}\right| dx.$$
  Splitting at $x = 1/4$: on $[0, 1/4]$, $|v| = 2\sqrt{2}x \le 2^{-1/2}$, $|\sinh v/v - 1| \le 0.086 < 1/2$, and $|(1+u)^{-1/2}-1|\le |u|$, yielding $\le 0.863\,s^{-5/2}$; on $[1/4,\infty)$, $\frac{\sqrt{2}}{\sqrt{\pi}}(\sinh(1/2)^{-1/2} + 2^{1/4})e^{-s/4}/s \approx 2.054\,e^{-s/4}/s$. Hence whenever $3 E^{3/2} e^{-E/4} \le 1$, for all $s \ge E$,
  $$\bigl|z^{(1/2)}(-s) + i/\sqrt{2s}\bigr| \le 3 s^{-5/2}, \qquad \bigl|z^{(1/2)}(+s) - 1/\sqrt{2s}\bigr| \le 3 s^{-5/2}.$$

### 5.2 Negative tail ($\eta = -s$, all $s \ge E$)

1. **Diagonal lower bound:** $d_0(-s) > 0$ and $D(-s) \ge -\delta_D$, where $\delta_D = |c_0|e^{-\pi E} + 4|w|e^{-\pi E/2} + s_\theta e^{-(\pi/2+\theta_{\min})E}$.
2. **Real part of $Z(-s)$:** Integrating by parts three times on $f_0(t) = 1/\cosh t$ gives $|\operatorname{Re} z_0(-s) + \frac{1}{2\pi s}| \le \frac{1 + 1 + 4/(3\sqrt{6})}{2\pi s^3} < 0.41 s^{-3} < 4 s^{-3}$. Integrating by parts three times on $g(t) = 1/\sinh(t+i\theta)$ ($g(0) = -i/a$, $g'(0) = \cos\theta/a^2$, $g'' = g + 2g^3$, $g''' = -\cosh(1/\sinh^2 + 6/\sinh^4)$, $a = \sin\theta$) yields $|g''(0)| \le 2/a^3$ and $\int_0^\infty |g'''(t)|\,dt \le \frac{\pi}{2a} + \frac{3\pi}{2a^3}$ (via $u = \sinh t$). Summing gives
   $$\operatorname{Re} Z(-s) = \gamma - \frac{A_1}{s} + \frac{A_2}{s^2} + r_R(s), \qquad |r_R(s)| \le \frac{R_1}{s^3} + \varepsilon_R,$$
   with $R_1 = 4|1+c_0| + K_3/(2\pi)$, $K_3 = \sum_j |c_j|((2 + 3\pi/2)/\sin^3\theta_j + \pi/(2\sin\theta_j))$, and $\varepsilon_R = 2|w|e^{-\pi E/2}$.
3. **Imaginary part of $Z(-s)$:** Using the reflection identity, $|\operatorname{Im} Z_c(-s)| \le \varepsilon_I = (|1-c_0|e^{-\pi E/2} + s_\theta e^{-\theta_{\min}E})/2$, and $|\operatorname{Im} Z(-s)| \le \varepsilon_I + |w|/\sqrt{2s} + R_h s^{-5/2}$ with $R_h = 3|w|$.
4. **Conclusion:** Setting $t_E = 1/E$ and $r_E = |A_2| t_E + R_1 t_E^2$, whenever $\gamma \ge 0$, $A_1 > 0$, $U > \gamma$, $U - \delta_D > 0$, $\gamma - A_1 t_E - |A_2| t_E^2 - R_1 t_E^3 - \varepsilon_R > 0$, and both
   $$M_{\mathrm{const}} = U(U - \delta_D) - \gamma^2 - 2\gamma\varepsilon_R - \varepsilon_R^2 - \varepsilon_I^2 - \sqrt{2}|w|\varepsilon_I t_E^{1/2} - 2 R_h \varepsilon_I t_E^{5/2} > 0,$$
   $$M_{\mathrm{lin}} = \left(2\gamma A_1 - \frac{w^2}{2}\right) - \Bigl[A_1^2 t_E + 2(\gamma+\varepsilon_R)r_E + r_E^2 t_E + \sqrt{2}|w|R_h t_E^2 + R_h^2 t_E^4\Bigr] > 0,$$
   we have $(d_0(-s)+U)(D(-s)+U) - |Z(-s)|^2 \ge M_{\mathrm{const}} + M_{\mathrm{lin}}/s > 0$ and $d_0(-s)+U > 0$ for **all** $s \ge E$.

### 5.3 Positive tail ($\eta = +s$, all $s \ge E$)

Assuming $3 E^{3/2} e^{-E/4} \le 1$ and $\sqrt{2} E^2 > 6$, set $a_{\mathrm{low}} = 1 - e^{-\pi E} \le d_0(+s)$, $d_{h,\mathrm{low}} = 0$ if $w \ge 0$ (since $d^{(1/2)} > 0$) or $w(\sqrt{2} t_E^{1/2} + 6 t_E^{5/2})$ if $w < 0$, and
$$d_{\mathrm{low}} = c_0 a_{\mathrm{low}} + d_{h,\mathrm{low}} - |c_0|e^{-\pi E} - \sum_{j=1}^K |c_j|e^{-(\pi/2-\theta_j)E} \le D(+s),$$
$$z_{\mathrm{up}} = |\gamma| + \frac{L_c}{E} + |w|\!\left(\frac{t_E^{1/2}}{\sqrt{2}} + 3 t_E^{5/2}\right) \ge |Z(+s)|.$$
Checking $a_{\mathrm{low}} + U > 0$, $d_{\mathrm{low}} + U > 0$, and $(a_{\mathrm{low}} + U)(d_{\mathrm{low}} + U) - z_{\mathrm{up}}^2 > 0$ proves positivity for **all** $s \ge E$.

---

## 6. Certified Results, Independent Cross-Checks, and Scope Notes

**Certified universal upper bound:** $c_{\mathrm{BM}} \le 0.038450567$ (`72` exponential angles $C_{\theta_j}$ + $B_0$ + $P_{1/2}$ + $\gamma\Pi$, witness SHA-256 `bc72da4e74d1c1d1...`, $\gamma=0.0384505665599158...$, $b_0\approx -0.370325$, $\|b\|_1\approx 9.211e+24$).

- Improvement vs. prior Physics Commons record `#1254` (`0.038450897`): **`-3.300e-07`**.
- Comparison vs. Fewster & Kirk-Karakaya (2025) conjectural upper endpoint (`0.038450568`): **strictly below (`-1.000e-09`)**.
- Deterministic parallel replay (`p1` vs `p1_dbl`): **byte-identical (`sha256=ad398170e5f28367...`)**.

| Run | Verifier | Bits | Extent $E$ | Intervals ($- / +$) | $\min\Delta$ floor ($- / +$) | Negative tail ($s \ge E$) | Positive tail ($s \ge E$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| Primary (`receipt_primary.json`) | `cauchy_gamma_exact_v2` | `416` | `2^{70}-1 = 1,180,591,620,717,411,303,423` | `1684` / `23047` | `7.137e-13` / `7.810e-14` | `cm>3.384e-11`, `ln>5.712e-05`, `A2=+1.3638` | `>9.852e+16` |
| Higher-prec (`receipt_cfg2.json`) | `cauchy_gamma_exact_v2` | `480` | `2^{72}-1 = 4,722,366,482,869,645,213,695` | `2018` / `5329` | `2.353e-12` / `2.180e-13` | `cm>3.384e-11`, `ln>5.712e-05`, `A2=+1.3638` | `>9.852e+16` |
| Independent ray (`receipt_independent_ray.json`) | `independent_rotated_ray_no_gamma_no_cauchy` | `448` | `2^{72}-1 = 4,722,366,482,869,645,213,695` | `1732` / `23095` | `7.137e-13` / `7.810e-14` | `cm>3.384e-11`, `ln>5.712e-05`, `A2=+1.3638` | `>9.852e+16` |

- **Independent symbol and tail-constant cross-check (`crosscheck_v2.py`):** Verified at 256-bit Arb precision with `overlap=True` on every check: $z^{(1/2)}(\eta)$ Gamma formula vs. direct rotated-ray $t=u^2$ integral (residual $\le 2.27\times 10^{-18}$), reflection identity ($\le 8.8\times 10^{-71}$), $z_0$ digamma vs. rotated-ray integral ($\le 1.36\times 10^{-21}$), $P_{1/2}$ $\theta$-integral vs. Gamma formula ($\le 3.21\times 10^{-12}$), $C_\theta$ diagonal formula vs. averaged kernel ($\le 1.06\times 10^{-21}$), $C_\theta$ off-diagonal rotated ray vs. shifted contour ($\le 1.71\times 10^{-21}$, reflection residual $\le 5.74\times 10^{-22}$), and all tail constants ($I_\theta$ prefactor $= 2.9587 < 4$, $r_0 s^3 \le 0.1685 < 4$, $P_{1/2}$ remainder $\cdot s^{5/2} \le 0.2352 < 3$, $\operatorname{csch}$ $A_1,A_2,K_3$ remainder $\cdot s^3 \le 4.905 \le 10.216$).
- **Scope and limitations:** This is a computer-assisted rigorous proof implemented in Python using `python-flint 0.9.0` (FLINT/Arb); it is **not** a Lean/Coq formalization. Problem 13 carries the `no-checker` label on Physics Commons because the legacy official v2 checker accepts only discrete `regions_parity` certificates (at most 64 regions), which submission `#161` proved cannot beat `0.0385589906`. Accordingly, this proof is a standalone whole-line Track B certificate.

## 7. References

1. A. J. Bracken and G. F. Melloy, *Probability backflow and a new dimensionless quantum number*, J. Phys. A **27**, 2197–2211 (1994).
2. M. Penz, G. Grübl, S. Kreidl, and P. Wagner, *A new approach to quantum backflow*, J. Phys. A **39**, 423–433 (2006).
3. D. Trillo, T. P. Le, and M. Navascués, *Quantum advantage in quantum backflow*, npj Quantum Inf. **9**, 69 (2023).
4. C. J. Fewster and B. Kirk-Karakaya, *Improved bounds on the quantum backflow constant*, Proc. R. Soc. A **481**, 20250577 (2025), arXiv:2505.13184v2.
5. L. N. Trefethen, *Approximation Theory and Approximation Practice*, SIAM (2013), Theorem 19.3.
6. Physics Commons prior Problem 13 records: `#91` (`0.038589314`), `#161` (`0.038587988`, v2 floor `> 0.0385589906`), `#1254` (`0.038450897`, refined in `#2449` to `0.038450896811` for fixed coefficients).
