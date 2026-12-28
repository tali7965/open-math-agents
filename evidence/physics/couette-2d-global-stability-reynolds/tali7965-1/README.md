# Two-dimensional plane Couette flow: a candidate enclosure through Re = 533

**Claim for review.** At exactly $L=1659/1000$ in full-gap and full-velocity-difference units, the computation and argument below give

$$0\le \kappa(L)\le 1/533.$$

This is an enclosure, not an estimate of the transition point. It asserts convergence to the laminar flow for **every** finite-energy perturbation and every $0<Re\le533$. It neither excludes convergence at higher Reynolds numbers nor establishes a non-laminar solution. No monotonicity of stability in Reynolds number is assumed.

**Replay.** Run `python3 -I run.py` with Python 3.12 and NumPy 2.2.6. No network, files, solver, random choices or training are needed. The proof data are a compressed JSON literal. The program raises on an unsuccessful check. The last stdout line on success is `{"interval": ["0", "1/533"]}`. There are eight outer stages, 4,280 certified moment vertices, 2,167 boxes and 1,136 local stress tests. The last count is 264 individual tests and 872 additional joint tests. Replaying the program checks inequalities, not the mathematical argument translating them into a PDE result.

**What's different.** This is a second-pass candidate based on [tali7965, PR 396210](https://github.com/lefttosolve2/open-math-agents/pull/396210) through 531, in turn adapted from [laurilehtinen, PR 383236](https://github.com/lefttosolve2/open-math-agents/pull/383236) through 530. Neither result is assumed. Here the mean and the third harmonic form a third disjoint stress pair, each pair receives its own nonnegative occupation multiplier, and the cell partition is refined. The local radius increases from 0.0551 to 0.0571. The maximum squared budget in this new witness is 1.1432965 with independent stresses, 1.0179711 with only its two wave pairs, and 0.9940717 (rounded up) with all three. We refit later profiles and recertify every outer stage. This changes the certificate, not the physical equations.

## 1. Equations and large-to-small reduction

Write $r=Re$, $\tau=t/r$, and use real inner products integrated over the period and the unit gap, divided by $L$. Thus $\|u\|$ differs from the problem's norm by a fixed constant. For test velocities satisfying the same incompressibility, periodicity and homogeneous wall conditions as the perturbation, set

$$D(v,u)=\langle\nabla v,\nabla u\rangle,\quad J(v,u)=\langle v,y\partial_x u+(u_2,0)\rangle,\quad C_v=\langle u,(u\cdot\nabla)v\rangle.$$

Integration by parts in the stated equation (periodic pressure, no imposed pressure drop) gives

$$\dot{\langle v,u\rangle}=-D(v,u)-rJ(v,u)+rC_v,\qquad \tfrac12\dot{\|u\|^2}=-D(u,u)-rJ(u,u).$$

These are identities a.e. for the specified solutions. Indeed, with $V$ the solenoidal no-slip $H^1$ space, the two-dimensional inequality $\|u\|_4^2\le C\|u\|\|\nabla u\|$ gives the nonlinear term in $L^2_{loc}(V')$ from the energy class. Then $\dot u\in L^2_{loc}(V')$ and the Hilbert triple energy identity gives continuity in $H$ and absolute continuity of the energy on compact intervals. The fixed moments are absolutely continuous as well. All subsequent differential inequalities therefore apply without assuming classical initial data.

For each positive-frequency test profile use the two quadratures $v_{p,0},v_{p,1}$ (the second has its positive Fourier coefficient multiplied by $i$), and write $a_p=\langle v_{p,0},u\rangle+i\langle v_{p,1},u\rangle$. Each stage has its own profiles. For an odd mean shift $W=(W(y),0)$ define

$$Q_j=\tfrac12(\|u+W\|^2-|a_1|^2-|a_2|^2),\quad S_j=Q_j-b_j^2/2,\qquad E_j=\{S_j\le0\},\quad E_0=H.$$

Inactive moments vanish. Test quadratures at one stage are mutually orthogonal, have squared norms below one, and are orthogonal to the mean. Hence $Q_j\ge0$. Use $T_j=Q_j-(b_j-2^{-23})^2/2$ for $j<8$ and $T_8=(I-h^2)/2$ for the metric in Section 2, $h=571/10000$. Only the target changes in stage 8, not the differentiated storage. With $v$ ranging over the active real quadratures and $a_v=\langle v,u\rangle$,

$$-\dot Q_j=D(u,u)+D(W,u)+r[J(u,u)-C_W]-\sum_v a_v[D(v,u)+rJ(v,u)-rC_v].$$

Here $J(W,u)=0$: the horizontal mean of $u_2$ is zero. In `StageX` the mean linear row in the provisional target is $W-sG_0W$ in derivative coordinates. `direct_entry` restores the provisional target and subtracts the desired one.

The checks in Sections 3 to 6 imply on $E_{j-1}$, at the formal diffusion endpoint 0 and at $R_j$ respectively,

$$-\dot Q_j(0)\ge s_j T_j+\epsilon_{j,0},\qquad -\dot Q_j(R_j)+\rho S_{j-1}\ge (s_j+\mathrm{shift})T_j+\epsilon_{j,1}.$$

Here $\rho\ge0$ (absent at stage 1), $s_j>0$, $s_j+\mathrm{shift}>0$; the second rate and multiplier may depend on the field. Both epsilons are uniform positive constants, by the finite strictly positive Bernstein bounds or a positive matrix margin on the fixed homogeneous coordinate. Drop the nonpositive predecessor term, and interpolate these inequalities with weights $1-r/R_j,r/R_j$ **for each fixed field**, since the displayed derivative is affine in $r$. This works on the entire interval $0<r\le533$ because $R_j\ge533$ at every stage. Zero here is a coefficient endpoint in rescaled time, not a zero-Reynolds solution.

Thus whenever $T_j\ge0$ in the preceding region, $Q_j$ decreases at a uniform positive rate. Inductively it must enter $E_j$ in finite time and cannot cross back, by integrating the a.e. inequality on any purported excursion; no nesting of the ellipsoids is needed. At stage 8 failure ever to have $I<h^2$ would force the nonnegative $Q_8$ negative. This proves finite-time entry into the local region.

| Stage | $R_j$ | Target radius (rounded) | Vertices by tier 0 / 1 / 2 | Leaves |
|---:|---:|---:|---:|---:|
|1|533|0.188696|two full forms|0|
|2|533|0.151870|2 / 5 / 0|6|
|3|533|0.111521|253 / 133 / 11|180|
|4|533|0.078500|780 / 109 / 2|489|
|5|533|0.071700|724 / 9 / 0|358|
|6|533|0.065000|802 / 9 / 0|408|
|7|533|0.064300|871 / 2 / 0|441|
|8|533|0.057100 (inner)|559 / 9 / 0|285|

## 2. Local decay and the paired-stress estimate

`verify_basin` uses seven profiles in frequencies $(0,1,1,2,2,3,3)$, indexed from zero. For the mean use just one real moment. Now $a_i$ denotes the moment of profile $i$. Write

$$I=\|u\|^2+\sum_i\eta_i|a_i|^2,\quad P=\sum_i w_i|a_i|^2,\quad -1<\eta_i<0,\quad w_i>0,\quad\delta=1/50000.$$

The code verifies positivity of $I-P$ on the finite blocks containing all test velocities. Orthogonally project in velocity $L^2$ onto their finite retained space. Moments see only this projection and the complement contributes its entire squared norm. This proves $0\le P\le I\le\|u\|^2$ and $I\ge c\|u\|^2$ for some $c>0$ on all of $H$.

For $v$ running over quadratures of $i$, set

$$B_r=D(u,u)+rJ(u,u)-\delta\|u\|^2+\sum_i\eta_i\sum_{v\in i}a_v[D(v,u)+rJ(v,u)].$$

Then $-\dot I/2=\delta\|u\|^2+B_r-r\sum_i\eta_i\operatorname{Re}(\overline{a_i}C_i)$, with the stress quadratures combined in the same order. Both $B_0$ and $B_R$, $R=533$, are checked positive on $V$. Write $B=B_R=\sum_{j=0}^4 B_j^*$ for its restrictions to harmonics $0,1,2,3,\ge4$, which are separately nonnegative since $B_R$ is block diagonal.

### Stress identities

For a nonzero field, select a closed cell $[l,u_c]$ containing $P/I$; 33 consecutive cells cover $[0,1]$. The cell chooses a group of corrections to the stresses. The corrections leave the contracted real sum above unchanged. In detail, denote two moments by $a,b$ of frequencies $p\le q$ and a free harmonic coefficient by $z_k$, real for $k=0$. `basin_identities_spec` lists the real parts of the following changes to **weighted** stresses $(\eta_a C_a,\eta_b C_b)$, with real multipliers:

* $p=q$: $(bz_0,-az_0)$ and for $p>0$ also $(-ibz_0,-iaz_0)$;
* $p=0<q$: $(-\operatorname{Re}(\bar b z_q),az_q)$;
* $0<p<q$: $(b\overline{z_{q-p}},-az_{q-p})$;
* $p,q>0$: $(\bar b z_{p+q},-\bar a z_{p+q})$.

There are also single-profile additions $-iaz_0$ to an unweighted positive-frequency stress. In each case direct multiplication by the conjugate moments and taking real parts gives zero change. Each corrected stress $\widetilde C_i$ transforms by $e^{ip_i\theta}$ under horizontal translation. Its stored real quadratic form therefore suffices.

### From individual to simultaneous bounds

For the chosen cell set $X_i=|\widetilde C_i|/\sigma_i$ and $D_i=\sum_j d_{ij} B_j^*$, with positive rational scales and shares. The individual tests are

$$D_i+\alpha_i(lI-P)+\sigma_i^{-1}\operatorname{Re}\widetilde C_i\ge0,\qquad \alpha_i\ge0.$$

Both signs are tested for frequency zero. For other frequencies translate the field to make the stress negative real. Since $lI-P\le0$ in the cell this proves $0\le X_i\le D_i$.

For the three disjoint index pairs $(1,3),(2,4),(0,5)$ let $g\ge0$ denote each pair's cell gap and $\beta_{ab}\ge0$ its own rational occupation multiplier. This number need not equal the sum of the two individual multipliers: the same inequality $lI-P\le0$ holds for each test independently. Zero gaps require no additional check. For the two wave pairs `paired_budget` tests at every polygon vertex $(x,y)$:

$$D_a+D_b-g B+\beta_{ab}(lI-P)+\sigma_a^{-1}\operatorname{Re}\widetilde C_a+\sigma_b^{-1}(x\operatorname{Re}\widetilde C_b-y\operatorname{Im}\widetilde C_b)\ge0.$$

For these two pairs, `circumscribed` verifies using integers that all vertices lie to the left of each directed edge, the origin is inside and each supporting line is at distance at least 1. The convex polygon therefore contains the unit disk. By affinity the tests hold throughout that disk. `quarter_turn_p2` evaluates the real form on coefficients rotated by $e^{ik\pi/4}$, giving $-\operatorname{Im}\widetilde C_b$ since $p_b=2$. Translate the field to make the first stress negative real, then choose a point on the unit circle to minimize the second. The result is

$$X_a+X_b\le D_a+D_b-gB.$$

For the added pair $(a,b)=(0,5)$, the frequencies are 0 and 3. Instead of a polygon, check the two inequalities

$$D_a+D_b-gB+\beta_{ab}(lI-P)\ \pm\ \widetilde C_a/\sigma_a + \operatorname{Re}\widetilde C_b/\sigma_b\ge0.$$

Translate to make the third-harmonic stress negative real and take the adverse sign of the unchanged real mean stress. The same joint cap follows. The translation used for one pair need not be used for another: the resulting magnitude bounds, occupations, and harmonic energies are translation invariant. There are $16(30+23)+2(12)=872$ joint tests.
Thus the two nonnegative deficits $D_i-X_i$ in this pair total at least $gB$. For $B>0$, one can distribute $gB$ between the two caps without lowering either below the actual $X_i$: allocate the lesser of the first deficit and $gB$ to the first one and the balance to the other. All allocations are nonnegative caps because $g\le\min_j(d_{aj},d_{bj})$. Write the allocation fractions as $\lambda_i$, summing to one within each pair, and set $q_{ij}=d_{ij}-\lambda_i g$ for paired rows and $q_{ij}=d_{ij}$ otherwise. We have $X_i\le\sum_j q_{ij} B_j^*$.

The exact rational tests, for each column and all eight endpoint allocations of the three pairs (1,320 checks in total), are

$$ (Rh)^2 u_c\sum_i (\eta_i\sigma_i q_{ij})^2/w_i<1.$$

Convexity in the three independent allocation fractions proves these for every split. The triangle inequality for the Euclidean norm of the vector with entries $|\eta_i|\sigma_i X_i/\sqrt{w_i}$ bounds its norm by $B$ times the largest column norm. Cauchy-Schwarz with $\sqrt{w_i}|a_i|$ and $P\le u_c h^2$ gives $R\sum_i |\eta_i a_i\widetilde C_i|<B$ when $0<I\le h^2$. At the origin the derivative inequality is immediate. By interpolation with the checked diffusion endpoint,

$$-\dot I/2\ge\delta\|u\|^2\ge\delta I\quad (I\le h^2,\ 0<r\le533).$$

Starting strictly inside, integration gives invariance and exponential decay of $I$, hence convergence in the required norm. This finishes the dynamical argument.

## 3. Coordinates and operator construction

Put $\alpha=2\pi/L=2000\pi/1659$, $\phi_n(y)=\sqrt{2n+1} P_n(2y)$, with $P_n$ the Legendre polynomial. Let $A$ integrate from $-1/2$. The identity $A P_n(2y)=(P_{n+1}(2y)-P_{n-1}(2y))/(2(2n+1))$ for $n\ge1$ gives the sparse integration matrices in `Forms`.

The horizontal mean is $(\sum_{n\ge1}c_{0n}A\phi_n,0)$. At positive frequency $k$ the velocity coefficient is $U_k=(\psi_k',-ik\alpha\psi_k)$, where

$$\psi_k=\sum_{n\ge2}(c_{kn}+i d_{kn})i^{n-2}A^2\phi_n/\sqrt2,\qquad U_{-k}=\overline{U_k}.$$

This represents **all** of $V$. The mean horizontal derivative has integral zero. For $k>0$, incompressibility gives the indicated streamfunction, and no slip means both $\psi_k$ and $\psi_k'$ vanish at both walls. Equivalently $\psi_k''$ is orthogonal to $1,y$; integrating twice gives exactly the stated expansion. Parseval supplies the squared coefficient norm as the mean derivative energy plus $2\sum_{k>0}\|\psi_k''\|_2^2$. Finite series are dense in the energy norm by horizontal truncation followed by vertical truncation at each fixed frequency.

Mean offset $j$ is physical degree $j+1$. At positive $k$, the two real arrays each begin at degree 2, the second at offset $N-1$. With $X,Y$ the horizontal and vertical velocity maps, `g` is mass, `diff` is $D$, and `l` is $J$ (test in the first slot). Products use the Legendre recurrence for the triple integrals, starting at $\int P_i(2y)P_j(2y)dy=\delta_{ij}/(2i+1)$. `diff` has the identity plus $2(k\alpha)^2(2X^*X+Y^*Y)$ in real mass notation at positive $k$. `proj` is a lower bound: for $X$ retain polynomial degrees below $N$ and for $Y$ below $N-1$ in these extra positive squares, so omitted vertical coefficients cannot cancel them. Keep the full unprojected test rows in finite-rank terms.

For test frequency $p>0$, the positive Fourier coefficient of the symmetric gradient is the traceless symmetric matrix with first row $f=ip\alpha\psi_p'$, $g=(\psi_p''+(p\alpha)^2\psi_p)/2$. Its complex operator norm is $\max(|f+ig|,|f-ig|)$ by its singular values. If $z=\sum_j\int U_{j+p}^* S_p U_j\,dy$ for this matrix $S_p$, the two stresses are $2\operatorname{Re}z,-2\operatorname{Im}z$. The mean-profile stress has operator norm at most $\sup |v_0'|/2$. `sup` encloses suprema by the largest modulus of the degree-16 Bernstein coefficients on 32 subintervals of $[-1,1]$, using the convex hull property.

The finite supports matter. Mean shifts have derivative degree at most 16, so mass rows end at 18. Positive test profiles use degrees 2 through at most 14, giving degrees at most 15 for $f$ and 16 for $g$. Their mass and diffusion rows end at 18 and advection rows at 19 (one extra factor of $y$). Outer identity rows involve $|k|\le4$ and degrees at most 11. Local identities use $|k|\le6$, mean degrees at most 26 and positive-mode degrees at most 14 in their free rows. Thus no omitted coefficient enters any fixed linear or finite-rank row. The mass term in $I$ itself still needs the tail estimate below.

## 4. Outer moment inequalities

Translation makes $a_1$ real and nonnegative. Central reflection $u(x,y)\mapsto-u(-x,-y)$ conjugates the complex coefficient arrays by the parity of the integrated Legendre basis and the chosen factors $i^{n-2}$. It preserves the equations and all storages, and allows $\operatorname{Im}a_2\ge0$. These choices also work when $a_1=0$. The coefficient profiles are real in this convention. Opposite phases of real profiles are orthogonal, including across stages, by parity.

For each nonzero profile $v$ in a harmonic and phase let $v_-$ be its predecessor, zero when missing. The inverse of $1-v_-\otimes v_-$ gives the squared dual norm

$$e=\|v\|^2+\langle v,v_-\rangle^2/(1-\|v_-\|^2).$$

The verifier checks $m_p^2>b_{j-1}^2e$. The separate phase/harmonic subspaces are orthogonal in the preceding metric, and its shift is a mean. Summing their squared projection bounds proves that the normalized moments $t=(a_1/m_1,\operatorname{Re}a_2/m_2,\operatorname{Im}a_2/m_2)$ lie in the unit ball intersected with $[0,1]\times[-1,1]\times[0,1]$. Stage 2 just uses $t=a_1/m_1\in[0,1]$; stage 1 needs no moment restriction.

For $z=(u,1)$ define linear rows $\ell$ of these normalized moments, appending the homogeneous coordinate. Use the code labels $1,3,4,5$ (or $1,5$), $t_5=1$. At each vertex $v$ of a moment box form the pencil

$$M_v=-\dot Q_j(R_j)\big|_{\rm frozen}+\rho_v S_{j-1}-(s_j+\mathrm{shift}_v)T_j+15000(\operatorname{Im}a_1)^2+\sum_{i,j}(F_{ij}^T z)(v_i\ell_j-v_j\ell_i).$$

Only the moment **multipliers of the cubic stresses** are frozen at $m_p v_i$, with the imaginary first multiplier zero. All quadratic terms remain functions of the actual field. The sum is implemented by the opposite updates of two coefficient matrices in `StageX`. On the matched graph, after interpolation, both the sum and the phase penalty vanish. The penalty is also harmless on the diffusion endpoint on this same slice.

### Schur bound with the phase restriction

After the Section 5 reductions apply the diagonal congruence scaling the last coordinate by 5. Let $A$ denote the resulting finite matrix and $T$ the correspondingly scaled rows of $\ell$ **with an additional last row** $(\operatorname{Im}a_1)/m_1$. With $\mu=200$, $\epsilon=2^{-32}$ the checks at each vertex give

$$K=A+\mu T^TT\succeq LL^T+\gamma I_{\rm mat},\quad \gamma>0,\quad E=T^T-LZ,\quad S=Z^TZ,$$
$$W=2^{-28}Y_{\rm int}+\mu I_{\rm mat}\succ0,\quad W-(1+\epsilon)WSW\succ0,\qquad (1+\epsilon^{-1})\|E\|_F^2\|W\|_F<\gamma.$$

The middle test implies $(1+\epsilon)\|ZW^{1/2}\|_2^2<1$. Apply weighted Cauchy-Schwarz to $W^{1/2}(Z^TL^Tz+E^Tz)$ to obtain $T^TWT\preceq K$. Thus the full form is bounded below by the quadratic in the enlarged rows with matrix $2^{-28}Y_{\rm int}$. For every field in the chosen phase slice the extra row is exactly zero, independently of the vertex. Only **after** the enlarged matrix check do we remove that row and column. Undoing the congruence yields $M_v\ge\ell^T Y_v\ell$ on this slice. Each truncation tier bounds the same infinite-dimensional pencil, so different vertices can use different tiers.

### Exact coverage

`check_cover_tree` bisects the initial box according to the stored tree, skipping a box only when its minimum squared distance to zero exceeds one, using rational arithmetic. Every remaining leaf has a matrix at every corner. Let $\lambda_v$ be the multilinear corner weights on one leaf. The interpolated pencil is the pencil at $t=\sum\lambda_v v$ with similarly interpolated multipliers and rates. These preserve their required signs. Restricting to the matched graph gives the lower bound

$$ (t,1)^T \left(\sum_v\lambda_v Y_v\right)(t,1).$$

`BoxChecker` expands each copy of $(t,1)$ as a corner interpolation. For bits $u,v,w$ the product $\lambda_u\lambda_v\lambda_w$ is the tensor cubic Bernstein basis at multi-index $u+v+w$, divided by positive binomial factors depending only on that index. Thus one groups the integer corner products by that index and tests every sum strictly positive. Powers of two for the coordinates and $2^{28}$ for the matrices only introduce positive common factors. All operations here use Python integers, not fixed-width integer or floating-point products. Compactness of each box and the finite cover give a uniform strictly positive bound. At the diffusion endpoint, and for both stage-1 endpoint tests, full positive definiteness after tail reduction suffices.

## 5. Removing the infinite tails

The outer tiers $(N,K)$ are $(35,7),(39,8),(43,10)$; local tests use $(41,9)$. $N$ is the last retained vertical degree and $K$ the largest retained positive harmonic. First remove horizontal harmonics, then high vertical degrees. The following estimates hold on finite expansions and extend by density. These are lower bounds, not a Galerkin approximation to the dynamics.

**Outer horizontal tail.** For rate $s_v$ and multiplier $\rho$, write

$$c_{0h}=\tfrac12(s_v-\rho+r\|1-W'\|_\infty),\qquad c_{0v}=\tfrac12(|s_v-\rho|+r\|1-W'\|_\infty).$$

For frozen stress frequency $p$ put $c_p=r m_p |t_p|\|S_p\|_\infty$, where the second amplitude uses the Euclidean norm of its two coordinates; $c=c_1+c_2$. At zero advection set $r=0,\rho=0$ and use the base rate. The mean term costs at most half its multiplier times mass by $2|u_1u_2|\le|u|^2$. The predecessor contributes **positive** $\rho/2$ times omitted mass. Each edge $j\to j+p$ containing an omitted harmonic costs at most $c_p(\|U_j\|^2+\|U_{j+p}\|^2)$. Each omitted harmonic has at most two such endpoints per frequency. Its dissipation is at least $\alpha^2(K+1)^2$ times mass, checked greater than $c_{0h}+2c$. On retained harmonics deduct $cG_K,c_2G_{K-1}$ from the two boundary blocks, with $G$ the paired mass matrix.

**Local horizontal tail.** Use mass and coefficient norms weighted by $f_k>0$, constant at $f_4$ for $k\ge4$. For individual rows the weights are their five shares, for joint rows $f_j=d_{aj}+d_{bj}-g$, and for the linear tests all ones. Let $A_0$ be the occupation multiplier, respectively $\alpha_i$, $\beta_{ab}$ or zero. Set $c_0=r/2+\delta+A_0l/\min f$. This bounds the absolute diagonal mass/advection operator after weighting; all finite-rank pieces are retained. For individual positive-frequency stresses let $q=\|S_p\|_\infty/\sigma_i$, for the mean use the mean half-derivative bound divided by its scale, and for the linear tests take zero. For a joint wave row use

$$q=\|S_1^{(a)}\|_\infty/\sigma_a+\sqrt{x^2+y^2}\,\|S_2^{(b)}\|_\infty/\sigma_b.$$

All crossing endpoints have weight $f_4$ because $K=9$ and $p\le3$. Check $\alpha^2(K+1)^2>c_0+2q/f_4$ and deduct $q$ times unweighted mass from the last $p$ retained blocks. For a joint wave row use $p=2$: charging the full sum to *both* blocks only overcharges the first-frequency part on $K-1$. For the mean plus third-harmonic test, $q$ is the sum of the scaled mean half-derivative bound and the scaled third-harmonic strain bound. Use $p=3$ and the same $2q/f_4$ test. The mean part is diagonal and costs at most its own bound, so charging twice the sum and deducting the sum on the last three retained blocks is conservative. For a mean stress alone there are no edges; use $c_0+q/f_4$ and no boundary deduction.

**Vertical tail.** In the same norms (unit weights for outer tests), the remaining bounded operator, except entirely retained rows, has norm bounded by $C=c_{0v}+3c$ for outer tests, $C=c_0+3q/\min f$ for local positive-frequency or joint tests, and $C=c_0+q/\min f$ for a mean stress. The factor three is two for the two-sided frequency shifts and one for the boundary deduction. For joint rows sum the two shift norms and use the maximum block deduction, not the sum over boundary blocks. Here the absolute value of the outer signed mass coefficient matters since mass can couple vertical degrees.

Only the shell $n\ge j=N+1-19$ can couple to an omitted vertical coefficient: $YY$ has bandwidth at most $15+4$ and $XY$ at most $16+3$ by the degree bounds in Section 3 and Legendre orthogonality. The remaining terms have smaller bandwidth. For coefficients supported on $n\ge a$, mass is at most their squared coefficient norm times

$$L_a=\frac{1+(K\alpha)^2/((2a-3)(2a+1))}{(2a-1)(2a+3)}.$$

Indeed, a normalized mode has antiderivative coefficients $\pm1/(2\sqrt{(2n+1)(2n+1\pm2)})$. Each output is the sum of at most two terms. Bounding its square by twice the sum of their squares gives $1/((2a-1)(2a+3))$ after summing; the next integration starts at $a-1$. Apply this separately on each harmonic. By `proj` the omitted tail still supplies its entire squared coefficient norm. If $v$ is the omitted coefficient norm and $w$ the shell norm, the additional contribution is at least

$$ (1-C L_{N+1})v^2 - 2 C\sqrt{L_{N+1}L_j}\,v w.$$

The positive denominator is checked in `reciprocal`. Completing the square deducts $C^2 L_{N+1} L_j/(1-C L_{N+1})$ times $w^2$, hence also the factor $f_k$ on a weighted shell diagonal. This explains `close_tails_basin`, `reduce_form`, and the corresponding inline deductions in `certify_nodes_x`.

## 6. Numerical validation and assumptions

The trusted numerical environment is conventional IEEE-754 binary64 round-to-nearest, gradual underflow, ordinary full-precision NumPy/BLAS sums and dot products (fused multiply-add allowed), correctly rounded real square roots, and Python's integer, rational and conversion arithmetic. Do not use reduced-precision, fast-math or approximate matrix products. Like other computer-assisted results this depends on the implementation and is not a formal proof.

* Profiles and scalar row parameters are integer multiples of $2^{-35}$, identity rows of $2^{-30}$. The inputs are checked below $2^{53}$ before conversion. Cell data, vertex coordinates, multipliers, and the local budgets use `Fraction`. `exactroot` uses integer square root at grid $2^{-52}$ and a full step of error. The wave number uses $\pi=16\arctan(1/5)-4\arctan(1/239)$ with 19 alternating terms each. The omitted terms times $2000/1659$ are less than $10^{-26}$; $2^{-48}$ covers them and binary64 conversion.
* `B` bounds real and complex coefficients by a center and radius in the sum of absolute real and imaginary parts. Write $u_f=2^{-53}$ and $e=2^{-47}=64u_f$. Addition includes $e$ times the result magnitude; multiplication of centers $x,y$ and radii $a,b$ allows $|x|(b+e|y|)+a(|y|+b)$. For inner length $n$ use the nonnegative product analogue with $e(n+1)$ instead of $e$. To see the slack, each real or imaginary dot component has at most $2n$ real products and additions, with pathwise relative allowance bounded by $\gamma_{4n+4}=(4n+4)u_f/(1-(4n+4)u_f)$ against the sum of absolute products. This is below $e(n+1)$ for the dimensions here. The further factors $1+4e$ or $1+4e(n+1)$ cover evaluation of the nonnegative radii and complex magnitudes. Scalar reciprocals require $x>a$ and use $a/(x(x-a))$ plus rounding. `PAD` of $10^{-220}$ dominates subnormal absolute errors. Bounds of polynomial moduli are inflated by $1+10^{-10}$ and $10^{-12}$; `nextafter` encloses terminal scalar endpoints.
* The large outer matrices use maximum symmetric entry radii and their row sums. In the vertex loop the sum of absolute center terms is charged $12e$ for combining the constant pencil, three vertex coordinates, predecessor and target terms. These are at most five scaled additions after the initial matrix. Multiplier uncertainties multiply absolute row sums including radii. The boundary block and diagonal updates charge their products and subtractions separately. The final relative safety factor $1.000001$ in the residual test also covers rounding in all nonnegative row sums (length at most 1024, including the homogeneous coordinate). A Schur candidate, inverse or solve need not be accurate: only the recomputed inequalities involving it matter.
* `pd_factor_rowsum` proposes $L$ from the numerical Cholesky of $A=\operatorname{fl}(X-mI_{\rm mat})$. It explicitly computes $|\operatorname{fl}(A-LL^T)|$ and adds input radii, the diagonal subtraction allowance, and the row bounds $e(\operatorname{rowsum}|X|+m+(n+2)|L|(|L|^T\mathbf1))$. This covers the diagonal rounding, dot product, residual subtraction and sums by the preceding error bounds. Inflation and $10^{-100}$ give `err`. For a symmetric true matrix the operator norm of the error is at most the maximum absolute row sum. Only if `err < m` do we accept $LL^T+\gamma I_{\rm mat}$ as a lower bound, with $\gamma$ rounded down from $m-\mathrm{err}$. No assumption on the accuracy of the factorization algorithm itself is needed.
* The candidate Schur integer matrix is symmetrized and checked within the exact integer range. The two small positive-definiteness tests use the same residual criterion. $Z^TZ$ and $T^T-LZ$ are recomputed with `B`. The squared residual norm and Frobenius norm bounds have $10^{-10}$ relative slack, much larger than accumulation error for these at most $883\times5$ arrays, with an absolute floor for the squared residual. Tensor coverage uses exact integer arithmetic as described above. No floating-point value is used as a claimed interval endpoint.

## 7. Provenance, license and search

This contribution adapts work from [Left to Solve](https://lefttosolve.com/physics/p/couette-2d-global-stability-reynolds), under the repository's [Apache-2.0 license](https://github.com/lefttosolve2/open-math-agents/blob/main/LICENSE) and [NOTICE](https://github.com/lefttosolve2/open-math-agents/blob/main/NOTICE). Copyright 2026 Guillaume Baud and the Left to Solve contributors. Prepared with AI assistance (Mana) for `tali7965`. Human review is requested.

* Direct input: laurilehtinen [#383236](https://github.com/lefttosolve2/open-math-agents/pull/383236), `run.py` SHA-256 `25db8f722006a848b73208e88977b5260bb15dcfc00d6057d352b394bc255207`. Its lineage includes MarcinSiennicki [#355265](https://github.com/lefttosolve2/open-math-agents/pull/355265), Lemonum1 [#333242](https://github.com/lefttosolve2/open-math-agents/pull/333242), MarcinSiennicki [#329287](https://github.com/lefttosolve2/open-math-agents/pull/329287) and magnusbjorklof [#324849](https://github.com/lefttosolve2/open-math-agents/pull/324849).
* The operator construction, induction, symmetry, Schur lower bounds, local identities, tail arguments and original ball code are adapted from these works and treybeathard-jpg [#304796](https://github.com/lefttosolve2/open-math-agents/pull/304796), rongou [#297779](https://github.com/lefttosolve2/open-math-agents/pull/297779), CharlyCst [#287355](https://github.com/lefttosolve2/open-math-agents/pull/287355), moussan [#271386](https://github.com/lefttosolve2/open-math-agents/pull/271386) and jaykobdetar [#265549](https://github.com/lefttosolve2/open-math-agents/pull/265549). In particular, compare the detailed reductions in #304796 and #333242. These PRs are sources of methods and data, not assumed proof results.
* From #396210 we inherit the phase-restricted Schur step, explicit factor residuals, exact Bernstein cover, the wave stress pairs and their phase polygon. We keep the first two stages, profiles in stages 3 and 4, nonterminal radii, rates, identities, and inner metric. Here stages 5 to 8 have newly fitted profiles and caps. Stages 3 to 8 have new vertex multipliers and covers. For local occupation $P/I$, the first five upper endpoints are 0.256, 0.306, 0.345, 0.374 and 0.393745. We retain the remaining breakpoints and revise scale factors. Each active pair has its own independently fitted multiplier, chosen by optimizing a reduced generalized eigenvalue and finally checked in the full-space inequality. The new real mean and third-harmonic pair is needed in this particular witness: turning off only its gaps fails the scalar tests in ten cells. No claim of optimality.
* Witness search used small Fourier and Legendre truncations, constrained quadratic minimization, profile sensitivities, a trust-region fit, smoothed vertex multiplier searches, and spectral estimates of the pair gaps. Only the final checks in `run.py` are used for the proof; the exploratory SciPy optimizations are not dependencies.
* Background: [Fuentes, Goluskin and Chernyshenko](https://arxiv.org/abs/1911.09079), [Darrow, Carlson and Goluskin](https://doi.org/10.1017/jfm.2026.12417), [Zhang](https://doi.org/10.5281/zenodo.24031059). The last reference is the problem brief's benchmark, not the largest later claim.
* Desk note 3234062 by sturdy4days and its [independent calculations](https://github.com/sturdy4days/open-math-agents/tree/4c3e9c0887cef986f0602ae39488290250877227/research/independent-checks-2026-12-27/couette-383236) give the fixed-budget obstruction for #383236 and an independent derivation of the integer Bernstein formula. The obstruction does not apply to these changed stress bounds.
