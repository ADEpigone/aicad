//! The ConsFormer-MDD loss: the weighted model count of each constraint, decomposed into its own
//! exact MDD.
//!
//! For a sample with constraints $c_1, \dots, c_m$ and network probabilities $p$, the loss is
//! $\frac{1}{m}\sum_j - \log(\mathrm{WMC}\_{c_j}(p) + \varepsilon)$, where $\mathrm{WMC}\_{c_j}$ is the
//! weighted model count of the MDD of $c_j$ with the probabilities of the network on its edges.
//! The loss of a batch is the mean over its samples.
//!
//! # Without belief propagation
//!
//! ## The count
//!
//! Let $X_c$ be the scope of $c$ and $q_x$ the probabilities of the network for the variable $x$
//! (one weight $q_x(v)$ per value $v$; a value outside the real domain of $x$ has weight $0$). The
//! weighted model count of $c$ under per-variable weights $w$ is
//!
//! $$\mathrm{WMC}\_c(w) = \sum_{\tau \models c} \ \prod_{x \in X_c} w_x(\tau(x)),$$
//!
//! the sum of the weights of the paths of the MDD of $c$, where the edge of the layer of $x$ with
//! value $v$ has weight $w_x(v)$ (see [`crate::mdd::wmc`]). With $\varepsilon = 10^{-6}$, the loss
//! of $c$ is $L_c = -\ln(\mathrm{WMC}\_c(q) + \varepsilon)$: the labels of the MDD are the
//! probabilities of the network themselves. The $\varepsilon$ keeps the loss finite when no path
//! has a positive weight, for example when the values pinned by the destroy step already violate
//! $c$.
//!
//! ## The gradient
//!
//! Write $W$ for $\mathrm{WMC}\_c$ and fix a variable $x$ of $X_c$. Every path of the MDD crosses
//! the layer of $x$ exactly once, on one edge $e$. Let $\alpha(n)$ be the total weight of the paths
//! from the root to the node $n$, $\beta(n)$ the total weight of the paths from $n$ to the sink, and
//! $v_e$ the value of the edge $e$. The paths through $e$ weigh
//! $\alpha(\mathrm{from}(e)) \ w_x(v_e) \ \beta(\mathrm{to}(e))$ together, so grouping the paths by
//! the edge where they cross the layer of $x$, then the edges by their value,
//!
//! $$W = \sum_{e} \alpha(\mathrm{from}(e)) \ w_x(v_e) \ \beta(\mathrm{to}(e)) = \sum_v w_x(v) \ R_x(v), \qquad R_x(v) = \sum_{e \ :\ v_e = v} \alpha(\mathrm{from}(e)) \ \beta(\mathrm{to}(e)),$$
//!
//! where the sums over $e$ are over the edges of the layer of $x$. $\alpha$ and $\beta$ only
//! involve the labels of the *other* layers, so $R_x$ does not depend on $w_x$, and the count is
//! linear in the labels of $x$:
//!
//! $$\frac{\partial W}{\partial w_x(v)} = R_x(v).$$
//!
//! The loss is $L_c = -\ln(W + \varepsilon)$, so $\partial L_c / \partial W = -1 / (W + \varepsilon)$.
//! The labels are the probabilities, $w_x = q_x$, and by the chain rule
//!
//! $$\frac{\partial L_c}{\partial q_x(v)} = \frac{\partial L_c}{\partial W} \ \frac{\partial W}{\partial w_x(v)} = -\frac{R_x(v)}{W + \varepsilon}.$$
//!
//! Two facts about $R_x$ are used below.
//!
//! - $w_x(v) \ R_x(v)$ is the weight of the paths that give $v$ to $x$, and so
//!   $w_x(v) \ R_x(v) / W$ is the probability that $x = v$ given that $c$ holds, if each variable
//!   is drawn from its labels.
//! - Summing over the values gives back the count: $\sum_v w_x(v) \ R_x(v) = W$.
//!
//! The loss of a sample is the mean over its $m$ constraints, so the gradient for $q_x$ is $1/m$
//! times the sum of these over the constraints that contain $x$; the others do not depend on
//! $q_x$. A value outside the domain of $x$ has a constant label $0$, and no gradient.
//!
//! # With belief propagation (`bp_rounds` $= k > 0$)
//!
//! The labels of the MDD of $c$ are no longer $q$. They are what belief propagation (see
//! [`crate::bp`] for the messages and its notation) would put on the MDD of $c$ after $k$ rounds,
//! with the network as the permanent prior of every variable. The loss then scores $c$ under what
//! the *rest* of the problem believes about its variables. The computation has four steps, for each
//! sample.
//!
//! ## 1. The cavity factors
//!
//! Run $k$ rounds of belief propagation from the priors $q$ (fewer if a tolerance is set with
//! [`DecomposedMddLoss::with_bp_tolerance`] and the marginals settle first, see
//! [`crate::bp::BpRounds`]). Variables that the network does not
//! re-predict are `decided`: their prior is a one-hot on their current value. Let
//! $\mu_{c^\prime \to x}$ be the message of the constraint $c^\prime$ to the variable $x$ in the last round
//! (a likelihood, see [`crate::bp`]). The *cavity factor* of $x$ for $c$ is the evidence about $x$
//! that comes from the constraints *other than $c$*:
//!
//! $$f_{c,x}(v) \ \propto \prod_{c^\prime \ni x,\ c^\prime \neq c} \mu_{c^\prime \to x}(v).$$
//!
//! It is the marginal of $x$ with the prior $q_x$ and the message $\mu_{c \to x}$ of $c$ itself
//! divided out: $f_{c,x} \propto m_x / (q_x \  \mu_{c \to x})$. A variable that is in no other
//! constraint, or no round, gives a uniform factor. Only the shape of $f$ matters, since it is
//! renormalised below. The factors are floored to keep the labels in the range of floating point
//! numbers (see the numerical considerations).
//!
//! ## 2. The labels
//!
//! The label of $x$ in the MDD of $c$ is the cavity message of $x$ to $c$: the prior combined
//! with what the other constraints say,
//!
//! $$\mu_{x \to c}(v) = \frac{q_x(v)\  f_{c,x}(v)}{Z_{c,x}}, \qquad Z_{c,x} = \sum_u q_x(u)\  f_{c,x}(u).$$
//!
//! Let $s_x = \sum_v q_x(v)$ be the mass of the prior: it is $1$ unless some values were masked
//! out of the domain, and keeping it means that probability put outside the domain is still
//! penalised, as it is without belief propagation. The labels are $w_{c,x} = s_x\  \mu_{x \to c}$.
//! With $f$ uniform, $\mu_{x \to c} = q_x / s_x$ and $w_{c,x} = q_x$: a variable that no other
//! constraint speaks about keeps its probabilities.
//!
//! ## 3. The count
//!
//! The loss of $c$ is $L_c = -\ln(\mathrm{WMC}\_c(w_c) + \varepsilon)$ with $w_c = (w_{c,x})\_{x \in
//! X_c}$, which is the probability that $c$ holds if each of its variables is drawn from the
//! network's distribution *tilted* by the evidence of the other constraints. The loss of a sample
//! is the mean of the $L_c$ over its constraints.
//!
//! ## 4. The gradient
//!
//! The loss of $c$ depends on $q_x$ only through the labels $w_{c,x}$ of step 2, and the cavity
//! factor $f_{c,x}$ is **held constant** (see the design notes). In this section $x$ and $c$ are
//! fixed, and the indices are dropped: $q$, $f$, $Z$, $s$, $w$ and $R$ stand for $q_x$, $f_{c,x}$,
//! $Z_{c,x}$, $s_x$, $w_{c,x}$ and $R_x$, and $\mu$ for the message $\mu_{x \to c}$. $W$ and $R$
//! are those of the MDD of $c$ labelled by $w_c$, as in the gradient without belief propagation.
//!
//! ### 4a. The chain rule
//!
//! Moving $q(u)$ moves the labels $w(v)$, which move the count $W$, which moves the loss:
//!
//! $$\frac{\partial L_c}{\partial q(u)} = \sum_v \frac{\partial L_c}{\partial W} \ \frac{\partial W}{\partial w(v)} \ \frac{\partial w(v)}{\partial q(u)} = -\frac{1}{W + \varepsilon} \sum_v R(v) \ \frac{\partial w(v)}{\partial q(u)}.$$
//!
//! The first two factors are those without belief propagation, $-1 / (W + \varepsilon)$ and
//! $R(v)$. The third is new.
//!
//! ### 4b. The derivative of the labels
//!
//! The labels are $w(v) = s \ q(v) \ f(v) / Z$ with $s = \sum_v q(v)$ and
//! $Z = \sum_v q(v) \ f(v)$. Moving $q(u)$ moves three things: the mass, with
//! $\partial s / \partial q(u) = 1$; the numerator $q(v) \ f(v)$, only when $v = u$; and the
//! normaliser, with $\partial Z / \partial q(u) = f(u)$. With $\delta_{vu}$ equal to $1$ if
//! $v = u$ and $0$ otherwise, the product and quotient rules give one term for each:
//!
//! $$\frac{\partial w(v)}{\partial q(u)} = \frac{q(v) \ f(v)}{Z} + \frac{s \ f(v) \ \delta_{vu}}{Z} - \frac{s \ q(v) \ f(v) \ f(u)}{Z^2}.$$
//!
//! The first fraction is $\mu(v)$. In the two others, $f(u) / Z = \mu(u) / q(u)$ (where
//! $q(u) > 0$), and $f(v) \ \delta_{vu} = f(u) \ \delta_{vu}$, so
//!
//! $$\frac{\partial w(v)}{\partial q(u)} = \mu(v) + s \ \frac{\mu(u)}{q(u)} \ \bigl(\delta_{vu} - \mu(v)\bigr).$$
//!
//! The first term is the effect of the mass: all the labels scale with $s$. The second is the
//! effect of the tilt: raising $q(u)$ raises the label of $u$ and, through the normalisation,
//! lowers every label in proportion to $\mu$.
//!
//! ### 4c. The product
//!
//! Putting 4b in 4a,
//!
//! $$\frac{\partial L_c}{\partial q(u)} = -\frac{1}{W + \varepsilon} \sum_v R(v) \Bigl(\mu(v) + s \ \frac{\mu(u)}{q(u)} \ \bigl(\delta_{vu} - \mu(v)\bigr)\Bigr).$$
//!
//! The $\delta_{vu}$ keeps only $v = u$ from its sum, so with $M = \sum_v R(v) \ \mu(v)$,
//!
//! $$\frac{\partial L_c}{\partial q(u)} = -\frac{1}{W + \varepsilon} \Bigl(M + s \ \frac{\mu(u)}{q(u)} \ \bigl(R(u) - M\bigr)\Bigr).$$
//!
//! Since $w = s \ \mu$, the second fact about $R$ gives $M = \frac{1}{s} \sum_v w(v) \ R(v) = W / s$.
//! And $s \ \mu(u) \ R(u) = w(u) \ R(u)$. So
//!
//! $$\frac{\partial L_c}{\partial q(u)} = -\frac{1}{W + \varepsilon} \Bigl(\frac{W}{s} + \frac{w(u) \ R(u) - \mu(u) \ W}{q(u)}\Bigr).$$
//!
//! ### 4d. Reading it with the messages
//!
//! Factor $W$ out of the parenthesis, and let
//!
//! $$\rho = \frac{W}{W + \varepsilon}, \qquad b_c(u) = \frac{w(u) \ R(u)}{W}.$$
//!
//! $\rho$ is close to $1$ unless $c$ is nearly impossible under the labels ($W \lesssim \varepsilon$),
//! and by the first fact about $R$, $b_c(u)$ is the probability that $x = u$ given that $c$
//! holds. This gives
//!
//! $$\frac{\partial L_c}{\partial q_x(u)} = -\rho \Bigl[\frac{1}{s_x} + \frac{b_c(u) - \mu_{x \to c}(u)}{q_x(u)}\Bigr].$$
//!
//! The quantities in it are those of belief propagation. $R(v)$ is the support that $c$ gives to
//! the value $v$, so the message of $c$ to $x$ is $R$ up to a constant, $\mu_{c \to x} \propto R$
//! ([`crate::bp`] normalises it to sum to one). And $w \propto \mu_{x \to c}$. So
//! $b_c \propto \mu_{x \to c} \ \mu_{c \to x}$, and since $b_c$ sums to one,
//!
//! $$b_c(u) = \frac{\mu_{x \to c}(u) \ \mu_{c \to x}(u)}{\sum_v \mu_{x \to c}(v) \ \mu_{c \to x}(v)}:$$
//!
//! the *belief* of $x$ once $c$ is added to what the other constraints say, the product of the
//! incoming messages normalised, as for a marginal in belief propagation.
//!
//! ### 4e. Check: a uniform factor
//!
//! When $f$ is uniform (a single constraint, or no round), $\mu = q / s$ and $w = q$. The formula
//! of 4c becomes $-\bigl(W/s + R(u) - W/s\bigr) / (W + \varepsilon) = -R(u) / (W + \varepsilon)$:
//! the gradient without belief propagation.
//!
//! ### 4f. With respect to the logits
//!
//! The network produces logits $z$, and $q = \mathrm{softmax}(z)$ for a variable that it
//! re-predicts, so $s = 1$. (The logits here are those after the Gumbel noise, scaled by `gumbel_scale`
//! (zero: no noise); if they are divided by a temperature $\tau$ first, the gradient with respect
//! to the raw output gets a factor $1 / \tau$. The noise is a constant of the gradient, so the
//! formula does not depend on the scale.) The Jacobian of the softmax is $\partial q(v) / \partial z(u) = q(v) \ (\delta_{vu} - q(u))$,
//! so the gradient of any function $L$ is
//!
//! $$\frac{\partial L}{\partial z(u)} = \sum_v \frac{\partial L}{\partial q(v)} \ q(v) \ \bigl(\delta_{vu} - q(u)\bigr) = q(u) \ \frac{\partial L}{\partial q(u)} - q(u) \sum_v q(v) \ \frac{\partial L}{\partial q(v)}.$$
//!
//! With the formula of 4d and $s = 1$:
//!
//! - $q(u) \ \partial L_c / \partial q(u) = -\rho \ \bigl(q(u) + b_c(u) - \mu_{x \to c}(u)\bigr)$;
//! - summing this over $u$, and since $q$, $b_c$ and $\mu_{x \to c}$ each sum to one,
//!   $\sum_v q(v) \ \partial L_c / \partial q(v) = -\rho \ (1 + 1 - 1) = -\rho$.
//!
//! The difference of the two is
//!
//! $$\frac{\partial L_c}{\partial z(u)} = -\rho \ \bigl(q(u) + b_c(u) - \mu_{x \to c}(u)\bigr) + \rho \ q(u) = \rho \ \bigl(\mu_{x \to c}(u) - b_c(u)\bigr).$$
//!
//! The $1/s$ term, the same for every value, contributed the $\rho \ q(u)$ that cancels: the
//! softmax does not see it. Another way to get this result: for $s = 1$ the tilt is a shift of
//! the logits, $\mu_{x \to c} = \mathrm{softmax}(z + \ln f)$, and $\rho \ (\mu - b)$ is the usual
//! gradient of the semantic loss at the logits $z + \ln f$.
//!
//! ### What the gradient says
//!
//! - It compares two distributions over the values of $x$: what the rest of the problem believes
//!   ($\mu_{x \to c}$), and what the belief becomes once $c$ is imposed on it ($b_c$). Gradient
//!   descent raises the logit of the values that $c$ makes more likely than the others believed.
//! - Without belief propagation $\mu_{x \to c} = q_x$: this is the usual gradient of the semantic
//!   loss, the difference between the network's distribution and its distribution conditioned on
//!   $c$.
//! - When $c$ has nothing to say about $x$, its message $\mu_{c \to x}$ is flat, $b_c = \mu_{x \to
//!   c}$ and the signal is zero. A value that the other constraints rule out has
//!   $\mu_{x \to c} \approx 0$ and hardly moves.
//! - $\rho$ switches the signal off when $c$ is hopeless ($W \ll \varepsilon$): the loss is flat
//!   at $-\ln \varepsilon$ there.
//!
//! # Training on partial assignments
//!
//! By default every variable with a choice is re-predicted (`mask_fraction` $= 1$). When training
//! samples are made by a destroy operator instead, as local search repairs (see
//! [`with_infeasible_constraints_skipped`](DecomposedMddLoss::with_infeasible_constraints_skipped)),
//! the other variables are *kept* at the values of a random assignment: they are one-hot in the
//! labels and decided in belief propagation, as in the repair of the local search
//! (`crate::local_search::repair`). Every constraint stays in the factor graph, as there.
//!
//! The kept values can leave a constraint $c$ with no completion: every path of its MDD then
//! crosses a kept layer on an edge of weight zero, and $W_c = 0$ whatever the network says. Such
//! a constraint
//!
//! - has no gradient: $\rho = W / (W + \varepsilon) = 0$ in 4f;
//! - sends the uniform message in belief propagation, every $\alpha \beta$ of its layers being
//!   zero, so it drops out of the products of the marginals: it is neutral, at every round, and
//!   at inference too;
//! - but adds the constant $-\ln \varepsilon \approx 13.8$ to the mean.
//!
//! So the mean is taken over the constraints that the kept values leave satisfiable,
//!
//! $$L = \frac{1}{|S|} \sum_{c \in S} -\ln(\mathrm{WMC}_c + \varepsilon), \qquad S = \lbrace c : c \text{ has a solution that agrees with the kept values} \rbrace,$$
//!
//! which changes the scale of the loss and not its gradient direction within a sample: the
//! constraints left out had no gradient. Whether $c \in S$ is decided by a count of $c$ with weight
//! one on every value of a free variable and the one-hot of a kept one, not by $W_c$, which can be
//! zero only because a confident probability was rounded to zero in `f32`. A sample with no
//! satisfiable constraint has a loss and a gradient of zero, and still counts in the mean of the
//! batch. With every variable re-predicted, every satisfiable problem has $S$ equal to all its
//! constraints, and nothing changes.
//!
//! # Numerical considerations
//!
//! The formulas above say what is computed, not how. The implementation differs in the following
//! points, none of which changes the result beyond rounding.
//!
//! - **Scaled counts.** On a large MDD, $\alpha$, $\beta$, $W$ and $R$ can be far below the
//!   smallest `f64`. The forward-backward pass of [`crate::mdd::wmc`] rescales them layer by layer
//!   and returns $\ln W$ and the ratios $g(v) = R(v) / W = \partial \ln W / \partial w(v)$, which
//!   stay in range. The derivative of the loss with respect to a label is therefore computed as
//!   $-R(v) / (W + \varepsilon) = -\rho \ g(v)$, with
//!   $\rho = \exp(\ln W - \ln(W + \varepsilon))$ and $\ln(W + \varepsilon)$ obtained from $\ln W$
//!   by `log_add_exp`. Without belief propagation, $-\rho \ g$ is the gradient (see
//!   `mdd_loss_and_gradient`).
//! - **Messages from ratios.** $R$ is only known through $g$, a constant multiple of it. This is
//!   enough: $\mu_{c \to x} = g / \sum_v g(v)$, and in $b_c$ every constant cancels.
//!   `prior_gradient` computes the formula of 4d from $q$, $\mu_{x \to c}$, $\mu_{c \to x}$ and
//!   $-\rho$.
//! - **Zero probabilities.** $(b_c(u) - \mu_{x \to c}(u)) / q(u)$ is computed as
//!   $\mu_{x \to c}(u) / q(u)$ times $\mu_{c \to x}(u) / \sum_v \mu_{x \to c}(v) \ \mu_{c \to x}(v) - 1$,
//!   with $\mu_{x \to c}(u) / q(u) = f(u) / Z$. This stays defined where $q(u) = 0$, which happens
//!   once a confident softmax is rounded to `f32`.
//! - **Floored factors.** A value that the other constraints rule out has a cavity factor of
//!   exactly zero, or a denormal one. A layer can then lose all its weight and $\ln W$ and its
//!   gradient overflow. Each factor is floored at $10^{-12}$ times its largest entry
//!   ([`FACTOR_FLOOR`]), which keeps the labels in the range of ordinary floating point numbers.
//! - **Degenerate layers.** When no value survives the tilt ($Z = 0$), the labels of the layer are
//!   the prior. When no path of positive weight crosses the layer, the gradient of the layer is
//!   zero, as $\rho = 0$ would give.
//!
//! The tests check `prior_gradient` against the derivative of the labels computed directly (4a and
//! 4b without the messages): they agree to about $10^{-15}$ relative for ordinary probabilities,
//! and to about $10^{-5}$ for near one-hot ones, where the floor of the factors dominates.
//!
//! # Design notes
//!
//! - **The messages are constants.** The factors $f$ are computed from the probabilities
//!   $q$ of all the variables, so $q_y$ also changes the labels that $x$ sees through $f_{c,x}$.
//!   That effect is ignored: the gradient flows from $c$ to the variables of its scope through its
//!   own labels, and not through the rounds of belief propagation. This is cheap, but biased; the
//!   principled alternative is to differentiate through the rounds, as in approximation-aware
//!   training of graphical models (Stoyanov et al., AISTATS 2011).
//! - **Which round.** The factors are made of the beliefs of the *last* round, which were computed
//!   from the labels of the round before: with $k = 1$ the other constraints speak from the plain
//!   priors, and each further round adds one hop of information.
//! - **Nothing to say.** A constraint whose labels give it no path of positive weight sends the
//!   uniform message (see [`crate::bp`]), so its factor tells nothing. With peaked probabilities
//!   (a low temperature of the network) this happens often, and the factors carry little.
//! - **Cost.** A round is a forward-backward pass over each MDD, as the count itself is: a step
//!   costs about $k + 1$ times the passes of the loss without belief propagation, plus a few
//!   operations per layer for the messages.
//!
//! # Example
//!
//! Take $x \neq y$ and $y \neq z$ over $\lbrace 0, 1 \rbrace$ with $q_x = (0.9, 0.1)$,
//! $q_y = (0.5, 0.5)$ and $q_z = (0.2, 0.8)$, and one round. Without belief propagation both
//! counts are $0.5$. With it, $y$ hears from $y \neq z$ the reverse of $q_z$, and from $x \neq y$
//! the reverse of $q_x$:
//!
//! - In $x \neq y$, $f_y = (0.8, 0.2)$ and $Z = 0.5$, so the message of $y$ to the constraint is
//!   $\mu_{y \to c} = (0.8, 0.2)$ and $\mathrm{WMC} = 0.9 \cdot 0.2 + 0.1 \cdot 0.8 = 0.26$. The
//!   message of the constraint to $y$ is $\mu_{c \to y} = (0.1, 0.9)$ ($y = 0$ needs $x = 1$,
//!   which has probability $0.1$). Their overlap is $0.26$, so the belief of $y$ given that the
//!   constraint holds is $b = (0.308, 0.692)$. With $\rho \approx 1$ the gradient with respect to
//!   the logits is $\mu_{y \to c} - b = (0.49, -0.49)$ and with respect to the probabilities
//!   $\partial L / \partial q_y = -\bigl[(1, 1) + (b - \mu_{y \to c}) / q_y\bigr] \approx (-0.02, -1.98)$:
//!   the network is pushed towards $y = 1$, which is what $x \neq y$ needs when $x$ is likely $0$
//!   and $z$ already pulls $y$ towards $0$.
//! - In $y \neq z$, $f_y = (0.1, 0.9)$ and $\mathrm{WMC} = 0.26$ as well. $x$ and $z$ are in one
//!   constraint each, so their labels are their probabilities.
//!
//! # References
//!
//! - The loss on the count of a constraint is the semantic loss of Xu et al., "A Semantic Loss
//!   Function for Deep Learning with Symbolic Knowledge", ICML 2018, here on the MDD of each
//!   constraint. Taking the constraints one by one, as a product of their probabilities, is the
//!   first independence assumption of Ahmed et al., "Semantic Strengthening of Neuro-Symbolic
//!   Learning", AISTATS 2023.
//! - The messages, the cavity and the permanent prior are those of [`crate::bp`]: Pesant, "From
//!   Support Propagation to Belief Propagation in Constraint Programming", JAIR 2019, and Manibod
//!   et al., "Constrained Sequential Inference in Machine Learning Using Constraint Programming",
//!   IJCAI 2025.
//! - Training through approximate inference: Stoyanov, Ropson and Eisner, "Empirical Risk
//!   Minimization of Graphical Model Parameters Given Approximate Inference, Decoding, and Model
//!   Structure", AISTATS 2011.
//!
//! The gradient is computed by hand, by a sink-to-root pass over each diagram
//! ([`crate::mdd::wmc`]), and handed to Burn's autodiff with the stop-gradient identity described
//! at [`DecomposedMddLoss::wmc_loss`]. The diagrams depend only on the problems, so they are
//! compiled once, by [`Loss::prepare`], before training.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use burn::tensor::Tensor;
use burn::tensor::backend::Backend;

use indicatif::{ParallelProgressIterator, ProgressBar, ProgressStyle};
use rayon::prelude::*;

use crate::bp::{BpRounds, RoundsStats, cavity_factors_with_rounds};
use crate::learning::Loss;
use crate::mdd::arena::{MddCompilationConfig, compile_constraints};
use crate::mdd::wmc::log_wmc_and_gradient;
use crate::mdd::{CompiledConstraint, MddArena};
use crate::modelling::{Problem, ValueIndex};
use crate::utils::tensor::to_rows;

use super::utils::{blend_with_current, gumbel_softmax};
use crate::neural::consformer::ConsFormerBatch;

/// Added to a weighted model count before its log, to avoid `ln(0)`.
const WMC_EPS: f64 = 1e-6;

/// `ln(exp(a) + exp(b))` without overflow or underflow; `a` may be `-inf`, `b` must be finite.
fn log_add_exp(a: f64, b: f64) -> f64 {
    let largest = a.max(b);
    largest + ((a - largest).exp() + (b - largest).exp()).ln()
}

/// Builds `constraint`'s per-layer weights from the raw network probabilities, **masking out** every
/// raw domain value that isn't actually in `real_problem`'s (possibly narrowed -- e.g. a Sudoku
/// given, or a masked/destroyed variable) domain for that layer's variable.
fn layer_weights_from_probs(
    constraint: &CompiledConstraint,
    real_problem: &Problem,
    probs_for_sample: &[f32],
    domain_size: usize,
) -> Vec<Vec<f64>> {
    let num_layers = constraint.order.len();
    let mut weights: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
    for layer in 0..num_layers {
        let variable = constraint.decision_at_layer(layer);
        let mut layer_weights = vec![0.0; domain_size];
        for (raw_value, w) in layer_weights.iter_mut().enumerate() {
            if real_problem[variable].in_domain(raw_value as isize) {
                *w = probs_for_sample[variable.0 * domain_size + raw_value] as f64;
            }
        }
        weights.push(layer_weights);
    }
    weights
}

/// What the belief propagation of a sample needs to know about the variables the network does not
/// re-predict: their value, and whether they are held to it.
struct Evidence {
    /// The current value of each variable.
    assignment: Vec<ValueIndex>,
    /// Whether each variable is pinned to its current value (not re-predicted).
    decided: Vec<bool>,
}

impl Evidence {
    /// No variable is pinned: all of them are re-predicted.
    #[cfg(test)]
    fn free(number_vars: usize) -> Self {
        Self {
            assignment: vec![ValueIndex(0); number_vars],
            decided: vec![false; number_vars],
        }
    }
}

/// Whether `constraint` has a solution that gives every decided variable of `evidence` its value
/// (see the module documentation, *Training on partial assignments*): a count with weight one on
/// every value of the domain of a free variable and the one-hot of a decided one.
fn completable(
    constraint: &CompiledConstraint,
    real_problem: &Problem,
    evidence: &Evidence,
    domain_size: usize,
) -> bool {
    if constraint.order.iter().all(|v| !evidence.decided[v.0]) {
        return true;
    }
    let weights: Vec<Vec<f64>> = constraint
        .order
        .iter()
        .map(|&variable| {
            (0..domain_size)
                .map(|raw_value| {
                    let allowed = real_problem[variable].in_domain(raw_value as isize)
                        && (!evidence.decided[variable.0]
                            || evidence.assignment[variable.0].0 == raw_value);
                    if allowed { 1.0 } else { 0.0 }
                })
                .collect()
        })
        .collect();
    crate::mdd::wmc::wmc(constraint, &weights) > 0.0
}

/// The cavity factors of every constraint of a sample after `rounds` rounds of belief
/// propagation from the probabilities of the network, see
/// [`cavity_factors`](crate::bp::cavity_factors). The probabilities are masked as the weights of
/// the diagrams are (`layer_weights_from_probs`): a value outside the real domain of its variable
/// is impossible. Also returns the number of rounds that ran.
fn sample_cavity_factors(
    constraints: &[CompiledConstraint],
    real_problem: &Problem,
    probs_for_sample: &[f32],
    number_vars: usize,
    domain_size: usize,
    rounds: impl Into<BpRounds>,
    evidence: &Evidence,
) -> (Vec<Vec<Vec<f64>>>, usize) {
    let priors: Vec<Vec<f64>> = (0..number_vars)
        .map(|var| {
            (0..domain_size)
                .map(|raw_value| {
                    if real_problem[crate::modelling::VariableIndex(var)]
                        .in_domain(raw_value as isize)
                    {
                        probs_for_sample[var * domain_size + raw_value] as f64
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    cavity_factors_with_rounds(
        constraints,
        &priors,
        &evidence.assignment,
        &evidence.decided,
        rounds,
    )
}

/// Smallest cavity factor, relative to the largest of its layer. A value that the other
/// constraints rule out has a factor of exactly zero (or a denormal one), which would let the
/// weight of a whole diagram collapse and the gradient of its logarithm overflow; the floor keeps
/// the labels, and so the loss, in the range of ordinary floating point numbers.
const FACTOR_FLOOR: f64 = 1e-12;

/// `factor` with no entry below [`FACTOR_FLOOR`] times the largest.
fn floored(factor: &[f64]) -> Vec<f64> {
    let largest = factor.iter().copied().fold(0.0, f64::max);
    factor
        .iter()
        .map(|f| f.max(largest * FACTOR_FLOOR))
        .collect()
}

/// The cavity message of a variable to a constraint, $\mu_{x \to c} \propto q_x \odot f_{c,x}$,
/// together with the ratio $\mu_{x \to c} / q_x$ (which is $f_{c,x}$ over the normaliser, and so
/// is defined even where $q_x$ is zero). `None` when nothing survives the product.
fn cavity_message(prior: &[f64], factor: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let factor = floored(factor);
    let total: f64 = prior.iter().zip(&factor).map(|(q, f)| q * f).sum();
    if !(total > 0.0 && total.is_finite()) {
        return None;
    }
    let message = prior
        .iter()
        .zip(&factor)
        .map(|(q, f)| q * f / total)
        .collect();
    let ratio = factor.iter().map(|f| f / total).collect();
    Some((message, ratio))
}

/// The labels of a layer: the cavity message $\mu_{x \to c}$, scaled to the mass of the prior so
/// that a prior that sums to one gives labels that do. When no value survives the factor, the
/// labels are the prior itself.
fn cavity_labels(prior: &[f64], factor: &[f64]) -> Vec<f64> {
    match cavity_message(prior, factor) {
        Some((message, _)) => {
            let mass: f64 = prior.iter().sum();
            message.iter().map(|m| mass * m).collect()
        }
        None => prior.to_vec(),
    }
}

/// The derivative of `chain` times the log count with respect to the prior $q_x$ of a layer, where
/// `count_gradient` is $\partial \ln \mathrm{WMC} / \partial w_{c,x}$ at the labels of
/// [`cavity_labels`] and `chain` is $-\rho$. In terms of the messages,
///
/// $$\frac{\partial L_c}{\partial q_x(u)} = -\rho \Bigl[ \frac{1}{s_x} +
/// \frac{\mu_{x \to c}(u)}{q_x(u)} \Bigl( \frac{\mu_{c \to x}(u)}{\langle \mu_{x \to c},
/// \mu_{c \to x} \rangle} - 1 \Bigr) \Bigr],$$
///
/// where $\mu_{c \to x}$ is the count gradient normalised to sum to one. The cavity factor is
/// held constant, and the layer is treated as the prior itself when no value survives it. Zero
/// when the constraint has no path through the layer.
fn prior_gradient(prior: &[f64], factor: &[f64], count_gradient: &[f64], chain: f64) -> Vec<f64> {
    let mass: f64 = prior.iter().sum();
    let (message, ratio) = match cavity_message(prior, factor) {
        Some(found) => found,
        None if mass > 0.0 && mass.is_finite() => (
            prior.iter().map(|q| q / mass).collect(),
            vec![1.0 / mass; prior.len()],
        ),
        None => return vec![0.0; prior.len()],
    };
    let norm: f64 = count_gradient.iter().sum();
    let to_variable: Vec<f64> = count_gradient.iter().map(|g| g / norm).collect();
    let overlap: f64 = message.iter().zip(&to_variable).map(|(m, c)| m * c).sum();
    if !(norm > 0.0 && norm.is_finite() && overlap > 0.0 && overlap.is_finite()) {
        return vec![0.0; prior.len()];
    }
    ratio
        .iter()
        .zip(&to_variable)
        .map(|(r, c)| chain * (1.0 / mass + r * (c / overlap - 1.0)))
        .collect()
}

/// One constraint MDD's contribution to a sample's loss and to `∂loss/∂probs_for_sample`, computed
/// by a plain sink-to-root chain-rule pass (`crate::mdd::wmc::wmc_and_gradient`) instead of
/// automatic differentiation.
/// `probs_for_sample` is that sample's flattened `(number_vars, domain_size)` probability slice,
/// indexed by each variable's *raw domain value*, not by `ValueIndex` position.
/// `grad` accumulates `∂(-log(wmc+eps))/∂probs_for_sample` into that same indexing.
/// With `factors` (one cavity factor per layer, see [`cavity_factors`](crate::bp::cavity_factors))
/// the diagram is labelled with the cavity messages of the variables (scaled to the mass of their
/// priors), and the gradient goes back to the probabilities through them.
fn mdd_loss_and_gradient(
    constraint: &CompiledConstraint,
    real_problem: &Problem,
    probs_for_sample: &[f32],
    domain_size: usize,
    factors: Option<&[Vec<f64>]>,
    grad: &mut [f32],
) -> f64 {
    let prior = layer_weights_from_probs(constraint, real_problem, probs_for_sample, domain_size);
    let weights: Vec<Vec<f64>> = match factors {
        Some(factors) => prior
            .iter()
            .zip(factors)
            .map(|(w, f)| cavity_labels(w, f))
            .collect(),
        None => prior.clone(),
    };
    let (log_wmc, gradient) = log_wmc_and_gradient(constraint, &weights);
    // `ln(wmc + eps)` and `d(-ln(wmc + eps))/d(weight) = -wmc / (wmc + eps) * d(ln wmc)/d(weight)`,
    // computed from `ln wmc` so that a count below the smallest `f64` does not flatten the loss.
    let log_total = log_add_exp(log_wmc, WMC_EPS.ln());
    let chain = -(log_wmc - log_total).exp();

    for (layer, layer_gradient) in gradient.iter().enumerate() {
        let variable = constraint.decision_at_layer(layer);
        let layer_gradient: Vec<f64> = match factors {
            Some(factors) => prior_gradient(&prior[layer], &factors[layer], layer_gradient, chain),
            None => layer_gradient.iter().map(|g| chain * g).collect(),
        };
        for (raw_value, &g) in layer_gradient.iter().enumerate() {
            // Masked the same way `layer_weights_from_probs` masked the forward weight: a raw
            // value outside `real_problem`'s actual domain has a *constant* (zero) weight,
            // independent of `probs_for_sample` -- so its contribution to d(loss)/d(probs) is
            // genuinely zero, not whatever d(wmc)/d(weight) the shared, unhinted structure
            // reports for that (structurally still-present, but never actually selectable) edge.
            if real_problem[variable].in_domain(raw_value as isize) {
                grad[variable.0 * domain_size + raw_value] += g as f32;
            }
        }
    }

    -log_total
}

/// A sample's plain average of `-log(wmc+eps)` over its constraint MDDs, plus
/// `∂(that average)/∂probs` (`mdds` iterated sequentially -- parallelism is across samples, see
/// `mdd_wmc_loss`).
///
/// With `bp_rounds` allowing a round or more, the diagrams are labelled after the rounds of belief
/// propagation that run (see the module documentation); `evidence` says which variables are pinned.
/// With `skip_infeasible`, the mean is over the constraints that the pinned values leave
/// satisfiable (see *Training on partial assignments*), instead of over all of them.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn sample_loss_and_gradient(
    constraints: &[CompiledConstraint],
    real_problem: &Problem,
    probs_for_sample: &[f32],
    number_vars: usize,
    domain_size: usize,
    bp_rounds: impl Into<BpRounds>,
    evidence: &Evidence,
    skip_infeasible: bool,
) -> (f64, Vec<f32>) {
    let (loss, grad, _) = sample_loss_gradient_and_rounds(
        constraints,
        real_problem,
        probs_for_sample,
        number_vars,
        domain_size,
        bp_rounds,
        evidence,
        skip_infeasible,
    );
    (loss, grad)
}

/// The loss of a sample and its gradient with respect to its probabilities (see the module
/// documentation), and the number of rounds of belief propagation that ran, `None` without belief
/// propagation. Same arguments as `sample_loss_and_gradient`, its test-only wrapper.
#[allow(clippy::too_many_arguments)]
fn sample_loss_gradient_and_rounds(
    constraints: &[CompiledConstraint],
    real_problem: &Problem,
    probs_for_sample: &[f32],
    number_vars: usize,
    domain_size: usize,
    bp_rounds: impl Into<BpRounds>,
    evidence: &Evidence,
    skip_infeasible: bool,
) -> (f64, Vec<f32>, Option<usize>) {
    let bp_rounds = bp_rounds.into();
    let factors_and_rounds = (bp_rounds.max > 0).then(|| {
        sample_cavity_factors(
            constraints,
            real_problem,
            probs_for_sample,
            number_vars,
            domain_size,
            bp_rounds,
            evidence,
        )
    });
    let (factors, rounds_run) = match factors_and_rounds {
        Some((factors, rounds)) => (Some(factors), Some(rounds)),
        None => (None, None),
    };
    let mut grad = vec![0.0f32; number_vars * domain_size];
    let mut loss_sum = 0.0;
    let mut counted = 0usize;
    for (index, constraint) in constraints.iter().enumerate() {
        if skip_infeasible && !completable(constraint, real_problem, evidence, domain_size) {
            continue;
        }
        counted += 1;
        loss_sum += mdd_loss_and_gradient(
            constraint,
            real_problem,
            probs_for_sample,
            domain_size,
            factors.as_ref().map(|f| f[index].as_slice()),
            &mut grad,
        );
    }
    // `.max(1)` so a (degenerate) sample with zero constraints reads back as zero loss instead of
    // `0.0 / 0.0`, matching the previous floor-based behaviour's result in that case.
    let denom = counted.max(1) as f64;
    let loss = loss_sum / denom;
    for g in &mut grad {
        *g /= denom as f32;
    }
    (loss, grad, rounds_run)
}

/// The settings of the ConsFormer-MDD loss ([`DecomposedMddLoss`]), as a training recipe takes
/// them (see [`train_consformer_mdd`](super::train_consformer_mdd)).
#[derive(Clone, Debug)]
pub struct MddLossConfig {
    /// How the constraints are compiled: the variable ordering of their diagrams. The width and
    /// the pass limit are ignored, since the loss needs exact diagrams.
    pub compilation: MddCompilationConfig,
    /// Rounds of belief propagation that label the diagrams before the loss is computed: with
    /// zero the diagrams are labelled with the probabilities of the network themselves, with more
    /// the loss also sees what the other constraints say about each variable (see the module
    /// documentation).
    pub bp_rounds: usize,
    /// Stops the rounds earlier, once no marginal moves by this much in a round (see
    /// [`BpRounds`]); zero runs all `bp_rounds`. Finite and non-negative.
    pub bp_tolerance: f64,
    /// Multiplies the Gumbel noise added to the network's logits before their softmax: `1.0` is
    /// the Gumbel-softmax relaxation of ConsFormer, `0.0` trains on the plain softmax, without
    /// noise (the validation loss, used to keep the best network, is then deterministic too).
    /// Finite and non-negative.
    pub gumbel_scale: f32,
}

impl Default for MddLossConfig {
    /// Exact diagrams in the default ordering, no belief propagation, and the Gumbel noise of
    /// ConsFormer.
    fn default() -> Self {
        Self {
            compilation: MddCompilationConfig::default(),
            bp_rounds: 0,
            bp_tolerance: 0.0,
            gumbel_scale: 1.0,
        }
    }
}

impl MddLossConfig {
    /// Checks the settings.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`](crate::Error::InvalidArgument) if `bp_tolerance` or
    /// `gumbel_scale` is negative or not finite.
    pub fn check(&self) -> crate::Result<()> {
        if !self.bp_tolerance.is_finite() || self.bp_tolerance < 0.0 {
            return Err(crate::Error::invalid_argument(format!(
                "bp_tolerance: the tolerance of belief propagation must be finite and \
                 non-negative, got {}",
                self.bp_tolerance
            )));
        }
        if !self.gumbel_scale.is_finite() || self.gumbel_scale < 0.0 {
            return Err(crate::Error::invalid_argument(format!(
                "gumbel_scale: must be finite and non-negative, got {}",
                self.gumbel_scale
            )));
        }
        Ok(())
    }
}

/// Plain (unweighted) per-constraint mean of `-log(wmc+eps)`, per-sample then per-batch -- see
/// `sample_loss_and_gradient`.
///
/// The loss decomposes each constraint of a problem into its own exact MDD, so it needs those
/// diagrams before it can score anything: [`Loss::prepare`] compiles them for every problem it
/// will be asked about, and keeps them (with the arena they were compiled in) until the next call.
pub struct DecomposedMddLoss {
    /// How the constraint MDDs are compiled. Always exact, whatever width the setting asked for.
    compilation: MddCompilationConfig,
    /// Number of values the network predicts per variable; the MDDs are compiled against it.
    domain_size: usize,
    /// Rounds of belief propagation that label the diagrams before the loss is computed; none
    /// scores the probabilities of the network as they are.
    bp_rounds: usize,
    /// Belief propagation stops before `bp_rounds` once no marginal moves by this much in a round
    /// (see [`BpRounds`]); zero runs every round.
    bp_tolerance: f64,
    /// Multiplier of the Gumbel(0, 1) noise added to the logits before their softmax: `1.0` is the
    /// Gumbel-softmax relaxation, `0.0` no noise (and a deterministic loss).
    gumbel_scale: f32,
    /// Whether the mean of a sample is over the constraints its kept values leave satisfiable
    /// (see the module documentation), instead of over all of them.
    skip_infeasible: bool,
    /// The rounds of belief propagation run per sample since the last [`Loss::take_bp_rounds`].
    rounds_run: Mutex<RoundsStats>,
    /// Where the MDDs are compiled, so that constraints of the same shape share their structure.
    arena: MddArena,
    /// The problems compiled by the last `compile`; they keep alive the addresses `compiled` is
    /// keyed by.
    problems: Vec<Arc<Problem>>,
    /// The constraints of each problem, one `CompiledConstraint` per constraint, keyed by the
    /// address of the problem's `Arc`.
    compiled: HashMap<usize, Vec<CompiledConstraint>>,
}

impl DecomposedMddLoss {
    /// A loss for a network predicting `domain_size` values per variable. `compilation` chooses
    /// the variable ordering; its width bound and pass limit are ignored, since the loss needs
    /// exact diagrams.
    pub fn new(compilation: MddCompilationConfig, domain_size: usize) -> Self {
        Self {
            compilation: MddCompilationConfig {
                max_width: usize::MAX,
                max_passes: usize::MAX,
                ..compilation
            },
            domain_size,
            bp_rounds: 0,
            bp_tolerance: 0.0,
            gumbel_scale: 1.0,
            skip_infeasible: false,
            rounds_run: Mutex::new(RoundsStats::default()),
            arena: MddArena::new(),
            problems: Vec::new(),
            compiled: HashMap::new(),
        }
    }

    /// The loss with the settings of `config`, for a network predicting `domain_size` values per
    /// variable. Panics if the settings do not pass [`MddLossConfig::check`].
    pub fn from_config(config: &MddLossConfig, domain_size: usize) -> Self {
        Self::new(config.compilation.clone(), domain_size)
            .with_bp_rounds(config.bp_rounds)
            .with_bp_tolerance(config.bp_tolerance)
            .with_gumbel_scale(config.gumbel_scale)
    }

    /// Labels the diagram of each constraint with the probabilities of the network after
    /// `rounds` rounds of belief propagation, instead of with the probabilities themselves. See the
    /// module documentation. Zero, the default, is no belief propagation.
    pub fn with_bp_rounds(mut self, rounds: usize) -> Self {
        self.bp_rounds = rounds;
        self
    }

    /// Stops belief propagation before its `bp_rounds` rounds once no marginal moves by
    /// `tolerance` or more in a round, in total variation distance (see [`BpRounds`]); the
    /// factors are then those of the last round that ran. Zero, the default, runs every round.
    ///
    /// # Panics
    ///
    /// If `tolerance` is negative or not finite.
    pub fn with_bp_tolerance(mut self, tolerance: f64) -> Self {
        self.bp_tolerance = BpRounds::until_converged(0, tolerance).tolerance;
        self
    }

    /// Sets the scale of the Gumbel noise added to the network's logits before the softmax that
    /// turns them into the probabilities the loss scores. One, the default, is the Gumbel-softmax
    /// relaxation of ConsFormer; zero adds no noise, so the probabilities are the plain softmax of
    /// the logits and the loss is deterministic. The noise is added before both the labels of
    /// the diagrams and the belief propagation read the probabilities, so the scale applies to
    /// the whole loss (see the module documentation, 4f).
    ///
    /// # Panics
    ///
    /// If `scale` is negative or not finite.
    pub fn with_gumbel_scale(mut self, scale: f32) -> Self {
        assert!(
            scale.is_finite() && scale >= 0.0,
            "the Gumbel scale must be finite and non-negative, got {scale}"
        );
        self.gumbel_scale = scale;
        self
    }

    /// Takes the mean of each sample over the constraints that its kept variables (those it does
    /// not re-predict) leave satisfiable, instead of over all of them; the default, `false`, counts
    /// every constraint. A constraint left out had no gradient and only added $-\ln \varepsilon$
    /// to the loss, and every constraint stays in belief propagation, as at inference. Meant for
    /// samples made by a destroy operator, whose kept variables hold the values of a random
    /// assignment: see the module documentation. When every variable is re-predicted the two give
    /// the same loss.
    pub fn with_infeasible_constraints_skipped(mut self, skip: bool) -> Self {
        self.skip_infeasible = skip;
        self
    }

    /// Compiles the constraints of `problems`, replacing those of the previous call. A problem
    /// given several times (the same `Arc`) is compiled once. Every problem the loss will score,
    /// training and validation alike, must be given.
    ///
    /// Problems are known by their identity: two equal problems held in different `Arc`s are
    /// compiled separately.
    fn compile(&mut self, problems: &[Arc<Problem>]) {
        let mut seen = HashSet::new();
        let unique: Vec<Arc<Problem>> = problems
            .iter()
            .filter(|problem| seen.insert(Self::key(problem)))
            .cloned()
            .collect();

        let progress = ProgressBar::new(unique.len() as u64);
        progress.set_style(
            ProgressStyle::with_template(
                "{msg} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})",
            )
            .expect("hard-coded progress bar template should always be valid"),
        );
        progress.set_message("Compiling MDDs");

        let start = Instant::now();
        let compiled: Vec<Vec<CompiledConstraint>> = crate::utils::worker_pool().install(|| {
            unique
                .par_iter()
                .progress_with(progress.clone())
                .map(|problem| {
                    compile_constraints(problem, &self.arena, &self.compilation, self.domain_size)
                })
                .collect()
        });
        progress.finish_and_clear();
        crate::diagnostics::data_log!(
            "mdd_compilation",
            num_problems = unique.len(),
            elapsed_s = start.elapsed().as_secs_f64(),
        );

        self.compiled = unique.iter().map(Self::key).zip(compiled).collect();
        self.problems = unique;
    }

    /// Identifies a problem by the address of its `Arc`.
    fn key(problem: &Arc<Problem>) -> usize {
        Arc::as_ptr(problem) as usize
    }

    /// The compiled constraints of `problem`.
    ///
    /// # Panics
    ///
    /// If `problem` is not (the same `Arc` as) one of the problems of the last `compile`.
    fn compiled_for(&self, problem: &Arc<Problem>) -> &[CompiledConstraint] {
        match self.compiled.get(&Self::key(problem)) {
            Some(constraints) => constraints,
            None => panic!(
                "DecomposedMddLoss was given a problem it has not compiled: `prepare` must be \
                 called with every training and validation problem"
            ),
        }
    }
}

impl DecomposedMddLoss {
    /// Computes the MDD-WMC loss and its exact gradient wrt `probs` by hand (see
    /// `mdd_loss_and_gradient`), then hands that gradient to Burn's autodiff via the standard
    /// stop-gradient identity `value + stop_gradient(desired_value - value)`, here as
    /// `grad_tensor * (probs - probs.detach())`: its *value* is always zero (`probs.clone()` and
    /// `probs.detach()` hold the same numbers), so the returned tensor's value is exactly
    /// `loss_value`, but its derivative wrt `probs` is exactly `grad_tensor`, since `grad_tensor` and
    /// `probs.detach()` are constants as far as autodiff is concerned. This keeps the whole hand-rolled
    /// backward pass outside Burn's graph -- nothing per-layer gets recorded or replayed -- while
    /// still letting `loss.backward()` reach every parameter upstream of `probs` normally.
    fn wmc_loss<B: Backend>(
        &self,
        probs: Tensor<B, 3>,
        batch: &ConsFormerBatch<B>,
    ) -> Tensor<B, 1> {
        let device = probs.device();
        let [batch_size, number_vars, domain_size] = probs.dims();

        let probs_data: Vec<f32> = probs
            .clone()
            .into_data()
            .to_vec::<f32>()
            .expect("probs should convert to f32");

        let compiled: Vec<&[CompiledConstraint]> = batch
            .problems
            .iter()
            .map(|problem| self.compiled_for(problem))
            .collect();

        // The variables the network does not re-predict are evidence for belief propagation, and
        // say which constraints are still satisfiable.
        let evidence: Vec<Evidence> = if self.bp_rounds > 0 || self.skip_infeasible {
            let values = to_rows(&batch.assignments, batch_size, number_vars);
            // Through a float tensor: the storage of a bool tensor depends on the backend (a u8 on
            // CUDA, a native bool on ndarray), and `to_vec::<bool>` only accepts the latter.
            let masks: Vec<bool> = batch
                .var_masks
                .clone()
                .float()
                .into_data()
                .to_vec::<f32>()
                .expect("variable masks should convert to f32")
                .into_iter()
                .map(|m| m > 0.5)
                .collect();
            values
                .iter()
                .enumerate()
                .map(|(i, row)| Evidence {
                    assignment: row.iter().map(|&v| ValueIndex(v.max(0) as usize)).collect(),
                    decided: masks[i * number_vars..(i + 1) * number_vars]
                        .iter()
                        .map(|&re_predicted| !re_predicted)
                        .collect(),
                })
                .collect()
        } else {
            Vec::new()
        };

        let results: Vec<(f64, Vec<f32>, Option<usize>)> =
            crate::utils::worker_pool().install(|| {
                compiled
                    .par_iter()
                    .zip(batch.problems.par_iter())
                    .enumerate()
                    .map(|(i, (constraints, real_problem))| {
                        let start = i * number_vars * domain_size;
                        let sample_probs = &probs_data[start..start + number_vars * domain_size];
                        let no_evidence;
                        let evidence = match evidence.get(i) {
                            Some(evidence) => evidence,
                            None => {
                                no_evidence = Evidence {
                                    assignment: Vec::new(),
                                    decided: Vec::new(),
                                };
                                &no_evidence
                            }
                        };
                        sample_loss_gradient_and_rounds(
                            constraints,
                            real_problem,
                            sample_probs,
                            number_vars,
                            domain_size,
                            BpRounds::until_converged(self.bp_rounds, self.bp_tolerance),
                            evidence,
                            self.skip_infeasible,
                        )
                    })
                    .collect()
            });

        {
            let mut rounds_run = self
                .rounds_run
                .lock()
                .expect("the rounds statistics lock is poisoned");
            for rounds in results.iter().filter_map(|(_, _, rounds)| *rounds) {
                rounds_run.record(rounds);
            }
        }

        let loss_value: f64 =
            results.iter().map(|(loss, _, _)| loss).sum::<f64>() / batch_size as f64;

        let mut grad_data = vec![0.0f32; batch_size * number_vars * domain_size];
        for (i, (_, grad, _)) in results.iter().enumerate() {
            let start = i * number_vars * domain_size;
            for (j, &g) in grad.iter().enumerate() {
                grad_data[start + j] = g / batch_size as f32;
            }
        }

        let grad_tensor: Tensor<B, 3> = Tensor::<B, 1>::from_data(grad_data.as_slice(), &device)
            .reshape([batch_size, number_vars, domain_size]);
        let loss_tensor: Tensor<B, 1> = Tensor::from_data([loss_value as f32].as_slice(), &device);

        (grad_tensor * (probs.clone() - probs.detach()))
            .sum()
            .reshape([1])
            + loss_tensor
    }
}

impl<B: Backend> Loss<B, ConsFormerBatch<B>> for DecomposedMddLoss {
    fn prepare(&mut self, problems: &[Arc<Problem>]) {
        self.compile(problems);
    }

    fn take_bp_rounds(&self) -> RoundsStats {
        std::mem::take(
            &mut *self
                .rounds_run
                .lock()
                .expect("the rounds statistics lock is poisoned"),
        )
    }

    fn loss(&self, logits: Tensor<B, 3>, batch: &ConsFormerBatch<B>) -> Tensor<B, 1> {
        let probs = gumbel_softmax(logits, self.gumbel_scale);
        let probs = blend_with_current(probs, batch.assignments.clone(), batch.var_masks.clone());
        self.wmc_loss(probs, batch)
    }
}

#[cfg(test)]
mod compile_tests;

#[cfg(test)]
mod loss_tests;
