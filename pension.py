
import numpy as np
from matplotlib import pyplot as plt
from datetime import datetime
import json, argparse, subprocess, shutil
from pathlib import Path

def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def format_exec_summary(params, metrics):
    cashout_year = params["year_of_cashout"]
    deposit = params["yearly_deposit"]
    pension = params["yearly_pension"]
    monthly_dep = deposit/12
    mu      = 100 * params["savings_growth_rate"]
    sigma   = 100 * params["savings_growth_volatility"]
    p_fail  = metrics["p_fail_ever_post_cashout_percent"]
    med_cashout = metrics["median_wealth_at_cashout"]
    end_year = params["end_year"]
    ruin_risk = params["ruin_risk_percent"]
    start_savings = params["start_savings"]
    num_runs = params["num_sims"]

    # Contribution growth assumption (real)
    gI = 100 * params.get("income_growth_rate", 0.0)

    # NEW: annual fee assumption
    fee_pct = 100 * float(params.get("fee_annual", 0.0))

    return rf"""
This report summarizes a Monte Carlo analysis of a personal pension fund under
real (inflation-adjusted) assumptions. The simulation models annual savings from
\textbf{{{params["start_year"]}}} through \textbf{{{cashout_year}}}, followed by a
constant real pension withdrawal until \textbf{{{end_year}}}. The model assumes an initial fund with \(\$\textbf{{{start_savings:.0f}}}\) million pesos.

During the accumulation phase, the annual contribution is modeled as a real (inflation-adjusted)
amount starting at
\(\$\textbf{{{deposit:.1f}}}\) million pesos per year (\(\$\textbf{{{monthly_dep:.1f}}}\) million pesos monthly) and growing at a constant real rate of
\(\textbf{{{gI:.1f}\%}}\) per year. This growth reflects assumed real income progression and is defined as 
independent of inflation.

Under the modeled investment environment, characterized by a long-run expected real
return of \(\textbf{{{mu:.1f}\%}}\) per year, annual volatility \(\textbf{{{sigma:.1f}\%}}\), and an
annual (admin) fee of \(\textbf{{{fee_pct:.1f}\%}}\) applied to assets, the simulation identifies this
contribution path as sufficient to satisfy a post-cashout ruin-risk constraint of
\textbf{{{ruin_risk:.1f}}}\%.

At cashout, the median simulated account balance is
\(\$\mathbf{{{med_cashout:.0f}}}\) million pesos.
After cashout, a constant real withdrawal of
\(\$\textbf{{{pension:.0f}}}\) million pesos per year
is applied for the remainder of the planning horizon.

The simulation is carried out with Monte Carlo techniques, using \(\textbf{{{num_runs:d}}}\) runs.

\vspace{{0.25cm}}

\hrule

\vspace{{0.25cm}}

The results should be interpreted as a policy guide rather than a forecast.
""".strip()


def latex_escape(s: str) -> str:
    """
    Escape a string for LaTeX text mode (good enough for paths / prose).
    For code blocks we use verbatim, so escape is mostly for titles/paragraphs.
    """
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(repl.get(ch, ch) for ch in s)


def compute_summary_metrics(params, trajectories, years):
    """
    Compute a handful of report-friendly metrics.
    Returns a dict of scalar values.
    """
    year_of_cashout = int(params["year_of_cashout"])

    # Probabilities
    p_ever = p_fail_ever(trajectories, years, start_year_of_check=year_of_cashout)
    p_term = p_fail_terminal(trajectories)

    # Wealth at retirement (cashout year)
    idx_cashout = int(np.where(years == year_of_cashout)[0][0])
    w_cashout = trajectories[:, idx_cashout]
    w_end = trajectories[:, -1]

    metrics = {
        "p_fail_ever_post_cashout_percent": float(p_ever),
        "p_fail_terminal_percent": float(p_term),
        "median_wealth_at_cashout": float(np.median(w_cashout)),
        "p10_wealth_at_cashout": float(np.percentile(w_cashout, 10)),
        "p90_wealth_at_cashout": float(np.percentile(w_cashout, 90)),
        "median_terminal_wealth": float(np.median(w_end)),
        "mean_terminal_wealth": float(np.mean(w_end)),
    }
    return metrics


def build_report_tex(tex_path, *, title, subtitle, params, metrics, fig1_path, fig2_path, fig3_path):
    """
    Create a LaTeX report that embeds two figures, prints params/metrics,
    and includes a formal model specification section.
    """
    tex_path = Path(tex_path)
    tex_path.parent.mkdir(parents=True, exist_ok=True)

    params_pretty = json.dumps(params, indent=2, sort_keys=True)

    # A compact narrative paragraph (you can tune this later)
    narrative = format_exec_summary(params, metrics)
    model_spec = r"""
\section*{Model specification}

\subsection*{Pension fund model — stochastic drift + lognormal realized returns}

\subsubsection*{Time grid}
Let time be indexed by $i = 0, 1, \dots, N$ and define the calendar year
\[
\mathrm{year}_i = \mathrm{start} + i,
\]
where $\mathrm{start}=\texttt{start\_year}$ and $N = \mathrm{end}-\mathrm{start}$ with $\mathrm{end}=\texttt{end\_year}$.
Let $S_i$ denote the account balance at calendar year $\mathrm{year}_i$.

\subsubsection*{Phases}
Let $\mathrm{cashout}=\texttt{year\_of\_cashout}$ and define the cashout index
\[
i_c = \mathrm{cashout} - \mathrm{start}.
\]
Accumulation phase: $i < i_c$. \qquad Decumulation phase: $i \ge i_c$.

\subsubsection*{Contributions (real terms)}
Let $D_0$ be the base annual contribution (\texttt{yearly\_deposit}) and let $g_I$ be the real contribution growth rate (\texttt{income\_growth\_rate}).
\[
D_i = D_0 (1 + g_I)^i.
\]

\subsubsection*{Withdrawals (real terms)}
Let $W$ be the annual withdrawal (\texttt{yearly\_pension}), applied as a constant real amount:
\[
W = \text{constant}.
\]

\subsubsection*{Investment return model}
Parameters:
\[
\mu=\texttt{savings\_growth\_rate},\qquad
\sigma=\texttt{savings\_growth\_volatility},\qquad
\sigma_\mu=\texttt{mu\_volatility}.
\]

\subsubsection*{Stochastic drift}
For each year $i = 0,\dots,N-1$,
\[
\mu_i \sim \mathcal{N}(\mu,\sigma_\mu^2).
\]
Optionally clamp $\mu_i$ to $[\mu_{\min},\mu_{\max}]$ (corresponding to \texttt{mu\_floor} and \texttt{mu\_cap}):
\[
\mu_i \leftarrow \min\!\big(\max(\mu_i,\mu_{\min}),\mu_{\max}\big),
\qquad \mu_{\min} > -1.
\]

\subsubsection*{Realized returns (lognormal)}
Define
\[
m_i = \log(1+\mu_i) - \tfrac{1}{2}\sigma^2.
\]
Then
\[
\ell_i \sim \mathcal{N}(m_i,\sigma^2),
\qquad
G_i = \exp(\ell_i).
\]

\subsubsection*{Fees}
Let $f$ be the annual fee rate (\texttt{fee\_annual}). Define the fee factor
\[
F = \frac{1}{1+f},
\qquad
G_i^{\mathrm{eff}} = G_i F.
\]

\subsubsection*{Wealth evolution}
For $i = 0,\dots,N-1$, the account evolves as
\[
S_{i+1} = S_i\, G_i^{\mathrm{eff}} + C_{i+1},
\]
where the cashflow term is
\[
C_{i+1} =
\begin{cases}
D_{i+1}, & i+1 < i_c, \\
-W,      & i+1 \ge i_c.
\end{cases}
\]

\subsubsection*{Non-negativity constraint (optional)}
If \texttt{clamp\_at\_zero} is enabled, enforce
\[
S_{i+1} \leftarrow \max(S_{i+1},0).
\]
""".strip()

    tex = rf"""
\documentclass[11pt]{{article}}
\usepackage[
margin=1in,
paperheight=38in, 
paperwidth=8.5in, 
top=1.0in, 
bottom=1.0in,
left=1.0in,
right=1.0in]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{float}}
\usepackage{{hyperref}}
\usepackage{{xcolor}}
\usepackage{{caption}}
\usepackage{{listings}}
\usepackage{{amsmath}}

\lstset{{
  basicstyle=\ttfamily\small,
  breaklines=true,
  columns=fullflexible,
  frame=single,
  rulecolor=\color{{black!20}},
  backgroundcolor=\color{{black!2}},
  showstringspaces=false
}}

\title{{{latex_escape(title)}}}
\date{{{latex_escape(subtitle)}}}

\begin{{document}}
\maketitle

\section*{{Executive summary}}
{narrative}


\section*{{Figures}}

\begin{{figure}}[H]
  \centering
  \includegraphics[width=0.95\linewidth]{{\detokenize{{{fig3_path}}}}}
  \caption{{Distribution of terminal account balance at the final simulation year.
  The dashed line indicates the median outcome across Monte Carlo scenarios.}}
\end{{figure}}

\begin{{figure}}[H]
  \centering
  \includegraphics[width=0.95\linewidth]{{\detokenize{{{fig1_path}}}}}
  \caption{{Failure probability vs.\ yearly deposit (post-cashout ruin).}}
\end{{figure}}

\begin{{figure}}[H]
  \centering
  \includegraphics[width=0.95\linewidth]{{\detokenize{{{fig2_path}}}}}
  \caption{{Monte Carlo outcomes: sample trajectories and quantile bands.}}
\end{{figure}}


{model_spec}

\section*{{Parameters}}

\begin{{lstlisting}}
{params_pretty}
\end{{lstlisting}}

\end{{document}}
""".lstrip()
    tex_path.write_text(tex, encoding="utf-8")


def run_pdflatex(tex_path, *, n_passes=2, timeout_s=30):
    """
    Compile a TeX file into a PDF using pdflatex, and fail fast.
    """
    tex_path = Path(tex_path).resolve()
    workdir = tex_path.parent
    cmd = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        tex_path.name,
    ]

    for _ in range(n_passes):
        proc = subprocess.run(
            cmd,
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.splitlines()[-80:] + proc.stderr.splitlines()[-80:])
            raise RuntimeError(f"pdflatex failed.\n--- tail ---\n{tail}")
    pdf_path = tex_path.with_suffix(".pdf")
    pdf_path_up = (tex_path.parents[2] / pdf_path.name).with_suffix(".pdf")
    shutil.copy2(pdf_path, pdf_path_up)
    return tex_path.with_suffix(".pdf")


def make_run_report(
    *,
    out_dir,
    base_params,
    final_params,
    metrics,
    fig1,
    fig2,
    fig3,
    report_title="Pension Simulation Report",
):
    """
    Create a timestamped run directory with:
    - params_used.json
    - fig1.png, fig2.png
    - report.tex
    - report.pdf
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_dir / f"run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save params (base + final)
    save_json(run_dir / "params_base.json", base_params)
    save_json(run_dir / "params_used.json", final_params)
    save_json(run_dir / "metrics.json", metrics)

    # Save figures (copy/rename into run dir)
    fig1_path = run_dir / "fail_prob_vs_deposit.png"
    fig2_path = run_dir / "fan_chart.png"
    fig3_path = run_dir / "terminal_wealth_histogram.png"
    
    fig1.savefig(fig1_path, dpi=200, bbox_inches="tight")
    fig2.savefig(fig2_path, dpi=200, bbox_inches="tight")
    fig3.savefig(fig3_path, dpi=200, bbox_inches="tight")

    # Build TeX
    tex_path = run_dir / "report.tex"
    subtitle = f"Generated {datetime.now().isoformat(timespec='seconds')}"
    build_report_tex(
        tex_path,
        title=report_title,
        subtitle=subtitle,
        params=final_params,
        metrics=metrics,
        fig1_path=fig1_path.name,  # use relative paths inside run_dir
        fig2_path=fig2_path.name,
        fig3_path=fig3_path.name
    )

    # Compile
    pdf_path = run_pdflatex(tex_path)
    
    return run_dir, pdf_path


def load_params_json(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as f:
        params = json.load(f)

    if not isinstance(params, dict):
        raise ValueError("JSON parameter file must contain an object at top level.")

    # provenance (very useful later)
    params["_params_file"] = str(path.resolve())
    return params


def save_run_params(params: dict, out_dir="runs"):
    import os, json
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"{out_dir}/params_used_{stamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, sort_keys=True)
    return path


def pension_simulator(params):
    """
    Monte Carlo simulator for retirement savings with stochastic drift and market volatility.

    This function simulates the evolution of a retirement account on a yearly time grid,
    including an accumulation phase (contributions) and a decumulation phase (pension
    withdrawals). Investment returns are modeled using a *stochastic drift* model:

        - The expected annual return (drift) mu_t varies randomly from year to year.
        - Given mu_t, realized returns are lognormally distributed.
        - Wealth evolves multiplicatively, with optional annual fees applied.
    
    This model is designed to capture both:
        (i) year-to-year market noise, and
        (ii) slower-changing investment environments (good/bad decades).

    All monetary quantities are assumed to be in *real terms* unless explicitly modeled
    otherwise (i.e. inflation-adjusted).

    ------------------------------------------------------------------------
    Parameters
    ------------------------------------------------------------------------
    params : dict
        Dictionary of model parameters. Required and optional keys are listed below.

        --- Time structure ---
        start_year : int
            First calendar year of the simulation (e.g. 2026).

        end_year : int
            Final calendar year of the simulation (inclusive).

        year_of_cashout : int
            First year in which withdrawals begin. For years strictly before this,
            the model is in the accumulation phase (contributions added). For this
            year and after, withdrawals are applied instead.

        --- Simulation control ---
        num_sims : int
            Number of Monte Carlo trajectories to simulate.

        seed : int, optional
            Seed for the random number generator. Supplying a fixed seed is strongly
            recommended when comparing different contribution levels, as it ensures
            a fair comparison using identical random realizations.

        --- Initial conditions ---
        start_savings : float
            Initial account balance at start_year.

        --- Investment return model (Option B: stochastic drift) ---
        savings_growth_rate : float
            Long-run expected annual arithmetic return (mu). This is the mean level
            around which the stochastic drift fluctuates. Typical real-world values
            might be 0.03–0.05 (3–5% real).

        savings_growth_volatility : float
            Annual volatility of realized returns (sigma). This controls the
            year-to-year market noise around the drift. Typical values are
            ~0.10–0.15 for equity-heavy portfolios.

        mu_volatility : float
            Volatility of the *expected return itself*. Each year, the drift mu_t is
            drawn from Normal(mu, mu_volatility). This parameter controls how much
            the investment environment changes over time (e.g. regime shifts).
            Setting mu_volatility = 0 reduces the model to a standard lognormal
            return model with fixed drift.

        mu_floor : float, optional
            Lower bound applied to mu_t after sampling. Must be greater than -1.0.
            This prevents pathological regimes with extreme negative expected returns.
            Default is typically around -0.3.

        mu_cap : float, optional
            Upper bound applied to mu_t after sampling. Prevents unrealistically
            high expected-return regimes. Default is typically around +0.3.

        --- Contributions ---
        yearly_deposit : float
            Contribution amount added each year during the accumulation phase.
            This amount is assumed to be in real terms (today’s purchasing power).

        income_growth_rate : float
            Annual real growth rate of contributions. The contribution in year t
            is given by:
                yearly_deposit * (1 + income_growth_rate)^t
            where t is the number of years since start_year.

        --- Withdrawals ---
        yearly_pension : float
            Amount withdrawn each year during the decumulation phase. This value
            is applied once per year, after investment growth, and is assumed to
            be in real terms.

        --- Fees and safeguards ---
        fee_annual : float, optional
            Annual fee applied multiplicatively to the account (e.g. 0.008 for 0.8%).
            This models management fees, administrative costs, etc.

        clamp_at_zero : bool, optional
            If True (recommended), account balances are floored at zero. Once the
            account is depleted, it cannot go negative. This makes "ruin" an absorbing
            state and simplifies failure-probability calculations.

    ------------------------------------------------------------------------
    Returns
    ------------------------------------------------------------------------
    trajectories : ndarray, shape (num_sims, num_years)
        Simulated account balances for each Monte Carlo path. Each row corresponds
        to one simulation. Columns correspond to calendar years from start_year
        through end_year (inclusive).

    years : ndarray, shape (num_years,)
        Array of calendar years corresponding to the columns of trajectories.

    ------------------------------------------------------------------------
    Notes
    ------------------------------------------------------------------------
    - Investment growth is applied *before* contributions or withdrawals each year.
    - Contributions are added only for years strictly before year_of_cashout.
    - Withdrawals are applied from year_of_cashout onward.
    - Failure (ruin) is not defined internally; users are expected to compute
      probabilities such as:
          * terminal ruin (balance at end_year <= 0)
          * ever ruin (balance hits zero at any time, often after retirement)

    This function is intended as a policy-evaluation tool rather than a literal
    market simulator; results should be interpreted as scenario exploration,
    not prediction.
    """

    # --- Required parameters ---
    start_year = int(params["start_year"])
    end_year   = int(params["end_year"])
    years      = np.arange(start_year, end_year + 1)
    num_years  = years.size
    n_steps    = num_years - 1

    year_of_cashout = int(params["year_of_cashout"])
    yearly_pension  = float(params["yearly_pension"])

    num_sims = int(params["num_sims"])
    start    = float(params["start_savings"])

    # Long-run drift and market vol (annual)
    mu    = float(params["savings_growth_rate"])         # e.g. 0.04
    sigma = float(params["savings_growth_volatility"])   # e.g. 0.12

    # Drift volatility (annual): this is the Option B ingredient
    mu_volatility = float(params.get("mu_volatility", 0.0))  # e.g. 0.03

    # Contribution model
    igr            = float(params["income_growth_rate"])
    yearly_deposit = float(params["yearly_deposit"])

    # Optional knobs
    seed          = params.get("seed", None)
    fee_annual    = float(params.get("fee_annual", 0.0))
    clamp_at_zero = bool(params.get("clamp_at_zero", True))

    # Recommended safety: clamp mu_t so log1p(mu_t) stays defined and sane
    mu_floor = float(params.get("mu_floor", -0.50))  # must be > -1.0
    mu_cap   = float(params.get("mu_cap",  0.50))

    rng = np.random.default_rng(seed)

    # --- Contribution schedule (same convention as your original: deposit happens for years[1:]) ---
    t = np.arange(num_years)  # 0..num_years-1
    contrib_schedule = yearly_deposit * np.power(1.0 + igr, t)

    # --- Draw stochastic drift mu_t for each sim and each step ---
    # shape: (num_sims, n_steps)
    mu_t = rng.normal(loc=mu, scale=mu_volatility, size=(num_sims, n_steps))
    mu_t = np.clip(mu_t, mu_floor, mu_cap)

    # --- Convert to lognormal realized gross returns ---
    # log gross ~ Normal(m_t, sigma)
    # where m_t chosen so that the arithmetic mean is roughly mu_t (approximation).
    m_t = np.log1p(mu_t) - 0.5 * sigma**2
    log_gross = rng.normal(loc=m_t, scale=sigma, size=(num_sims, n_steps))
    gross = np.exp(log_gross)  # strictly positive

    # Fees: multiplicative drag per year
    fee_factor = 1.0 / (1.0 + fee_annual)
    gross *= fee_factor

    # --- Simulate paths ---
    trajectories = np.empty((num_sims, num_years), dtype=float)
    trajectories[:, 0] = start
    saved = np.full(num_sims, start, dtype=float)

    for i in range(1, num_years):
        year = years[i]

        # Grow first (matches your ordering)
        saved = saved * gross[:, i - 1]

        # Deposit or withdraw
        if year < year_of_cashout:
            saved = saved + contrib_schedule[i]
        else:
            saved = saved - yearly_pension

        if clamp_at_zero:
            saved = np.maximum(saved, 0.0)

        trajectories[:, i] = saved

    return trajectories, years


def p_fail_terminal(traj, *, eps=1e-12):
    terminal = traj[:, -1]
    return 100.0 * np.mean(terminal <= eps)


def p_fail_ever(traj, years, *, start_year_of_check=None, eps=1e-12):
    """
    Probability the balance ever drops to (near) zero, optionally only after a given year.
    """
    if start_year_of_check is None:
        mask = np.ones_like(years, dtype=bool)
    else:
        mask = years >= start_year_of_check

    ruined = np.any(traj[:, mask] <= eps, axis=1)
    return 100.0 * np.mean(ruined)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params_base.json",
                        help="JSON parameter file")
    args = parser.parse_args()

    base_params = load_params_json(args.params)
    ruin_risk  = base_params["ruin_risk_percent"]
    years_in_pension = base_params["end_year"] - base_params["year_of_cashout"]

    yearly_deposits = np.arange(int(years_in_pension * base_params["yearly_pension"]/40), 
                                int(years_in_pension * base_params["yearly_pension"]/5), 
                                1)
    all_fails = []

    for yd in yearly_deposits:
        params = dict(base_params, yearly_deposit=float(yd))
        traj, years = pension_simulator(params)

        # check ruin after cashout begins
        all_fails.append(p_fail_ever(traj, years, start_year_of_check=params["year_of_cashout"]))

    all_fails = np.array(all_fails)

    fig1 = plt.figure(figsize=(10,5))
    plt.plot(yearly_deposits, all_fails, 'o--')
    plt.plot([yearly_deposits[0], yearly_deposits[-1]], [params['ruin_risk_percent'], params['ruin_risk_percent']])
    plt.ylim(0, all_fails[0])
    plt.xlim(yearly_deposits[0], yearly_deposits[-1])
    plt.xlabel('yearly_deposit / M$')
    plt.ylabel('p_ever_fail / %')
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.01)
    
    all_fails_mono = np.maximum.accumulate(all_fails[::-1])[::-1]  # enforce non-increasing
    deposit_star = np.interp(ruin_risk, 
                             all_fails_mono[::-1], 
                             yearly_deposits[::-1])

    "Need to save %.2f million per year." % deposit_star
    
    runfile = save_run_params(params)
    print("Saved run params to:", runfile)


    params = base_params
    
    params["yearly_deposit"] = deposit_star

    trajectories, years = pension_simulator(params)

    rng = np.random.default_rng(42)
    n_spaghetti = 200
    idx = rng.choice(trajectories.shape[0], size=n_spaghetti, replace=False)

    # --- quantiles for fan chart ---
    p5, p25, p50, p75, p95 = np.percentile(
        trajectories, [5, 25, 50, 75, 95], axis=0
    )

    mean_trajectory = np.mean(trajectories, axis=0)
    
    fig2 = plt.figure(figsize=(10, 5.5))

    for i in idx:
        plt.plot(years, trajectories[i], color="gray", alpha=0.05, linewidth=1)

    plt.fill_between(years, p5,  p95, alpha=0.2, label="90% band")
    plt.fill_between(years, p25, p75, alpha=0.35, label="50% band")

    plt.plot(years, p50, linewidth=2, label="Median")
    plt.plot(years, mean_trajectory, linestyle="--", linewidth=1.5, label="Mean")
    plt.axhline(0, linewidth=1)

    plt.xlabel("Year")
    plt.ylabel("Account balance / M$")
    plt.title("Monte Carlo pension outcomes")
    plt.legend()
    plt.tight_layout()
    plt.ylim(0,mean_trajectory[-1]*3)
    plt.xlim(years[0],years[-1])
    plt.show(block=False)
    plt.pause(0.01)
    
    # --- Histogram of terminal wealth ---
    terminal_wealth = trajectories[:, -1]

    fig3, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        terminal_wealth,
        bins=int(params['num_sims']/100),
        alpha=0.75,
        edgecolor="black"
    )
    
    the_med = np.median(terminal_wealth) 
    ax.axvline(
        the_med,
        color="black",
        linestyle="--",
        linewidth=2,
        label="Median"
    )
    ax.set_xlim(0, 5*the_med)
    ax.set_xlabel("Final account balance / M$")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of terminal wealth at final year")
    ax.legend()
    plt.tight_layout()  
    plt.show(block=False)
    plt.pause(0.01)

    # Compute summary metrics for the report
    metrics = compute_summary_metrics(params, trajectories, years)

    # Create the report bundle (figs + tex + pdf + params snapshots)
    run_dir, pdf_path = make_run_report(
        out_dir="runs",
        base_params=base_params,
        final_params=params,
        metrics=metrics,
        fig1=fig1,
        fig2=fig2,
        fig3=fig3,
        report_title="Pension Simulator"
    )
    print("Report written to:", pdf_path)
    print("Run directory:", run_dir)
    # Open PDF report on macOS
    subprocess.run(["open", str(pdf_path)], check=False)
    print("Close figures to exit.")
