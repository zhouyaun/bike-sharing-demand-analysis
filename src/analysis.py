#!/usr/bin/env python3
"""共享单车日租量需求分析（作品集项目）。

Bike Sharing Demand Analysis
----------------------------
数据：UCI Machine Learning Repository 的 Bike Sharing 数据集 day.csv
      （Washington D.C. Capital Bikeshare，2011-2012 年日度数据，CC BY 4.0）。
方法：描述统计与探索性分析；OLS / log-OLS / Poisson / 负二项（NB2）回归对比；
      五折交叉验证（固定随机种子）；VIF、异方差、自相关与影响点诊断；
      极端天气日的敏感性分析；运营场景预测。
输出：outputs/ 下的 CSV 结果表、summary.json 与 SVG 图表。

在项目根目录运行：
    python src/analysis.py

仅依赖 pandas、numpy、scipy、matplotlib。模型用 scipy 优化手写估计，
便于逐项检查似然、标准误与诊断量，而不是把结果当作黑箱。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "day.csv"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261228  # 固定随机种子，保证交叉验证可复现

# 变量英文名 -> 中文标签（输出表同时保留两者，便于阅读与复用）
TERM_CN = {
    "intercept": "截距",
    "year_2012": "2012年（vs 2011年）",
    "spring": "春季（vs 冬季）",
    "summer": "夏季（vs 冬季）",
    "autumn": "秋季（vs 冬季）",
    "holiday": "节假日",
    "workingday": "工作日",
    "weather_mist": "雾/多云（vs 晴/少云）",
    "weather_light_rain_snow": "小雨雪等（vs 晴/少云）",
    "temp_c_minus20": "温度-20（°C）",
    "temp_c_minus20_sq": "(温度-20)^2",
    "humidity_per10": "湿度/10（百分点）",
    "wind_per10": "风速/10（km/h）",
}


def pick_font() -> str:
    """优先选择能显示中文的字体；找不到时退回 DejaVu Sans。"""
    available = {f.name for f in fm.fontManager.ttflist}
    for candidate in (
        "Noto Sans CJK SC",
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK JP",
        "DejaVu Sans",
    ):
        if candidate in available:
            return candidate
    return "DejaVu Sans"


plt.rcParams["font.family"] = pick_font()
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"  # SVG 中保留可检索的文本


# ---------------------------------------------------------------------------
# 数据加载与校验
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["dteday"])

    # --- 数据校验：任何一项不通过都直接报错，避免在错误数据上出结论 ---
    assert len(df) == 731, f"期望 731 行，实际 {len(df)} 行"
    assert df["dteday"].is_unique, "日期存在重复"
    assert df.isna().sum().sum() == 0, "存在缺失值"
    assert (df["casual"] + df["registered"] == df["cnt"]).all(), "cnt != casual + registered"
    assert set(df["weathersit"]) <= {1, 2, 3, 4}, "weathersit 编码异常"

    # 按数据集说明还原归一化变量的真实尺度：
    # temp*41 (°C)、atemp*50 (°C)、hum*100 (%)、windspeed*67 (km/h)。
    df["temp_c"] = df["temp"] * 41
    df["atemp_c"] = df["atemp"] * 50
    df["hum_pct"] = df["hum"] * 100
    df["wind_kmh"] = df["windspeed"] * 67

    # 季节编码用月份交叉表核对：实际数据中 1=冬(12-3月)、2=春、3=夏、4=秋，
    # 与数据集 Readme 的文字说明（1:spring...）不一致，以数据本身为准。
    df["season_cn"] = df["season"].map({1: "冬", 2: "春", 3: "夏", 4: "秋"})
    df["weather_cn"] = df["weathersit"].map(
        {1: "晴/少云", 2: "雾/多云", 3: "小雨雪等", 4: "恶劣天气"}
    )
    return df.sort_values("dteday").reset_index(drop=True)


def design(df: pd.DataFrame, quadratic: bool = True) -> pd.DataFrame:
    """构造设计矩阵。

    参照组：2011 年、冬季、非节假日、非工作日、晴/少云。
    温度以 20°C 为中心（截距与一次项更易解释，也降低一次/二次项相关）；
    湿度、风速以 10 个单位计，系数对应“每增加 10 个百分点 / 10 km/h”。
    注意：casual 与 registered 是 cnt 的组成部分（cnt = 两者之和），
    放入模型会造成目标泄漏，故一律排除；atemp 与 temp 相关高达 0.99，
    只保留 temp，避免共线性（见 README）。
    """
    temp_c20 = df["temp_c"] - 20
    cols = {
        "intercept": np.ones(len(df)),
        "year_2012": df["yr"].to_numpy(float),
        "spring": (df["season"] == 2).to_numpy(float),
        "summer": (df["season"] == 3).to_numpy(float),
        "autumn": (df["season"] == 4).to_numpy(float),
        "holiday": df["holiday"].to_numpy(float),
        "workingday": df["workingday"].to_numpy(float),
        "weather_mist": (df["weathersit"] == 2).to_numpy(float),
        "weather_light_rain_snow": (df["weathersit"] == 3).to_numpy(float),
        "temp_c_minus20": temp_c20.to_numpy(float),
    }
    if quadratic:
        cols["temp_c_minus20_sq"] = (temp_c20**2).to_numpy(float)
    cols["humidity_per10"] = (df["hum_pct"] / 10).to_numpy(float)
    cols["wind_per10"] = (df["wind_kmh"] / 10).to_numpy(float)
    return pd.DataFrame(cols, index=df.index)


# ---------------------------------------------------------------------------
# 模型估计（手写，便于核查标准误口径）
# ---------------------------------------------------------------------------
def ols_fit(X: pd.DataFrame, y: np.ndarray) -> dict:
    """OLS，标准误为 HC1 异方差稳健标准误。"""
    x = X.to_numpy(float)
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    fitted = x @ beta
    resid = y - fitted
    n, p = x.shape
    sigma2 = float(resid @ resid / (n - p))
    meat = x.T @ np.diag(resid**2) @ x
    cov_hc1 = (n / (n - p)) * xtx_inv @ meat @ xtx_inv
    hat = np.einsum("ij,jk,ik->i", x, xtx_inv, x)
    press_resid = resid / (1 - hat)
    sst = float(((y - y.mean()) ** 2).sum())
    sse = float((resid**2).sum())
    loglik = -0.5 * n * (math.log(2 * math.pi * sse / n) + 1)
    return {
        "beta": beta,
        "fitted": fitted,
        "resid": resid,
        "cov": cov_hc1,
        "se": np.sqrt(np.diag(cov_hc1)),
        "se_type": "HC1 robust",
        "hat": hat,
        "r2": 1 - sse / sst,
        "adj_r2": 1 - (sse / (n - p)) / (sst / (n - 1)),
        "rmse": math.sqrt(sse / n),
        "mae": float(np.mean(np.abs(resid))),
        "press_rmse": math.sqrt(float(np.mean(press_resid**2))),
        "aic": 2 * p - 2 * loglik,
        "bic": math.log(n) * p - 2 * loglik,
        "sigma": math.sqrt(sigma2),
    }


def poisson_fit(X: pd.DataFrame, y: np.ndarray) -> dict:
    """Poisson 回归（对数连接），标准误为三明治稳健标准误。"""
    x = X.to_numpy(float)

    def nll(beta):
        eta = np.clip(x @ beta, -30, 30)
        return float(np.sum(np.exp(eta) - y * eta))

    def grad(beta):
        eta = np.clip(x @ beta, -30, 30)
        return x.T @ (np.exp(eta) - y)

    start = np.zeros(x.shape[1])
    start[0] = math.log(y.mean())
    res = optimize.minimize(nll, start, jac=grad, method="BFGS")
    beta = res.x
    mu = np.exp(np.clip(x @ beta, -30, 30))
    cov_model = np.linalg.inv(x.T @ np.diag(mu) @ x)
    score_i = x * (y - mu)[:, None]
    cov_robust = cov_model @ (score_i.T @ score_i) @ cov_model
    # 完整对数似然（含 -log(y!) 常数项），使 AIC/BIC 可与负二项比较。
    loglik = float(np.sum(y * np.log(mu) - mu - [math.lgamma(v + 1) for v in y]))
    pearson = float(np.sum((y - mu) ** 2 / mu))
    return {
        "beta": beta,
        "fitted": mu,
        "resid": y - mu,
        "cov": cov_robust,
        "se": np.sqrt(np.diag(cov_robust)),
        "se_type": "sandwich robust",
        "loglik": loglik,
        "aic": 2 * len(beta) - 2 * loglik,
        "bic": math.log(len(y)) * len(beta) - 2 * loglik,
        "pearson_dispersion": pearson / (len(y) - len(beta)),
        "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
        "mae": float(np.mean(np.abs(y - mu))),
        "success": bool(res.success),
    }


def nb_fit(X: pd.DataFrame, y: np.ndarray) -> dict:
    """负二项 NB2：Var(y) = mu + alpha * mu^2，alpha 与 beta 联合极大似然。

    标准误来自观测信息矩阵（数值 Hessian 的逆），是模型型标准误，
    不是稳健标准误；残差自相关意味着它仍可能偏乐观（见 README 局限）。
    """
    x = X.to_numpy(float)
    pois = poisson_fit(X, y)  # 以 Poisson 估计为初值

    def nll(theta):
        beta, alpha = theta[:-1], math.exp(theta[-1])
        mu = np.exp(np.clip(x @ beta, -30, 30))
        r = 1.0 / alpha
        ll = (
            np.array([math.lgamma(v + r) for v in y])
            - math.lgamma(r)
            - np.array([math.lgamma(v + 1) for v in y])
            + r * np.log(r / (r + mu))
            + y * np.log(mu / (r + mu))
        )
        return -float(np.sum(ll))

    start = np.r_[pois["beta"], math.log(0.02)]
    res = optimize.minimize(nll, start, method="BFGS")
    theta = res.x
    beta, alpha = theta[:-1], math.exp(theta[-1])
    mu = np.exp(np.clip(x @ beta, -30, 30))

    # 数值 Hessian -> 协方差（参数 14 个，计算量可接受）
    k = len(theta)
    hess = np.zeros((k, k))
    eps = 1e-5
    f0 = nll(theta)
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = eps
        hess[i, i] = (nll(theta + ei) - 2 * f0 + nll(theta - ei)) / eps**2
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = eps
            val = (
                nll(theta + ei + ej)
                - nll(theta + ei - ej)
                - nll(theta - ei + ej)
                + nll(theta - ei - ej)
            ) / (4 * eps**2)
            hess[i, j] = hess[j, i] = val
    cov = np.linalg.inv(hess)[:-1, :-1]
    loglik = -float(res.fun)
    pearson = float(np.sum((y - mu) ** 2 / (mu + alpha * mu**2)))
    return {
        "beta": beta,
        "alpha": alpha,
        "fitted": mu,
        "resid": y - mu,
        "cov": cov,
        "se": np.sqrt(np.diag(cov)),
        "se_type": "model-based (observed information)",
        "loglik": loglik,
        "aic": 2 * len(theta) - 2 * loglik,
        "bic": math.log(len(y)) * len(theta) - 2 * loglik,
        "pearson_dispersion": pearson / (len(y) - len(theta)),
        "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
        "mae": float(np.mean(np.abs(y - mu))),
        "success": bool(res.success),
    }


def coef_table(names, fit: dict, exponentiate: bool = False) -> pd.DataFrame:
    beta, se = fit["beta"], fit["se"]
    z = beta / se
    out = pd.DataFrame(
        {
            "term": list(names),
            "term_cn": [TERM_CN.get(n, n) for n in names],
            "coef": beta,
            "std_error": se,
            "se_type": fit["se_type"],
            "statistic": z,
            "p_value": 2 * stats.norm.sf(np.abs(z)),
            "ci_low": beta - 1.96 * se,
            "ci_high": beta + 1.96 * se,
        }
    )
    if exponentiate:  # 对数连接模型：exp(系数) = 发生率比 IRR
        out["irr"] = np.exp(beta)
        out["pct_change"] = (np.exp(beta) - 1) * 100
        out["irr_ci_low"] = np.exp(out["ci_low"])
        out["irr_ci_high"] = np.exp(out["ci_high"])
    return out


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in X.columns:
        if col == "intercept":
            continue
        aux = ols_fit(X.drop(columns=[col]), X[col].to_numpy(float))
        rows.append(
            {
                "term": col,
                "term_cn": TERM_CN.get(col, col),
                "vif": 1 / max(1 - aux["r2"], 1e-12),
                "aux_r2": aux["r2"],
            }
        )
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def cv_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """固定种子的随机五折交叉验证，统一在原始租量尺度比较。

    注意：随机分折会让相邻日期同时出现在训练/测试集，存在时间泄漏，
    因此这里只用于同一口径下的模型相对比较，不能当作未来预测精度。
    """
    rng = np.random.default_rng(SEED)
    folds = np.array_split(rng.permutation(len(df)), 5)
    y = df["cnt"].to_numpy(float)
    methods = [
        "OLS (linear temp)",
        "OLS (quadratic temp)",
        "log-OLS (quadratic temp)",
        "Poisson (quadratic temp)",
        "Negative binomial (quadratic temp)",
    ]
    errors = {m: [] for m in methods}
    actual = []
    for test_idx in folds:
        train_idx = np.setdiff1d(np.arange(len(df)), test_idx)
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        ytr, yte = y[train_idx], y[test_idx]
        actual.append(yte)
        for method in methods:
            quad = "linear" not in method
            Xtr, Xte = design(train, quad), design(test, quad)
            if method.startswith("OLS"):
                pred = Xte.to_numpy(float) @ ols_fit(Xtr, ytr)["beta"]
            elif method.startswith("log"):
                fit = ols_fit(Xtr, np.log(ytr))
                # Duan smearing 校正：把 log 尺度预测还原到原尺度
                pred = np.exp(Xte.to_numpy(float) @ fit["beta"]) * np.mean(np.exp(fit["resid"]))
            elif method.startswith("Poisson"):
                pred = np.exp(Xte.to_numpy(float) @ poisson_fit(Xtr, ytr)["beta"])
            else:
                pred = np.exp(Xte.to_numpy(float) @ nb_fit(Xtr, ytr)["beta"])
            errors[method].append(yte - pred)

    y_all = np.concatenate(actual)
    rows = []
    for method, parts in errors.items():
        err = np.concatenate(parts)
        rows.append(
            {
                "model": method,
                "cv_rmse": float(np.sqrt(np.mean(err**2))),
                "cv_mae": float(np.mean(np.abs(err))),
                # MAPE 对极低租量日（如 22 辆次）极敏感，仅作参考
                "cv_mape_pct": float(np.mean(np.abs(err / y_all)) * 100),
            }
        )
    return pd.DataFrame(rows)



def time_series_cv_metrics(df: pd.DataFrame, n_folds: int = 4) -> pd.DataFrame:
    """Expanding-window (walk-forward) evaluation respecting time order.

    The first 60% of days form the initial training window; each fold then
    tests on the next contiguous block and expands the training window.
    Unlike shuffled k-fold, no future day is ever used to predict the past,
    so this is the honest estimate for forward-looking use. Covariates are
    same-day weather/calendar variables, i.e. this evaluates conditional
    demand estimation given known weather, not a weather forecast.
    """
    y = df["cnt"].to_numpy(float)
    methods = ["OLS (linear temp)", "OLS (quadratic temp)",
               "log-OLS (quadratic temp)", "Poisson (quadratic temp)",
               "Negative binomial (quadratic temp)"]
    start = int(len(df) * 0.6)
    edges = np.linspace(start, len(df), n_folds + 1).astype(int)
    errors = {m: [] for m in methods}; actual = []
    for k in range(n_folds):
        train_idx = np.arange(0, edges[k]); test_idx = np.arange(edges[k], edges[k + 1])
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        ytr, yte = y[train_idx], y[test_idx]; actual.append(yte)
        for method in methods:
            quad = "linear" not in method
            Xtr, Xte = design(train, quad), design(test, quad)
            if method.startswith("OLS"):
                pred = Xte.to_numpy(float) @ ols_fit(Xtr, ytr)["beta"]
            elif method.startswith("log"):
                fit = ols_fit(Xtr, np.log(ytr))
                pred = np.exp(Xte.to_numpy(float) @ fit["beta"]) * np.mean(np.exp(fit["resid"]))
            elif method.startswith("Poisson"):
                pred = np.exp(Xte.to_numpy(float) @ poisson_fit(Xtr, ytr)["beta"])
            else:
                pred = np.exp(Xte.to_numpy(float) @ nb_fit(Xtr, ytr)["beta"])
            errors[method].append(yte - pred)
    y_all = np.concatenate(actual); rows = []
    for method, parts in errors.items():
        err = np.concatenate(parts)
        rows.append({"model": method, "ts_cv_rmse": float(np.sqrt(np.mean(err**2))),
                     "ts_cv_mae": float(np.mean(np.abs(err))),
                     "n_test_days": int(len(y_all)),
                     "test_period_start": str(df["dteday"].iloc[start].date()),
                     "test_period_end": str(df["dteday"].iloc[-1].date())})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Figures（SVG：体积小、可缩放、文本可检索，适合 GitHub 展示）
# ---------------------------------------------------------------------------
def save_svg(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, format="svg")
    plt.close(fig)


def make_figures(df, ols, nb, nb_table, temp_curve, peak_c):
    # 图 1：日租量时间序列与 30 日移动平均
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(df["dteday"], df["cnt"], color="#9db8d2", lw=0.8, label="每日租量")
    ax.plot(
        df["dteday"],
        df["cnt"].rolling(30, center=True).mean(),
        color="#17456b",
        lw=2,
        label="30 日移动平均",
    )
    low = df.loc[df["cnt"].idxmin()]
    ax.annotate(
        f"最低点 {low['dteday'].date()}：{int(low['cnt'])} 辆次\n（飓风 Sandy 影响期）",
        xy=(low["dteday"], low["cnt"]),
        xytext=(-170, 55),
        textcoords="offset points",
        fontsize=9,
        arrowprops={"arrowstyle": "->", "color": "#555555"},
    )
    ax.set_ylabel("日租量（辆次）")
    ax.set_xlabel("日期")
    ax.set_title("Figure 1. Daily rentals and 30-day trend (2011-2012)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    save_svg(fig, "fig1_time_series.svg")

    # 图 2：探索性分析——温度散点、季节与天气分组分布
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    for weather, sub in df.groupby("weather_cn"):
        axes[0].scatter(sub["temp_c"], sub["cnt"], s=14, alpha=0.55, label=weather)
    axes[0].set_xlabel("温度（°C）")
    axes[0].set_ylabel("日租量（辆次）")
    axes[0].set_title("Temperature vs rentals (by weather)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)
    order = ["冬", "春", "夏", "秋"]
    axes[1].boxplot([df.loc[df.season_cn == s, "cnt"] for s in order], patch_artist=True)
    axes[1].set_xticklabels(order)
    axes[1].set_xlabel("季节")
    axes[1].set_title("Rentals by season")
    axes[1].grid(axis="y", alpha=0.2)
    order_w = ["晴/少云", "雾/多云", "小雨雪等"]
    axes[2].boxplot(
        [df.loc[df.weather_cn == s, "cnt"] for s in order_w], patch_artist=True
    )
    axes[2].set_xticklabels(order_w)
    axes[2].set_xlabel("天气")
    axes[2].set_title("Rentals by weather")
    axes[2].grid(axis="y", alpha=0.2)
    save_svg(fig, "fig2_exploratory.svg")

    # 图 3：负二项模型效应（IRR 森林图）+ 温度乘数曲线
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    forest = nb_table[
        ~nb_table["term"].isin(["intercept", "temp_c_minus20", "temp_c_minus20_sq"])
    ].iloc[::-1]
    y_pos = np.arange(len(forest))
    axes[0].errorbar(
        forest["irr"],
        y_pos,
        xerr=[forest["irr"] - forest["irr_ci_low"], forest["irr_ci_high"] - forest["irr"]],
        fmt="o",
        color="#17456b",
        ecolor="#7aa3c4",
        capsize=3,
    )
    axes[0].axvline(1, color="red", lw=1, ls="--")
    axes[0].set_yticks(y_pos, forest["term_cn"], fontsize=9)
    axes[0].set_xlabel("发生率比 IRR = exp(系数)（含 95% CI）")
    axes[0].set_title("Negative binomial: multiplicative effects")
    axes[0].grid(axis="x", alpha=0.2)

    axes[1].plot(temp_curve["temp_c"], temp_curve["multiplier_vs_20c"], color="#17456b", lw=2)
    axes[1].axvline(peak_c, color="red", lw=1, ls="--")
    peak_mult = float(temp_curve["multiplier_vs_20c"].max())
    axes[1].annotate(
        f"峰值约 {peak_c:.1f}°C",
        xy=(peak_c, peak_mult),
        xytext=(8, -18),
        textcoords="offset points",
        fontsize=9,
        color="red",
    )
    axes[1].set_xlabel("温度（°C）")
    axes[1].set_ylabel("相对 20°C 的租量乘数")
    axes[1].set_title("Temperature effect (quadratic)")
    axes[1].grid(alpha=0.2)
    save_svg(fig, "fig3_nb_effects.svg")

    # 图 4：诊断——OLS 残差与负二项拟合
    resid = ols["resid"]
    std_resid = resid / (ols["sigma"] * np.sqrt(1 - ols["hat"]))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].scatter(ols["fitted"], resid, s=16, alpha=0.55)
    axes[0, 0].axhline(0, color="red", lw=1)
    axes[0, 0].set_xlabel("OLS 拟合值")
    axes[0, 0].set_ylabel("残差")
    axes[0, 0].set_title("Residuals vs fitted (heteroskedasticity)")
    stats.probplot(std_resid, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title("Standardised residuals Q-Q plot")
    axes[1, 0].plot(df["dteday"], resid, lw=0.8)
    axes[1, 0].axhline(0, color="red", lw=1)
    axes[1, 0].set_xlabel("日期")
    axes[1, 0].set_ylabel("OLS 残差")
    axes[1, 0].set_title("Residuals over time (autocorrelation)")
    axes[1, 1].scatter(nb["fitted"], df["cnt"], s=16, alpha=0.55)
    lims = [0, max(nb["fitted"].max(), df["cnt"].max()) * 1.05]
    axes[1, 1].plot(lims, lims, color="red", lw=1)
    axes[1, 1].set_xlim(lims)
    axes[1, 1].set_ylim(lims)
    axes[1, 1].set_xlabel("负二项模型拟合值")
    axes[1, 1].set_ylabel("实际日租量")
    axes[1, 1].set_title("Actual vs fitted (negative binomial)")
    for ax in axes.ravel():
        ax.grid(alpha=0.2)
    save_svg(fig, "fig4_diagnostics.svg")


def write_csv(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(OUT / name, index=False, encoding="utf-8", float_format="%.6g")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_data()
    y = df["cnt"].to_numpy(float)

    # --- 描述统计与分组均值 ---
    desc = (
        df[["cnt", "temp_c", "atemp_c", "hum_pct", "wind_kmh"]]
        .describe()
        .T.reset_index(names="variable")
    )
    write_csv(desc, "descriptive_statistics.csv")

    group = (
        df.groupby(["season_cn", "weather_cn"], observed=True)["cnt"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
        .rename(columns={"season_cn": "season", "weather_cn": "weather"})
    )
    write_csv(group, "group_means_season_weather.csv")

    def group_mean(col, value):
        sub = df.loc[df[col] == value, "cnt"]
        return {"n": int(len(sub)), "mean": float(sub.mean()), "median": float(sub.median())}

    # --- 模型拟合与比较 ---
    X_lin, X_quad = design(df, quadratic=False), design(df, quadratic=True)
    ols_lin = ols_fit(X_lin, y)
    ols_quad = ols_fit(X_quad, y)
    log_ols = ols_fit(X_quad, np.log(y))
    pois = poisson_fit(X_quad, y)
    nb = nb_fit(X_quad, y)

    comparison = pd.DataFrame(
        [
            {"model": "OLS (linear temp)", "in_sample_rmse": ols_lin["rmse"],
             "in_sample_mae": ols_lin["mae"], "r2": ols_lin["r2"],
             "adj_r2": ols_lin["adj_r2"], "aic": ols_lin["aic"], "bic": ols_lin["bic"]},
            {"model": "OLS (quadratic temp)", "in_sample_rmse": ols_quad["rmse"],
             "in_sample_mae": ols_quad["mae"], "r2": ols_quad["r2"],
             "adj_r2": ols_quad["adj_r2"], "aic": ols_quad["aic"], "bic": ols_quad["bic"]},
            {"model": "log-OLS (quadratic temp)", "in_sample_rmse": np.nan,
             "in_sample_mae": np.nan, "r2": log_ols["r2"],
             "adj_r2": log_ols["adj_r2"], "aic": np.nan, "bic": np.nan},
            {"model": "Poisson (quadratic temp)", "in_sample_rmse": pois["rmse"],
             "in_sample_mae": pois["mae"], "r2": np.nan, "adj_r2": np.nan,
             "aic": pois["aic"], "bic": pois["bic"]},
            {"model": "Negative binomial (quadratic temp)", "in_sample_rmse": nb["rmse"],
             "in_sample_mae": nb["mae"], "r2": np.nan, "adj_r2": np.nan,
             "aic": nb["aic"], "bic": nb["bic"]},
        ]
    ).merge(cv_metrics(df), on="model", how="left")
    ts_cv = time_series_cv_metrics(df)
    comparison = comparison.merge(ts_cv, on="model", how="left")
    write_csv(comparison, "model_comparison.csv")
    write_csv(ts_cv, "time_series_cv.csv")

    ols_table = coef_table(X_quad.columns, ols_quad)
    pois_table = coef_table(X_quad.columns, pois, exponentiate=True)
    nb_table = coef_table(X_quad.columns, nb, exponentiate=True)
    write_csv(ols_table, "coefficients_ols.csv")
    write_csv(pois_table, "coefficients_poisson.csv")
    write_csv(nb_table, "coefficients_negative_binomial.csv")
    vif = vif_table(X_quad)
    write_csv(vif, "vif.csv")

    # --- 诊断：异方差（Breusch-Pagan）、自相关（DW）、影响点（Cook 距离） ---
    aux = ols_fit(X_quad, ols_quad["resid"] ** 2)
    bp_stat = len(df) * aux["r2"]
    bp_p = float(stats.chi2.sf(bp_stat, X_quad.shape[1] - 1))
    resid = ols_quad["resid"]
    dw = float(np.sum(np.diff(resid) ** 2) / np.sum(resid**2))
    lag1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    p_dim = X_quad.shape[1]
    std_resid = resid / (ols_quad["sigma"] * np.sqrt(1 - ols_quad["hat"]))
    cook = (std_resid**2 / p_dim) * (ols_quad["hat"] / (1 - ols_quad["hat"]))
    cook_order = np.argsort(cook)[::-1][:10]
    influential = df.iloc[cook_order][
        ["dteday", "season_cn", "weather_cn", "temp_c", "hum_pct", "wind_kmh", "cnt"]
    ].copy()
    influential.columns = ["date", "season", "weather", "temp_c", "hum_pct", "wind_kmh", "cnt"]
    influential["date"] = influential["date"].dt.date
    influential["ols_fitted"] = ols_quad["fitted"][cook_order]
    influential["ols_resid"] = resid[cook_order]
    influential["leverage"] = ols_quad["hat"][cook_order]
    influential["cook_distance"] = cook[cook_order]
    write_csv(influential, "influential_points.csv")

    # --- 温度峰值（负二项）与 delta 法置信区间 ---
    names = list(X_quad.columns)
    i1, i2 = names.index("temp_c_minus20"), names.index("temp_c_minus20_sq")
    b1, b2 = nb["beta"][i1], nb["beta"][i2]
    peak_c = 20 - b1 / (2 * b2)
    grad = np.array([-1 / (2 * b2), b1 / (2 * b2**2)])  # d(peak)/d(b1, b2)
    peak_se = float(np.sqrt(grad @ nb["cov"][np.ix_([i1, i2], [i1, i2])] @ grad))

    def temp_multiplier(temp_c: float, ref_c: float = 20.0) -> float:
        return float(
            np.exp(b1 * (temp_c - ref_c) + b2 * ((temp_c - 20) ** 2 - (ref_c - 20) ** 2))
        )

    grid = np.arange(0, 36, 1.0)
    temp_curve = pd.DataFrame(
        {"temp_c": grid, "multiplier_vs_20c": [temp_multiplier(t) for t in grid]}
    )
    write_csv(temp_curve, "temperature_curve.csv")

    # --- 敏感性分析：剔除极端日后关键结论是否稳定（主分析保留全部样本） ---
    sandy = df["dteday"].isin(pd.to_datetime(["2012-10-29", "2012-10-30"])).to_numpy()
    top10 = np.isin(np.arange(len(df)), cook_order)
    sens_rows = []
    for label, mask in [
        ("full sample", np.ones(len(df), bool)),
        ("exclude 2012-10-29/30 (Hurricane Sandy)", ~sandy),
        ("exclude top-10 Cook distance days", ~top10),
    ]:
        fit = nb if label == "full sample" else nb_fit(X_quad[mask], y[mask])
        beta = dict(zip(names, fit["beta"]))
        sens_rows.append(
            {
                "sample": label,
                "n": int(mask.sum()),
                "alpha": fit["alpha"],
                "year_2012_pct": (np.exp(beta["year_2012"]) - 1) * 100,
                "weather_light_rain_snow_pct": (np.exp(beta["weather_light_rain_snow"]) - 1) * 100,
                "workingday_pct": (np.exp(beta["workingday"]) - 1) * 100,
                "temp_peak_c": 20 - beta["temp_c_minus20"] / (2 * beta["temp_c_minus20_sq"]),
            }
        )
    sensitivity = pd.DataFrame(sens_rows)
    write_csv(sensitivity, "sensitivity_analysis.csv")

    # --- 运营场景预测：同一典型日、不同天气/温度下的期望租量与近似预测区间 ---
    beta = dict(zip(names, nb["beta"]))

    def scenario(temp_c, weather="clear", season="autumn", workingday=1,
                 holiday=0, year=1, hum_pct=60.0, wind_kmh=12.0):
        eta = (
            beta["intercept"]
            + beta["year_2012"] * year
            + beta.get(season, 0.0)
            + beta["holiday"] * holiday
            + beta["workingday"] * workingday
            + (beta["weather_mist"] if weather == "mist" else 0.0)
            + (beta["weather_light_rain_snow"] if weather == "light_rain_snow" else 0.0)
            + b1 * (temp_c - 20)
            + b2 * (temp_c - 20) ** 2
            + beta["humidity_per10"] * hum_pct / 10
            + beta["wind_per10"] * wind_kmh / 10
        )
        mu = float(np.exp(eta))
        sd = float(np.sqrt(mu + nb["alpha"] * mu**2))  # NB2 方差
        return mu, sd

    scenario_defs = [
        ("Typical clear working day (autumn 2012, 25C)", dict(temp_c=25)),
        ("Same, but mist/cloud", dict(temp_c=25, weather="mist")),
        ("Same, but light rain/snow", dict(temp_c=25, weather="light_rain_snow")),
        ("Same, but 10C", dict(temp_c=10)),
        ("Same, but 35C", dict(temp_c=35)),
        ("Typical clear holiday (autumn 2012, 25C, non-working day)",
         dict(temp_c=25, workingday=0, holiday=1)),
    ]
    scenario_rows = []
    for label, kwargs in scenario_defs:
        mu, sd = scenario(**kwargs)
        scenario_rows.append(
            {
                "scenario": label,
                "expected_cnt": mu,
                "predictive_sd": sd,
                "approx_pi95_low": max(mu - 1.96 * sd, 0.0),
                "approx_pi95_high": mu + 1.96 * sd,
            }
        )
    scenarios = pd.DataFrame(scenario_rows)
    write_csv(scenarios, "scenario_predictions.csv")

    make_figures(df, ols_quad, nb, nb_table, temp_curve, peak_c)

    # --- 汇总 JSON：README 中的每个数字都应能在此找到出处 ---
    nb_pct = {
        row.term: float(row.pct_change) for row in nb_table.itertuples() if row.term != "intercept"
    }
    summary = {
        "seed": SEED,
        "n": int(len(df)),
        "date_min": str(df["dteday"].min().date()),
        "date_max": str(df["dteday"].max().date()),
        "missing_values": int(df.isna().sum().sum()),
        "cnt_mean": float(df["cnt"].mean()),
        "cnt_median": float(df["cnt"].median()),
        "cnt_sd": float(df["cnt"].std()),
        "cnt_min": int(df["cnt"].min()),
        "cnt_min_date": str(df.loc[df["cnt"].idxmin(), "dteday"].date()),
        "cnt_max": int(df["cnt"].max()),
        "cnt_max_date": str(df.loc[df["cnt"].idxmax(), "dteday"].date()),
        "corr_temp_cnt": float(df[["temp_c", "cnt"]].corr().iloc[0, 1]),
        "corr_atemp_temp": float(df[["temp_c", "atemp_c"]].corr().iloc[0, 1]),
        "corr_humidity_cnt": float(df[["hum_pct", "cnt"]].corr().iloc[0, 1]),
        "corr_wind_cnt": float(df[["wind_kmh", "cnt"]].corr().iloc[0, 1]),
        "group_means": {
            "year_2011": group_mean("yr", 0),
            "year_2012": group_mean("yr", 1),
            "winter": group_mean("season_cn", "冬"),
            "spring": group_mean("season_cn", "春"),
            "summer": group_mean("season_cn", "夏"),
            "autumn": group_mean("season_cn", "秋"),
            "clear": group_mean("weather_cn", "晴/少云"),
            "mist": group_mean("weather_cn", "雾/多云"),
            "light_rain_snow": group_mean("weather_cn", "小雨雪等"),
            "holiday": group_mean("holiday", 1),
            "workingday": group_mean("workingday", 1),
            "non_workingday": group_mean("workingday", 0),
        },
        "ols_quadratic": {
            "r2": ols_quad["r2"],
            "adj_r2": ols_quad["adj_r2"],
            "press_rmse": ols_quad["press_rmse"],
            "breusch_pagan_stat": float(bp_stat),
            "breusch_pagan_p": bp_p,
            "durbin_watson": dw,
            "resid_lag1_corr": lag1,
            "max_cook_distance": float(cook.max()),
            "max_cook_date": str(df.iloc[int(np.argmax(cook))]["dteday"].date()),
        },
        "poisson": {
            "pearson_dispersion": pois["pearson_dispersion"],
            "aic": pois["aic"],
            "bic": pois["bic"],
            "loglik": pois["loglik"],
        },
        "negative_binomial": {
            "alpha": nb["alpha"],
            "pearson_dispersion": nb["pearson_dispersion"],
            "aic": nb["aic"],
            "bic": nb["bic"],
            "loglik": nb["loglik"],
            "lr_vs_poisson": float(2 * (nb["loglik"] - pois["loglik"])),
            "pct_change": nb_pct,
            "temp_peak_c": float(peak_c),
            "temp_peak_se": peak_se,
            "temp_peak_ci95": [float(peak_c - 1.96 * peak_se), float(peak_c + 1.96 * peak_se)],
            "temp_multiplier": {
                "10c_vs_20c": temp_multiplier(10),
                "20c_vs_10c": temp_multiplier(20, ref_c=10),
                "peak_vs_20c": temp_multiplier(peak_c),
                "30c_vs_peak": temp_multiplier(30, ref_c=peak_c),
                "35c_vs_peak": temp_multiplier(35, ref_c=peak_c),
            },
        },
        "vif_max": {"term": str(vif.iloc[0]["term"]), "vif": float(vif.iloc[0]["vif"])},
        "model_comparison": comparison.to_dict(orient="records"),
        "time_series_cv_note": "Expanding-window CV (train on past, test on next block); shuffled 5-fold CV is interpolation only and optimistic under autocorrelation.",
        "sensitivity": sensitivity.to_dict(orient="records"),
        "scenarios": scenarios.to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"样本量 n = {len(df)}（{summary['date_min']} 至 {summary['date_max']}）")
    print(f"日租量均值 {summary['cnt_mean']:.1f}，中位数 {summary['cnt_median']:.0f}，"
          f"范围 {summary['cnt_min']}–{summary['cnt_max']}")
    print("\n模型比较（随机五折 CV，种子固定）")
    print(comparison.round(2).to_string(index=False))
    print(f"\nPoisson Pearson 离散度 = {pois['pearson_dispersion']:.1f}（远大于 1，过度离散）")
    print(f"负二项 alpha = {nb['alpha']:.4f}，AIC = {nb['aic']:.1f}"
          f"（Poisson AIC = {pois['aic']:.1f}）")
    print(f"温度峰值约 {peak_c:.1f}°C（delta 法 95% CI "
          f"{peak_c - 1.96 * peak_se:.1f}–{peak_c + 1.96 * peak_se:.1f}°C）")
    print("\n负二项系数（百分比变化）")
    print(nb_table[["term_cn", "coef", "std_error", "p_value", "pct_change"]]
          .round(4).to_string(index=False))
    print(f"\n结果已写入 {OUT}")


if __name__ == "__main__":
    main()
