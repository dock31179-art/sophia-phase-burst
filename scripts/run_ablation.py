import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.baselines import compute_kinematic_baselines
from src.reservoir import SophiaFast173M


def load_flex_table(base_dir: str, stem: str, usecols=None) -> pd.DataFrame:
    for ext in (".parquet", ".csv"):
        path = os.path.join(base_dir, stem + ext)
        if os.path.exists(path):
            return (
                pd.read_parquet(path, columns=usecols)
                if ext == ".parquet"
                else pd.read_csv(path, usecols=usecols)
            )
    raise FileNotFoundError(f"Таблица '{stem}' (.parquet или .csv) не найдена в {base_dir}")


def bootstrap_pearson(x: np.ndarray, y: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(x)
    rs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        x_sub = x.take(idx)
        y_sub = y.take(idx)
        if np.std(x_sub) > 1e-9 and np.std(y_sub) > 1e-9:
            rs.__setitem__(i, np.corrcoef(x_sub, y_sub).__getitem__((0, 1)))
        else:
            rs.__setitem__(i, 0.0)
    ci_low, ci_high = np.percentile(rs, [2.5, 97.5])
    return float(np.mean(rs)), float(ci_low), float(ci_high)


def run_benchmark(data_dir: str, cache_dir: str):
    safe_cache = os.path.join(cache_dir, "caches_safe", "man_coverage_895_safe.pt")
    if not os.path.exists(safe_cache):
        raise FileNotFoundError(
            f"Не найден SAFE-кэш: {safe_cache}. "
            f"Сначала запустите python scripts/build_reproducible_release.py"
        )

    print(f"[Cache] Загружаю SAFE-кэш (weights_only=True): {safe_cache}")
    ckpt = torch.load(safe_cache, map_location="cpu", weights_only=True)
    seasons = ckpt.get("season").numpy()
    g_ids = ckpt.get("game_id").numpy()
    p_ids = ckpt.get("play_id").numpy()
    n_ids = ckpt.get("nfl_id").numpy()
    waves = ckpt.get("waves")

    rows = []
    for i in range(len(seasons)):
        vec_np = waves.narrow(0, i, 1).squeeze(0).numpy()
        rows.append({
            "season": int(seasons.item(i)),
            "game_id": int(g_ids.item(i)),
            "play_id": int(p_ids.item(i)),
            "nfl_id": int(n_ids.item(i)),
            "sophia_phase_burst": SophiaFast173M.extract_phase_burst_index(vec_np),
        })

    if not rows:
        raise RuntimeError("Кэш волн пуст — нечего анализировать.")

    # --- Определяем источник таблиц: полный датасет NFL или лёгкий срез examples/ ---
    full_pp_exists = (
        os.path.exists(os.path.join(data_dir, "player_play.parquet"))
        or os.path.exists(os.path.join(data_dir, "player_play.csv"))
    )
    examples_dir = os.path.join(REPO_ROOT, "examples")

    if full_pp_exists:
        use_examples = False
        pp = load_flex_table(
            data_dir,
            "player_play",
            usecols=["game_id", "play_id", "nfl_id", "lined_up_position", "route_ran", "separation_at_pass_forward"],
        )
        pl_exists = (
            os.path.exists(os.path.join(data_dir, "players.parquet"))
            or os.path.exists(os.path.join(data_dir, "players.csv"))
        )
        pl = load_flex_table(data_dir, "players", usecols=["nfl_id", "display_name"]) if pl_exists else pd.DataFrame(columns=["nfl_id", "display_name"])
    else:
        print(f"[Reviewer Mode] Полный датасет в {data_dir} не найден — переключаюсь на {examples_dir}")
        use_examples = True
        pp = load_flex_table(
            examples_dir,
            "sample_player_play",
            usecols=["game_id", "play_id", "nfl_id", "lined_up_position", "route_ran", "separation_at_pass_forward"],
        )
        pl = pd.DataFrame(columns=["nfl_id", "display_name"])

    df = pd.DataFrame(rows).merge(pp, on=["game_id", "play_id", "nfl_id"], how="inner")
    if len(pl) > 0:
        df = df.merge(pl, on="nfl_id", how="left")

    # --- Кинематические бейзлайны ---
    base_records = []
    tracking_sources = (
        [(2024, examples_dir, "sample_tracking")]
        if use_examples
        else [(2023, data_dir, "game_tracking_2023"), (2024, data_dir, "game_tracking_2024")]
    )

    for season, src_dir, stem in tracking_sources:
        if not (os.path.exists(os.path.join(src_dir, stem + ".parquet")) or os.path.exists(os.path.join(src_dir, stem + ".csv"))):
            print(f"[Skip] Не найден {stem} в {src_dir}, пропускаю кинематику для сезона {season}")
            continue

        df_season = df.loc.__getitem__(df.get("season") == season)
        sub_keys = set(zip(df_season.get("game_id"), df_season.get("play_id"), df_season.get("nfl_id")))
        gt = load_flex_table(src_dir, stem, usecols=["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "a", "dir", "o", "event"])
        mask = [(g, p, n) in sub_keys for g, p, n in zip(gt.get("game_id"), gt.get("play_id"), gt.get("nfl_id"))]
        gt_s = gt.loc.__getitem__(mask).sort_values(["game_id", "play_id", "nfl_id", "time"])

        for (gid, pid, nid), grp in gt_s.groupby(["game_id", "play_id", "nfl_id"]):
            snap_idx = grp.index.__getitem__(grp.get("event").isin(["ball_snap", "autoevent_ballsnap"]))
            s_pos = snap_idx.item(0) if len(snap_idx) > 0 else grp.index.item(0)
            pass_idx = grp.index.__getitem__(grp.get("event").isin(["pass_forward", "autoevent_passforward", "pass_arrived"]))
            e_pos = pass_idx.item(0) if len(pass_idx) > 0 else grp.index.item(-1)
            seg = grp.loc.__getitem__(slice(s_pos, e_pos))
            if len(seg) < 6:
                seg = grp.iloc.__getitem__(slice(0, min(35, len(grp))))

            metrics = compute_kinematic_baselines(seg.get("x").to_numpy(), seg.get("y").to_numpy(), dt=0.1)
            twist = np.abs(((seg.get("dir").fillna(0) - seg.get("o").fillna(0) + 180.0) % 360.0) - 180.0)
            metrics.update({
                "max_body_twist": float(np.max(twist)),
                "game_id": gid,
                "play_id": pid,
                "nfl_id": nid,
            })
            base_records.append(metrics)

    if base_records:
        df_full = df.merge(pd.DataFrame(base_records), on=["game_id", "play_id", "nfl_id"], how="inner")
    else:
        print("[Warning] Кинематические бейзлайны не посчитаны — нет таблиц трекинга.")
        df_full = df

    y = df_full.get("separation_at_pass_forward").to_numpy()

    print("=" * 84)
    print(f"ABLATION & BASELINE COMPARISON ON N = {len(df_full)} MAN_COVERAGE DUELS")
    print("=" * 84)

    features = [
        ("Peak Speed (max_s)", "max_speed"),
        ("Peak Acceleration (max_a)", "max_accel"),
        ("Kinematic Jerk (|da/dt| max)", "max_jerk"),
        ("Kinematic Jerk (Top-3 mean)", "mean_top3_jerk"),
        ("Angular Turn Velocity", "max_angular_vel"),
        ("Ricker Wavelet Burst (CWT)", "cwt_burst_energy"),
        ("Body Torque Twist (|dir - o|)", "max_body_twist"),
        ("SOPHIA-173M Phase-Burst Index", "sophia_phase_burst"),
    ]

    for label, col in features:
        if col not in df_full.columns:
            continue
        r_p, p_p = pearsonr(df_full.get(col), y)
        r_s, _ = spearmanr(df_full.get(col), y)
        print(f"  {label:32s} | Pearson r = {r_p:+.4f} (p = {p_p:.2e}) | Spearman rho = {r_s:+.4f}")

    # --- Year-over-Year Stability + Bootstrap CI ---
    wr = df_full.loc.__getitem__(df_full.get("lined_up_position").isin(["WR", "SLOT_WR"]))
    cols_avail = [c for c in ("sophia_phase_burst", "max_speed", "max_jerk") if c in wr.columns]
    if len(wr) > 0 and cols_avail:
        p23 = wr.loc.__getitem__(wr.get("season") == 2023).groupby("nfl_id").__getitem__(cols_avail).mean()
        p24 = wr.loc.__getitem__(wr.get("season") == 2024).groupby("nfl_id").__getitem__(cols_avail).mean()
        both = p23.join(p24, lsuffix="_23", rsuffix="_24", how="inner")

        if len(both) >= 3:
            print("\n" + "=" * 84)
            print(f"YEAR-OVER-YEAR STABILITY (2023 vs. 2024, N = {len(both)} RECEIVERS) + 10,000 BOOTSTRAP CI")
            print("=" * 84)
            for m_name, col_base in (("Peak Speed", "max_speed"), ("Kinematic Jerk", "max_jerk"), ("Sophia Phase-Burst", "sophia_phase_burst")):
                if f"{col_base}_23" not in both.columns:
                    continue
                x23 = both.get(f"{col_base}_23").to_numpy()
                x24 = both.get(f"{col_base}_24").to_numpy()
                r_val, p_val = pearsonr(x23, x24)
                _, ci_l, ci_h = bootstrap_pearson(x23, x24)
                print(f"  {m_name:22s} | r = {r_val:+.3f} (p = {p_val:.4f}) | Bootstrap 95% CI: [{ci_l:+.3f}, {ci_h:+.3f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join(os.path.dirname(REPO_ROOT), "data_nfl2027", "nfl-big-data-bowl-2027"))
    parser.add_argument("--cache", default=REPO_ROOT)
    args = parser.parse_args()
    run_benchmark(args.data, args.cache)
