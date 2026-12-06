import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.baselines import compute_kinematic_baselines
from src.reservoir import SophiaFast173M


def bootstrap_pearson(x: np.ndarray, y: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(x)
    rs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(x[idx]) > 1e-9 and np.std(y[idx]) > 1e-9:
            rs[i] = np.corrcoef(x[idx], y[idx])[0, 1]
        else:
            rs[i] = 0.0
    ci_low, ci_high = np.percentile(rs, [2.5, 97.5])
    return float(np.mean(rs)), float(ci_low), float(ci_high)


def run_benchmark(data_dir: str, cache_dir: str):
    # --- Пытаемся использовать SAFE-кэш из build_reproducible_release.py ---
    safe_cache = os.path.join(cache_dir, "caches_safe", "man_coverage_895_safe.pt")
    raw_w23 = os.path.join(cache_dir, "nfl2027_man450_173m.pt")
    raw_w24 = os.path.join(cache_dir, "nfl2027_man1000_2024.pt")

    rows = []
    if os.path.exists(safe_cache):
        print(f"[Cache] Загружаю SAFE-кэш: {safe_cache}")
        ckpt = torch.load(safe_cache, map_location="cpu", weights_only=True)
        seasons = ckpt["season"].numpy()
        g_ids = ckpt["game_id"].numpy()
        p_ids = ckpt["play_id"].numpy()
        n_ids = ckpt["nfl_id"].numpy()
        waves = ckpt["waves"]
        for i in range(len(seasons)):
            vec_np = waves[i].numpy()
            rows.append({
                "season": int(seasons[i]),
                "game_id": int(g_ids[i]),
                "play_id": int(p_ids[i]),
                "nfl_id": int(n_ids[i]),
                "sophia_phase_burst": SophiaFast173M.extract_phase_burst_index(vec_np),
            })
    else:
        # Fallback на raw-кэши (старый формат словаря)
        if not (os.path.exists(raw_w23) and os.path.exists(raw_w24)):
            raise FileNotFoundError(
                f"Не найдены ни SAFE-кэш ({safe_cache}), ни RAW-кэши "
                f"({raw_w23}, {raw_w24}). Сначала запустите "
                f"scripts/build_reproducible_release.py"
            )
        print("[Cache] SAFE-кэш не найден, гружу RAW-кэши...")
        for season, path in [(2023, raw_w23), (2024, raw_w24)]:
            wmap = torch.load(path, map_location="cpu", weights_only=False)
            for (gid, pid, nid), vec in wmap.items():
                vec_np = vec.numpy() if torch.is_tensor(vec) else np.asarray(vec)
                rows.append({
                    "season": season,
                    "game_id": gid,
                    "play_id": pid,
                    "nfl_id": nid,
                    "sophia_phase_burst": SophiaFast173M.extract_phase_burst_index(vec_np),
                })

    if not rows:
        raise RuntimeError("Кэш волн пуст — нечего анализировать.")

    # --- Метаданные игроков и розыгрышей ---
    pp_path = os.path.join(data_dir, "player_play.csv")
    if not os.path.exists(pp_path):
        raise FileNotFoundError(
            f"Не найден {pp_path}. Скачайте NFL Big Data Bowl 2027 "
            f"и положите CSV в {data_dir}"
        )

    pp = pd.read_csv(pp_path, usecols=[
        "game_id", "play_id", "nfl_id", "lined_up_position",
        "route_ran", "separation_at_pass_forward"
    ])
    pl_path = os.path.join(data_dir, "players.csv")
    pl = pd.read_csv(pl_path, usecols=["nfl_id", "display_name"]) if os.path.exists(pl_path) else pd.DataFrame(columns=["nfl_id", "display_name"])

    df = pd.DataFrame(rows).merge(pp, on=["game_id", "play_id", "nfl_id"], how="inner")
    if len(pl) > 0:
        df = df.merge(pl, on="nfl_id", how="left")

    # --- Кинематические бейзлайны ---
    base_records = []
    for season, fname in [(2023, "game_tracking_2023.csv"), (2024, "game_tracking_2024.csv")]:
        gt_path = os.path.join(data_dir, fname)
        if not os.path.exists(gt_path):
            print(f"[Skip] Не найден {gt_path}, пропускаю кинематику для сезона {season}")
            continue
        sub_keys = set(zip(
            df[df["season"] == season]["game_id"],
            df[df["season"] == season]["play_id"],
            df[df["season"] == season]["nfl_id"],
        ))
        gt = pd.read_csv(gt_path, usecols=["game_id", "play_id", "nfl_id", "time", "x", "y", "s", "a", "dir", "o", "event"])
        gt_s = gt[[(g, p, n) in sub_keys for g, p, n in zip(gt["game_id"], gt["play_id"], gt["nfl_id"])]].sort_values(["game_id", "play_id", "nfl_id", "time"])

        for (gid, pid, nid), grp in gt_s.groupby(["game_id", "play_id", "nfl_id"]):
            snap_idx = grp.index[grp["event"].isin(["ball_snap", "autoevent_ballsnap"])]
            s_pos = snap_idx[0] if len(snap_idx) > 0 else grp.index[0]
            pass_idx = grp.index[grp["event"].isin(["pass_forward", "autoevent_passforward", "pass_arrived"])]
            e_pos = pass_idx[0] if len(pass_idx) > 0 else grp.index[-1]
            seg = grp.loc[s_pos:e_pos]
            if len(seg) < 6:
                seg = grp.iloc[:min(35, len(grp))]

            metrics = compute_kinematic_baselines(seg["x"].to_numpy(), seg["y"].to_numpy(), dt=0.1)
            twist = np.abs(((seg["dir"].fillna(0) - seg["o"].fillna(0) + 180.0) % 360.0) - 180.0)
            metrics["max_body_twist"] = float(np.max(twist))
            metrics["game_id"] = gid
            metrics["play_id"] = pid
            metrics["nfl_id"] = nid
            base_records.append(metrics)

    if base_records:
        df_full = df.merge(pd.DataFrame(base_records), on=["game_id", "play_id", "nfl_id"], how="inner")
    else:
        print("[Warning] Кинематические бейзлайны не посчитаны — нет game_tracking CSV.")
        df_full = df

    y = df_full["separation_at_pass_forward"].to_numpy()

    print("=" * 84)
    print(f"ABLATION & BASELINE COMPARISON ON N = {len(df_full)} MAN_COVERAGE DUELS (2023–2024)")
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
        r_p, p_p = pearsonr(df_full[col], y)
        r_s, p_s = spearmanr(df_full[col], y)
        print(f"  {label:32s} | Pearson r = {r_p:+.4f} (p = {p_p:.2e}) | Spearman rho = {r_s:+.4f}")

    # --- Year-over-Year Stability + Bootstrap CI ---
    wr = df_full[df_full["lined_up_position"].isin(["WR", "SLOT_WR"])]
    cols_avail = [c for c in ["sophia_phase_burst", "max_speed", "max_jerk"] if c in wr.columns]
    if len(wr) > 0 and cols_avail:
        p23 = wr[wr["season"] == 2023].groupby("nfl_id")[cols_avail].mean()
        p24 = wr[wr["season"] == 2024].groupby("nfl_id")[cols_avail].mean()
        both = p23.join(p24, lsuffix="_23", rsuffix="_24", how="inner")

        print("\n" + "=" * 84)
        print(f"YEAR-OVER-YEAR STABILITY (2023 vs. 2024, N = {len(both)} RECEIVERS) + 10,000 BOOTSTRAP CI")
        print("=" * 84)
        for m_name, col_base in [("Peak Speed", "max_speed"), ("Kinematic Jerk", "max_jerk"), ("Sophia Phase-Burst", "sophia_phase_burst")]:
            if f"{col_base}_23" not in both.columns:
                continue
            x23 = both[f"{col_base}_23"].to_numpy()
            x24 = both[f"{col_base}_24"].to_numpy()
            r_val, p_val = pearsonr(x23, x24)
            _, ci_l, ci_h = bootstrap_pearson(x23, x24)
            print(f"  {m_name:22s} | r = {r_val:+.3f} (p = {p_val:.4f}) | Bootstrap 95% CI: [{ci_l:+.3f}, {ci_h:+.3f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join("data_nfl2027", "nfl-big-data-bowl-2027"))
    parser.add_argument("--cache", default=".")
    args = parser.parse_args()
    run_benchmark(args.data, args.cache)