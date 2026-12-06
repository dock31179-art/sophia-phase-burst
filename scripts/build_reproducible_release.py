import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import root_mean_squared_error

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = str(SCRIPT_DIR.parent)
BASE_DIR = str(SCRIPT_DIR.parent.parent)
DATA_DIR = os.environ.get("SOPHIA_DATA_DIR", os.path.join(BASE_DIR, "data_nfl2027", "nfl-big-data-bowl-2027"))


if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from src.reservoir import SophiaFast173M


def load_table_auto(path_no_ext: str, usecols=None) -> pd.DataFrame:
    for ext in (".parquet", ".csv"):
        full_p = path_no_ext + ext if not path_no_ext.endswith(ext) else path_no_ext
        if os.path.exists(full_p):
            return pd.read_parquet(full_p, columns=usecols) if ext == ".parquet" else pd.read_csv(full_p, usecols=usecols)
    raise FileNotFoundError(f"Файл не найден ни в .parquet, ни в .csv: {path_no_ext}")


def export_safe_weights_only_caches():
    """Конвертирует словарные кэши в чистые тензорные словари без pickle (PyTorch 2.6+ weights_only=True)."""
    safe_dir = os.path.join(REPO_DIR, "caches_safe")
    os.makedirs(safe_dir, exist_ok=True)

    g_ids, p_ids, n_ids, seasons, waves = [], [], [], [], []
    for season, fname in [(2023, "nfl2027_man450_173m.pt"), (2024, "nfl2027_man1000_2024.pt")]:
        fpath = os.path.join(BASE_DIR, fname)
        if os.path.exists(fpath):
            raw = torch.load(fpath, map_location="cpu", weights_only=False)
            for (gid, pid, nid), vec in raw.items():
                seasons.append(int(season))
                g_ids.append(int(gid))
                p_ids.append(int(pid))
                n_ids.append(int(nid))
                waves.append(torch.as_tensor(vec, dtype=torch.float32))

    if waves:
        safe_game_path = os.path.join(safe_dir, "man_coverage_895_safe.pt")
        torch.save(
            {
                "season": torch.tensor(seasons, dtype=torch.int32),
                "game_id": torch.tensor(g_ids, dtype=torch.int64),
                "play_id": torch.tensor(p_ids, dtype=torch.int64),
                "nfl_id": torch.tensor(n_ids, dtype=torch.int64),
                "waves": torch.stack(waves, dim=0),
            },
            safe_game_path,
            _use_new_zipfile_serialization=True,
        )
        chk = torch.load(safe_game_path, map_location="cpu", weights_only=True)
        print(f"[Safe Cache OK] man_coverage_895_safe.pt проверен под weights_only=True: {tuple(chk['waves'].shape)}")

    comb_path = os.path.join(BASE_DIR, "sophia_combine_173m.pt")
    if os.path.exists(comb_path):
        raw_c = torch.load(comb_path, map_location="cpu", weights_only=False)
        d_years, c_nids, c_waves, drill_names = [], [], [], []
        for (dy, eid, nid, dtype, dname, att), vec in raw_c.items():
            d_years.append(int(dy))
            c_nids.append(int(nid))
            drill_names.append(str(dname))
            c_waves.append(torch.as_tensor(vec, dtype=torch.float32))
        safe_comb_path = os.path.join(safe_dir, "combine_1219_safe.pt")
        torch.save(
            {
                "draft_year": torch.tensor(d_years, dtype=torch.int32),
                "nfl_id": torch.tensor(c_nids, dtype=torch.int64),
                "waves": torch.stack(c_waves, dim=0),
            },
            safe_comb_path,
            _use_new_zipfile_serialization=True,
        )
        pd.DataFrame({"draft_year": d_years, "nfl_id": c_nids, "drill_name": drill_names}).to_csv(
            os.path.join(safe_dir, "combine_1219_meta.csv"), index=False
        )
        chk_c = torch.load(safe_comb_path, map_location="cpu", weights_only=True)
        print(f"[Safe Cache OK] combine_1219_safe.pt проверен под weights_only=True: {tuple(chk_c['waves'].shape)}")
    for safe_name in ("man_coverage_895_safe.pt", "combine_1219_safe.pt"):
        sp = os.path.join(safe_dir, safe_name)
        if os.path.exists(sp):
            chk_s = torch.load(sp, map_location="cpu", weights_only=True)
            print(f"[Safe Cache Verified] {safe_name} -> {tuple(chk_s['waves'].shape)}")


def build_examples_and_early_horizon_test():
    ex_dir = os.path.join(REPO_DIR, "examples")
    os.makedirs(ex_dir, exist_ok=True)

    raw_exists = (
        os.path.exists(os.path.join(DATA_DIR, "game_tracking_2024.parquet"))
        or os.path.exists(os.path.join(DATA_DIR, "game_tracking_2024.csv"))
    )

    if not raw_exists:
        print("[Reviewer Mode] Сырые таблицы NFL не найдены, запускаем быструю проверку на examples/...")
        gt_sub = load_table_auto(os.path.join(ex_dir, "sample_tracking"))
        pp_valid = load_table_auto(os.path.join(ex_dir, "sample_player_play"))
    else:
        # 1. Сохраняем 5 профилей Combine в examples/
        comb_path = os.path.join(DATA_DIR, "combine_tracking")
        if os.path.exists(comb_path + ".parquet") or os.path.exists(comb_path + ".csv"):
            comb_tr = load_table_auto(
                comb_path,
                usecols=["draft_year", "event_id", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt", "x", "y", "s", "a", "dir"],
            )
            comb_sub = comb_tr[(comb_tr["entity_type"] == "PLAYER") & (comb_tr["drill_type"] == "THREE_CONE_DRILL")]
            sample_c_ids = comb_sub["nfl_id"].drop_duplicates().head(5).tolist()
            comb_demo = comb_sub[comb_sub["nfl_id"].isin(sample_c_ids)].copy()
            comb_demo.to_csv(os.path.join(ex_dir, "sample_combine.csv"), index=False)
            try:
                comb_demo.to_parquet(os.path.join(ex_dir, "sample_combine.parquet"), index=False)
            except Exception:
                pass


    # 2. Отбираем 200 дуэлей MAN_COVERAGE 2024 и сохраняем срез 15 дуэлей в examples/
    pp = load_table_auto(
        os.path.join(DATA_DIR, "player_play"),
        usecols=["game_id", "play_id", "nfl_id", "lined_up_position", "route_ran", "separation_at_pass_forward", "cushion", "team_coverage_man_zone"],
    )
    sharp_routes = {"CROSS", "IN", "OUT", "POST", "HITCH", "SLANT", "CORNER", "GO"}
    pp_man = pp[
        (pp["team_coverage_man_zone"] == "MAN_COVERAGE")
        & (pp["route_ran"].isin(sharp_routes))
        & (pp["separation_at_pass_forward"].notna())
    ].copy()

    gt = load_table_auto(os.path.join(DATA_DIR, "game_tracking_2024"))
    gt_keys = set(zip(gt["game_id"], gt["play_id"], gt["nfl_id"]))
    pp_man["in_gt"] = [(g, p, n) in gt_keys for g, p, n in zip(pp_man["game_id"], pp_man["play_id"], pp_man["nfl_id"])]
    pp_valid = pp_man[pp_man["in_gt"]].groupby("nfl_id", group_keys=False).head(4).head(200).reset_index(drop=True)

    valid_triples = set(zip(pp_valid["game_id"], pp_valid["play_id"], pp_valid["nfl_id"]))
    gt_sub = gt[[(g, p, n) in valid_triples for g, p, n in zip(gt["game_id"], gt["play_id"], gt["nfl_id"])]].copy()
    gt_sub = gt_sub.sort_values(["game_id", "play_id", "nfl_id", "time"]).reset_index(drop=True)

    demo_triples = set(zip(pp_valid.head(15)["game_id"], pp_valid.head(15)["play_id"], pp_valid.head(15)["nfl_id"]))
    gt_demo = gt_sub[[(g, p, n) in demo_triples for g, p, n in zip(gt_sub["game_id"], gt_sub["play_id"], gt_sub["nfl_id"])]]
    gt_demo.to_csv(os.path.join(ex_dir, "sample_tracking.csv"), index=False)
    pp_valid.head(15).to_csv(os.path.join(ex_dir, "sample_player_play.csv"), index=False)
    try:
        gt_demo.to_parquet(os.path.join(ex_dir, "sample_tracking.parquet"), index=False)
        pp_valid.head(15).to_parquet(os.path.join(ex_dir, "sample_player_play.parquet"), index=False)
    except Exception:
        pass
    print(f"[Quick Start OK] Демо-наборы (15 дуэлей + 5 профилей Combine) сохранены в {ex_dir}")

    # 3. Тест раннего горизонта: обрезка за 1.0 секунду (10 кадров) до паса
    w_dir = REPO_DIR if os.path.exists(os.path.join(REPO_DIR, "lorenz_predictor_14diamond.pt")) else BASE_DIR
    model = SophiaFast173M(seed=42, weights_dir=w_dir)
    rows_early = []
    grouped = list(gt_sub.groupby(["game_id", "play_id", "nfl_id"]))
    print(f"[Early Horizon Test] Расчёт {len(grouped)} дуэлей с обрезкой t_pass - 1.0 сек (10 кадров)...")
    t0 = time.time()


    for idx, ((gid, pid, nid), grp) in enumerate(grouped):
        snap_idx = grp.index[grp["event"].isin(["ball_snap", "autoevent_ballsnap"])]
        s_pos = snap_idx[0] if len(snap_idx) > 0 else grp.index[0]
        pass_idx = grp.index[grp["event"].isin(["pass_forward", "autoevent_passforward", "pass_arrived"])]
        e_pos = pass_idx[0] if len(pass_idx) > 0 else grp.index[-1]

        seg_full = grp.loc[s_pos:e_pos]
        if len(seg_full) < 16:
            continue

        seg_early = seg_full.iloc[:-10]
        x_rel = (seg_early["x"].to_numpy() - seg_early["x"].iloc[0]) / 15.0
        y_rel = (seg_early["y"].to_numpy() - seg_early["y"].iloc[0]) / 15.0
        s_n = seg_early["s"].to_numpy() / 10.0
        a_n = seg_early["a"].to_numpy() / 6.0
        rad_dir = np.deg2rad(seg_early["dir"].fillna(0.0).to_numpy())
        rad_twist = np.deg2rad(seg_early["dir"].fillna(0.0).to_numpy() - seg_early["o"].fillna(0.0).to_numpy())

        seq_6ch = np.tanh(np.column_stack([
            x_rel, y_rel, s_n, a_n, np.sin(rad_dir), np.sin(rad_twist)
        ])).astype(np.float32)

        vec = model.encode_play_route(seq_6ch)
        vec_np = vec.numpy() if torch.is_tensor(vec) else np.asarray(vec)
        rows_early.append({
            "game_id": gid,
            "play_id": pid,
            "nfl_id": nid,
            "early_s_max": float(seg_early["s"].max()),
            "early_a_max": float(seg_early["a"].max()),
            "early_sophia_burst": SophiaFast173M.extract_phase_burst_index(vec_np),
        })
        if (idx + 1) % 50 == 0:
            print(f"  Обработано (-1.0s): {idx + 1}/{len(grouped)} ({time.time() - t0:.1f}с)", flush=True)

    df_e = pp_valid.merge(pd.DataFrame(rows_early), on=["game_id", "play_id", "nfl_id"], how="inner")
    y = df_e["separation_at_pass_forward"].to_numpy()

    r_s, p_s = pearsonr(df_e["early_s_max"], y)
    r_a, p_a = pearsonr(df_e["early_a_max"], y)
    r_b, p_b = pearsonr(df_e["early_sophia_burst"], y)

    print("\n" + "=" * 84)
    print(f"ТЕСТ РАННЕГО УПРЕЖДЕНИЯ ЗА 1.0 СЕКУНДУ ДО ПАСА (N={len(df_e)} ДУЭЛЕЙ)")
    print("=" * 84)
    print(f"  Early Speed max_s (-1.0s)      -> Pearson r = {r_s:+.4f} (p = {p_s:.4f})")
    print(f"  Early Accel max_a (-1.0s)      -> Pearson r = {r_a:+.4f} (p = {p_a:.4f})")
    print(f"  Early Sophia Phase-Burst (-1s) -> Pearson r = {r_b:+.4f} (p = {p_b:.4f})")

    df_e["cushion_fill"] = df_e["cushion"].fillna(df_e["cushion"].median())
    n_games = int(df_e["game_id"].nunique())
    if n_games < 2:
        print(f"[Early Horizon OK] Расчёт завершён на {len(df_e)} дуэлях (для CV по матчам нужно >= 2 game_id).")
        return
    gss = GroupShuffleSplit(n_splits=min(10, n_games), test_size=0.25, random_state=42)
    rmses_base, rmses_hyb = [], []

    for tr_i, te_i in gss.split(df_e, y, groups=df_e["game_id"]):
        sc1, sc2 = RobustScaler(), RobustScaler()
        Xb_tr = sc1.fit_transform(df_e.iloc[tr_i][["cushion_fill", "early_s_max", "early_a_max"]])
        Xb_te = sc1.transform(df_e.iloc[te_i][["cushion_fill", "early_s_max", "early_a_max"]])
        Xh_tr = sc2.fit_transform(df_e.iloc[tr_i][["cushion_fill", "early_s_max", "early_a_max", "early_sophia_burst"]])
        Xh_te = sc2.transform(df_e.iloc[te_i][["cushion_fill", "early_s_max", "early_a_max", "early_sophia_burst"]])

        m1 = RidgeCV(alphas=np.logspace(-1, 3, 20)).fit(Xb_tr, y[tr_i])
        m2 = RidgeCV(alphas=np.logspace(-1, 3, 20)).fit(Xh_tr, y[tr_i])
        rmses_base.append(root_mean_squared_error(y[te_i], m1.predict(Xb_te)))
        rmses_hyb.append(root_mean_squared_error(y[te_i], m2.predict(Xh_te)))

    print(f"\nОтложенные матчи (10 сплитов по game_id, горизонт t_pass - 1.0 сек):")
    print(f"  База (cushion + early_s + early_a):        mean RMSE = {np.mean(rmses_base):.4f}")
    print(f"  База + Early Sophia Phase-Burst (-1.0s):   mean RMSE = {np.mean(rmses_hyb):.4f} (выигрыш: {np.mean(rmses_base) - np.mean(rmses_hyb):+.4f} ярда)")

def main():
    export_safe_weights_only_caches()
    build_examples_and_early_horizon_test()

if __name__ == "__main__":
    main()
