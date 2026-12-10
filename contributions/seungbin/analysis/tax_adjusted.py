"""피드백 2a: 유류세 휴일을 '미리 공표된 입력'으로 처리하면 예측이 나아지는가?
보정: 세전 가격 g_pre = g + (그 주에 면제된 세금)으로 모형(특징·마진 포함)을 만들고 추정·예측한 뒤,
      목표 주에 적용될 면제액을 뺀다. 면제 일정은 시행 몇 주~몇 달 전에 법으로 공표되므로 실시간으로 쓸 수 있는 정보다."""
import warnings, numpy as np, pandas as pd
from joblib import Parallel, delayed
import realtime_forecast as rf

SNAP = rf.SNAP_DIR / "2026-11-11"
HOL = {"SFL": [("2022-10-01", "2022-10-31", 0.253)],          # 플로리다 25.3¢, 2022-10-01~31
       "SNY": [("2022-06-01", "2022-12-31", 0.16)]}            # 뉴욕 16¢ (유류세 8¢ + 판매세 약 8¢), 2022-06-01~12-31
NAME = {"SFL": "Florida", "SNY": "New York"}

def cut(dates, code):
    h = pd.Series(0.0, index=dates.index)
    for a, b, v in HOL[code]:
        h[(dates >= a) & (dates <= b)] = v
    return h

def frame(code, adjust):
    x = rf.build_frame(SNAP, code)
    x["h"] = cut(x["date"], code) if adjust else 0.0
    x["g_obs"] = x["g"]; x["g"] = x["g"] + x["h"]
    x["d_g"] = x["g"].diff(); x["y"] = x["d_g"].shift(-1)
    m = x["g"] - x["w_close"]; dev = m - m.rolling(52).mean()
    x["m_hi"] = dev.clip(lower=0); x["m_lo"] = dev.clip(upper=0); x["m_dev"] = dev
    x = rf.clean(x, code)
    return x[x["y"].notna()].reset_index(drop=True)

def run(code, adjust, model, j, x):
    warnings.filterwarnings("ignore")
    cols = rf.MODELS[model]; X = x[cols].to_numpy(float) if cols else None
    mu = rf.fit_one(x["y"].to_numpy(float), X, j)[0]
    td = x.at[j, "target_date"]
    h_next = cut(pd.Series([td]), code).iloc[0] if adjust else 0.0
    return {"region": code, "adjusted": adjust, "model": model, "target_date": td,
            "actual": x.at[j + 1, "g_obs"] if j + 1 < len(x) else np.nan, "pred": x.at[j, "g"] + mu - h_next}

if __name__ == "__main__":
    tasks = []
    for code in HOL:
        for adj in [False, True]:
            x = frame(code, adj)
            idx = x.index[(x["target_date"] >= "2022-01-01") & (x["target_date"] <= "2023-12-31")]
            tasks += [(code, adj, m, j, x) for m in ["M0 ARIMA", "M2 Asym-close+devECM"] for j in idx]
    R = pd.DataFrame(Parallel(n_jobs=-1)(delayed(run)(*t) for t in tasks))
    R.to_csv(rf.ROOT / "outputs" / "improved_forecast" / "tax_adjusted_forecasts.csv", index=False)
    # 노트북 지역 예측과 일치하는지 (보정 안 한 버전)
    ref = pd.read_csv(rf.ROOT / "outputs" / "improved_forecast" / "regional_forecasts.csv", parse_dates=["target_date"])
    ref = ref[ref.model == "Asym-close+devECM"].set_index(["region", "target_date"]).pred
    chk = R[(~R.adjusted) & (R.model == "M2 Asym-close+devECM")].set_index(["region", "target_date"]).pred
    print("max |diff| vs notebook:", float((chk - ref.reindex(chk.index)).abs().max()))
    R["e2"] = (R.actual - R.pred) ** 2
    rows = []
    for (code, model), g in R.groupby(["region", "model"]):
        for lab, a, b in [("휴일 기간(전후 1주 포함)", *{"SFL": ("2022-10-01", "2022-11-14"), "SNY": ("2022-06-01", "2023-01-09")}[code]),
                          ("2022–2023 전체", "2022-01-01", "2023-12-31")]:
            w = g[(g.target_date >= a) & (g.target_date <= b)]
            p = w.pivot(index="target_date", columns="adjusted", values="e2")
            rows.append({"지역": NAME[code], "모형": model, "기간": lab, "주 수": len(p),
                         "RMSE 보정 전(¢)": np.sqrt(p[False].mean()) * 100, "RMSE 보정 후(¢)": np.sqrt(p[True].mean()) * 100})
    S = pd.DataFrame(rows); S["변화(%)"] = (S["RMSE 보정 후(¢)"] / S["RMSE 보정 전(¢)"] - 1) * 100
    S.to_csv(rf.ROOT / "outputs" / "improved_forecast" / "tax_adjustment.csv", index=False)
    pd.set_option("display.width", 200); print(S.round(2).to_string(index=False))
    ev = {"SFL": ["2022-10-03", "2022-11-07"], "SNY": ["2022-06-06", "2023-01-02"]}
    E = R[[str(t.date()) in ev[r] for r, t in zip(R.region, R.target_date)]].copy()
    E["err(¢)"] = (E.actual - E.pred) * 100
    print(E.pivot_table(index=["region", "target_date"], columns=["model", "adjusted"], values="err(¢)").round(1).to_string())
