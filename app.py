import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(
    page_title="Оцінювання пріоритетності евакуації постраждалих",
    page_icon="🚑",
    layout="wide",
)


# --- Функції належності (трикутні та трапецієподібні) ---
def trimf(x, a, b, c):
    x = np.asarray(x, dtype=float)
    res = np.zeros_like(x)
    idx1 = (a < x) & (x <= b)
    if b != a:
        res[idx1] = (x[idx1] - a) / (b - a)
    idx2 = (b < x) & (x < c)
    if c != b:
        res[idx2] = (c - x[idx2]) / (c - b)
    res[x == b] = 1.0
    if a == b:
        res[x <= b] = 1.0
    if b == c:
        res[x >= b] = 1.0
    return np.clip(res, 0.0, 1.0)


def trapmf(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    left = np.ones_like(x) if a == b else np.clip((x - a) / (b - a), 0.0, 1.0)
    right = np.ones_like(x) if c == d else np.clip((d - x) / (d - c), 0.0, 1.0)
    return np.minimum(left, right)


def fuzzify_inputs(severity: float, critical: float, mobility: float):
    sev_mf = {
        "low": float(trapmf(severity, 0, 0, 2.5, 4.5)),
        "med": float(trimf(severity, 3.0, 5.5, 8.0)),
        "high": float(trapmf(severity, 6.5, 8.5, 10, 10)),
    }
    crit_mf = {
        "low": float(trapmf(critical, 0.0, 0.0, 0.25, 0.45)),
        "med": float(trimf(critical, 0.3, 0.55, 0.8)),
        "high": float(trapmf(critical, 0.65, 0.85, 1.0, 1.0)),
    }
    mob_mf = {
        "mobile": float(trapmf(mobility, 0.0, 0.0, 0.2, 0.45)),
        "limited": float(trimf(mobility, 0.25, 0.5, 0.75)),
        "immobile": float(trapmf(mobility, 0.55, 0.8, 1.0, 1.0)),
    }
    return sev_mf, crit_mf, mob_mf


def evaluate_fuzzy_priority(
    severity: float,
    critical: float,
    mobility: float,
    confidence: float,
    penalty_score: float = 50.0,
):
    sev_mf, crit_mf, mob_mf = fuzzify_inputs(severity, critical, mobility)

    y = np.linspace(0, 100, 501)
    out_low = trapmf(y, 0, 0, 20, 40)
    out_med = trimf(y, 30, 52, 72)
    out_high = trapmf(y, 62, 82, 100, 100)

    rules = [
        (min(sev_mf["high"], crit_mf["high"]), out_high),
        (min(crit_mf["high"], mob_mf["immobile"]), out_high),
        (min(sev_mf["high"], mob_mf["immobile"]), out_high),
        (min(sev_mf["high"], crit_mf["med"], mob_mf["limited"]), out_high),
        (min(sev_mf["med"], crit_mf["med"]), out_med),
        (min(sev_mf["high"], crit_mf["low"], mob_mf["mobile"]), out_med),
        (min(sev_mf["low"], crit_mf["high"]), out_med),
        (min(crit_mf["med"], mob_mf["limited"]), out_med),
        (min(sev_mf["med"], mob_mf["immobile"]), out_med),
        (min(sev_mf["low"], crit_mf["low"], mob_mf["mobile"]), out_low),
        (min(sev_mf["low"], crit_mf["low"], mob_mf["limited"]), out_low),
        (min(sev_mf["med"], crit_mf["low"], mob_mf["mobile"]), out_low),
    ]

    agg = np.zeros_like(y)
    for strength, mf in rules:
        if strength > 0:
            agg = np.maximum(agg, np.minimum(strength, mf))

    denom = np.sum(agg)
    p_base = float(np.sum(y * agg) / denom) if denom > 0 else 0.0

    c = float(np.clip(confidence, 0.1, 1.0))
    i_evac = p_base * c + penalty_score * (1.0 - c)
    i_evac = float(np.clip(i_evac, 0.0, 100.0))

    needs_verification = c < 0.6

    if i_evac >= 75:
        triage_group = "🔴 Червона (Екстрена)"
    elif i_evac >= 45:
        triage_group = "🟡 Жовта (Невідкладна)"
    else:
        triage_group = "🟢 Зелена (Відкладена)"

    return {
        "p_base": round(p_base, 2),
        "i_evac": round(i_evac, 2),
        "triage_group": triage_group,
        "needs_verification": needs_verification,
        "y_grid": y,
        "agg_mf": agg,
    }


@st.cache_resource
def train_neural_network(n_samples: int = 600, seed: int = 42):
    rng = np.random.default_rng(seed)
    sev = rng.uniform(0.0, 10.0, n_samples)
    crit = rng.uniform(0.0, 1.0, n_samples)
    mob = rng.uniform(0.0, 1.0, n_samples)
    conf = rng.uniform(0.1, 1.0, n_samples)

    targets = np.array([
        evaluate_fuzzy_priority(s, kr, m, c)["i_evac"]
        for s, kr, m, c in zip(sev, crit, mob, conf)
    ])

    # Нормалізація вхідних ознак у [0..1]
    X = np.column_stack([sev / 10.0, crit, mob, conf])
    X_train, X_test, y_train, y_test = train_test_split(
        X, targets, test_size=0.2, random_state=seed
    )

    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        max_iter=800,
        random_state=seed,
    )
    mlp.fit(X_train, y_train)
    preds_test = np.clip(mlp.predict(X_test), 0.0, 100.0)

    metrics = {
        "mae": round(float(mean_absolute_error(y_test, preds_test)), 2),
        "r2": round(float(r2_score(y_test, preds_test)), 4),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    return mlp, metrics


def predict_nn_priority(mlp: MLPRegressor, severity: float, critical: float, mobility: float, confidence: float) -> float:
    x_in = np.array([[severity / 10.0, critical, mobility, float(np.clip(confidence, 0.1, 1.0))]])
    val = float(mlp.predict(x_in)[0])
    return round(float(np.clip(val, 0.0, 100.0)), 2)


def generate_scenario_df(scenario_name: str, mlp: MLPRegressor, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []

    if scenario_name == "Сценарій А: Масове ДТП / завал (16 постраждалих)":
        injury_types = [
            "Артеріальна кровотеча",
            "ЧМТ / втрата свідомості",
            "Комбінована травма / опіки",
            "Закритий перелом кінцівки",
            "Забій / садна",
        ]
        for i in range(1, 17):
            inj = str(rng.choice(injury_types))
            if "кровотеча" in inj or "ЧМТ" in inj:
                sev = float(np.round(rng.uniform(7.5, 9.8), 1))
                crit = float(np.round(rng.uniform(0.65, 0.98), 2))
                mob = float(np.round(rng.uniform(0.7, 1.0), 2))
            elif "Комбінована" in inj or "перелом" in inj:
                sev = float(np.round(rng.uniform(4.5, 7.5), 1))
                crit = float(np.round(rng.uniform(0.3, 0.7), 2))
                mob = float(np.round(rng.uniform(0.4, 0.85), 2))
            else:
                sev = float(np.round(rng.uniform(1.0, 3.8), 1))
                crit = float(np.round(rng.uniform(0.05, 0.3), 2))
                mob = float(np.round(rng.uniform(0.0, 0.25), 2))

            conf = float(np.round(rng.uniform(0.4, 1.0), 2))
            res = evaluate_fuzzy_priority(sev, crit, mob, conf)
            p_nn = predict_nn_priority(mlp, sev, crit, mob, conf)
            records.append({
                "ID": f"P-{i:02d}",
                "Тип ураження": inj,
                "Тяжкість (X1)": sev,
                "Критичність (X2)": crit,
                "Нерухомість (X3)": mob,
                "Достовірність (C)": conf,
                "I_evac (Fuzzy)": res["i_evac"],
                "P_NN (Нейронка)": p_nn,
                "Категорія": res["triage_group"],
                "Перевірка медиком": "⚠️ Так" if res["needs_verification"] else "Ні",
            })

    elif scenario_name == "Сценарій Б: Вплив достовірності даних (C)":
        cases = [
            ("P-01 (Сенсори + лікар)", 8.5, 0.80, 0.90, 1.00),
            ("P-02 (Огляд парамедика)", 8.5, 0.80, 0.90, 0.75),
            ("P-03 (Відео з перешкодами)", 8.5, 0.80, 0.90, 0.50),
            ("P-04 (Слова очевидців)", 8.5, 0.80, 0.90, 0.30),
            ("P-05 (Легка травма, слова свідка)", 2.0, 0.15, 0.10, 0.30),
            ("P-06 (Легка травма, підтверджено)", 2.0, 0.15, 0.10, 0.95),
        ]
        for pid, sev, crit, mob, conf in cases:
            res = evaluate_fuzzy_priority(sev, crit, mob, conf)
            p_nn = predict_nn_priority(mlp, sev, crit, mob, conf)
            records.append({
                "ID": pid,
                "Тип ураження": "Тестовий профіль",
                "Тяжкість (X1)": sev,
                "Критичність (X2)": crit,
                "Нерухомість (X3)": mob,
                "Достовірність (C)": conf,
                "I_evac (Fuzzy)": res["i_evac"],
                "P_NN (Нейронка)": p_nn,
                "Категорія": res["triage_group"],
                "Перевірка медиком": "⚠️ Так" if res["needs_verification"] else "Ні",
            })

    df = pd.DataFrame(records)
    return df.sort_values(by="I_evac (Fuzzy)", ascending=False).reset_index(drop=True)


mlp_model, nn_metrics = train_neural_network()

# --- Інтерфейс ---
st.title("🚑 Оцінювання пріоритетності евакуації постраждалих на основі багатокритеріального аналізу даних")
st.caption(
    "Метод оцінювання пріоритетності на основі багатокритеріального аналізу даних "
    "(нечітка логіка Mamdani + нейромережа MLP + коефіцієнт достовірності). "
    "Остаточне рішення завжди приймає медичний працівник."
)

with st.expander("🧠 Параметри та точність нейромережі (MLPRegressor: шари 32 → 16, ReLU)"):
    st.write(
        f"Навчальна вибірка: **{nn_metrics['train_size']}** записів, тестова: **{nn_metrics['test_size']}** записів | "
        f"Середня абсолютна помилка **MAE**: **{nn_metrics['mae']}** балів | Коефіцієнт детермінації **R²**: **{nn_metrics['r2']}**"
    )

tab1, tab2, tab3 = st.tabs([
    "1. Одиночний постраждалий",
    "2. Моделювання сценаріїв НС",
    "3. Аналіз стабільності (чутливості)",
])

with tab1:
    col_in, col_out = st.columns([1, 1.3])
    with col_in:
        st.subheader("Вхідні параметри")
        severity = st.slider("Тяжкість та тип ураження (X1, 0–10)", 0.0, 10.0, 7.5, 0.1)
        critical = st.slider("Ознаки критичного стану (X2, 0–1)", 0.0, 1.0, 0.75, 0.01)
        mobility = st.slider(
            "Нерухомість / обмеження руху (X3: 0 — ходить сам, 1 — нерухомий)",
            0.0, 1.0, 0.80, 0.05,
        )
        confidence = st.slider("Достовірність даних (C, 0.1–1.0)", 0.1, 1.0, 0.85, 0.05)
        penalty = st.number_input("Коефіцієнт ризику невизначеності P_penalty", 0.0, 100.0, 50.0, 5.0)

    res = evaluate_fuzzy_priority(severity, critical, mobility, confidence, penalty)
    p_nn = predict_nn_priority(mlp_model, severity, critical, mobility, confidence)

    with col_out:
        st.subheader("Результат оцінювання")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Базовий P_base", f"{res['p_base']}")
        m2.metric("Інтегральний I_evac", f"{res['i_evac']}")
        m3.metric("Прогноз NN (MLP)", f"{p_nn}")
        m4.metric("Група", res["triage_group"].split()[0])

        if res["needs_verification"]:
            st.warning("⚠️ Низька достовірність даних (C < 0.6): потрібна першочергова верифікація стану медиком.")
        else:
            st.info("ℹ️ Система виконує функцію інформаційної підтримки. Рішення приймає медичний працівник.")

        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        ax.plot(res["y_grid"], res["agg_mf"], linewidth=2)
        ax.axvline(res["p_base"], linestyle="--", label=f"P_base = {res['p_base']}")
        ax.axvline(res["i_evac"], linestyle=":", label=f"I_evac = {res['i_evac']}")
        ax.axvline(p_nn, linestyle="-.", label=f"NN = {p_nn}")
        ax.set_title("Агрегована функція належності та індекси пріоритету")
        ax.set_xlabel("Шкала пріоритетності [0..100]")
        ax.set_ylabel("Ступінь належності")
        ax.set_ylim(0, 1.08)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

with tab2:
    st.subheader("Ранжування черги евакуації за сценарієм")
    c_sel, c_seed = st.columns([2, 1])
    scenario = c_sel.selectbox(
        "Оберіть сценарій",
        [
            "Сценарій А: Масове ДТП / завал (16 постраждалих)",
            "Сценарій Б: Вплив достовірності даних (C)",
        ],
    )
    seed = c_seed.number_input("Seed генератора", min_value=1, max_value=9999, value=42)

    df_res = generate_scenario_df(scenario, mlp_model, seed=int(seed))
    st.dataframe(df_res, use_container_width=True, hide_index=True)

    fig_bar, ax_bar = plt.subplots(figsize=(8, 3.2))
    ax_bar.barh(df_res["ID"][::-1], df_res["I_evac (Fuzzy)"][::-1])
    ax_bar.set_xlabel("Інтегральний індекс пріоритетності I_evac")
    ax_bar.set_title("Упорядкована черга евакуації (від вищого пріоритету)")
    ax_bar.set_xlim(0, 105)
    ax_bar.grid(True, axis="x", alpha=0.3)
    st.pyplot(fig_bar)

with tab3:
    st.subheader("Перевірка стабільності (чутливості) алгоритму")
    param_choice = st.selectbox(
        "Який параметр плавно змінюємо?",
        ["Тяжкість (X1)", "Критичність (X2)", "Нерухомість (X3)", "Достовірність (C)"],
    )
    fixed_c = st.slider("Фіксована достовірність C для аналізу X1–X3", 0.1, 1.0, 0.9, 0.05)

    if param_choice == "Тяжкість (X1)":
        grid = np.linspace(0, 10, 101)
        vals_fuzzy = [evaluate_fuzzy_priority(v, 0.6, 0.6, fixed_c)["i_evac"] for v in grid]
        vals_nn = [predict_nn_priority(mlp_model, v, 0.6, 0.6, fixed_c) for v in grid]
    elif param_choice == "Критичність (X2)":
        grid = np.linspace(0, 1, 101)
        vals_fuzzy = [evaluate_fuzzy_priority(7.0, v, 0.6, fixed_c)["i_evac"] for v in grid]
        vals_nn = [predict_nn_priority(mlp_model, 7.0, v, 0.6, fixed_c) for v in grid]
    elif param_choice == "Нерухомість (X3)":
        grid = np.linspace(0, 1, 101)
        vals_fuzzy = [evaluate_fuzzy_priority(7.0, 0.6, v, fixed_c)["i_evac"] for v in grid]
        vals_nn = [predict_nn_priority(mlp_model, 7.0, 0.6, v, fixed_c) for v in grid]
    else:
        grid = np.linspace(0.1, 1.0, 91)
        vals_fuzzy = [evaluate_fuzzy_priority(8.0, 0.75, 0.8, v)["i_evac"] for v in grid]
        vals_nn = [predict_nn_priority(mlp_model, 8.0, 0.75, 0.8, v) for v in grid]

    fig_s, ax_s = plt.subplots(figsize=(7, 3))
    ax_s.plot(grid, vals_fuzzy, linewidth=2, label="I_evac (Fuzzy)")
    ax_s.plot(grid, vals_nn, linewidth=2, linestyle="--", label="P_NN (Нейронка MLP)")
    ax_s.set_xlabel(param_choice)
    ax_s.set_ylabel("Індекс пріоритету")
    ax_s.set_title(f"Залежність показників від параметра: {param_choice}")
    ax_s.set_ylim(0, 105)
    ax_s.legend(loc="best", fontsize=8)
    ax_s.grid(True, alpha=0.3)
    st.pyplot(fig_s)
    
