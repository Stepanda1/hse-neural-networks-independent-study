"""Проверка прогноза по возрасту кандидатов на выборах президента."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


STUDY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = STUDY_DIR / "Данные" / "candidate_age.csv"
FIGURE_FILE = STUDY_DIR / "Графики" / "Возраст_и_выборы.png"
AGE_COLUMNS = ["age_days", "opponent_age_days"]
DAYS_PER_YEAR = 365.2425
FIRST_TEST_YEAR = 1996


def ages_in_years(rows):
    """Переводим оба возраста в годы одинаково при обучении и проверке."""
    return rows[AGE_COLUMNS].to_numpy() / DAYS_PER_YEAR


def gaussian_response(distances):
    """Отклик нейрона максимален в центре и убывает с расстоянием."""
    return np.exp(-0.5 * distances**2)


def make_model(kind, size):
    if kind == "Персептрон":
        layers = [
            MLPClassifier(
                hidden_layer_sizes=(size,),
                activation="tanh",
                solver="lbfgs",
                alpha=1,
                max_iter=2000,
                random_state=42,
            )
        ]
    elif kind == "Радиально-базисная":
        # Центры скрытых нейронов ищем по возрастам, без меток победы.
        layers = [
            KMeans(n_clusters=size, random_state=42, n_init=10),
            FunctionTransformer(gaussian_response),
            LogisticRegression(C=1, max_iter=2000),
        ]
    else:
        raise ValueError(kind)
    return make_pipeline(StandardScaler(), *layers)


def fit_model(kind, size, training):
    return make_model(kind, size).fit(ages_in_years(training), training["won"])


def predict_winners(model, rows):
    scores = model.predict_proba(ages_in_years(rows))[:, 1]
    # При равных оценках выбираем по имени, независимо от порядка строк.
    ranked = rows.assign(score=scores).sort_values(
        ["year", "score", "candidate"], ascending=[True, False, True]
    )
    return ranked.drop_duplicates("year").set_index("year")


def choose_size(kind, development):
    # Учим на всех предыдущих кампаниях, проверяем на следующих четырёх.
    totals = {}
    for size in (2, 4, 6):
        hits = []
        for start in (1948, 1964, 1980):
            training = development[development.year < start]
            validation = development[development.year.between(start, start + 12)]
            model = fit_model(kind, size, training)
            hits.append(int(predict_winners(model, validation)["won"].sum()))
        totals[size] = sum(hits)
        print(f"{kind}, {size} нейронов: {hits}, всего {sum(hits)}/12")
    # При равной точности оставляем меньшую сеть.
    return max(totals, key=lambda size: (totals[size], -size))


def yearly_errors(models, test):
    """Средний квадрат ошибки по двум кандидатам в каждой кампании."""
    errors = {}
    for name, model in models.items():
        scores = model.predict_proba(ages_in_years(test))[:, 1]
        squared = (scores - test["won"]) ** 2
        errors[name] = squared.groupby(test["year"]).mean()
    return pd.DataFrame(errors)


def draw_figure(winners, errors):
    fig, (history, response) = plt.subplots(
        1,
        2,
        figsize=(8.5, 2.8),
        layout="constrained",
    )
    # Сравниваем соперников на день одних и тех же выборов.
    for column, label, style, color in [
        ("age_days", "Победитель", "o-", "#245176"),
        ("opponent_age_days", "Соперник", "s--", "#aa542c"),
    ]:
        history.plot(
            winners["year"],
            winners[column] / DAYS_PER_YEAR,
            style,
            label=label,
            color=color,
            markersize=3,
            linewidth=1.2,
        )
    history.set(
        title="Возраст участников выборов",
        xlabel="Год выборов",
        ylabel="Возраст, лет",
        ylim=(0, 80),
        yticks=range(0, 81, 20),
        xticks=[1900, 1940, 1980, 2024],
    )
    history.axvspan(FIRST_TEST_YEAR, winners["year"].max(), color="#e4edf2", zorder=0)
    history.text(2010, 6, "Тест", ha="center", color="#40515c", fontsize=8)
    history.legend(loc="lower left", fontsize=8, frameon=False)

    # Высота точки показывает ошибку сети на двух строках одних выборов.
    for name, style, color in [
        ("Персептрон", "o-", "#235578"),
        ("Радиально-базисная", "s--", "#aa542c"),
    ]:
        response.plot(
            errors.index,
            errors[name],
            style,
            label=name,
            color=color,
            markersize=4,
            linewidth=1.4,
        )
    response.axhline(0.25, linestyle=":", color="0.35", label="Оценка 0,5 для всех")
    response.set(
        title="Ошибка по выборам: ниже лучше",
        xlabel="Год выборов",
        ylabel="Средний квадрат ошибки",
        ylim=(0, 1),
        xticks=errors.index[::2],
    )
    response.legend(loc="upper left", fontsize=8, frameon=False)
    for axis in (history, response):
        axis.spines[["top", "right"]].set_visible(False)
    FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_FILE, dpi=300)
    plt.close(fig)


def inspect_data(data):
    """Сверяем даты, взаимность пар и необычные возрасты до моделирования."""
    if data.isna().any().any() or data.duplicated(["year", "candidate"]).any():
        raise ValueError("Пропуск или повтор кандидата в одной кампании")
    ages = pd.to_datetime(data.election_date) - pd.to_datetime(data.birth)
    if not ages.dt.days.equals(data.age_days):
        raise ValueError("Возраст расходится с датами")
    for year, pair in data.groupby("year"):
        if len(pair) != 2 or set(pair.won) != {0, 1}:
            raise ValueError(f"Неполная пара: {year}")
        a, b = pair.itertuples(index=False)
        if (a.candidate, a.age_days, b.candidate, b.age_days) != (
            b.opponent,
            b.opponent_age_days,
            a.opponent,
            a.opponent_age_days,
        ):
            raise ValueError(f"Несогласованные соперники: {year}")
    years = data.age_days / DAYS_PER_YEAR
    q1, q3 = years.quantile([0.25, 0.75])
    spread = q3 - q1
    unusual = ~years.between(q1 - 1.5 * spread, q3 + 1.5 * spread)
    print(
        "Строк, участников, классы:",
        len(data),
        data.candidate.nunique(),
        data.won.value_counts().to_dict(),
    )
    print(
        "Возраст: минимум, медиана, максимум", years.min(), years.median(), years.max()
    )
    print("Границы и наблюдения вне них:", q1 - 1.5 * spread, q3 + 1.5 * spread)
    print(data.loc[unusual, ["year", "candidate", "birth"]].to_string(index=False))


def freeze_age(models):
    """Меняем только возраст первого кандидата у уже обученных сетей."""
    ages = np.arange(45, 71)
    fig, axes = plt.subplots(
        1, 2, figsize=(8.5, 2.8), sharex=True, sharey=True, layout="constrained"
    )
    for axis, (kind, model) in zip(axes, models.items()):
        for opponent, style in [(55, "-"), (65, "--")]:
            pairs = np.column_stack((ages, np.full_like(ages, opponent)))
            scores = model.predict_proba(pairs)[:, 1]
            axis.plot(
                ages,
                scores,
                style,
                marker="o",
                markevery=5,
                label=f"Сопернику {opponent} лет",
                markersize=3,
            )
            print(
                kind,
                opponent,
                "для возрастов 45, 50, 55, 60, 65, 70:",
                scores[::5].round(3),
                "максимум при",
                ages[scores.argmax()],
            )
        axis.axhline(0.5, lw=0.8, color="0.6", zorder=0)
        axis.set(title=kind, xlabel="Возраст кандидата, лет", ylim=(0, 1))
        axis.legend(fontsize=8, loc="lower right", frameon=False)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Оценка победы")
    fig.savefig(FIGURE_FILE.with_name("Замораживание_возраста.png"), dpi=300)
    plt.close(fig)


def main():
    data = pd.read_csv(DATA_FILE).sort_values("year", kind="stable")
    inspect_data(data)
    winners = data.loc[data["won"] == 1]
    # Считаем выборы по строкам победителей, иначе каждая пара учтётся дважды.
    for label, group in [
        ("Все выборы", winners),
        ("Обучение", winners.loc[winners["year"] < FIRST_TEST_YEAR]),
        ("Проверка", winners.loc[winners["year"] >= FIRST_TEST_YEAR]),
    ]:
        older_wins = (group["age_days"] > group["opponent_age_days"]).sum()
        print(f"{label}: побед старшего кандидата: {older_wins} из {len(group)}")
    early = data["year"] < FIRST_TEST_YEAR
    development, test = data.loc[early], data.loc[~early]
    kinds = ("Персептрон", "Радиально-базисная")
    sizes = {kind: choose_size(kind, development) for kind in kinds}
    models = {kind: fit_model(kind, sizes[kind], development) for kind in kinds}
    for kind, model in models.items():
        picks = predict_winners(model, test)
        print(f"{kind}, {sizes[kind]} нейронов, тест: {picks.won.sum()}/{len(picks)}")
        print(picks[["candidate", "won"]].to_string())
    errors = yearly_errors(models, test)
    print(errors.round(4).to_string())
    print("Средняя ошибка на тесте:")
    print(errors.mean().round(4).to_string())
    draw_figure(winners, errors)
    freeze_age(models)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
