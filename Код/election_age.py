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


def main():
    data = pd.read_csv(DATA_FILE).sort_values("year", kind="stable")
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


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
