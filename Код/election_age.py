"""Проверка прогноза по возрасту кандидатов на выборах президента."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


def fit_age_model(training):
    # Настраиваем шкалу возрастов только по ранним выборам.
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(2,),
            activation="tanh",
            solver="lbfgs",
            alpha=1,
            max_iter=2000,
            random_state=42,
        ),
    )
    ages = ages_in_years(training)
    return model.fit(ages, training["won"])


def check_predictions(model, test):
    # В одном году есть две строки: каждый участник по очереди стоит первым.
    # Победителем считаем кандидата, которому сеть дала большую оценку.
    ages = ages_in_years(test)
    scores = model.predict_proba(ages)[:, 1]
    predictions = test.assign(score=scores)
    selected = predictions.loc[predictions.groupby("year")["score"].idxmax()]
    print(selected[["year", "candidate", "won"]].to_string(index=False))
    print(f"Верных прогнозов сети: {selected['won'].sum()} из {len(selected)}")


def draw_figure(winners, model):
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
    history.legend(loc="lower left", fontsize=8, frameon=False)

    # Справа меняем только возраст кандидата. Каждая линия соответствует
    # одному возрасту соперника, который остаётся постоянным.
    candidate_ages = np.array([45, 55, 65])
    for opponent_age, marker in [(55, "o"), (65, "s")]:
        pairs = np.column_stack((candidate_ages, np.full(3, opponent_age)))
        scores = model.predict_proba(pairs)[:, 1]
        response.plot(
            candidate_ages,
            scores,
            marker=marker,
            linewidth=1.4,
            label=f"Сопернику {opponent_age} лет",
        )
        print(f"Сопернику {opponent_age} лет: {scores.round(3)}")
    response.set(
        title="Как меняется ответ сети?",
        xlabel="Возраст кандидата, лет",
        ylabel="Оценка сети",
        xticks=candidate_ages,
        ylim=(0, 1),
    )
    response.legend(fontsize=8)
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
    model = fit_age_model(data.loc[early])
    check_predictions(model, data.loc[~early])
    draw_figure(winners, model)


if __name__ == "__main__":
    main()
